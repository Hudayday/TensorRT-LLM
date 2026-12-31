# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise DeepSeek-V4.1 compaction through the CSA2 cache and its native reader layouts."""

from random import Random
from types import SimpleNamespace

import pytest
import torch
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
    CSA2CacheManager,
    CSA2CacheRole,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.compressor import (
    CSA2Compressor,
    set_decode_rope_positions,
)
from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout
from tensorrt_llm._torch.attention.backends.sparse.csa2.quantization import read_index_rows
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import build_mla_layout
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_request
from .test_auto_eviction import RandomEviction

_REQUEST = 23
_PROMPT = 129
_LENGTH = 769


def _slots(
    cache: CSA2CacheManager, layer: int, role: CSA2CacheRole, rows: list[int]
) -> torch.Tensor:
    pages = cache.get_cache_indices(_REQUEST, layer, role)
    size = cache.get_buffers(layer, role).shape[1]
    ids = [pages[row // size] * size + row % size for row in rows]
    assert min(ids) >= 0
    return torch.tensor(ids, device="cuda")


def _read(
    cache: CSA2CacheManager, layer: int, role: CSA2CacheRole, rows: list[int]
) -> torch.Tensor:
    slots = _slots(cache, layer, role, rows)
    if role == CSA2CacheRole.INDEX:
        return read_index_rows(cache.get_index_pages(layer), slots)
    return cache.get_buffers(layer, role).flatten(0, 1).view(torch.uint8)[slots]


def _prepare_decode(metadata: CSA2TrtllmMetadata, start: int) -> None:
    metadata.request_ids = [_REQUEST]
    metadata.seq_lens = torch.ones(1, dtype=torch.int32)
    metadata.num_contexts = 0
    metadata.prompt_lens = [_PROMPT]
    metadata.kv_cache_params = KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[start])
    metadata.prepare()
    metadata.begin_model_forward()


@skip_pre_blackwell
@pytest.mark.parametrize(
    "page_size,dtype,reserved", [(128, "fp8", False), (256, "fp8_ds_mla", True)]
)
@torch.inference_mode()
def test_csa2_compaction(page_size: int, dtype: str, reserved: bool) -> None:
    """Keep disjoint groups across native index pages, then finish an odd compressor tail."""
    layout = CSA2Layout((0, 2, 2, 2, 1, 1), (1, 3, 4), (1, 3, 4, 5), candidate_source_layer_id=4)
    cache = CSA2CacheManager(
        KvCacheConfig(
            max_tokens=16384,
            host_cache_size=(64 << 20) if reserved else 0,
            enable_block_reuse=False,
            enable_swa_scratch_reuse=False,
            dtype=dtype,
        ),
        CacheType.SELFKONLY,
        layout=layout,
        num_layers=len(layout.compress_ratios),
        tokens_per_block=page_size,
        mapping=Mapping(),
        max_seq_len=1024,
        max_batch_size=1,
        max_num_tokens=1024,
        dtype=DataType.BF16,
        vocab_size=8192,
    )
    policy = RandomEviction()
    allocated = []
    try:
        with pytest.raises(ValueError, match="multiple of 8"):
            build_mla_layout(cache, granularity=2)
        size = SimpleNamespace(
            prompt_len=_PROMPT, max_new_tokens=_LENGTH - _PROMPT, is_context_init_state=False
        )
        sliding = cache.get_needed_resource_to_completion(size)
        policy.bind_kv_cache_managers(cache)
        assert cache.get_needed_resource_to_completion(size) > sliding
        allocated = cache.add_dummy_requests(
            [_REQUEST], [_LENGTH], is_gen=True, materialize_history=True
        )
        assert allocated
        live = cache.kv_cache_map[_REQUEST]
        assert live.resize(None, _PROMPT)
        cache._stream.synchronize()
        request = make_request(_REQUEST, py_prompt_len=_PROMPT)
        if reserved:
            assert cache.has_cache_tier_below_gpu
            live.suspend()
            policy.evict([request])
            assert request.py_num_compressed_tokens == 0 and live.capacity == _LENGTH
            assert cache._resume_and_restore(_REQUEST, live)
            cache._stream.synchronize()
        metadata = CSA2TrtllmMetadata(
            max_num_requests=1, max_num_tokens=1024, kv_cache_manager=cache
        )
        _prepare_decode(metadata, _LENGTH - 1)

        kept = list(range(136))
        rng = Random((_REQUEST << 32) | (_LENGTH - int(reserved)))
        for group in sorted(rng.sample(range(63), 2)):
            start = 136 + group * 8
            kept.extend(range(start, start + 8))
        kept.extend(range(640, _LENGTH))
        dropped = _LENGTH - len(kept)
        expected = []
        for layer, ratio, role in cache._physical_roles.values():
            data = cache.get_buffers(layer, role)
            active = cache.get_cache_indices(_REQUEST, layer, role)[: live.num_blocks]
            active = [page for page in active if page >= 0]
            if role in (CSA2CacheRole.GLOBAL, CSA2CacheRole.INDEX):
                source = [kept[i] // ratio for i in range(0, len(kept) - ratio + 1, ratio)]
                target = list(range(len(source)))
            else:
                tail = layout.window_size if role == CSA2CacheRole.SWA else 2
                source = list(range(_LENGTH - tail - int(reserved), _LENGTH))
                target = [i - dropped for i in source]
            raw = data.view(torch.uint8)
            raw[active] = torch.randint(
                0, 256, (len(active), *raw.shape[1:]), dtype=torch.uint8, device="cuda"
            )
            if layer == 1 and role in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
                # A known pending value and zero gate make the next pooled pair deterministic.
                slot = _slots(cache, layer, role, [_LENGTH - 1])
                data.flatten(0, 1)[slot] = float(role == CSA2CacheRole.COMPRESSOR_KV)
            expected.append((layer, role, target, _read(cache, layer, role, source)))

        old_blocks = live.num_blocks
        policy.evict([request], reserved_ids={_REQUEST} if reserved else ())
        assert request.py_num_compressed_tokens == dropped
        assert live.capacity == len(kept) and live.num_blocks < old_blocks
        for layer, role, target, reference in expected:
            assert torch.equal(_read(cache, layer, role, target), reference), (layer, role)
        assert cache.get_index_pages(5) is cache.get_index_pages(4)

        # Reuse the metadata instance after shrinking its cached page tables.
        assert live.resize(len(kept) + 1, None)
        _prepare_decode(metadata, len(kept))
        batch = metadata.get_compression_batch(1)
        slots = {i: rows.clone() for i, rows in metadata.csa2_main_write_slots.items()}
        metadata.set_decode_rope_positions(
            torch.tensor([_LENGTH], dtype=torch.int32, device="cuda")
        )
        metadata.resolve_swa_slots()
        assert metadata.csa2_positions.item() == len(kept)
        assert batch.start_positions.item() == len(kept)
        for owner in layout.kv_source_layer_ids:
            ratio = layout.compress_ratios[owner]
            assert metadata.get_compressed_positions(owner).item() == _LENGTH // ratio * ratio
            slot = _slots(cache, owner, CSA2CacheRole.GLOBAL, [len(kept) // ratio])
            assert torch.equal(metadata.csa2_main_write_slots[owner], slot)
            assert torch.equal(slots[owner], slot)
            assert metadata.csa2_visible_lengths[owner].item() == (len(kept) + 1) // ratio
            swa = _slots(cache, owner, CSA2CacheRole.SWA, [len(kept)])
            assert torch.equal(metadata.csa2_swa_write_slots[owner], swa)

        compressor = CSA2Compressor(32, 512, 2, 1e-6).cuda()
        compressor.wkv_gate.weight.zero_()
        compressor.norm.weight.fill_(1)
        latent = compressor(torch.zeros(1, 32, dtype=torch.bfloat16, device="cuda"), batch)
        torch.testing.assert_close(latent, torch.ones_like(latent))
    finally:
        policy.unbind_kv_cache_managers()
        for req in allocated or []:
            cache.free_resources(req)
        cache.shutdown()


@skip_pre_blackwell
def test_mixed_csa2_rope_replay() -> None:
    """Preserve context groups, incomplete pairs and padding across graph replay."""

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    logical = ints([104, 113, 125])
    singles = ints([-1] * 3)
    pairs = ints([8, 10, -1, -1, -1])
    cumulative = ints([2, 2, 3, 4])

    def update() -> None:
        set_decode_rope_positions(logical, (singles,), ((pairs, cumulative),))

    update()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()
    assert pairs.tolist() == [8, 10, 112, 124, -1]
    logical.copy_(ints([105, 114, 126]))
    cumulative.copy_(ints([2, 3, 3, 3]))
    pairs[2:].fill_(-1)
    graph.replay()
    assert pairs.tolist() == [8, 10, 104, -1, -1]
    assert torch.equal(singles, logical)


@pytest.mark.cpu_only
def test_csa2_route_declines_custom_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.modeling_v2 import _router_index
    from tensorrt_llm._torch.models.modeling_auto import AutoModelForCausalLM

    monkeypatch.setattr(_router_index, "_device_compute_capability", lambda: (10, 3))
    config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]),
        mm_encoder_only=False,
        modeling_v2_target=None,
    )
    args = SimpleNamespace(
        modeling_v2="auto",
        extra_resource_managers={
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: RandomEviction()
        },
    )
    assert _router_index.modeling_v2_resolve(config, args) is None
    model = AutoModelForCausalLM._resolve_class(config)
    assert model is not None and model.__name__ == "DeepseekV41ForCausalLM"
    args.modeling_v2 = "require"
    with pytest.raises(ValueError, match="KV token eviction"):
        _router_index.modeling_v2_resolve(config, args)

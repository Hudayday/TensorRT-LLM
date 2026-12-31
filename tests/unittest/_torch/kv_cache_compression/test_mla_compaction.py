# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MLA compaction against V2 slot mappings and the DSA reader's page layout."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
from tensorrt_llm._torch.kv_cache_compression.buffers import use_buffers
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    MLAKVCompaction,
    build_mla_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2, make_request


class _Positions(TokenEvictionManager):
    capabilities = EvictionCapabilities(kv_layouts=("mla", "sparse_mla"))

    def should_evict(self, request: object, source_length: int) -> bool:
        return True


@pytest.mark.cpu_only
def test_mla_rejects_incompatible_cache_before_reading_addresses() -> None:
    manager = make_fake_v2()
    with pytest.raises(ValueError, match="key-only"):
        build_mla_layout(manager)
    manager.kv_factor = 1
    # A PP stage can have no local recurrent layers even when its model has state.
    manager.keeps_recurrent_state = True
    with pytest.raises(ValueError, match="recurrent"):
        build_mla_layout(manager)
    manager.keeps_recurrent_state = False
    manager.max_attention_window_vec = [64]
    with pytest.raises(ValueError, match="sliding"):
        build_mla_layout(manager)
    manager.max_attention_window_vec = []
    manager._sparse_kv_offload = object()
    with pytest.raises(ValueError, match="device-resident"):
        build_mla_layout(manager)


def _manager(mode: str) -> KVCacheManagerV2:
    config = SimpleNamespace(
        num_hidden_layers=3,
        index_topk_pattern=["F", "S", "F"],
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    args = dict(
        num_layers=3,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=64,
        max_seq_len=256,
        max_batch_size=2,
        mapping=Mapping(),
        pretrained_config=config,
    )
    kv = KvCacheConfig(max_tokens=1024, enable_block_reuse=False)
    if mode == "mla":
        return KVCacheManagerV2(kv, CacheType.SELFKONLY, dtype=DataType.BF16, **args)
    if mode == "inline":
        kv = KvCacheConfig(max_tokens=1024, enable_block_reuse=False, dtype="fp8_ds_mla")
    return DSACacheManagerV2(
        kv,
        CacheType.SELFKONLY,
        dtype=DataType.NVFP4 if mode in ("residual", "fp8rope") else DataType.FP8,
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_head_dim=128, indexer_k_dtype="fp4" if mode == "residual" else "fp8"
        ),
        **args,
    )


def _fields(cache: KVCacheManagerV2) -> list[torch.Tensor]:
    """Use the attention reader's views, independent of the compactor's pointer table."""
    tokens = cache.tokens_per_block
    fields = []
    if not isinstance(cache, DSACacheManagerV2):
        for layer in cache.pp_layers:
            pool = cache.get_buffers(layer)
            assert pool is not None
            fields.append(
                pool[:: cache.get_layer_page_index_scale(layer)]
                .view(torch.uint8)
                .view(-1, tokens, 1152)
            )
        return fields
    latent = cache.get_unique_primary_pool().view(torch.uint8)
    slots = latent.size(0)
    fields.extend(latent.view(slots, 3, tokens, -1).unbind(1))
    if cache.has_buffer(0, Role.KEY_BLOCK_SCALE):
        scales = convert_to_torch_tensor(
            TensorWrapper(
                int(cache.kv_cache_pool_pointers[0, 0, 1]),
                torch.uint8,
                [slots, 3, tokens, cache.get_layer_bytes_per_token(0, Role.KEY_BLOCK_SCALE)],
            )
        )
        fields.extend(scales.unbind(1))
    assert cache.indexer_k_cache_local_layer_mask == [True, False, True]
    for layer in (0, 2):
        pool = cache.get_indexer_k_cache_buffers(layer)[:: cache.indexer_k_cache_page_scale]
        data, scale = pool.view(slots, -1).split(
            [tokens * (64 if cache.use_fp4 else 128), tokens * 4], -1
        )
        fields.extend((data.view(slots, tokens, -1), scale.view(slots, tokens, 4)))
    return fields


@pytest.mark.parametrize("mode", ["mla", "dsa", "residual", "fp8rope", "inline"])
def test_mla_compaction(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if mode in ("residual", "fp8rope"):
        if torch.cuda.get_device_capability()[0] != 10:
            pytest.skip("NVFP4 DSA layouts require Blackwell")
        monkeypatch.setenv("TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT", mode)
    cache = _manager(mode)
    allocated = []
    policy = _Positions(SimpleNamespace(changes_physical_kv_length=True))
    try:
        allocated = cache.add_dummy_requests(
            [17, 42], [173, 169], is_gen=True, materialize_history=True
        )
        policy.bind_kv_cache_managers(cache)
        caches = [(cache, build_mla_layout(cache))]
        buffers = policy.kvcc_buffers
        selected = [list(range(6, 46)) + [63, 67, 128, 156], list(range(9, 90, 2))]
        keep = torch.tensor([selected[0], selected[1] + [-1] * 3], device="cuda", dtype=torch.int32)
        MLAKVCompaction.reserve(buffers, caches, keep.size(1), 1, 2)
        buffers.allocate(keep.device)
        mover = MLAKVCompaction(buffers, caches, keep)
        ids = [42, 17]
        requests = [make_request(i, py_prompt_len=n) for i, n in zip(ids, [5, 8], strict=True)]
        for request in requests:
            assert cache.kv_cache_map[request.py_request_id].resize(None, request.py_prompt_len)
        batch = policy.collect_eviction_requests(requests, reserved_ids=set(ids))
        assert len(batch) == 2
        if mode == "mla":
            mover.prepare_inputs([], cache._stream, [])
            mover.compact(0)
            with pytest.raises(ValueError, match="shorten the prompt"):
                mover.prepare_inputs(batch[:1], cache._stream, [range(4, 6)])
            with pytest.raises(ValueError, match="prepared request count"):
                mover.compact(1)

            def missing_page(
                live: torch.Tensor, snapshot: torch.Tensor, ids: list[int], width: int
            ) -> None:
                snapshot.fill_(-1)

            with patch.object(
                cache, "index_mapper", SimpleNamespace(gather_k_block_offsets=missing_page)
            ):
                with pytest.raises(ValueError, match="Invalid slot"):
                    mover.prepare_inputs(batch[:1], cache._stream, [range(5, 7)])
        fields = _fields(cache)
        for field in fields:
            field.random_(0, 256)
        slots = cache.get_batch_cache_indices(ids, raw_indices=True)
        destinations = []
        expected = []
        for item, pages, positions in zip(batch, slots, selected, strict=True):
            prefix = item.request.py_prompt_len
            destinations.append(range(prefix, prefix + len(positions)))
            assert item.target_tail_length == 1
            rows = list(range(prefix)) + positions + [item.source_length]
            expected.append([field[pages].flatten(0, 1)[rows] for field in fields])

        # Reverse allocation order, cross two page boundaries and move the
        # first 40 rows left by one. Parallel row copies can corrupt this case.
        other = torch.cuda.Stream()
        other.wait_stream(cache._stream)
        with (
            torch.cuda.stream(other),
            use_buffers(mover.last_use, consumer=cache._stream) as stream,
        ):
            mover.prepare_inputs(batch, stream, destinations)
            mover.compact(len(batch))
        policy.commit_eviction(batch, destinations)
        for i, pages in enumerate(cache.get_batch_cache_indices(ids, raw_indices=True)):
            assert len(pages) == 1
            item = batch[i]
            assert item.target_cache.capacity == destinations[i].stop + 1
            assert item.target_cache.history_length == item.request.py_prompt_len
            assert (
                item.request.py_num_compressed_tokens == item.source_length - destinations[i].stop
            )
            for field, reference in zip(fields, expected[i], strict=True):
                assert torch.equal(field[pages[0], : len(reference)], reference)
        # Retry with a smaller batch and an identity selection after the shrink.
        if mode == "dsa":
            single = policy.collect_eviction_requests(requests[:1], reserved_ids={42})
            keep[0].copy_(torch.arange(5, 49, device=keep.device, dtype=torch.int32))
            with use_buffers(mover.last_use, consumer=cache._stream) as stream:
                mover.prepare_inputs(single, stream, destinations[:1])
                mover.compact(1)
            policy.commit_eviction(single, destinations[:1])
            for field, reference in zip(fields, expected[0], strict=True):
                assert torch.equal(field[slots[0][0], : len(reference)], reference)
        policy.unbind_kv_cache_managers()
    finally:
        for request in allocated or []:
            cache.free_resources(request)
        cache.shutdown()


@torch.inference_mode()
def test_mla_decode_preserves_logical_rope_positions() -> None:
    """Repeat the same append at a shorter physical length. Rotated Q and K must not change."""
    from _torch.attention.test_mla_rope_hadamard import _mla_layer

    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.metadata import KVCacheParams

    cache = _manager("mla")
    allocated = []
    try:
        allocated = cache.add_dummy_requests([17], [99], is_gen=True, materialize_history=True)
        with torch.device("cuda"):
            layer = _mla_layer("TRTLLM")
            layer.create_weights()
        layer.k_b_proj_trans.zero_()
        layer.v_b_proj.zero_()
        q = torch.randn((1, 4 * 192), device="cuda", dtype=torch.bfloat16)
        latent = torch.randn((1, 576), device="cuda", dtype=torch.bfloat16)
        positions = torch.tensor([[1, 2, 98]], dtype=torch.int32, device="cuda")
        rotated = []

        def read_query(
            backend: object, query: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            rotated.append(query.clone())
            return query.new_zeros((1, 4 * 512))

        layer._attn_forward_gen = read_query

        def append(past: int) -> torch.Tensor:
            metadata = TrtllmAttention.Metadata(
                num_contexts=0,
                kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[past]),
                seq_lens=torch.ones(1, dtype=torch.int),
                max_num_requests=2,
                max_num_tokens=256,
                kv_cache_manager=cache,
                request_ids=[17],
                prompt_lens=[5],
                mapping=Mapping(),
                enable_flash_mla=False,
            )
            metadata.prepare()
            layer.forward_absorption_generation(
                q.clone(),
                latent[:, :512],
                latent[:, 512:],
                metadata,
                q.new_empty((1, 4 * 128)),
                position_ids=positions,
                latent_cache=latent.clone(),
            )
            pages = cache.get_batch_cache_indices([17], 0)[0]
            return cache.get_buffers(0)[pages[past // 64], 0, past % 64, 0].clone()

        original = append(98)
        cache.kv_compression_manages_history = True
        assert cache.kv_cache_map[17].resize(28, None)
        compacted = append(27)
        assert torch.equal(original, compacted)
        assert torch.equal(rotated[0], rotated[1])
        assert not torch.equal(original[-64:], latent[0, -64:])
    finally:
        for request in allocated or []:
            cache.free_resources(request)
        cache.shutdown()

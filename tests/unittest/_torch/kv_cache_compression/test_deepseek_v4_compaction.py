# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise 128-token eviction groups with the DeepSeek-V4 KVCM and its reader views."""

from types import SimpleNamespace

import pytest
import torch
from _torch.attention.sparse.deepseek_v4 import test_deepseek_v4_cache_manager as dsv4
from utils.util import skip_pre_blackwell, skip_pre_hopper

from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4 import footer_scale_kv
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
    DeepseekV4CacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
    DeepseekV4AttentionType as Kind,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    build_mla_layout,
    deepseek_v4,
)
from tensorrt_llm.bindings import DataType

from .conftest import make_request
from .test_auto_eviction import RandomEviction

_REQUEST = 17
_GROUP = 128
_PROMPT = 386
# The last reserved token completes a CSA output but leaves a partial HCA group.
_LENGTH = 8 * _GROUP + 3
_RATIOS = [1, 4, 128]


def _fields(cache: DeepseekV4CacheManager, layer: int, kind: Kind) -> tuple[torch.Tensor, ...]:
    """Expose data and scale bytes separately using the attention backend views."""
    data = cache.get_buffers(layer, kind).view(torch.uint8)
    if kind == Kind.INDEXER_COMPRESS:
        pages, rows, _ = data.shape
        codes, scales = data.view(pages, -1).split(
            [data.shape[1] * (data.size(2) - 4), rows * 4], -1
        )
        return codes.view(pages, rows, -1), scales.view(pages, rows, 4)
    if kind == Kind.COMPRESS and cache._use_nvfp4_compress:
        return data, cache.get_compress_scale_buffers(layer).view(torch.uint8)
    return (data,)


def _rows(
    cache: DeepseekV4CacheManager, layer: int, kind: Kind, field: torch.Tensor, ids: list[int]
) -> torch.Tensor:
    """Read actual page IDs after KVCM conversion, including PER_LAYER offsets for SWA."""
    pages = cache.get_cache_indices(_REQUEST, layer, kind)
    indices = [pages[i // field.size(1)] for i in ids]
    assert min(indices) >= 0
    return field[indices, [i % field.size(1) for i in ids]]


def _footer_rows(
    cache: DeepseekV4CacheManager,
    layer: int,
    kind: Kind,
    ids: list[int],
    swa_page_size: int,
    *,
    initialize: bool = False,
) -> torch.Tensor:
    """Use the backend writer and reader with KVCM's layer-specific page IDs."""
    data = cache.get_buffers(layer, kind)
    block = data.shape[1]
    page = swa_page_size if kind == Kind.SWA else block
    pages = cache.get_cache_indices(_REQUEST, layer, kind)
    slots = [pages[i // block] * block + i % block for i in ids]
    assert min(slots) >= 0
    loc = torch.tensor(slots, device=data.device, dtype=torch.int32)
    pool = data.view(-1, page * footer_scale_kv.TOKEN_BYTES)
    if initialize:
        # Vary the seven scales independently across tiles and tokens.
        scales = torch.randint(-8, 8, (len(ids), 8), device=data.device).float().exp2()
        rows = torch.randn((len(ids), 512), device=data.device) * scales.repeat_interleave(64, 1)
        footer_scale_kv.quant_scatter(pool, loc, rows.bfloat16(), page_size=page)
    with torch.compiler.set_stance("force_eager"):
        return footer_scale_kv.dequant_gather(pool, loc, page_size=page)


def _check_footer_append(cache: DeepseekV4CacheManager, page_size: int) -> None:
    """Apply the original rotary phase to a mixed batch's first decode row after eviction."""
    logical = _LENGTH + 1
    physical = logical - _GROUP
    assert cache.kv_cache_map[_REQUEST].resize(physical + 1, None)
    pages = cache.get_cache_indices(_REQUEST, 0, Kind.SWA)
    table = torch.tensor([pages], device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        kv_cache_manager=cache,
        num_ctx_tokens=1,
        position_ids=torch.tensor([0, logical], device="cuda", dtype=torch.int32),
        token_positions_cuda=torch.tensor([0, physical], device="cuda", dtype=torch.int32),
        req_idx_per_token=torch.zeros(2, device="cuda", dtype=torch.int32),
        sliding_block_tables={(0, Kind.SWA.value): table},
        sparse_mla_base_ptrs={1: cache.swa_pool_ptr},
        swa_buffer_ptrs={0: cache.swa_pool_ptr},
    )
    attention = SimpleNamespace(
        layer_idx=0, num_heads=1, mla_params=SimpleNamespace(kv_lora_rank=448, qk_rope_head_dim=64)
    )
    cos_sin = torch.zeros((logical + 1, 2, 32), device="cuda", dtype=torch.float32)
    cos_sin[:, 0] = 1
    cos_sin[logical, 0] = -1
    q = torch.ones((1, 512), device="cuda", dtype=torch.bfloat16)
    latent = q.clone()
    expected = q.clone()
    expected[:, 448:] = -1
    footer_scale_kv.apply_rope_and_append_swa(
        attention, metadata, q, latent, 1, 2, cos_sin, False, page_size=page_size
    )
    assert torch.equal(q, expected)
    assert torch.equal(_footer_rows(cache, 0, Kind.SWA, [physical], page_size), expected)


@skip_pre_hopper
@pytest.mark.parametrize(
    "page_size,dtype,index_dtype,footer_sm",
    [
        pytest.param(128, DataType.FP8, "fp8", None, marks=skip_pre_blackwell),
        pytest.param(256, DataType.NVFP4, "fp4", None, marks=skip_pre_blackwell),
        (128, DataType.FP8, "fp8", 90),
        (256, DataType.FP8, "fp8", 90),
        (256, DataType.FP8, "fp8", 120),
    ],
)
def test_deepseek_v4_compaction(
    page_size: int, dtype: DataType, index_dtype: str, footer_sm: int | None, monkeypatch
) -> None:
    """Drop group five, keep groups four and six, then append the untouched tail."""
    # Exercise both packing geometries without dispatching an architecture-specific FMHA.
    if footer_sm is not None:
        monkeypatch.setattr(deepseek_v4, "get_sm_version", lambda: footer_sm)
        monkeypatch.setattr(dsv4.deepseek_v4_cache, "get_sm_version", lambda: footer_sm)
    swa_page = page_size if footer_sm == 90 else footer_scale_kv.PAGE_SIZE
    cache, _ = dsv4.TestDeepseekV4CacheManager()._create_deepseek_v4_cache_manager(
        tokens_per_block=page_size,
        max_batch_size=1,
        max_seq_len=1536,
        compress_ratios=_RATIOS,
        dtype=dtype,
        compressor_dtype=DataType.FLOAT,
        indexer_k_dtype=index_dtype,
        kv_cache_dtype="fp8_ds_mla" if footer_sm is not None else "auto",
        enable_swa_scratch_reuse=False,
    )
    policy = RandomEviction()
    allocated = []
    try:
        allocated = cache.add_dummy_requests(
            [_REQUEST], [_LENGTH + 1], is_gen=True, materialize_history=True
        )
        assert allocated
        request_size = SimpleNamespace(prompt_len=_PROMPT, max_new_tokens=_LENGTH - _PROMPT)
        sliding_budget = cache._get_generation_bytes(request_size)
        policy.bind_kv_cache_managers(cache)
        assert cache._get_generation_bytes(request_size) > sliding_budget
        assert cache.get_request_device_bytes(_LENGTH) >= cache._get_generation_bytes(request_size)
        live = cache.kv_cache_map[_REQUEST]
        assert live.resize(None, _PROMPT)
        request = make_request(_REQUEST, py_prompt_len=_PROMPT)
        batch = policy.collect_eviction_requests([request], reserved_ids={_REQUEST})
        assert len(batch) == 1
        assert (batch[0].source_length, batch[0].target_tail_length) == (_LENGTH, 1)

        with pytest.raises(ValueError):
            build_mla_layout(cache, granularity=4)
        expected = []
        packed = []
        for layer, ratio in enumerate(_RATIOS):
            for kind in Kind:
                if (layer, kind) not in cache._layer_attn_to_layer_id:
                    continue
                if kind in (Kind.COMPRESS, Kind.INDEXER_COMPRESS):
                    # Reader positions in completed compression groups, not raw tokens.
                    end = (_LENGTH + 1) // ratio
                    source = list(range(5 * _GROUP // ratio)) + list(
                        range(6 * _GROUP // ratio, end)
                    )
                    target = list(range(end - _GROUP // ratio))
                else:
                    # SWA keeps 128 rows. CSA needs both the previous and current group.
                    window = 8 if ratio == 4 and kind != Kind.SWA else 128
                    source = list(range(_LENGTH - window, _LENGTH + 1))
                    target = [i - _GROUP for i in source]
                if footer_sm is not None and kind in (Kind.SWA, Kind.COMPRESS):
                    reference = _footer_rows(cache, layer, kind, source, swa_page, initialize=True)
                    packed.append((layer, kind, target, reference))
                    continue
                for field in _fields(cache, layer, kind):
                    pages = cache.get_cache_indices(_REQUEST, layer, kind)
                    active = [page for page in pages[: live.num_blocks] if page >= 0]
                    field[active] = torch.randint(
                        0,
                        256,
                        (len(active), *field.shape[1:]),
                        dtype=torch.uint8,
                        device=field.device,
                    )
                    expected.append(
                        (layer, kind, field, target, _rows(cache, layer, kind, field, source))
                    )

        initial_blocks = live.num_blocks
        policy.evict([request], reserved_ids={_REQUEST})
        assert request.py_num_compressed_tokens == _GROUP
        assert live.capacity == _LENGTH + 1 - _GROUP
        assert live.num_blocks == initial_blocks - 1
        for layer, kind, field, target, reference in expected:
            assert torch.equal(_rows(cache, layer, kind, field, target), reference), (layer, kind)
        for layer, kind, target, reference in packed:
            assert torch.equal(_footer_rows(cache, layer, kind, target, swa_page), reference), (
                layer,
                kind,
            )
        if footer_sm is not None:
            _check_footer_append(cache, swa_page)
    finally:
        policy.unbind_kv_cache_managers()
        for req in allocated or []:
            cache.free_resources(req)
        cache.shutdown()


@skip_pre_blackwell
def test_logical_compressor_positions_across_group_boundaries() -> None:
    """Mixed requests and padding must not exchange logical positions during replay."""
    from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.kernels import (
        set_decode_compressor_positions,
    )

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    # One context row already compressed. Three generation requests end at
    # logical lengths 132, 259, 384. Only the last one completes an HCA row.
    positions = ints([0, 1, 2, 3, 131, 257, 258, 383])
    cu_query = ints([0, 4, 5, 7, 8])
    cu_rows = {4: ints([0, 1, 2, 2, 3]), 128: ints([0, 0, 0, 0, 1])}
    output = {4: ints([0, -1, -1, -1]), 128: ints([-1, -1])}

    def refresh() -> None:
        set_decode_compressor_positions(positions, cu_query, cu_rows, output, 1, 3)

    refresh()
    assert output[4].tolist() == [0, 128, 380, -1]
    assert output[128].tolist() == [256, -1]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refresh()
    positions[4:].add_(128)
    graph.replay()
    assert output[4].tolist() == [0, 256, 508, -1]
    assert output[128].tolist() == [384, -1]

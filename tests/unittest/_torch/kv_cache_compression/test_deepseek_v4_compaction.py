# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise 128-token eviction groups with the DeepSeek-V4 KVCM and its reader views."""

from types import SimpleNamespace

import pytest
import torch
from _torch.attention.sparse.deepseek_v4 import test_deepseek_v4_cache_manager as dsv4
from utils.util import skip_pre_blackwell

from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.cache_manager import (
    DeepseekV4CacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.deepseek_v4.params import (
    DeepseekV4AttentionType as Kind,
)
from tensorrt_llm._torch.kv_cache_compression.buffers import use_buffers
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    MLAKVCompaction,
    build_mla_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm.bindings import DataType

from .conftest import make_request


class _GroupedPolicy(TokenEvictionManager):
    capabilities = EvictionCapabilities(kv_layouts=("deepseek_v4",))

    def should_evict(self, request: object, source_length: int) -> bool:
        return True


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


@skip_pre_blackwell
@pytest.mark.parametrize(
    "page_size,dtype,index_dtype",
    [(128, DataType.FP8, "fp8"), (256, DataType.NVFP4, "fp4")],
)
def test_deepseek_v4_compaction(page_size: int, dtype: DataType, index_dtype: str) -> None:
    """Drop group five, keep groups four and six, then append the untouched tail."""
    cache, _ = dsv4.TestDeepseekV4CacheManager()._create_deepseek_v4_cache_manager(
        tokens_per_block=page_size,
        max_batch_size=1,
        max_seq_len=1536,
        compress_ratios=_RATIOS,
        dtype=dtype,
        compressor_dtype=DataType.FLOAT,
        indexer_k_dtype=index_dtype,
        enable_swa_scratch_reuse=False,
    )
    policy = _GroupedPolicy(SimpleNamespace(changes_physical_kv_length=True))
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
        caches = [(cache, build_mla_layout(cache, granularity=_GROUP))]
        keep = torch.tensor([[0, 2]], dtype=torch.int32, device="cuda")
        buffers = policy.kvcc_buffers
        MLAKVCompaction.reserve(buffers, caches, 2, 1, 1)
        buffers.allocate(keep.device)
        mover = MLAKVCompaction(buffers, caches, keep)
        groups = mover.groups(batch[0])
        assert (groups.start, groups.count) == (4 * _GROUP, 3)

        expected = []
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
        with use_buffers(mover.last_use, consumer=cache._stream) as stream:
            destinations = mover.prepare_groups(batch, stream, keep_counts=[2])
            mover.compact(len(batch))
        policy.commit_eviction(batch, destinations)
        assert request.py_num_compressed_tokens == _GROUP
        assert live.capacity == _LENGTH + 1 - _GROUP
        assert live.num_blocks == initial_blocks - 1
        for layer, kind, field, target, reference in expected:
            assert torch.equal(_rows(cache, layer, kind, field, target), reference), (layer, kind)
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

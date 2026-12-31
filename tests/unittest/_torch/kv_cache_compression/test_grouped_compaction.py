# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relative group IDs have the same meaning in paired K/V and latent caches."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.buffers import KVCCBuffers, use_buffers
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    DenseKVCompaction,
    GroupRange,
    MLAKVCompaction,
    build_dense_kv_layout,
    build_mla_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.batch import (
    CompactionBatch,
    check_granularity,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import EvictionRequest
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_request


@pytest.mark.cpu_only
def test_group_contract() -> None:
    for bad in (None, 0, -4, 1, 6, True, 4.0):
        with pytest.raises(ValueError, match="multiple"):
            check_granularity(bad, 4)
    check_granularity(12, 4)
    with pytest.raises(ValueError, match="multiple"):
        check_granularity(4, 128)

    # A group never crosses either cache's committed history. IDs restart at zero.
    item = EvictionRequest(
        make_request(11, py_prompt_len=5),
        SimpleNamespace(history_length=5),
        SimpleNamespace(history_length=9),
        23,
        2,
        1,
    )
    mover = CompactionBatch.__new__(CompactionBatch)
    mover.granularity = 4
    mover.protected_tokens = 0
    assert mover.groups(item) == GroupRange(12, 2, 4)
    assert mover.groups(item._replace(draft_cache=None)) == GroupRange(8, 3, 4)
    assert mover.groups(item._replace(source_length=14)).count == 0


@pytest.mark.parametrize("paired", [True, False], ids=["dense", "mla"])
def test_group_selection_and_tail(paired: bool) -> None:
    manager = KVCacheManagerV2(
        KvCacheConfig(max_tokens=512, enable_block_reuse=False),
        CacheType.SELF if paired else CacheType.SELFKONLY,
        num_layers=1,
        num_kv_heads=2 if paired else 1,
        head_dim=64 if paired else 576,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=128,
    )
    requests = []
    try:
        # The second request has no complete, unprotected group.
        requests = manager.add_dummy_requests(
            [11, 12], [86, 11], is_gen=True, materialize_history=True
        )
        batch = [
            EvictionRequest(
                make_request(i, py_prompt_len=5), manager.kv_cache_map[i], None, length, 1
            )
            for i, length in [(11, 85), (12, 10)]
        ]
        if paired:
            layout = build_dense_kv_layout(manager, granularity=8)
            cls = DenseKVCompaction
        else:
            layout = build_mla_layout(manager, granularity=8)
            cls = MLAKVCompaction
        caches = [(manager, layout)]
        buffers = KVCCBuffers()
        keep = torch.tensor([[0, 4, 8], [-1, -1, -1]], device="cuda", dtype=torch.int32)
        cls.reserve(buffers, caches, 3, 1, 2)
        buffers.allocate(keep.device)
        mover = cls(buffers, caches, keep)
        pool = manager.get_buffers(0, kv_layout="HND")
        assert pool is not None
        pool.random_(0, 128)
        pages = manager.get_batch_cache_indices([11, 12], 0)

        def rows() -> torch.Tensor:
            return pool[pages[0]].permute(1, 2, 0, 3, 4).flatten(2, 3)

        before = rows()
        untouched = pool[pages[1]].clone()
        with use_buffers(mover.last_use, consumer=manager._stream) as stream:
            assert mover.groups(batch[0]) == GroupRange(8, 9, 8)
            with pytest.raises(ValueError, match="prepare_groups"):
                mover.prepare_inputs(batch, stream, [range(5, 6), range(5, 6)])
            for invalid in ([4, 0], [1, 1], [-1, 0]):
                with pytest.raises(ValueError, match="keep count"):
                    mover.prepare_groups(batch, stream, keep_counts=invalid)
            dests = mover.prepare_groups(batch, stream, keep_counts=[3, 0])
            mover.compact(2)
        assert dests == [range(8, 37), range(10, 10)]
        # The tail has five confirmed rows and one pending row.
        expected = [*range(16), *range(40, 48), *range(72, 86)]
        assert torch.equal(rows()[:, :, :38], before[:, :, expected])
        assert torch.equal(pool[pages[1]], untouched)
        # Reuse the same buffers for a shorter round with no groups selected.
        with use_buffers(mover.last_use, consumer=manager._stream) as stream:
            dests = mover.prepare_groups(
                [batch[0]._replace(source_length=37)], stream, keep_counts=[0]
            )
            mover.compact(1)
        assert dests == [range(8, 13)]
        assert torch.equal(rows()[:, :, :14], before[:, :, [*range(8), *range(80, 86)]])
    finally:
        for request in requests or []:
            manager.free_resources(request)
        manager.shutdown()


def test_dense_per_head_groups_preserve_window_with_short_request() -> None:
    """A short request contributes zero moves to the sliding pool before the longer request."""
    manager = KVCacheManagerV2(
        KvCacheConfig(max_tokens=512, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=128,
        max_batch_size=2,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=128,
    )
    allocated = []
    try:
        allocated = manager.add_dummy_requests(
            [1, 2], [8, 52], is_gen=True, materialize_history=True
        )
        batch = [
            EvictionRequest(
                make_request(i, py_prompt_len=5), manager.kv_cache_map[i], None, length, 1
            )
            for i, length in [(1, 7), (2, 51)]
        ]
        layout = build_dense_kv_layout(manager, attention_windows={0: None, 1: 9}, granularity=4)
        caches = [(manager, layout)]
        buffers = KVCCBuffers()
        kept = torch.tensor([[-1, -1], [-1, -1], [1, 5], [2, 7]], dtype=torch.int32, device="cuda")
        DenseKVCompaction.reserve(buffers, caches, 2, 2, 2)
        buffers.allocate(kept.device)
        mover = DenseKVCompaction(buffers, caches, kept)
        assert mover.groups(batch[0]).count == 0
        assert mover.groups(batch[1]) == GroupRange(8, 8, 4)
        for pool in layout.layer_pools:
            pool.random_(0, 128)

        def snapshot(layer: int) -> tuple[torch.Tensor, torch.Tensor]:
            short, long = manager.get_batch_cache_indices([1, 2], layer)
            pool = layout.layer_pools[layer]
            return pool[short], pool[long].permute(1, 2, 0, 3, 4).flatten(2, 3)

        before = [snapshot(i) for i in range(2)]
        with use_buffers(mover.last_use, consumer=manager._stream) as stream:
            ranges = mover.prepare_groups(batch, stream, [0, 2])
            mover.compact(2)
        assert [r.stop for r in ranges] == [7, 27]
        short, dense = snapshot(0)
        assert torch.equal(short, before[0][0])
        for head, (a, b) in enumerate(((12, 28), (16, 36))):
            ids = [*range(8), *range(a, a + 4), *range(b, b + 4), *range(40, 52)]
            assert torch.equal(dense[:, head, :28], before[0][1][:, head, ids])
        short, sliding = snapshot(1)
        assert torch.equal(short, before[1][0])
        assert torch.equal(sliding[:, :, 18:28], before[1][1][:, :, 42:52])
    finally:
        for request in allocated or []:
            manager.free_resources(request)
        manager.shutdown()


def test_dense_group_spanning_multiple_packing_tiles() -> None:
    """A 128-token selection may span several source pages and packing tiles."""
    from .conftest import make_fake_v2, make_ramp_pools

    cache = make_fake_v2()
    cache.num_pools = cache.max_batch_size = 1
    cache._page_table_materializer.uses_device_staging = True
    cache.max_blocks_per_seq = 8
    cache.tokens_per_block = cache._ledger_tokens_per_block = 128
    pool = make_ramp_pools(1, pages=8, tokens_per_block=128, device="cuda")[0]
    cache.get_buffers.return_value = pool
    layout = build_dense_kv_layout(cache, granularity=128)
    pages = torch.tensor([2, 4, 3, 0, 6, 1, 5, 7], dtype=torch.int32)

    def gather(live: torch.Tensor, dest: torch.Tensor, ids: list[int], width: int) -> None:
        dest[0, 0, 0, :].copy_(pages)

    cache.index_mapper.gather_k_block_offsets.side_effect = gather
    batch = [
        EvictionRequest(
            make_request(11, py_prompt_len=5), SimpleNamespace(history_length=5), None, 771, 1
        )
    ]
    caches = [(cache, layout)]
    ids = torch.tensor([[0, 2, 4]], dtype=torch.int32, device="cuda")
    buffers = KVCCBuffers()
    DenseKVCompaction.reserve(buffers, caches, 3, 1, 1)
    buffers.allocate(ids.device)
    mover = DenseKVCompaction(buffers, caches, ids)

    def snapshot() -> torch.Tensor:
        return pool[pages.long()].permute(1, 2, 0, 3, 4).flatten(2, 3)

    original = snapshot()
    with use_buffers(mover.last_use) as stream:
        dests = mover.prepare_groups(batch, stream, [3])
        mover.compact(1)
    assert dests == [range(128, 515)]
    expected = [*range(256), *range(384, 512), *range(640, 772)]
    assert torch.equal(snapshot()[:, :, :516], original[:, :, expected])

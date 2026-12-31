# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One group selector with real paired, latent, indexed and compressed caches."""

from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.runtime import bind_compression_manager
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_fake_v2, make_request


class RandomEviction(TokenEvictionManager):
    """The seed depends only on the request, independent of batching and rank."""

    capabilities = EvictionCapabilities.shared_groups()
    max_keep_groups = 2
    max_requests_per_round = 2

    def __init__(self):
        super().__init__(SimpleNamespace(changes_physical_kv_length=True))

    def should_evict(self, request, source_length):
        return source_length > request.py_prompt_len

    def select(self, batch, out):
        counts = []
        for item, rows in zip(batch, out, strict=True):
            rng = Random((item.request.py_request_id << 32) | item.logical_length)
            count = min(item.groups.count, self.max_keep_groups)
            for row in rows:
                indices = sorted(rng.sample(range(item.groups.count), count))
                row[:count].copy_(
                    torch.tensor(indices, dtype=torch.int32, device="cpu"), non_blocking=True
                )
            counts.append(count)
        return counts


@pytest.mark.cpu_only
def test_group_declarations_and_rejected_bindings():
    for params in [
        dict(layouts=()),
        dict(layouts=("unknown",)),
        dict(selection="unknown"),
        dict(selection="per_head", layouts=("mla",)),
        dict(kv_layouts=("mla",)),
        *(dict(granularity=value) for value in (None, 0, -1, True, 4.0, "4")),
    ]:
        with pytest.raises(ValueError):
            EvictionCapabilities(**{"selection": "shared", **params})
    with pytest.raises(ValueError, match="requires a selection"):
        EvictionCapabilities(granularity=8)

    policy = RandomEviction()
    for name, value, message in [
        ("_sparse_kv_offload", object(), "host-backed"),
        ("mixed_precision_high_layers", {1}, "single active"),
        ("has_standalone_draft_cache", True, "independent draft history"),
        ("_is_dflash_draft", True, "independent draft history"),
        ("enable_block_reuse", True, "enable_block_reuse"),
        ("max_beam_width", 2, "max_beam_width"),
        ("kv_layout", "unknown", "writer layout"),
        ("kv_factor", 3, "No group compaction"),
    ]:
        cache = make_fake_v2()
        setattr(cache, name, value)
        with pytest.raises(ValueError, match=message):
            policy.bind_kv_cache_managers(cache)
        assert not cache.kv_compression_manages_history and policy.kvcc_buffers is None
        cache.get_buffers.assert_not_called()

    cache = make_fake_v2()
    cache.keeps_recurrent_state = True
    cache.max_total_draft_tokens = 4
    with pytest.raises(ValueError, match="hybrid speculative"):
        policy.bind_kv_cache_managers(cache)
    cache = make_fake_v2()
    model = SimpleNamespace(model_config=SimpleNamespace(attn_backend="VANILLA"))
    with pytest.raises(ValueError, match="VANILLA"):
        bind_compression_manager(policy, cache.mapping, cache, None, model=model)
    assert policy.kv_cache_manager is None and not cache.kv_compression_manages_history
    policy.capabilities = EvictionCapabilities.shared_groups(layouts=("mla",))
    with pytest.raises(ValueError, match="excludes dense"):
        policy.bind_kv_cache_managers(cache)
    cache.kv_factor = 1
    policy.capabilities = EvictionCapabilities.shared_groups(layouts=("dense",))
    with pytest.raises(ValueError, match="excludes mla"):
        policy.bind_kv_cache_managers(cache)
    policy.capabilities = EvictionCapabilities(selection="per_head")
    with pytest.raises(ValueError, match="shared selection"):
        policy.bind_kv_cache_managers(cache)
    assert not cache.kv_compression_manages_history


def _dense():
    return KVCacheManagerV2(
        KvCacheConfig(max_tokens=1024, enable_block_reuse=False),
        CacheType.SELF,
        num_layers=2,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=32,
        max_seq_len=256,
        max_batch_size=3,
        mapping=Mapping(),
        dtype=DataType.BF16,
        vocab_size=128,
    )


@pytest.mark.parametrize("selection", ["shared", "per_head", "per_layer_per_head"])
def test_auto_dense(selection):
    cache = _dense()
    policy = RandomEviction()
    policy.capabilities = EvictionCapabilities(selection=selection)
    allocated = []
    try:
        allocated = cache.add_dummy_requests(
            [11, 12, 13], [87, 77, 80], is_gen=True, materialize_history=True
        )
        requests = [make_request(i, py_prompt_len=5) for i in (11, 12, 13)]
        for req in requests:
            assert cache.kv_cache_map[req.py_request_id].resize(None, 5)
        bind_compression_manager(policy, cache.mapping, cache, None)
        pools = [cache.get_buffers(i, kv_layout="HND") for i in range(2)]
        for pool in pools:
            pool.random_(0, 128)
        expected = []
        for rid, length in ((11, 87), (12, 76), (13, 80)):
            rng = Random((rid << 32) | length)
            count = {"shared": 1, "per_head": 2, "per_layer_per_head": 4}[selection]
            positions = [sorted(rng.sample(range(5, length), 2)) for _ in range(count)]
            for layer, pool in enumerate(pools):
                pages = cache.get_batch_cache_indices([rid], layer)[0]
                rows = pool[pages].permute(1, 2, 0, 3, 4).flatten(2, 3)
                for head in (0, 1):
                    ids = [*range(5), *positions[(layer * 2 + head) % count]]
                    if rid == 12:
                        ids.append(length)
                    expected.append((pool[pages[0], :, head, : len(ids)], rows[:, head, ids]))
        # The next batch owns one unconfirmed token only for the middle request.
        current = SimpleNamespace(generation_requests=requests)
        pending = SimpleNamespace(generation_requests=requests[1:2])
        policy.on_generation_step_begin(current)
        policy.on_generation_step_begin(pending)
        policy.on_generation_step_end(current)
        assert [req.py_num_compressed_tokens for req in requests] == [80, 69, 73]
        for actual, original in expected:
            assert torch.equal(actual, original)
        policy.on_generation_step_end(pending)
        assert cache.kv_cache_map[12].capacity == 7
        assert requests[1].py_num_compressed_tokens == 70
        old = policy.kvcc_buffers
        policy.bind_kv_cache_managers(cache)
        assert policy.kvcc_buffers is not old and cache.kv_compression_manages_history
        policy.unbind_kv_cache_managers()
        assert not cache.kv_compression_manages_history and policy.kvcc_buffers is None
    finally:
        policy.shutdown()
        for r in allocated or []:
            cache.free_resources(r)
        cache.shutdown()


@pytest.mark.parametrize(
    "mode", ["mla", "dsa", "inline", "residual", "fp8rope", "k3", "k31", "kpool", "packed"]
)
def test_auto_mla(mode, monkeypatch):
    from . import test_glm_kpool_compaction as glm
    from . import test_kimi_compaction as kimi
    from . import test_mla_compaction as mla

    if mode in ("residual", "fp8rope"):
        if torch.cuda.get_device_capability()[0] != 10:
            pytest.skip("NVFP4 DSA layouts require Blackwell")
        monkeypatch.setenv("TRTLLM_NVFP4_MLA_KV_CACHE_LAYOUT", mode)
    pooled = mode in ("kpool", "packed")
    hybrid = mode in ("k3", "k31")
    cache: KVCacheManagerV2
    if pooled:
        cache = glm._manager(mode == "packed", replay=False)
    elif hybrid:
        cache = kimi._manager(mode == "k31")
    else:
        cache = mla._manager(mode)
    policy = RandomEviction()
    allocated = []
    try:
        if pooled:
            policy.capabilities = EvictionCapabilities.shared_groups(granularity=1)
            with pytest.raises(ValueError, match="multiple of 4"):
                policy.bind_kv_cache_managers(cache)
            assert not cache.kv_compression_manages_history
            policy.capabilities = EvictionCapabilities.shared_groups()
        policy.bind_kv_cache_managers(cache)
        allocated = cache.add_dummy_requests([17], [151])
        live = cache.kv_cache_map[17]
        assert live.resize(None, 5)
        req = make_request(17, py_prompt_len=5)
        size = 4 if pooled else 1
        first = 8 if pooled else 5
        end = 150 // size * size
        selected = sorted(Random((17 << 32) | 150).sample(range(first, end, size), 2))
        ids = [*range(first), *(i + j for i in selected for j in range(size)), *range(end, 151)]
        slots = cache.get_batch_cache_indices([17], layer_idx=1, raw_indices=True)[0]
        if pooled:
            fields = glm._fields(cache, 1, mode == "packed")[:2]
        elif hybrid:
            latent = cache.get_buffers(1)[:: cache.get_layer_page_index_scale(1)].view(torch.uint8)
            fields = [latent.view(len(latent), 64, -1)]
        else:
            fields = mla._fields(cache)
        expected = []
        for field in fields:
            field[slots] = torch.randint_like(field[slots], 0, 127)
            expected.append((field[slots[0], : len(ids)], field[slots].flatten(0, 1)[ids]))
        policy.evict([req], reserved_ids={17})
        assert live.capacity == len(ids) and live.num_blocks == 1
        assert req.py_num_compressed_tokens == 151 - len(ids)
        for actual, original in expected:
            assert torch.equal(actual, original)
        if pooled:
            policy.capabilities = EvictionCapabilities.shared_groups(
                layouts=("mla",), granularity=8
            )
            policy.bind_kv_cache_managers(cache)
            with patch.object(policy, "select", side_effect=AssertionError("no full group")):
                policy.evict([make_request(17, py_prompt_len=live.capacity - 1)])
    finally:
        policy.shutdown()
        for r in allocated or []:
            cache.free_resources(r)
        cache.shutdown()


def test_binding_vote_and_synchronized_draft():
    """A peer mismatch aborts binding. Synchronized histories can use different physical pages."""
    from tensorrt_llm._torch.distributed.communicator import Distributed

    from .test_mla_compaction import _fields, _manager

    target = _manager("dsa")
    draft = _manager("mla")
    policy = RandomEviction()
    policy.capabilities = EvictionCapabilities.shared_groups(
        supports_independent_draft_kv_cache=True
    )
    targets, drafts = [], []
    try:
        with patch.object(Distributed, "get") as dist:
            dist.return_value.allreduce.return_value = 0
            dist.return_value.allgather.side_effect = lambda x: [x, ("shared", 128, 128, 2, 2)]
            with pytest.raises(ValueError, match="Ranks disagree"):
                bind_compression_manager(policy, SimpleNamespace(world_size=2), target, draft)
        assert (
            not target.kv_compression_manages_history and not draft.kv_compression_manages_history
        )
        assert policy.kvcc_buffers is None
        with patch.object(draft, "_is_dflash_draft", True):
            with pytest.raises(ValueError, match="independent draft history"):
                policy.bind_kv_cache_managers(target, draft)
        targets = target.add_dummy_requests([23], [163], is_gen=True, materialize_history=True)
        drafts = draft.add_dummy_requests(
            [50, 23], [64, 162], is_gen=True, materialize_history=True
        )
        policy.bind_kv_cache_managers(target, draft)
        request = make_request(23, py_prompt_len=16)
        indices = sorted(Random((23 << 32) | 162).sample(range(16, 162), 2))
        checks = []
        for cache in (target, draft):
            pages = cache.get_batch_cache_indices([23], raw_indices=True)[0]
            ids = [*range(16), *indices]
            if cache is target:
                ids.append(162)
            for field in _fields(cache):
                field.random_(0, 256)
                checks.append((field[pages[0], : len(ids)], field[pages].flatten(0, 1)[ids]))
        with (
            patch.object(policy, "select", return_value=[3]),
            pytest.raises(ValueError, match="keep count"),
        ):
            policy.evict([request], reserved_ids={23})
        assert request.py_num_compressed_tokens == 0 and target.kv_cache_map[23].capacity == 163
        policy.evict([request], reserved_ids={23})
        assert [x.kv_cache_map[23].capacity for x in (target, draft)] == [19, 18]
        assert request.py_num_compressed_tokens == 144
        for actual, reference in checks:
            assert torch.equal(actual, reference)
    finally:
        policy.shutdown()
        for r in targets or []:
            target.free_resources(r)
        for r in drafts or []:
            draft.free_resources(r)
        target.shutdown()
        draft.shutdown()

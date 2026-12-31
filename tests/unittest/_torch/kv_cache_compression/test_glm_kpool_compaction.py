# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GLM pool selection moves token fields and complete pool keys without editing KDA slots."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.cache_manager import (
    Glm5NextCacheManager,
)
from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.kernels import (
    kpool_expand,
    kpool_update,
)
from tensorrt_llm._torch.attention.backends.sparse.glm_kpool.metadata import Glm5NextMamba2Metadata
from tensorrt_llm._torch.kv_cache_compression.buffers import use_buffers
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    MLAKVCompaction,
    build_mla_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.glm_kpool import (
    build_glm_kpool_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_request


class _Pools(TokenEvictionManager):
    capabilities = EvictionCapabilities(kv_layouts=("glm_kpool",))

    def should_evict(self, request: object, source_length: int) -> bool:
        return True


def _manager(packed: bool, replay: bool) -> Glm5NextCacheManager:
    config = ModelConfig()
    config.pretrained_config = SimpleNamespace(
        kv_lora_rank=512, qk_rope_head_dim=0, index_head_dim=128, index_kpool=4
    )
    if packed:
        config.extra_attrs.update(
            glm_kpool_index_state_dim=288, glm_kpool_index_layout="pool_keys_first"
        )
    attention = [False, True, True]
    return Glm5NextCacheManager(
        model_config=config,
        mamba_params=MambaKVCacheParams(
            state_size=128,
            conv_kernel=4,
            num_heads=1,
            n_groups=1,
            head_dim=128,
            mamba_layer_mask=[True, False, False],
            target_full_attention_layer_mask=attention,
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        kda_2fp4_replay=replay,
        kv_cache_config=KvCacheConfig(
            max_tokens=1024,
            enable_block_reuse=False,
            mamba_state_config={"kda_2fp4_replay": replay},
        ),
        layer_mask=attention,
        tokens_per_block=128,
        max_seq_len=256,
        max_batch_size=1,
        mapping=Mapping(),
        dtype=DataType.BF16 if packed else DataType.FP8,
        vocab_size=1024,
    )


def _fields(manager: Glm5NextCacheManager, layer: int, packed: bool) -> tuple[torch.Tensor, ...]:
    latent = manager.get_latent_state_buffer(layer)
    index = manager.get_index_state_buffer(layer)
    assert latent is not None and index is not None
    if packed:
        # The TP4 kernels address 128-channel rows within one page.
        rows = index.view(len(index), -1, 128)
        pooled = rows[:, :32]
        pairs = rows[:, 32:].view(len(index), 128, 256)
    else:
        pairs = index[:, :, 0, :256]
        pooled = index[:, ::4, 0, 256:]
    return latent.view(torch.uint8), pairs, pooled


def _complete_tail(manager: Glm5NextCacheManager, slot: int) -> None:
    """Finish a group after compaction and read it through the regular GLM kernels."""
    index = manager.get_index_state_buffer(1)
    latent = manager.get_latent_state_buffer(1)
    assert index is not None and latent is not None
    index = index[:, :, 0]
    # Zero gates and APE give every member equal weight. Append the fourth key.
    index[slot, 19, :256].zero_()
    table = torch.tensor([[slot]], dtype=torch.int64, device="cuda")
    kpool_update(
        index, table, table.new_tensor([19]), index.new_zeros((4, 128)), 128, head_dim=128, kpool=4
    )
    expected = index[slot, 16:20, :128].float().mean(0).bfloat16()
    assert torch.equal(index[slot, 16, 256:], expected)
    # The earlier query sees a three-token tail. The next one selects the full pool.
    stride = latent.stride(0) // latent.size(3)
    rows = kpool_expand(
        table.new_tensor([[3], [4]], dtype=torch.int32),
        table.new_tensor([19, 20]),
        table.repeat(2, 1),
        128,
        base_row=0,
        rows_per_slot=stride,
        kpool=4,
        out_width=8,
    )
    assert rows[0, 4:].tolist() == [slot * stride + p for p in (16, 17, 18)] + [-1]
    assert rows[1, :4].tolist() == [slot * stride + p for p in (16, 17, 18, 19)]
    assert rows[1, 4:].eq(-1).all()


@pytest.mark.cpu_only
def test_glm_rejects_ambiguous_index_pages_and_kda_replay() -> None:
    manager = Glm5NextCacheManager.__new__(Glm5NextCacheManager)
    manager._kda_2fp4 = True
    with pytest.raises(ValueError, match="replay"):
        build_glm_kpool_layout(manager)
    manager._kda_2fp4 = False
    manager.pp_layers = []
    manager.layer_specs = None
    manager.tokens_per_block = 128
    manager.index_kpool = 4
    manager.index_head_dim = 128
    manager.index_state_dim = 288
    manager.kpool_index_layout = "token_rows"
    with pytest.raises(ValueError, match="indexer layout"):
        build_glm_kpool_layout(manager)


@pytest.mark.parametrize(
    "packed,replay",
    [(False, False), (True, False), (False, True)],
    ids=["token-rows", "pool-keys-first", "kda-2fp4"],
)
def test_glm_kpool_moves_whole_groups_and_keeps_state(packed: bool, replay: bool) -> None:
    if replay:
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
        from tensorrt_llm._utils import get_sm_version, is_sm_100f

        if not IS_CUTLASS_DSL_AVAILABLE or not is_sm_100f(get_sm_version()):
            pytest.skip("KDA 2FP4 needs SM100/103 and CUTLASS DSL")
    manager = _manager(packed, replay)
    requests = []
    try:
        requests = manager.add_dummy_requests([17], [151])
        live = manager.kv_cache_map[17]
        assert live.resize(None, 5)
        policy = _Pools(SimpleNamespace(changes_physical_kv_length=True))
        policy.bind_kv_cache_managers(manager)
        caches = [(manager, build_mla_layout(manager, granularity=4))]
        buffers = policy.kvcc_buffers
        kept = torch.tensor([[1, 30]], device="cuda", dtype=torch.int32)
        MLAKVCompaction.reserve(buffers, caches, 2, 1, 1)
        buffers.allocate(kept.device)
        mover = MLAKVCompaction(buffers, caches, kept)
        batch = policy.collect_eviction_requests(
            [make_request(17, py_prompt_len=5)], reserved_ids={17}
        )
        assert batch[0].source_length == 150 and batch[0].target_tail_length == 1
        group_range = mover.groups(batch[0])
        assert group_range.start == 8 and group_range.count == 35
        # Protect the group crossing the prompt, two partial members and one reserved token.
        rows = [*range(8), *range(12, 16), *range(128, 132), 148, 149, 150]
        pages = manager.get_batch_slot_tables([17])[0]
        assert len(pages) == 2
        state_slot = manager.get_request_state_slot(17, manager.ssm_layer_group_id)
        assert state_slot is not None
        state = manager.mamba_layer_cache(0)
        state.conv[state_slot].fill_(5)
        state.temporal[state_slot].fill_(7)
        history = replay_slot = None
        if replay:
            from tensorrt_llm._torch.modules.kimi_kda.cache_manager import Kda2Fp4LayerCache

            assert isinstance(state, Kda2Fp4LayerCache) and state.history is not None
            history = state.history
            replay_slot = manager.get_replay_state_indices([17])[0]
            history.length[replay_slot].fill_(3)
            history.k[replay_slot, :, :3].fill_(5)
        checks = []
        for layer in (1, 2):
            latent, pairs, pooled = _fields(manager, layer, packed)
            for field, positions in ((latent, rows), (pairs, rows), (pooled, [0, 1, 3, 32])):
                field[pages] = torch.randint_like(field[pages], 0, 127)
                if field is pairs and layer == 1 and not packed:
                    pairs[pages[1], 20:23, 128:].zero_()
                expected = field[pages].flatten(0, 1)[positions]
                checks.append((field[pages[0], : len(positions)], expected))

        with use_buffers(mover.last_use, consumer=manager._stream) as stream:
            destinations = mover.prepare_groups(batch, stream, keep_counts=[2])
            mover.compact(1)
        policy.commit_eviction(batch, destinations)
        assert live.capacity == 19 and live.history_length == 5
        assert manager.get_batch_slot_tables([17])[0] == pages[:1]
        assert manager.get_request_state_slot(17, manager.ssm_layer_group_id) == state_slot
        assert state.conv[state_slot].eq(5).all() and state.temporal[state_slot].eq(7).all()
        for actual, expected in checks:
            assert torch.equal(actual, expected)
        if not packed:
            assert live.resize(20, None)
            _complete_tail(manager, pages[0])
        assert live.resize(151, None)
        assert manager.get_request_state_slot(17, manager.ssm_layer_group_id) == state_slot
        assert state.conv[state_slot].eq(5).all() and state.temporal[state_slot].eq(7).all()
        if replay:
            assert history is not None and replay_slot is not None
            assert manager.get_replay_state_indices([17])[0] == replay_slot
            assert int(history.length[replay_slot]) == 3
            assert history.k[replay_slot, :, :3].eq(5).all()
        policy.unbind_kv_cache_managers()
    finally:
        for request in requests or []:
            manager.free_resources(request)
        manager.shutdown()


def test_glm_packed_positions_follow_live_lengths_on_replay() -> None:
    """The same logical inputs can have different slot IDs across CUDA graph replays."""
    locate = Glm5NextMamba2Metadata.compacted_positions
    logical = torch.tensor([41, 42, 43, 150, 231], dtype=torch.int32, device="cuda")
    lengths = logical.new_tensor([44, 19, 132])
    workspace = torch.empty_like(logical)
    positions = locate(logical, lengths[1:], 3, workspace)
    assert positions.tolist() == [41, 42, 43, 18, 131]
    with pytest.raises(ValueError, match="one token"):
        locate(logical, lengths[1:], 1, workspace)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode = locate(logical[3:], lengths[1:], 0, workspace)
    graph.replay()
    assert decode.tolist() == [18, 131]
    lengths[1:].sub_(12)
    graph.replay()
    assert decode.tolist() == [6, 119]
    assert logical.tolist() == [41, 42, 43, 150, 231]

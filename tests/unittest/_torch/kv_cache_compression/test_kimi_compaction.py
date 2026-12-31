# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use real Kimi KDA slots alongside token-addressable attention pools."""

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.kv_cache_compression.buffers import use_buffers
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import (
    MLAKVCompaction,
    build_mla_layout,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction.kimi import is_kimi_mla
from tensorrt_llm._torch.kv_cache_compression.token_eviction.manager import (
    EvictionCapabilities,
    TokenEvictionManager,
)
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DeepSeekSparseAttentionConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_request


class _Policy(TokenEvictionManager):
    capabilities = EvictionCapabilities(kv_layouts=("mla", "sparse_mla"))

    def should_evict(self, request: object, source_length: int) -> bool:
        return True


def _manager(indexed: bool) -> KimiK3HybridCacheManager:
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
        KimiK3DSAHybridCacheManager,
    )

    # Put KDA first. A mover assuming pool zero contains token rows reads a state slot.
    mask = [True, False, False]
    attention = [not recurrent for recurrent in mask]
    cls = KimiK3DSAHybridCacheManager if indexed else KimiK3HybridCacheManager
    return cls(
        mamba_params=MambaKVCacheParams(
            state_size=8,
            conv_kernel=4,
            num_heads=4,
            n_groups=4,
            head_dim=8,
            mamba_layer_mask=mask,
            target_full_attention_layer_mask=attention,
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        layer_mask=attention,
        kv_cache_config=KvCacheConfig(max_tokens=1024, enable_block_reuse=False),
        kv_cache_type=CacheType.SELFKONLY,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=64,
        max_seq_len=256,
        max_batch_size=1,
        mapping=Mapping(),
        dtype=DataType.FP8 if indexed else DataType.BF16,
        pretrained_config=SimpleNamespace(
            num_hidden_layers=3,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_topk_pattern=["F", "F", "S"],
        ),
        sparse_attention_config=DeepSeekSparseAttentionConfig(
            index_head_dim=128, index_n_heads=32, index_topk=2048, indexer_k_dtype="fp8"
        )
        if indexed
        else None,
    )


@pytest.mark.cpu_only
def test_kimi_rejects_tail_ring_and_replay() -> None:
    manager = KimiK3HybridCacheManager.__new__(KimiK3HybridCacheManager)
    manager.fp4_mla_layout = object()
    with pytest.raises(ValueError, match="tail ring"):
        is_kimi_mla(manager)
    manager.fp4_mla_layout = None
    manager.spec_config = None
    manager._kda_2fp4 = True
    with pytest.raises(ValueError, match="replay"):
        is_kimi_mla(manager)


@pytest.mark.parametrize("indexed", [False, True], ids=["k3", "k31"])
def test_kimi_compaction_preserves_kda_slot(indexed: bool) -> None:
    """A partial group and a reservation move with the latent. The KDA slot never moves."""
    cache = _manager(indexed)
    allocated = []
    policy = _Policy(SimpleNamespace(changes_physical_kv_length=True))
    try:
        allocated = cache.add_dummy_requests([17], [143])
        assert allocated
        live = cache.kv_cache_map[17]
        assert live.resize(None, 8)
        slot = cache.get_request_state_slot(17, cache.ssm_layer_group_id)
        assert slot is not None
        states = (cache.get_conv_states(0)[slot], cache.get_ssm_states(0)[slot])
        for state in states:
            state.normal_()
        original = [state.clone() for state in states]

        policy.bind_kv_cache_managers(cache)
        layout = build_mla_layout(cache, granularity=4)
        assert layout.slot_limits[cache.ssm_layer_group_id] == 0
        assert len(layout.planes) == (4 if indexed else 2)
        caches = [(cache, layout)]
        buffers = policy.kvcc_buffers
        chosen = torch.tensor([[1, 30]], device="cuda", dtype=torch.int32)
        MLAKVCompaction.reserve(buffers, caches, 2, 1, 1)
        buffers.allocate(chosen.device)
        mover = MLAKVCompaction(buffers, caches, chosen)
        request = make_request(17, py_prompt_len=8)
        batch = policy.collect_eviction_requests([request], reserved_ids={17})
        assert batch[0].source_length == 142 and batch[0].target_tail_length == 1

        pages = cache.get_batch_cache_indices([17], layer_idx=1, raw_indices=True)[0]
        fields = []
        for layer in (1, 2):
            pool = cache.get_buffers(layer)
            assert pool is not None
            fields.append(
                pool[:: cache.get_layer_page_index_scale(layer)]
                .view(torch.uint8)
                .view(-1, 64, 576 if indexed else 1152)
            )
        if indexed:
            from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
                KimiK3DSAHybridCacheManager,
            )

            assert isinstance(cache, KimiK3DSAHybridCacheManager)
            assert cache.has_buffer(1, Role.INDEX_KEY) and not cache.has_buffer(2, Role.INDEX_KEY)
            raw = cache.get_indexer_k_cache_buffers(1).flatten(1)
            codes, scales = raw.split([64 * 128, 64 * 4], dim=1)
            fields.extend([codes.view(-1, 64, 128), scales.view(-1, 64, 4)])
        for field in fields:
            field.random_(0, 256)
        rows = [*range(8), *range(12, 16), *range(128, 132), 140, 141, 142]
        expected = [field[pages].flatten(0, 1)[rows] for field in fields]

        with use_buffers(mover.last_use, consumer=cache._stream) as stream:
            destinations = mover.prepare_groups(batch, stream, keep_counts=[2])
            mover.compact(1)
        policy.commit_eviction(batch, destinations)
        assert live.capacity == len(rows) and live.num_blocks == 1
        assert live.history_length == 8
        assert request.py_num_compressed_tokens == 124
        for field, want in zip(fields, expected, strict=True):
            assert torch.equal(field[pages[0], : len(rows)], want)

        if not indexed:
            _check_k3_append(cache, live.capacity - 1)

        assert live.resize(143, None)
        assert cache.get_request_state_slot(17, cache.ssm_layer_group_id) == slot
        assert cache.get_state_indices([17]) == [slot]
        for state, saved in zip(states, original, strict=True):
            assert torch.equal(state, saved)
        policy.unbind_kv_cache_managers()
    finally:
        for request in allocated or []:
            cache.free_resources(request)
        cache.shutdown()


@torch.inference_mode()
def _check_k3_append(cache: KimiK3HybridCacheManager, past: int) -> None:
    """Append at the compacted slot with the same absent position IDs as Kimi K3."""
    from tensorrt_llm._torch.attention.backends import TrtllmAttention
    from tensorrt_llm._torch.metadata import KVCacheParams
    from tensorrt_llm._torch.model_config import ModelConfig
    from tensorrt_llm._torch.modules.kimi_k3_mla import KimiK3MLAAttention
    from tensorrt_llm._torch.modules.kimi_kda.kimi_k3_mamba_metadata import KimiK3MambaMetadata
    from tensorrt_llm.models.modeling_utils import QuantConfig

    with torch.device("cuda"):
        layer = KimiK3MLAAttention(
            hidden_size=256,
            num_heads=4,
            layer_idx=1,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            max_position_embeddings=256,
            dtype=torch.bfloat16,
            aux_stream_dict={},
            model_config=ModelConfig(
                mapping=Mapping(), attn_backend="TRTLLM", quant_config=QuantConfig()
            ),
        )
    layer.k_b_proj_trans.zero_()
    layer.v_b_proj.zero_()
    metadata = TrtllmAttention.Metadata(
        num_contexts=0,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[past]),
        seq_lens=torch.ones(1, dtype=torch.int),
        max_num_requests=1,
        max_num_tokens=256,
        kv_cache_manager=cache,
        request_ids=[17],
        prompt_lens=[8],
        mapping=cache.mapping,
        mamba_metadata_cls=KimiK3MambaMetadata,
        enable_flash_mla=False,
    )
    metadata.prepare()
    query = torch.randn((1, 4, 192), device="cuda", dtype=torch.bfloat16)
    latent = torch.randn((1, 576), device="cuda", dtype=torch.bfloat16)

    def read_query(
        backend: object, fused_q: torch.Tensor, *args: object, **kwargs: object
    ) -> torch.Tensor:
        assert torch.equal(fused_q.view(1, 4, 576)[..., 512:], query[..., 128:])
        return fused_q.new_zeros((1, 4 * 512))

    # Inspect Q immediately after the native fused RoPE and cache append.
    layer._attn_forward_gen = read_query
    layer.forward_absorption_generation(
        query.flatten(1),
        latent[:, :512],
        latent[:, 512:],
        metadata,
        query.new_empty((1, 4 * 128)),
        position_ids=None,
        latent_cache=latent.clone(),
    )
    pages = cache.get_batch_cache_indices([17], layer_idx=1)[0]
    pool = cache.get_buffers(1)
    assert pool is not None
    assert torch.equal(pool[pages[0], 0, past, 0], latent[0])

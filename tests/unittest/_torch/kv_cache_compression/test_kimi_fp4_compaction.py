# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read NVFP4 compaction results using the attention and replay owners' own pool views."""

from random import Random
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
from tensorrt_llm._torch.attention.backends.fp4_mla.config import (
    FP4_MLA_ATTENTION_BACKEND_ENV,
    FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV,
)
from tensorrt_llm._torch.kv_cache_compression.token_eviction.compaction import build_mla_layout
from tensorrt_llm._torch.modules.kimi_kda.cache_manager import (
    Kda2Fp4LayerCache,
    KimiK3HybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor.config_utils import MambaKVCacheParams
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping

from .conftest import make_request
from .test_auto_eviction import RandomEviction


def _manager(hybrid: bool) -> KimiK3HybridCacheManager | Fp4MlaKVCacheManagerV2:
    config = SimpleNamespace(
        model_type="kimi_linear" if hybrid else "deepseek_v3",
        num_hidden_layers=4 if hybrid else 1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        linear_attn_config={"full_attn_layers": [2, 3, 4]},
    )
    kwargs = dict(
        kv_cache_config=KvCacheConfig(
            max_tokens=4096,
            dtype="nvfp4",
            enable_block_reuse=False,
            mamba_state_config={"kda_2fp4_replay": hybrid},
        ),
        kv_cache_type=CacheType.SELFKONLY,
        num_kv_heads=1,
        head_dim=576,
        tokens_per_block=128,
        max_seq_len=1024,
        max_batch_size=1,
        max_num_tokens=1024,
        mapping=Mapping(),
        dtype=DataType.NVFP4,
        pretrained_config=config,
    )
    if not hybrid:
        return Fp4MlaKVCacheManagerV2(num_layers=1, **kwargs)
    attention = [False, True, True, True]
    return KimiK3HybridCacheManager(
        mamba_params=MambaKVCacheParams(
            state_size=128,
            conv_kernel=4,
            num_heads=4,
            n_groups=4,
            head_dim=128,
            mamba_layer_mask=[not active for active in attention],
            target_full_attention_layer_mask=attention,
            num_mamba_layers=1,
            num_draft_layers=0,
            dtype=torch.bfloat16,
            mamba_ssm_cache_dtype=torch.float32,
        ),
        layer_mask=attention,
        kda_2fp4_replay=True,
        vocab_size=1024,
        **kwargs,
    )


@pytest.mark.parametrize("hybrid", [False, True], ids=["triton", "kimi-packed-v-replay"])
def test_mla_whole_pages_and_ring(hybrid: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if hybrid:
        from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
        from tensorrt_llm._utils import get_sm_version, is_sm_100f

        if not IS_CUTLASS_DSL_AVAILABLE or not is_sm_100f(get_sm_version()):
            pytest.skip("KDA 2FP4 needs SM100/103 and CUTLASS DSL")
    monkeypatch.setenv(FP4_MLA_ATTENTION_BACKEND_ENV, "cutedsl" if hybrid else "triton")
    monkeypatch.setenv(FP4_MLA_CUTEDSL_FUSED_V_TRANSPOSE_ENV, "0")
    monkeypatch.setenv("TLLM_KIMI_K3_FP8_KV_LAYERS", "3" if hybrid else "")
    manager = _manager(hybrid)
    allocated = []
    policy = RandomEviction()
    policy.max_keep_groups = 1
    try:
        allocated = manager.add_dummy_requests([17], [656])
        assert allocated
        live = manager.kv_cache_map[17]
        assert live.resize(None, 8)
        with monkeypatch.context() as patch:
            patch.setattr(manager, "max_total_draft_tokens", 1)
            with pytest.raises(ValueError, match="draft|speculative"):
                policy.bind_kv_cache_managers(manager)
            assert not manager.kv_compression_manages_history
        policy.bind_kv_cache_managers(manager)
        layout = build_mla_layout(manager, granularity="auto")
        assert layout.granularity == 128 and layout.protected_tokens == 16
        with pytest.raises(ValueError, match="128"):
            build_mla_layout(manager, granularity=16)
        fp4 = manager.fp4_mla_layout
        assert fp4 is not None
        v_scales = fp4.get_mla_v_scale_pool()
        assert v_scales is not None
        snapshots = []
        slot = replay = None
        if isinstance(manager, KimiK3HybridCacheManager):
            slot = manager.get_request_state_slot(17, manager.ssm_layer_group_id)
            assert slot is not None
            state = manager.mamba_layer_cache(0)
            assert isinstance(state, Kda2Fp4LayerCache)
            history = state.history
            assert history is not None
            replay = manager.get_replay_state_indices([17])[0]
            for i, value in enumerate(
                (
                    state.temporal[slot],
                    state.conv[slot],
                    history.k[replay],
                    history.u[replay],
                    history.g[replay],
                    history.length[replay],
                ),
                1,
            ):
                value.fill_(i)
                snapshots.append((value, value.clone()))

        request = make_request(17, py_prompt_len=8)
        for remainder in (0, 1, 15):
            # Page 0 contains the prompt. Keep one of pages 1-3 and preserve the last
            # 16 tokens across pages 4 and 5, plus one reserved row at 15.
            source = 640 + remainder
            tail = int(remainder == 15)
            assert live.resize(source + tail, None)
            logical = source + request.py_num_compressed_tokens
            retained = Random((17 << 32) | logical).sample(range(1, 4), 1)[0]
            checks = []

            def seed(field: torch.Tensor, pages: list[int], *, ring: bool = False) -> None:
                first = 4 if ring else 0
                selected = [4] if ring else [0, retained, 4]
                if remainder:
                    selected.append(5)
                data = field.view(torch.uint8)
                data[pages[first:]] = torch.randint_like(data[pages[first:]], 0, 256)
                expected = data[[pages[i] for i in selected]]
                checks.append(
                    (
                        data,
                        pages[2 : len(selected) + 2] if ring else pages[: len(selected)],
                        expected,
                    )
                )

            for compact, layer in enumerate((1, 2) if hybrid else (0,)):
                pages = manager.get_batch_cache_indices([17], layer_idx=layer)[0]
                key, scale = fp4.get_fp4_mla_cache_buffers(layer)
                seed(key, pages)
                seed(scale, pages)
                seed(v_scales[compact], pages)
                packed = fp4.get_mla_v_packed_pool(compact)
                assert (packed is not None) == hybrid
                if packed is not None:
                    seed(packed.view(-1, 512, 64), pages)
                hp_pages = manager._get_batch_cache_indices_by_pool_id(
                    [17],
                    pool_id=fp4.get_fp4_mla_page_table_spec(layer).hp_pool_id,
                    is_kv_aggregate=False,
                )[0]
                seed(fp4.get_fp4_mla_hp_pool()[:, compact], hp_pages, ring=True)
            if hybrid:
                fallback = manager.get_buffers(3)
                assert fallback is not None and fallback.dtype == torch.float8_e4m3fn
                seed(fallback, manager.get_batch_cache_indices([17], layer_idx=3)[0])

            policy.evict([request], reserved_ids={17} if tail else set())
            assert request.py_num_compressed_tokens == logical - source + 256
            assert live.capacity == source + tail - 256 and live.history_length == 8
            for data, pages, expected in checks:
                assert torch.equal(data[pages], expected)
            for state_field, before in snapshots:
                assert torch.equal(state_field, before)
            if isinstance(manager, KimiK3HybridCacheManager):
                assert manager.get_request_state_slot(17, manager.ssm_layer_group_id) == slot
                assert manager.get_replay_state_indices([17])[0] == replay
    finally:
        policy.shutdown()
        for item in allocated or []:
            manager.free_resources(item)
        manager.shutdown()

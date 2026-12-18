# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder query capture and compression buffer lifetimes."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.test_inputs import input_preparer_and_kv_cache
from _torch.pyexecutor.engine_test_utils import _create_request_with_tokens
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.dsa.module import forward_context_sparse_attn
from tensorrt_llm._torch.attention.mla import MLA
from tensorrt_llm._torch.kv_cache_compression.buffers import CompressionBuffers
from tensorrt_llm._torch.kv_cache_compression.inputs import (
    QueryWindows,
    QueryWindowSpec,
    SparseSelectionSpec,
)
from tensorrt_llm._torch.models.modeling_minimaxm3 import MiniMaxM3Attention
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheCompressionManager,
    ResourceManager,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

from .conftest import make_request


def _request(slot: int, end: int, start: int, count: int) -> SimpleNamespace:
    return make_request(
        slot,
        py_seq_slot=slot,
        py_prompt_len=end,
        prompt_len=end,
        context_current_position=start,
        context_chunk_size=count,
        is_first_context_chunk=start == 0,
    )


def _windows(width: int, *, device: str = "cpu") -> QueryWindows:
    return QueryWindows(
        QueryWindowSpec((1, 3), width),
        CompressionBuffers(2, torch.device(device)),
        {1: (2, 3, torch.float32), 3: (1, 4, torch.float32)},
    )


@pytest.fixture
def host_copies() -> Iterator[Mock]:
    """Model the DMA on CPU. The GPU tests exercise the actual pitched copy."""

    def copy_rows(site, dst, src, *, src_start, dst_start, count, stream):
        assert site is device_copy.CopySite.KVCC_QUERY
        dst.numpy()[dst_start : dst_start + count] = src.numpy()[
            src_start : src_start + count, : dst.shape[1]
        ]

    with patch.object(device_copy, "copy_rows", side_effect=copy_rows) as copies:
        yield copies


@pytest.mark.cpu_only
def test_cross_chunk_query_uses_packed_rows_and_only_query_columns(host_copies: Mock) -> None:
    windows = _windows(64)
    first = _request(0, 1000, 768, 192)
    second = _request(1, 2, 0, 2)
    windows.start(first)
    windows.start(second)
    dummy = _request(9, 1, 0, 1)
    dummy.is_dummy = True
    # Packed rows end in a generation token and padding. Neither belongs to the window.
    query = torch.arange(197 * 12, dtype=torch.float32).reshape(-1, 12)
    plan = windows.plan([second, dummy, first], [1, 9, 0, 7], [2, 1, 192, 1])
    assert plan is not None
    plan.record_post_rope(0, query)
    host_copies.assert_not_called()
    plan.record_post_rope(1, query)
    assert [call.kwargs["count"] for call in host_copies.call_args_list] == [2, 24]
    with windows.query_window(second, 1) as rows:
        assert torch.equal(rows.flatten(1), query[:2, :6])
    for _ in range(2):
        plan.record_post_rope(1, query)
    with windows.query_window(first, 1) as rows:
        assert rows is None  # Repeated writes cannot fill a missing chunk.
    first.context_current_position, first.context_chunk_size = 960, 40
    last = windows.plan([first], [0], [40])
    tail = torch.arange(40 * 6, dtype=torch.float32).reshape(-1, 6)
    last.record_post_rope(1, tail)
    with windows.query_window(first, 1) as rows:
        assert rows.shape == (64, 2, 3)
        assert torch.equal(rows.flatten(1), torch.cat([query[171:195, :6], tail]))
    with windows.query_window(first, 3) as rows:
        assert rows is None  # Each layer needs its own coverage.


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_one_row_replay_and_cancellation_invalidate_old_plans() -> None:
    manager = KVCacheCompressionManager(config=SimpleNamespace())
    windows = manager.query_windows = _windows(1)
    first = _request(0, 5, 0, 4)
    batch = SimpleNamespace(context_requests=[first])
    manager.prepare_resources(batch)
    assert windows.plan([first], [0], [4]) is None
    first.context_current_position, first.context_chunk_size = 4, 1
    plan = windows.plan([first], [0], [1])
    query = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    plan.record_post_rope(3, query)
    with windows.query_window(first, 3) as rows:
        address = rows.data_ptr()
        assert torch.equal(rows.flatten(1), query)
        with pytest.raises(RuntimeError, match="already in use"):
            plan.record_post_rope(3, query)
    first.prompt_len = 6
    first.context_current_position, first.context_chunk_size = 0, 5
    manager.prepare_resources(batch)
    assert windows.plan([first], [0], [5]) is None
    with windows.query_window(first, 3) as rows:
        assert rows is None
    with pytest.raises(RuntimeError, match="Stale"):
        plan.record_post_rope(3, query)
    manager.free_resources(first)
    second = _request(0, 1, 0, 1)
    manager.prepare_resources(SimpleNamespace(context_requests=[second]))
    with pytest.raises(RuntimeError, match="does not belong"), windows.query_window(first, 3):
        pytest.fail("A recycled slot cannot serve its old owner")
    new_plan = windows.plan([second], [0], [1])
    new_plan.record_post_rope(3, query + 1)
    with windows.query_window(second, 3) as rows:
        assert rows.data_ptr() == address
        assert torch.equal(rows.flatten(1), query + 1)


@pytest.mark.cpu_only
def test_reused_prefix_contributes_only_computed_rows(host_copies: Mock) -> None:
    windows = _windows(2)
    complete = _request(0, 10, 8, 2)
    incomplete = _request(1, 10, 9, 1)
    windows.start(complete)
    windows.start(incomplete)
    plan = windows.plan([incomplete, complete], [1, 0], [1, 2])
    query = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    plan.record_post_rope(3, query)
    with windows.query_window(complete, 3) as rows:
        assert torch.equal(rows.flatten(1), query[1:])
    with windows.query_window(incomplete, 3) as rows:
        assert rows is None
    # Replayed encoder rows change the decoder's packed offsets.
    complete.py_ced_replay = EncoderReplay(request_id=0, cache_identity=0, global_end=8, start=6)
    assert windows.plan([complete], [0], [4]) is None


@pytest.mark.cpu_only
def test_mismatched_dtype_skips_capture_but_invalid_rows_fail() -> None:
    windows = _windows(1)
    request = _request(0, 1, 0, 1)
    windows.start(request)
    with pytest.raises(ValueError, match="packed"):
        windows.plan([request], [10], [1])
    plan = windows.plan([request], [0], [1])
    for incompatible in (
        torch.zeros(1, 4, dtype=torch.float16),
        torch.zeros(1, 3),
        torch.zeros(1, 2, 2),
        torch.zeros(1, 8)[:, ::2],
        torch.zeros(0, 4),
    ):
        plan.record_post_rope(3, incompatible)
    with windows.query_window(request, 3) as rows:
        assert rows is None
    request.context_chunk_size = 2
    with pytest.raises(ValueError, match="outside"):
        windows.plan([request], [0], [2])


@pytest.mark.cpu_only
def test_attention_publishes_post_rope_query_without_changing_output(host_copies: Mock) -> None:
    attention = Attention.__new__(Attention)
    torch.nn.Module.__init__(attention)
    attention.layer_idx = 1
    attention.register_to_config = True
    attention.mapping = attention.mapping_o = SimpleNamespace(has_cp_helix=lambda: False)
    attention.qkv_proj = torch.nn.Identity()
    attention.qkv_proj.dtype = torch.float32
    attention.attn_output_gate = attention.rope_fusion = attention.use_gqa_decode_fmha = False
    attention.num_heads, attention.head_dim = 2, 3
    attention.q_size, attention.kv_size = 6, 3
    attention.rotary_emb = lambda positions, values: (values[0] + 10, values[1])
    attention.sparse_attn_hooks = None
    attention.support_fused_qkv = False
    attention.forward_impl = Mock(side_effect=lambda query, *args, **kwargs: query)
    attention.o_proj = Mock(side_effect=lambda output, **kwargs: output)
    request = _request(0, 3, 0, 3)
    windows = _windows(1)
    windows.start(request)
    metadata = SimpleNamespace(query_capture=None)
    inputs = torch.arange(36, dtype=torch.float32).reshape(3, 12)
    positions = torch.arange(3)
    baseline = attention(positions, inputs, metadata)
    host_copies.assert_not_called()
    metadata.query_capture = windows.plan([request], [0], [3])
    # A deferred prologue leaves an unrotated projection in q.
    folded = (inputs, None, None, None, SimpleNamespace(fold=object()))
    with patch.object(attention, "preprocess_qkv", return_value=folded):
        attention(positions, inputs, metadata)
    attention(None, inputs, metadata)
    with patch.object(attention, "rope_fusion", True):
        attention(positions, inputs, metadata)
    host_copies.assert_not_called()
    assert torch.equal(attention(positions, inputs, metadata), baseline)
    with windows.query_window(request, 1) as rows:
        assert torch.equal(rows.flatten(1), inputs[-1:, :6] + 10)

    attention.sparse_attn_hooks = object()
    assert attention.post_rope_query_layouts() == {1: (2, 3, torch.float32)}
    for setting in ("rope_fusion", "skip_rope"):
        with patch.object(attention, setting, True):
            assert not attention.post_rope_query_layouts()


def _engine(model: torch.nn.Module) -> SimpleNamespace:
    return SimpleNamespace(
        mapping=SimpleNamespace(cp_size=1, pp_size=1),
        model=model,
        spec_config=None,
        llm_args=SimpleNamespace(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED, torch_compile_config=None
        ),
    )


@pytest.mark.cpu_only
def test_missing_provider_and_ineligible_engine_have_no_storage() -> None:
    class Producer(torch.nn.Module):
        def post_rope_query_layouts(self):
            return {1: (1, 4, torch.float32)}

    request = _request(0, 1, 0, 1)
    duplicate = torch.nn.ModuleList([Producer(), Producer()])
    for model, disagg in ((torch.nn.Identity(), False), (Producer(), True), (duplicate, False)):
        with patch.object(CompressionBuffers, "allocate", side_effect=AssertionError):
            windows = QueryWindows.bind(
                QueryWindowSpec((1,), 1),
                _engine(model),
                capacity=2,
                is_disagg=disagg,
            )
        windows.start(request)
        assert windows.plan([request], [0], [1]) is None
        with windows.query_window(request, 1) as rows:
            assert rows is None
        windows.release(request)


@pytest.mark.cpu_only
def test_dsa_publishes_rotated_main_query_before_absorption(host_copies: Mock) -> None:
    windows = _windows(1)
    request = _request(0, 2, 0, 2)
    windows.start(request)
    metadata = SimpleNamespace(
        query_capture=windows.plan([request], [0], [2]), has_mixed_precision_high_rows=False
    )
    query = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    rotated = query + 100
    output = torch.empty_like(query)
    mla = MLA.__new__(MLA)
    torch.nn.Module.__init__(mla)
    mla.layer_idx = 1
    mla.register_to_config = True
    mla.num_context_heads, mla.qk_head_dim, mla.qk_rope_head_dim, mla.dtype = 2, 3, 2, query.dtype
    assert mla.post_rope_query_layouts() == {1: (2, 3, query.dtype)}

    def append(q, cache, md, *, is_generation):
        assert not is_generation
        q.copy_(rotated)

    mla.mqa = SimpleNamespace(has_fp4_kv_cache=True, mla_rope_append_paged_kv_assign_q=append)
    mla.forward_absorption_context = Mock(return_value=output)
    assert (
        forward_context_sparse_attn(
            mla,
            query,
            query,
            query,
            metadata,
            output,
            latent_cache=query,
            indexer_intermediates=[torch.zeros_like(query)],
        )
        is output
    )
    host_copies.assert_called_once()
    with windows.query_window(request, 1) as rows:
        assert torch.equal(rows.flatten(), rotated[-1])


@pytest.mark.cpu_only
@pytest.mark.parametrize("unit", ["token", "compressed_row", "block"])
def test_sparse_selection_is_unavailable_without_a_provider(unit: str) -> None:
    assert SparseSelectionSpec((0,), unit, "generation").availability() == "unavailable"
    with pytest.raises(ValueError, match="No sparse selection provider"):
        SparseSelectionSpec((0,), unit, "generation", required=True).availability()


def test_decoder_packs_slots_in_forward_order_and_clears_the_plan() -> None:
    with input_preparer_and_kv_cache(max_batch_size=2) as (preparer, cache):
        method = KVCacheCompressionManager(config=SimpleNamespace())
        windows = method.query_windows = _windows(1, device="cuda")
        resources = ResourceManager(
            {
                ResourceManagerType.KV_CACHE_MANAGER: cache,
                ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: method,
            }
        )
        batch = ScheduledRequests()
        first = _create_request_with_tokens([10, 11, 12], 7)
        second = _create_request_with_tokens([20], 8)
        first.py_seq_slot, second.py_seq_slot = 1, 0
        batch.context_requests_last_chunk = [first, second]
        method.prepare_resources(batch)
        metadata = AttentionMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=cache)
        for dummy in (False, True):
            preparer.prepare_inputs(
                batch,
                cache,
                metadata,
                resource_manager=resources,
                enable_spec_decode=False,
                runtime_draft_len=0,
                is_dummy=dummy,
            )
            if dummy:
                assert metadata.query_capture is None
            else:
                assert metadata.query_capture is not None
                query = torch.arange(16, device="cuda", dtype=torch.float32).view(4, 4)
                metadata.query_capture.record_post_rope(3, query)
                for request, index in ((first, 2), (second, 3)):
                    with windows.query_window(request, 3) as rows:
                        assert torch.equal(rows.flatten(), query[index])


def test_pitched_query_capture_dispatches_no_torch_ops() -> None:
    class NoTorchOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"Unexpected operator during query capture: {func}")

    class Producer(torch.nn.Module):
        def post_rope_query_layouts(self):
            return {1: (2, 3, torch.float32), 2: (1, 4, torch.float32)}

    windows = QueryWindows.bind(
        QueryWindowSpec((1, 3), 3),
        _engine(Producer()),
        capacity=2,
        is_disagg=False,
    )
    assert set(windows.layers) == {1}
    request = _request(1, 4, 0, 4)
    windows.start(request)
    plan = windows.plan([request], [1], [4])
    # K and V follow the six Q columns. A nonzero source offset checks row pitch.
    packed = torch.arange(48, device="cuda", dtype=torch.float32).reshape(4, 12)
    with NoTorchOps():
        plan.record_post_rope(1, packed)
        with windows.query_window(request, 1) as rows:
            assert rows.shape == (3, 2, 3)
    with windows.query_window(request, 1) as rows:
        assert torch.equal(rows.flatten(1), packed[1:, :6])
    with windows.query_window(request, 3) as rows:
        assert rows is None
    unpacked = packed[:, :6].view(4, 2, 3)
    with NoTorchOps():
        plan.record_post_rope(1, unpacked)
    with windows.query_window(request, 1) as rows:
        assert torch.equal(rows, unpacked[1:])
    windows.close()


def test_minimax_fused_projection_borrows_only_main_fp8_query() -> None:
    attention = MiniMaxM3Attention.__new__(MiniMaxM3Attention)
    torch.nn.Module.__init__(attention)
    attention.layer_idx = 1
    attention.num_heads, attention.head_dim = 2, 4
    attention.register_to_config = False
    attention.enable_fused_qkv_index_projection = True
    attention.main_kv_is_fp8 = False
    attention._msa_backend_active = lambda: True
    attention.qkv_proj = torch.nn.Identity()
    main, index = (
        torch.arange(48, device="cuda")
        .float()
        .reshape(2, 24)
        .to(torch.float8_e4m3fn)
        .split((8, 16), dim=1)
    )
    attention._fused_fp8_qkv_indexer_norm_rope_kv_insert = Mock(return_value=(main, index))
    attention._forward_attention_core = Mock(return_value=main)
    attention.o_proj = Mock(return_value=main)
    windows = QueryWindows.bind(
        QueryWindowSpec((1,), 1), _engine(attention), capacity=1, is_disagg=False
    )
    request = _request(0, 2, 0, 2)
    windows.start(request)
    metadata = SimpleNamespace(query_capture=windows.plan([request], [0], [2]))
    output = attention._sparse_forward(torch.arange(2, device="cuda"), main, metadata)
    assert output is main
    with windows.query_window(request, 1) as rows:
        assert rows.dtype == main.dtype
        assert torch.equal(rows.view(torch.uint8).flatten(), main[-1].view(torch.uint8))
    windows.close()


def test_query_slot_orders_cross_stream_consumption_and_reuse() -> None:
    windows = _windows(1, device="cuda")
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    copies = []
    for value in (1, 2):
        request = _request(0, 1, 0, 1)
        windows.start(request)
        capture = windows.plan([request], [0], [1])
        with torch.cuda.stream(writer):
            query = torch.full((1, 4), float(value), device="cuda")
            capture.record_post_rope(3, query)
        with torch.cuda.stream(reader), windows.query_window(request, 3) as rows:
            if value == 1:
                torch.cuda._sleep(1_000_000)
            copies.append(rows.clone())
        windows.release(request)
    reader.synchronize()
    assert torch.all(copies[0] == 1)
    assert torch.all(copies[1] == 2)

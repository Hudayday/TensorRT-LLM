# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder query capture and compression buffer lifetimes."""

from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.test_inputs import input_preparer_and_kv_cache
from _torch.pyexecutor.engine.runners.decoder.test_runner import _make_decoder_runner
from _torch.pyexecutor.engine_test_utils import _create_request_with_tokens, _make_request_stub
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata
from tensorrt_llm._torch.kv_cache_compression.buffers import CompressionBuffers
from tensorrt_llm._torch.kv_cache_compression.inputs import QueryWindows, QueryWindowSpec
from tensorrt_llm._torch.pyexecutor import _util, device_copy
from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import ScheduledInputs
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheCompressionManager,
    ResourceManager,
    ResourceManagerType,
)
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.mapping import Mapping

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


def _packed(*requests):
    return SimpleNamespace(
        request_ids=[r.py_request_id for r in requests],
        prompt_lens=[r.context_chunk_size for r in requests],
        num_contexts=len(requests),
        is_cuda_graph=False,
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
    first.is_first_context_chunk = True  # The earlier prefix was reused.
    dummy = _request(9, 1, 0, 1)
    dummy.is_dummy = True
    # Packed rows end in a generation token and padding. Neither belongs to the window.
    query = torch.arange(197 * 12, dtype=torch.float32).reshape(-1, 12)
    windows.prepare_resources(SimpleNamespace(context_requests=[first, second, dummy]))
    metadata = _packed(second, dummy, first)
    metadata.request_ids.append(7)
    metadata.prompt_lens.append(1)
    layer = _attention()
    positions = torch.arange(197)
    with model_extra_attrs({"attention_metadata": lambda: metadata}):
        windows._observe(layer, query, positions, None)
    assert [call.kwargs["count"] for call in host_copies.call_args_list] == [2, 24]
    with windows.query_window(second, 1) as rows:
        assert torch.equal(rows.flatten(1), query[:2, :6])
    with model_extra_attrs({"attention_metadata": lambda: metadata}):
        windows._observe(layer, query, positions, None)
    with windows.query_window(first, 1) as rows:
        assert rows is None  # Repeated writes cannot fill a missing chunk.
    first.context_current_position, first.context_chunk_size = 960, 40
    first.is_first_context_chunk = False
    windows.prepare_resources(SimpleNamespace(context_requests=[first]))
    tail = torch.arange(40 * 6, dtype=torch.float32).reshape(-1, 6)
    with model_extra_attrs({"attention_metadata": lambda: _packed(first)}):
        windows._observe(layer, tail, positions, None)
    with windows.query_window(first, 1) as rows:
        assert rows.shape == (64, 2, 3)
        assert torch.equal(rows.flatten(1), torch.cat([query[171:195, :6], tail]))
    with windows.query_window(first, 3) as rows:
        assert rows is None  # Each layer needs its own coverage.


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_one_row_replay_and_cancellation_invalidate_old_plans() -> None:
    windows = _windows(1)
    manager = ResourceManager({ResourceManagerType.KV_CACHE_COMPRESSION_INPUTS: windows})
    first = _request(0, 5, 0, 4)
    batch = SimpleNamespace(context_requests=[first])
    manager.prepare_resources(batch)
    assert not windows._plan(_packed(first))
    first.context_current_position, first.context_chunk_size = 4, 1
    spans = windows._plan(_packed(first))
    query = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    windows._copy(3, query, spans)
    with windows.query_window(first, 3) as rows:
        address = rows.data_ptr()
        assert torch.equal(rows.flatten(1), query)
        with pytest.raises(RuntimeError, match="already in use"):
            windows._copy(3, query, spans)
    first.prompt_len = 6
    first.context_current_position, first.context_chunk_size = 0, 5
    manager.prepare_resources(batch)
    assert not windows._plan(_packed(first))
    with windows.query_window(first, 3) as rows:
        assert rows is None
    with pytest.raises(RuntimeError, match="Stale"):
        windows._copy(3, query, spans)
    manager.free_resources(first)
    second = _request(0, 1, 0, 1)
    manager.prepare_resources(SimpleNamespace(context_requests=[second]))
    with pytest.raises(RuntimeError, match="does not belong"), windows.query_window(first, 3):
        pytest.fail("A recycled slot cannot serve its old owner")
    windows._copy(3, query + 1, windows._plan(_packed(second)))
    with windows.query_window(second, 3) as rows:
        assert rows.data_ptr() == address
        assert torch.equal(rows.flatten(1), query + 1)


@pytest.mark.cpu_only
def test_reused_prefix_contributes_only_computed_rows(host_copies: Mock) -> None:
    windows = _windows(2)
    complete = _request(0, 10, 8, 2)
    incomplete = _request(1, 10, 9, 1)
    complete.is_first_context_chunk = incomplete.is_first_context_chunk = True
    windows.prepare_resources(SimpleNamespace(context_requests=[complete, incomplete]))
    spans = windows._plan(_packed(incomplete, complete))
    query = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    windows._copy(3, query, spans)
    with windows.query_window(complete, 3) as rows:
        assert torch.equal(rows.flatten(1), query[1:])
    with windows.query_window(incomplete, 3) as rows:
        assert rows is None
    # Replayed encoder rows change the decoder's packed offsets.
    complete.py_ced_replay = EncoderReplay(request_id=0, cache_identity=0, global_end=8, start=6)
    assert windows._plan(_packed(incomplete, complete)) is None


@pytest.mark.cpu_only
def test_mismatched_dtype_skips_capture_but_invalid_rows_fail() -> None:
    windows = _windows(1)
    request = _request(0, 1, 0, 1)
    windows.prepare_resources(SimpleNamespace(context_requests=[request]))
    metadata = _packed(request)
    metadata.prompt_lens[0] = 2
    with pytest.raises(ValueError, match="packed"):
        windows._plan(metadata)
    spans = windows._plan(_packed(request))
    for incompatible in (
        torch.zeros(1, 4, dtype=torch.float16),
        torch.zeros(1, 3),
        torch.zeros(1, 2, 2),
        torch.zeros(1, 8)[:, ::2],
        torch.zeros(0, 4),
    ):
        windows._copy(3, incompatible, spans)
    with windows.query_window(request, 3) as rows:
        assert rows is None
    request.context_chunk_size = 2
    with pytest.raises(ValueError, match="outside"):
        windows._plan(_packed(request))


def _attention() -> Attention:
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
    return attention


@pytest.mark.cpu_only
def test_attention_observer_reads_only_materialized_queries(host_copies: Mock) -> None:
    attention = _attention()
    request = _request(0, 3, 0, 3)
    windows = _windows(1)
    metadata = _packed(request)
    inputs = torch.arange(36, dtype=torch.float32).reshape(3, 12)
    positions = torch.arange(3)
    baseline = attention(positions, inputs, metadata)
    host_copies.assert_not_called()
    windows.prepare_resources(SimpleNamespace(context_requests=[request]))
    with model_extra_attrs({"attention_metadata": lambda: metadata}):
        with attention.observe_queries(windows._observe):
            attention(None, inputs, metadata)
            with patch.object(metadata, "is_cuda_graph", True):
                attention(positions, inputs, metadata)
            host_copies.assert_not_called()
            assert torch.equal(attention(positions, inputs, metadata), baseline)
        assert "preprocess_qkv" not in vars(attention)
        with windows.query_window(request, 1) as rows:
            assert torch.equal(rows.flatten(1), inputs[-1:, :6] + 10)
        # The deferred prologue leaves raw Q. A fused RoPE returns rotated packed QKV.
        packed = inputs + 20
        with (
            patch.object(Attention, "preprocess_qkv") as preprocess,
            attention.observe_queries(windows._observe),
        ):
            preprocess.return_value = (inputs, None, None, None, SimpleNamespace(fold=object()))
            attention(positions, inputs, metadata)
            host_copies.assert_called_once()
            preprocess.return_value = (packed, None, None, None, None)
            attention(positions, inputs, metadata)
        with windows.query_window(request, 1) as rows:
            assert torch.equal(rows.flatten(1), packed[-1:, :6])


def _engine(model: torch.nn.Module) -> SimpleNamespace:
    return SimpleNamespace(
        mapping=Mapping(),
        model=model,
        spec_config=None,
        llm_args=SimpleNamespace(
            prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED, torch_compile_config=None
        ),
    )


@pytest.mark.cpu_only
def test_missing_provider_and_ineligible_engine_have_no_storage() -> None:
    duplicate = torch.nn.ModuleList([_attention(), _attention()])
    fused, skipped, custom = _attention(), _attention(), _attention()
    fused.rope_fusion = True
    skipped.skip_rope = True
    custom.preprocess_qkv = Mock()
    compiled = _engine(_attention())
    compiled.llm_args.torch_compile_config = object()
    engines = [_engine(m) for m in (torch.nn.Identity(), duplicate, fused, skipped, custom)]
    with patch.object(CompressionBuffers, "allocate", side_effect=AssertionError):
        for engine in [*engines, compiled]:
            assert QueryWindows.bind(QueryWindowSpec((1,), 1), engine, capacity=2) is None


@pytest.mark.cpu_only
def test_ordered_allocations_can_be_borrowed_independently() -> None:
    buffers = CompressionBuffers(2, torch.device("cpu"))
    a = buffers.allocate(4, 8, dtype=torch.float32, ordered=True)
    b = buffers.allocate(4, 8, dtype=torch.float32, ordered=True)
    assert isinstance(a, torch.Tensor) and a.data_ptr() != b.data_ptr()
    with buffers.access(a), buffers.access(b):
        with pytest.raises(RuntimeError, match="already in use"), buffers.access(a):
            pytest.fail("Cannot borrow the same allocation twice")
    with buffers.access(a) as stream:
        assert stream is None
    buffers.close()


@pytest.mark.cpu_only
@pytest.mark.parametrize("overlap", [True, False])
def test_disabled_capture_leaves_eager_prefill_alone(overlap: bool) -> None:
    runner, _, resources, _, outputs = _make_decoder_runner(
        None, disable_overlap_scheduler=not overlap
    )
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [_make_request_stub(0)]
    with patch.object(torch.cuda, "Event", return_value=Mock()):
        result = runner.forward(ScheduledInputs(batch=batch), resource_manager=resources)
    assert result["logits"] is outputs["logits"]
    assert all(
        call.args[0]
        not in (
            ResourceManagerType.KV_CACHE_COMPRESSION_INPUTS,
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER,
        )
        for call in resources.get_resource_manager.call_args_list
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "role,subscribe,expected",
    [
        (None, False, False),
        (None, True, True),
        ("context", True, True),
        ("generation", True, False),
    ],
)
def test_executor_registers_only_local_prefill_subscribers(role, subscribe, expected):
    class Bound(Exception):
        pass

    attention = _attention()
    engine = _engine(attention)
    manager = KVCacheCompressionManager(config=SimpleNamespace())
    if subscribe:
        manager.query_window_spec = QueryWindowSpec((1,), 1)
    resources = {ResourceManagerType.KV_CACHE_MANAGER: object()}
    args = SimpleNamespace(
        extra_resource_managers={ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER: manager},
        env_overrides={"TRTLLM_DISAGG_ROLE": role} if role else {},
    )
    # Stop at resource ordering, before constructing a scheduler or a transceiver.
    mapping = SimpleNamespace(pp_size=1, enable_attention_dp=False)
    pipeline = ResourceManager({**resources, **args.extra_resource_managers})
    move = pipeline.resource_managers.move_to_end

    def stop_after_bind(kind, *, last):
        move(kind, last=last)
        if kind == ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER:
            raise Bound

    with (
        patch.object(_util, "set_low_latency_dispatch"),
        patch.object(manager, "bind_kv_cache_managers"),
        patch.object(QueryWindows, "bind", return_value=_windows(1)) as bind,
        patch.object(_util, "ResourceManager", return_value=pipeline),
        patch.object(pipeline.resource_managers, "move_to_end", side_effect=stop_after_bind),
        pytest.raises(Bound),
    ):
        _util.create_py_executor_resources(
            dist=None,
            resources=resources,
            mapping=mapping,
            llm_args=args,
            ctx_chunk_config=None,
            model_engine=engine,
            cache_transceiver_config=SimpleNamespace(backend="NIXL") if role else None,
            max_num_sequences=2,
        )
    assert bind.call_count == int(expected)
    assert (
        ResourceManagerType.KV_CACHE_COMPRESSION_INPUTS in pipeline.resource_managers
    ) == expected
    assert list(pipeline.resource_managers)[-1] == ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER
    assert (manager.query_windows is bind.return_value) == expected
    assert "preprocess_qkv" not in vars(attention)


@pytest.mark.cpu_only
def test_decode_graph_replay_does_not_request_queries() -> None:
    runner, graph, resources, _, _ = _make_decoder_runner(
        KeyType(batch_size=1, draft_len=0), disable_overlap_scheduler=False
    )
    batch = ScheduledRequests()
    batch.generation_requests = [_make_request_stub(1)]
    with patch.object(torch.cuda, "Event", return_value=Mock()):
        runner.forward(ScheduledInputs(batch=batch), resource_manager=resources)
    graph.replay.assert_called_once()
    assert all(
        call.args[0]
        not in (
            ResourceManagerType.KV_CACHE_COMPRESSION_INPUTS,
            ResourceManagerType.KV_CACHE_COMPRESSION_MANAGER,
        )
        for call in resources.get_resource_manager.call_args_list
    )


def test_decoder_packs_slots_in_forward_order_and_clears_the_plan() -> None:
    with input_preparer_and_kv_cache(max_batch_size=2) as (preparer, cache):
        attention = _attention()
        windows = QueryWindows.bind(QueryWindowSpec((1,), 1), _engine(attention), capacity=2)
        resources = ResourceManager(
            {
                ResourceManagerType.KV_CACHE_MANAGER: cache,
                ResourceManagerType.KV_CACHE_COMPRESSION_INPUTS: windows,
            }
        )
        batch = ScheduledRequests()
        first = _create_request_with_tokens([10, 11, 12], 7)
        second = _create_request_with_tokens([20], 8)
        first.py_seq_slot, second.py_seq_slot = 1, 0
        batch.context_requests_last_chunk = [first, second]
        windows.prepare_resources(batch)
        metadata = AttentionMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=cache)
        preparer.prepare_inputs(
            batch,
            cache,
            metadata,
            resource_manager=resources,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        )
        query = torch.arange(48, device="cuda", dtype=torch.float32).view(4, 12)
        with model_extra_attrs({"attention_metadata": lambda: metadata}):
            attention(torch.arange(4, device="cuda"), query, metadata)
        for request, index in ((first, 2), (second, 3)):
            with windows.query_window(request, 1) as rows:
                assert torch.equal(rows.flatten(), query[index, :6] + 10)
        # Overlap prepares the next batch before the previous consumer reads the window.
        windows.prepare_resources(ScheduledRequests())
        with windows.query_window(first, 1) as rows:
            assert torch.equal(rows.flatten(), query[2, :6] + 10)
        windows.shutdown()
        assert "preprocess_qkv" not in vars(attention)


def test_pitched_query_capture_dispatches_no_torch_ops() -> None:
    class NoTorchOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"Unexpected operator during query capture: {func}")

    attention = _attention()
    attention.sparse_attn_hooks = object()
    windows = QueryWindows.bind(
        QueryWindowSpec((1, 3), 3),
        _engine(attention),
        capacity=2,
    )
    assert set(windows.layers) == {1}
    request = _request(1, 4, 0, 4)
    windows.prepare_resources(SimpleNamespace(context_requests=[request]))
    metadata = _packed(request)
    positions = torch.arange(4, device="cuda")
    # K and V follow the six Q columns. A nonzero source offset checks row pitch.
    packed = torch.arange(48, device="cuda", dtype=torch.float32).reshape(4, 12)
    with model_extra_attrs({"attention_metadata": lambda: metadata}), NoTorchOps():
        windows._observe(attention, packed, positions, None)
        with windows.query_window(request, 1) as rows:
            assert rows.shape == (3, 2, 3)
    with windows.query_window(request, 1) as rows:
        assert torch.equal(rows.flatten(1), packed[1:, :6])
    with windows.query_window(request, 3) as rows:
        assert rows is None
    unpacked = packed[:, :6].view(4, 2, 3)
    with model_extra_attrs({"attention_metadata": lambda: metadata}), NoTorchOps():
        windows._observe(attention, unpacked, positions, None)
    with windows.query_window(request, 1) as rows:
        assert torch.equal(rows, unpacked[1:])
    windows.shutdown()


def test_query_slot_orders_cross_stream_consumption_and_reuse() -> None:
    windows = _windows(1, device="cuda")
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    copies = []
    for value in (1, 2):
        request = _request(0, 1, 0, 1)
        windows.prepare_resources(SimpleNamespace(context_requests=[request]))
        spans = windows._plan(_packed(request))
        with torch.cuda.stream(writer):
            query = torch.full((1, 4), float(value), device="cuda")
            windows._copy(3, query, spans)
        with torch.cuda.stream(reader), windows.query_window(request, 3) as rows:
            if value == 1:
                torch.cuda._sleep(1_000_000)
            copies.append(rows.clone())
        windows.free_resources(request)
    reader.synchronize()
    assert torch.all(copies[0] == 1)
    assert torch.all(copies[1] == 2)


@pytest.mark.cpu_only
@pytest.mark.parametrize("dp", [False, True], ids=["tp", "attention-dp"])
def test_local_capture_uses_packed_ids_and_ignores_foreign_requests(
    dp: bool, host_copies: Mock
) -> None:
    for rank in (0, 1):
        mapping = Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=dp)
        layer = _attention()
        engine = _engine(layer)
        engine.mapping = mapping
        # Use CPU storage for the real binding and capture logic.
        with patch(
            "tensorrt_llm._torch.kv_cache_compression.inputs.CompressionBuffers",
            return_value=CompressionBuffers(2, torch.device("cpu")),
        ):
            windows = QueryWindows.bind(QueryWindowSpec((1,), 1), engine, capacity=2)
        first, second = _request(0, 1, 0, 1), _request(1, 2, 0, 2)
        first.py_request_id = 10 * rank if dp else 0
        second.py_request_id = first.py_request_id + 1
        windows.prepare_resources(SimpleNamespace(context_requests=[first, second]))
        metadata = SimpleNamespace(
            num_contexts=2, request_ids=[-1, -2], prompt_lens=[2, 1], is_cuda_graph=False
        )
        x = torch.arange(36, dtype=torch.float32).reshape(3, 12) + rank * 100
        with model_extra_attrs({"attention_metadata": lambda: metadata}):
            layer(torch.arange(3), x, metadata)
            with windows.query_window(first, 1) as missing:
                assert missing is None
            metadata.request_ids = [second.py_request_id, first.py_request_id]
            layer(torch.arange(3), x, metadata)
        for request, row in ((first, 2), (second, 1)):
            with windows.query_window(request, 1) as q:
                assert torch.equal(q.flatten(), x[row, :6] + 10)
        windows.shutdown()
        assert "preprocess_qkv" not in vars(layer)
    assert host_copies.call_count == 4

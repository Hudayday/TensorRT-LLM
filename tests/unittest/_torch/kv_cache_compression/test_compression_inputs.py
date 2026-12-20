# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoder query capture and compression buffer lifetimes."""

from collections.abc import Iterator
from functools import partialmethod
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from _torch.pyexecutor.engine.runners.decoder.test_inputs import input_preparer_and_kv_cache
from _torch.pyexecutor.engine.runners.decoder.test_runner import _make_decoder_runner
from _torch.pyexecutor.engine_test_utils import _create_request_with_tokens, _make_request_stub
from torch.utils._python_dispatch import TorchDispatchMode

from tensorrt_llm._torch.attention.attention import Attention
from tensorrt_llm._torch.attention.backends.interface import AttentionInputType, AttentionMetadata
from tensorrt_llm._torch.kv_cache_compression.inputs import QueryWindows, QueryWindowSpec
from tensorrt_llm._torch.kv_cache_compression.query_sources import QuerySource
from tensorrt_llm._torch.pyexecutor import _util, device_copy
from tensorrt_llm._torch.pyexecutor.ced_replay import EncoderReplay
from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import KeyType
from tensorrt_llm._torch.pyexecutor.engine.runners.interface import ScheduledInputs
from tensorrt_llm._torch.pyexecutor.resource_manager import (
    KVCacheCompressionManager,
    ResourceManager,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType as Resource
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.utils import model_extra_attrs
from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend
from tensorrt_llm.mapping import Mapping

from .conftest import make_request

INPUTS = Resource.KV_CACHE_COMPRESSION_INPUTS
POLICY = Resource.KV_CACHE_COMPRESSION_MANAGER


def _request(slot, end, start, count):
    return make_request(
        slot,
        py_seq_slot=slot,
        py_prompt_len=end,
        prompt_len=end,
        context_current_position=start,
        context_chunk_size=count,
        is_first_context_chunk=True,
    )


def _windows(width=1, device="cpu"):
    sources = {
        1: QuerySource((2, 3, torch.float32), Mock()),
        3: QuerySource((1, 4, torch.float32), Mock()),
    }
    return QueryWindows(width, 2, sources, device)


def _bind_cpu(layer, width=1, engine=None):
    with patch.object(QueryWindows, "__init__", partialmethod(QueryWindows.__init__, device="cpu")):
        return QueryWindows.bind(QueryWindowSpec((1,), width), engine or _engine(layer), capacity=2)


def _packed(*requests):
    return SimpleNamespace(
        request_ids=[r.py_request_id for r in requests],
        prompt_lens=[r.context_chunk_size for r in requests],
        num_contexts=len(requests),
        is_cuda_graph=False,
    )


def _prepare(windows, *requests):
    windows.prepare_resources(SimpleNamespace(context_requests=requests))
    return _packed(*requests)


def _check(windows, req, expected, layer=1):
    with windows.query_window(req, layer) as rows:
        if expected is None:
            assert rows is None
        else:
            assert torch.equal(rows.flatten(1), expected)


def _forward(metadata):
    return model_extra_attrs({"attention_metadata": lambda: metadata})


@pytest.fixture
def host_copies() -> Iterator[Mock]:
    """Emulate the pitched DMA on CPU. CUDA cases use the real copy."""

    def copy(site, dst, src, stream, *, src_start, dst_start, count):
        assert site == device_copy.CopySite.KVCC_QUERY
        rows = dst.view(torch.uint8).numpy().reshape(len(dst), -1)
        source = src.view(torch.uint8).numpy().reshape(len(src), -1)
        rows[dst_start : dst_start + count] = source[src_start : src_start + count, : rows.shape[1]]
        return True

    with patch.object(device_copy, "copy_rows", side_effect=copy) as copies:
        yield copies


@pytest.mark.cpu_only
def test_cross_chunk_query_uses_packed_rows_and_only_query_columns(host_copies):
    windows = _windows(64)
    first, second, dummy = _request(0, 1000, 768, 192), _request(1, 2, 0, 2), _request(9, 1, 0, 1)
    dummy.is_dummy = True
    _prepare(windows, first, second, dummy)
    # The decoder reorders the requests and pads after one generation token.
    md = _packed(second, dummy, first)
    md.request_ids.append(7)
    md.prompt_lens.append(1)
    query = torch.arange(197 * 12, dtype=torch.float32).reshape(-1, 12)
    with _forward(md):
        windows.record(1, query)
        assert [call.kwargs["count"] for call in host_copies.call_args_list] == [2, 24]
        _check(windows, second, query[:2, :6])
        windows.record(1, query)
        _check(windows, first, None)  # Duplicate writes cannot fill a gap.
    first.is_first_context_chunk = False
    first.context_current_position, first.context_chunk_size = 960, 40
    tail = torch.arange(40 * 6, dtype=torch.float32).reshape(-1, 6)
    with _forward(_prepare(windows, first)):
        windows.record(1, tail)
    _check(windows, first, torch.cat([query[171:195, :6], tail]))
    _check(windows, first, None, layer=3)


@pytest.mark.cpu_only
def test_query_plan_follows_the_active_packed_context(host_copies):
    windows = _windows()
    a, b = _request(0, 1, 0, 1), _request(1, 2, 0, 2)
    first = torch.arange(18, dtype=torch.float32).reshape(3, 6)
    second = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with _forward(_prepare(windows, a, b)):
        windows.record(1, first)
        # Another forward can publish different metadata before the next layer.
        with _forward(_packed(_request(8, 1, 0, 1), b)):
            windows.record(3, second)
        _check(windows, a, None, 3)
    md = _packed(b, a)
    with _forward(md):
        windows.record(3, second[:-1])  # Incomplete producer output must not publish a window.
        _check(windows, b, None, 3)
        windows.record(3, second)
    _check(windows, a, first[:1])
    _check(windows, b, first[2:])
    _check(windows, a, second[2:], 3)
    _check(windows, b, second[1:2], 3)
    assert host_copies.call_count == 4


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_one_row_replay_and_cancellation_invalidate_old_plans():
    windows = _windows()
    manager = ResourceManager({INPUTS: windows})
    first, second = _request(0, 5, 4, 1), _request(0, 1, 0, 1)
    query = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    with _forward(_prepare(manager, first)):
        windows.record(3, query)
        windows.record(1, torch.zeros(1, 6))
        with windows.query_window(first, 3) as rows:
            address = rows.data_ptr()
            assert torch.equal(rows.flatten(1), query)
            with windows.query_window(first, 1) as other:
                assert other is not None
                with pytest.raises(RuntimeError, match="already in use"):
                    windows.record(3, query)
    first.prompt_len, first.context_current_position, first.context_chunk_size = 6, 0, 5
    with _forward(_prepare(manager, first)):
        windows.record(3, query)
        _check(windows, first, None, 3)
        manager.free_resources(first)
        windows.record(3, query)
    with _forward(_prepare(manager, second)):
        windows.record(3, query + 1)
    with pytest.raises(RuntimeError, match="does not belong"):
        _check(windows, first, None, 3)
    with windows.query_window(second, 3) as rows:
        assert rows.data_ptr() == address
        assert torch.equal(rows.flatten(1), query + 1)


@pytest.mark.cpu_only
@pytest.mark.usefixtures("host_copies")
def test_reused_prefix_contributes_only_computed_rows():
    windows = _windows(2)
    full, partial = _request(0, 10, 8, 2), _request(1, 10, 9, 1)
    md = _prepare(windows, partial, full)
    query = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    with _forward(md):
        windows.record(3, query)
    _check(windows, full, query[1:], 3)
    _check(windows, partial, None, 3)
    full.py_ced_replay = EncoderReplay(request_id=0, cache_identity=0, global_end=8, start=6)
    with (
        _forward(_prepare(windows, partial, full)),
        patch.object(windows, "_plan_copies", wraps=windows._plan_copies) as plan,
    ):
        windows.record(3, query)
        windows.record(1, torch.zeros(3, 6))
        plan.assert_called_once()
    _check(windows, full, None, 3)


@pytest.mark.cpu_only
def test_mismatched_dtype_skips_capture_but_invalid_rows_fail():
    windows, req = _windows(), _request(0, 1, 0, 1)
    md = _prepare(windows, req)
    for q in (
        torch.zeros(1, 4, dtype=torch.float16),
        torch.zeros(1, 3),
        torch.zeros(1, 2, 2),
        torch.zeros(1, 8)[:, ::2],
        torch.zeros(0, 4),
    ):
        with _forward(md):
            windows.record(3, q)
    _check(windows, req, None, 3)
    md = _prepare(windows, req)
    md.prompt_lens[0] = 2
    with _forward(md), pytest.raises(ValueError, match="packed"):
        windows.record(3, torch.zeros(1, 4))
    req.context_chunk_size = 2
    with _forward(md), pytest.raises(ValueError, match="outside"):
        windows.record(3, torch.zeros(1, 4))


def _attention():
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.layer_idx, layer.register_to_config = 1, True
    layer.mapping = layer.mapping_o = SimpleNamespace(has_cp_helix=lambda: False)
    layer.qkv_proj = torch.nn.Identity()
    layer.qkv_proj.dtype = torch.float32
    layer.attn_output_gate = layer.rope_fusion = layer.use_gqa_decode_fmha = False
    layer.num_heads, layer.head_dim, layer.q_size, layer.kv_size = 2, 3, 6, 3
    layer.rotary_emb = lambda positions, values: (values[0] + 10, values[1])
    layer.sparse_attn_hooks, layer.support_fused_qkv = None, False
    layer.forward_impl = lambda query, *args, **kwargs: query
    layer.o_proj = lambda output, **kwargs: output
    return layer


def _engine(model):
    args = SimpleNamespace(
        prefill_cuda_graph_backend=PrefillCudaGraphBackend.DISABLED, torch_compile_config=None
    )
    return SimpleNamespace(mapping=Mapping(), model=model, spec_config=None, llm_args=args)


@pytest.mark.cpu_only
def test_attention_observer_reads_only_materialized_queries(host_copies):
    layer, req = _attention(), _request(0, 3, 0, 3)
    x, pos = torch.arange(36, dtype=torch.float32).reshape(3, 12), torch.arange(3)
    baseline = layer(pos, x, _packed(req))
    windows = _bind_cpu(layer)
    md = _prepare(windows, req)
    with _forward(md):
        layer(None, x, md)
        with patch.object(md, "is_cuda_graph", True):
            layer(pos, x, md)
        host_copies.assert_not_called()
        assert torch.equal(layer(pos, x, md), baseline)
    _check(windows, req, x[-1:, :6] + 10)
    windows.shutdown()
    assert "preprocess_qkv" not in vars(layer)

    with patch.object(Attention, "preprocess_qkv") as preprocess:
        windows = _bind_cpu(layer)
        with _forward(_prepare(windows, req)):
            preprocess.return_value = (x, None, None, None, SimpleNamespace(fold=object()))
            layer(pos, x, md)
            host_copies.assert_called_once()
            preprocess.return_value = (x + 20, None, None, None, None)
            layer(pos, x, md)
        _check(windows, req, x[-1:, :6] + 20)
        windows.shutdown()


@pytest.mark.cpu_only
def test_missing_provider_and_ineligible_engine_have_no_storage():
    duplicate = torch.nn.ModuleList([_attention(), _attention()])
    fused, skipped, custom = _attention(), _attention(), _attention()
    fused.rope_fusion, skipped.skip_rope, custom.preprocess_qkv = True, True, Mock()
    engines = [_engine(m) for m in (torch.nn.Identity(), duplicate, fused, skipped, custom)]
    compiled, graph, speculative, cp = (_engine(_attention()) for _ in range(4))
    compiled.llm_args.torch_compile_config = object()
    graph.llm_args.prefill_cuda_graph_backend = PrefillCudaGraphBackend.PIECEWISE
    speculative.spec_config = object()
    cp.mapping = Mapping(world_size=2, cp_size=2)
    with patch.object(QueryWindows, "__init__", side_effect=AssertionError):
        for engine in [*engines, compiled, graph, speculative, cp]:
            assert QueryWindows.bind(QueryWindowSpec((1,), 1), engine, capacity=2) is None


@pytest.mark.cpu_only
@pytest.mark.parametrize("overlap, replay", [(True, False), (False, False), (True, True)])
def test_disabled_capture_does_not_touch_decoder_resources(overlap, replay):
    batch = ScheduledRequests()
    key = KeyType(batch_size=1, draft_len=0) if replay else None
    if replay:
        batch.generation_requests = [_make_request_stub(1)]
    else:
        batch.context_requests_last_chunk = [_make_request_stub(0)]
    runner, graph, resources, _, outputs = _make_decoder_runner(
        key, disable_overlap_scheduler=not overlap
    )
    with patch.object(torch.cuda, "Event", return_value=Mock()):
        result = runner.forward(ScheduledInputs(batch=batch), resource_manager=resources)
    assert result["logits"] is outputs["logits"]
    assert all(
        c.args[0] not in (INPUTS, POLICY) for c in resources.get_resource_manager.call_args_list
    )
    if replay:
        graph.replay.assert_called_once()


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
    layer = _attention()
    manager = KVCacheCompressionManager(config=SimpleNamespace())
    if subscribe:
        manager.query_window_spec = QueryWindowSpec((1,), 1)
    resources = {Resource.KV_CACHE_MANAGER: object(), POLICY: manager}
    args = SimpleNamespace(
        extra_resource_managers={}, env_overrides={"TRTLLM_DISAGG_ROLE": role} if role else {}
    )
    pipeline = ResourceManager(resources)
    move = pipeline.resource_managers.move_to_end

    def stop_after_bind(kind, *, last):
        move(kind, last=last)
        if kind == POLICY:
            raise StopIteration

    with (
        patch.object(_util, "set_low_latency_dispatch"),
        patch.object(manager, "bind_kv_cache_managers"),
        patch.object(QueryWindows, "bind", return_value=_windows()) as bind,
        patch.object(_util, "ResourceManager", return_value=pipeline),
        patch.object(pipeline.resource_managers, "move_to_end", side_effect=stop_after_bind),
        pytest.raises(StopIteration),
    ):
        _util.create_py_executor_resources(
            dist=None,
            resources=resources,
            mapping=Mapping(),
            llm_args=args,
            ctx_chunk_config=None,
            model_engine=_engine(layer),
            cache_transceiver_config=SimpleNamespace(backend="NIXL") if role else None,
            max_num_sequences=2,
        )
    assert bind.call_count == int(expected)
    assert (INPUTS in pipeline.resource_managers) == expected
    assert list(pipeline.resource_managers)[-1] == POLICY
    assert (manager.query_windows is bind.return_value) == expected
    assert "preprocess_qkv" not in vars(layer)


def test_decoder_packs_slots_in_forward_order_and_clears_the_plan():
    with input_preparer_and_kv_cache(max_batch_size=2) as (preparer, cache):
        layer = _attention()
        windows = QueryWindows.bind(QueryWindowSpec((1,), 1), _engine(layer), capacity=2)
        resources = ResourceManager({Resource.KV_CACHE_MANAGER: cache, INPUTS: windows})
        batch = ScheduledRequests()
        first = _create_request_with_tokens([10, 11, 12], 7)
        second = _create_request_with_tokens([20], 8)
        first.py_seq_slot, second.py_seq_slot = 1, 0
        batch.context_requests_last_chunk = [first, second]
        windows.prepare_resources(batch)
        md = AttentionMetadata(max_num_requests=2, max_num_tokens=8, kv_cache_manager=cache)
        preparer.prepare_inputs(
            batch,
            cache,
            md,
            resource_manager=resources,
            enable_spec_decode=False,
            runtime_draft_len=0,
            is_dummy=False,
        )
        query = torch.arange(48, device="cuda", dtype=torch.float32).view(4, 12)
        with _forward(md):
            layer(torch.arange(4, device="cuda"), query, md)
        _check(windows, second, query[3:4, :6] + 10)
        # Overlap can prepare the next batch before consuming this one.
        windows.prepare_resources(ScheduledRequests())
        _check(windows, first, query[2:3, :6] + 10)
        windows.shutdown()
        assert "preprocess_qkv" not in vars(layer)


def test_pitched_query_capture_dispatches_no_torch_ops():
    class NoTorchOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            pytest.fail(f"Unexpected operator during query capture: {func}")

    layer = _attention()
    layer.sparse_attn_hooks = object()
    windows = QueryWindows.bind(QueryWindowSpec((1, 3), 3), _engine(layer), capacity=2)
    assert set(windows._storage) == {(1, torch.float32)}
    req = _request(1, 4, 0, 4)
    packed = torch.arange(48, device="cuda", dtype=torch.float32).reshape(4, 12)
    for query in (packed, (packed + 1)[:, :6].view(4, 2, 3), packed[:, :6].contiguous()):
        with NoTorchOps():
            with _forward(_prepare(windows, req)):
                windows.record(1, query)
                with windows.query_window(req, 1) as rows:
                    assert rows.shape == (3, 2, 3)
        _check(windows, req, query.flatten(1)[1:, :6])
    _check(windows, req, None, 3)
    short = _request(1, 1, 0, 1)
    with NoTorchOps():
        with _forward(_prepare(windows, short)):
            _check(windows, short, None)
            windows.record(1, packed)
    _check(windows, short, packed[:1, :6])
    windows.shutdown()


def test_query_slot_orders_cross_stream_consumption_and_reuse():
    windows = _windows(device="cuda")
    writer, reader = torch.cuda.Stream(), torch.cuda.Stream()
    copies = []
    for value in (1, 2):
        req = _request(0, 1, 0, 1)
        with torch.cuda.stream(writer), _forward(_prepare(windows, req)):
            windows.record(3, torch.full((1, 4), float(value), device="cuda"))
        with torch.cuda.stream(reader), windows.query_window(req, 3) as rows:
            if value == 1:
                torch.cuda._sleep(1_000_000)
            copies.append(rows.clone())
        windows.free_resources(req)
    reader.synchronize()
    assert torch.all(copies[0] == 1) and torch.all(copies[1] == 2)
    windows.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("dp", [False, True], ids=["tp", "attention-dp"])
def test_local_capture_uses_packed_ids_and_ignores_foreign_requests(dp, host_copies):
    for rank in (0, 1):
        layer = _attention()
        engine = _engine(layer)
        engine.mapping = Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=dp)
        windows = _bind_cpu(layer, engine=engine)
        first, second = _request(0, 1, 0, 1), _request(1, 2, 0, 2)
        first.py_request_id = 10 * rank if dp else 0
        second.py_request_id = first.py_request_id + 1
        _prepare(windows, first, second)
        md = _packed(second, first)
        x = torch.arange(36, dtype=torch.float32).reshape(3, 12) + rank * 100
        with _forward(md):
            with patch.object(md, "request_ids", [-1, -2]):
                layer(torch.arange(3), x, md)
            _check(windows, first, None)
            layer(torch.arange(3), x, md)
        _check(windows, first, x[2:3, :6] + 10)
        _check(windows, second, x[1:2, :6] + 10)
        windows.shutdown()
        assert "preprocess_qkv" not in vars(layer)
    assert host_copies.call_count == 4


@pytest.mark.cpu_only
def test_producer_declares_a_source_and_detaches_on_shutdown(host_copies):
    class Decoder(torch.nn.Module):
        layer_idx = 1

        def compression_query_source(self):
            def subscribe(stack, record):
                handle = self.register_forward_hook(lambda layer, args, q: record(q))
                stack.callback(handle.remove)

            return QuerySource((1, 4, torch.float32), subscribe)

        def forward(self, q):
            return q

    layer, req = Decoder(), _request(0, 2, 0, 2)
    # The declared producer owns layer 1, including when it declines capture.
    layer.attention = _attention()
    with patch.object(layer, "compression_query_source", return_value=None):
        assert _bind_cpu(layer) is None
    assert _bind_cpu(torch.nn.ModuleList([layer, Decoder()])) is None
    windows = _bind_cpu(layer)
    assert "preprocess_qkv" not in vars(layer.attention)
    q = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    with _forward(_prepare(windows, req)):
        assert layer(q) is q
        _check(windows, req, q[-1:])
        windows.shutdown()
        assert layer(q) is q
    assert not layer._forward_hooks
    host_copies.assert_called_once()


@pytest.mark.cpu_only
@pytest.mark.parametrize("mode", ["external", "append", "fused", "identity"])
def test_mla_observes_only_positioned_context_before_absorption(mode, host_copies):
    from tensorrt_llm._torch.attention.mla import MLA
    from tensorrt_llm._torch.modules.kimi_k3_mla.kimi_k3_mla_attention import KimiK3MLAAttention

    cls = KimiK3MLAAttention if mode == "identity" else MLA
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.layer_idx, layer.num_heads_tp, layer.qk_head_dim = 1, 2, 3
    layer.dtype, layer.apply_rotary_emb = torch.float32, mode == "external"
    req, q = _request(0, 2, 0, 2), torch.arange(12, dtype=torch.float32).reshape(2, 6)
    with patch.object(cls, "forward_absorption_context", return_value=None) as native:
        windows = _bind_cpu(layer)
        md = _prepare(windows, req)
        with _forward(md):
            layer.forward_absorption_context(q, q, q, md, q, q_rope_applied=mode == "append")
        native.assert_called_once_with(q, q, q, md, q, q_rope_applied=mode == "append")
        _check(windows, req, None if mode == "fused" else q[-1:])
        assert host_copies.call_count == int(mode != "fused")
        windows.shutdown()
        assert "forward_absorption_context" not in vars(layer)


@pytest.mark.cpu_only
def test_nope_sparse_attention_never_records_index_or_generation_queries(host_copies):
    class Sparse(torch.nn.Module):
        layer_idx, num_heads, qk_head_dim, qk_rope_head_dim = 1, 2, 3, 0
        q_b_proj = SimpleNamespace(dtype=torch.float32)

        def _select_and_attend_paged(
            self, q_resid, query, index_weights, visible, metadata, input_type
        ):
            return query

    layer, req = Sparse(), _request(0, 2, 0, 2)
    windows = _bind_cpu(layer)
    q = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    with _forward(_prepare(windows, req)):
        for phase in [AttentionInputType.generation_only, AttentionInputType.context_only]:
            assert layer._select_and_attend_paged(-q, q, -q, None, None, phase) is q
    host_copies.assert_called_once()
    _check(windows, req, q[-1:].flatten(1))
    windows.shutdown()


class _CSA2(torch.nn.Module):
    layer = SimpleNamespace(layer_idx=1)
    num_heads_tp, qk_head_dim, dtype = 1, 4, torch.bfloat16

    def _rope_query(self, q, positions):
        return q + 1, False

    def _project_prefill_query_and_swa(self, q, **kwargs):
        return -q, q, -q


@pytest.mark.cpu_only
def test_existing_query_subscription_is_never_replaced():
    layer = _CSA2()
    windows = _bind_cpu(layer)
    assert windows is not None
    try:
        with patch.object(QueryWindows, "__init__", side_effect=AssertionError):
            assert QueryWindows.bind(QueryWindowSpec((1,), 1), _engine(layer), capacity=2) is None
    finally:
        windows.shutdown()


@pytest.mark.cpu_only
@pytest.mark.parametrize("path", ["rope", "fused", "fp8"])
def test_csa2_ignores_latent_unrotated_and_unwritten_rows(path, host_copies):
    layer, req = _CSA2(), _request(0, 2, 0, 2)
    windows = _bind_cpu(layer)
    q = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    fp8 = q.to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, req)):
        layer._project_prefill_query_and_swa(q)
        host_copies.assert_not_called()
        if path == "rope":
            expected, _ = layer._rope_query(q, torch.arange(2))
        else:
            layer._project_prefill_query_and_swa(
                -q, positions=torch.arange(2), quant_q=fp8, fp8_only=path == "fp8"
            )
            expected = fp8 if path == "fp8" else -q
    with windows.query_window(req, 1) as rows:
        assert rows.dtype == expected.dtype
        assert torch.equal(rows.flatten(1).float(), expected[-1:].float())
    windows.shutdown()


@pytest.mark.cpu_only
def test_v4_requires_full_rotated_fp8_and_preserves_native_output(host_copies):
    class V4(torch.nn.Module):
        layer_idx, num_heads_tp, qk_head_dim, dtype = 1, 1, 4, torch.bfloat16
        _quant_scale_qkv = 1
        _fused_q_rope_applied = _fused_kv_norm_active = apply_rotary_emb = False

        def forward_absorption_context(self):
            pytest.fail("V4 has its own context path")

        def _attn_forward_gen(self, attn_backend, q, **kwargs):
            return q

    layer, req = V4(), _request(1, 2, 0, 2)
    windows = _bind_cpu(layer)
    placeholder = torch.zeros(2, 4, dtype=torch.bfloat16)
    fp8 = torch.arange(8).reshape(2, 1, 4).to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, req)):

        def run(phase):
            return layer._attn_forward_gen(
                None, placeholder, attention_input_type=phase, quant_q_buffer=fp8
            )

        run(AttentionInputType.context_only)
        layer._fused_kv_norm_active = True
        run(AttentionInputType.generation_only)
        host_copies.assert_not_called()
        assert run(AttentionInputType.context_only) is placeholder
        with windows.query_window(req, 1) as rows:
            assert torch.equal(rows.float(), fp8[-1:].float())
    windows.shutdown()


@pytest.mark.cpu_only
def test_mixed_query_formats_do_not_silently_form_a_complete_window(host_copies):
    layer, req = _CSA2(), _request(0, 2, 0, 1)
    windows = _bind_cpu(layer, width=2)
    q = torch.ones(1, 4, dtype=torch.bfloat16)
    with _forward(_prepare(windows, req)):
        layer._rope_query(q, torch.arange(1))
    req.context_current_position, req.is_first_context_chunk = 1, False
    with _forward(_prepare(windows, req)):
        layer._project_prefill_query_and_swa(
            q, positions=torch.arange(1), fp8_only=True, quant_q=q.to(torch.float8_e4m3fn)
        )
    host_copies.assert_called_once()
    _check(windows, req, None)
    windows.shutdown()


@pytest.mark.cpu_only
def test_dense_cached_mla_observes_the_in_place_append(host_copies):
    class Backend:
        def mla_rope_append_paged_kv_assign_q(self, q, *args):
            q.add_(3)

    class Dense(torch.nn.Module):
        layer_idx, num_heads_tp, qk_head_dim, dtype = 1, 1, 4, torch.float32

        def forward_absorption_context(self, q):
            return q

    layer, req = Dense(), _request(0, 2, 0, 2)
    layer.mha = Backend()
    windows = _bind_cpu(layer)
    q = torch.zeros(2, 4)
    with _forward(_prepare(windows, req)):
        layer.mha.mla_rope_append_paged_kv_assign_q(q, None, None)
    _check(windows, req, torch.full((1, 4), 3.0))
    windows.shutdown()
    assert "mla_rope_append_paged_kv_assign_q" not in vars(layer.mha)


def test_shared_context_copies_unit_fp8_into_its_own_slot():
    class Shared(torch.nn.Module):
        layer, hl, hd = 1, 2, 4

        def _shared_context(self, ctx, q, *args):
            return q

    layer = Shared()
    windows = QueryWindows.bind(QueryWindowSpec((1,), 2), _engine(layer), capacity=2)
    first, second = _request(0, 3, 0, 3), _request(1, 1, 0, 1)
    q = torch.arange(32, device="cuda").reshape(4, 2, 4).to(torch.float8_e4m3fn)
    with _forward(_prepare(windows, first, second)):
        assert layer._shared_context(None, q) is q
    for req, expected in [(first, q[1:3]), (second, q[3:])]:
        with windows.query_window(req, 1) as rows:
            assert rows.dtype == q.dtype
            assert torch.equal(rows.float(), expected.float())
    windows.shutdown()


@pytest.mark.cpu_only
def test_pipeline_capture_only_binds_local_layers(host_copies):
    """Layer 1 belongs to the second PP rank. Its Q does not cross a stage boundary."""
    for rank in (0, 1):
        layer = _attention()
        layer.layer_idx = rank
        engine = _engine(layer)
        engine.mapping = Mapping(world_size=2, rank=rank, tp_size=1, pp_size=2)
        windows = _bind_cpu(layer, engine=engine)
        if rank == 0:
            assert windows is None
            assert "preprocess_qkv" not in vars(layer)
            continue
        request = _request(0, 2, 0, 2)
        x = torch.arange(24, dtype=torch.float32).reshape(2, 12)
        md = _prepare(windows, request)
        with _forward(md):
            layer(torch.arange(2), x, md)
        _check(windows, request, x[-1:, :6] + 10)
        windows.shutdown()
    host_copies.assert_called_once()

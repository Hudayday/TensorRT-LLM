# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the main query after normalization and positional encoding, before MLA absorption."""

from collections.abc import Callable
from contextlib import ExitStack
from functools import partial, wraps
from typing import NamedTuple

import torch

from ..attention.backends.interface import AttentionInputType


class QuerySource(NamedTuple):
    """A producer declares (local heads, head dimension, dtype) and how to subscribe to Q."""

    geometry: tuple[int, int, torch.dtype]
    subscribe: Callable[[ExitStack, Callable[[torch.Tensor], None]], None]
    unit_fp8: bool = False


def query_sources(model: torch.nn.Module, layers: tuple[int, ...]) -> dict[int, QuerySource]:
    """Resolve each requested layer once. A producer can explicitly decline by returning None."""
    candidates = {i: [] for i in layers}
    for module in model.modules():
        index = getattr(module, "layer_idx", None)
        if index is None:
            layer = getattr(module, "layer", None)
            index = layer if isinstance(layer, int) else getattr(layer, "layer_idx", None)
        if isinstance(index, int) and index in candidates:
            candidates[index].append(module)

    sources = {}
    for index, modules in candidates.items():
        # A producer may wrap native attention or own a plain Python prefill target.
        owners = [
            declare
            for m in modules
            if (declare := getattr(m, "compression_query_source", None)) is not None
        ]
        if owners:
            if len(owners) == 1 and (source := owners[0]()) is not None:
                sources[index] = source
            continue
        matches = [source for m in modules if (source := _native_source(m)) is not None]
        if len(matches) == 1:
            sources[index] = matches[0]
    return sources


def _observe(owner, name, select, stack, record, *, before=False):
    """Intercept one method only while the instance has a subscriber."""
    original = getattr(owner, name, None)
    if not callable(original) or name in vars(owner):
        return

    @wraps(original)
    def observed(*args, **kwargs):
        result = None if before else original(*args, **kwargs)
        query = select(result, *args, **kwargs)
        if query is not None:
            record(query)
        return original(*args, **kwargs) if before else result

    def restore():
        if vars(owner).get(name) is observed:
            delattr(owner, name)

    setattr(owner, name, observed)
    stack.callback(restore)


def _preprocessed(result, qkv, position_ids, *args, **kwargs):
    # A deferred prologue leaves the raw projection in the Q position.
    if position_ids is not None and getattr(result[-1], "fold", None) is None:
        return result[0]


def _paged(_, q_resid, query, index_weights, visible, metadata, input_type, *args, **kwargs):
    if input_type == AttentionInputType.context_only:
        return query


def _v4(layer, _, attn_backend, q, *args, attention_input_type=None, quant_q_buffer=None, **kwargs):
    if attention_input_type != AttentionInputType.context_only:
        return None
    # The split FP8 prologue leaves q and the FP8 RoPE columns unwritten.
    if quant_q_buffer is not None:
        if layer._fused_kv_norm_active or layer._fused_q_rope_applied:
            return quant_q_buffer
    elif layer.apply_rotary_emb:
        return q


def _shared_context(_, ctx, q, *args, **kwargs):
    return q


def _first(result, *args, **kwargs):
    return result[0]


def _subscribe_csa2(layer, stack, record):
    def projected(result, *args, positions=None, fp8_only=False, quant_q=None, **kwargs):
        if positions is not None:
            return quant_q if fp8_only else result[1]

    _observe(layer, "_rope_query", _first, stack, record)
    _observe(layer, "_project_prefill_query_and_swa", projected, stack, record)


def _subscribe_mla(layer, stack, record):
    # Kimi uses identity RoPE tables even with nonzero RoPE dimensions.
    identity = any(cls.__name__ in ("KimiK3MLAAttention", "K31MLA") for cls in type(layer).__mro__)
    external = identity or getattr(layer, "apply_rotary_emb", False)

    def context(_, q, *args, q_rope_applied=False, **kwargs):
        if external or q_rope_applied:
            return q

    def appended(_, q, *args, **kwargs):
        return q

    _observe(layer, "forward_absorption_context", context, stack, record, before=True)
    if external:
        _observe(layer, "forward_context", context, stack, record, before=True)
    else:
        # Dense cached prefill applies RoPE to Q in place during the context append.
        mha = getattr(layer, "mha", None)
        for name in ("mla_rope_append_paged_kv_assign_q", "append_fp4_mla_context_cache"):
            _observe(mha, name, appended, stack, record)


def _native_source(layer) -> QuerySource | None:
    """Use existing outputs without changing model code or importing Modeling V2 targets."""
    from ..attention.attention import Attention

    if isinstance(layer, Attention):
        if (
            not layer.register_to_config
            or layer.rope_fusion
            or layer.rotary_emb is None
            or getattr(layer, "skip_rope", False)
            or "preprocess_qkv" in vars(layer)
        ):
            return None
        geometry = (layer.num_heads, layer.head_dim, layer.qkv_proj.dtype)
        return QuerySource(geometry, partial(_observe, layer, "preprocess_qkv", _preprocessed))

    if hasattr(layer, "_shared_context") and hasattr(layer, "hl") and hasattr(layer, "hd"):
        # CSA2 shared-context targets expose local Q before staging, including unit-scale E4M3.
        geometry = (layer.hl, layer.hd, torch.bfloat16)
        subscribe = partial(_observe, layer, "_shared_context", _shared_context, before=True)
        return QuerySource(geometry, subscribe, unit_fp8=True)
    if not hasattr(layer, "qk_head_dim"):
        return None
    if getattr(layer, "qk_rope_head_dim", None) == 0 and hasattr(layer, "_select_and_attend_paged"):
        geometry = (layer.num_heads, layer.qk_head_dim, layer.q_b_proj.dtype)
        return QuerySource(
            geometry, partial(_observe, layer, "_select_and_attend_paged", _paged, before=True)
        )

    if not hasattr(layer, "num_heads_tp") or not hasattr(layer, "dtype"):
        return None
    geometry = (layer.num_heads_tp, layer.qk_head_dim, layer.dtype)
    if hasattr(layer, "_rope_query") and hasattr(layer, "_project_prefill_query_and_swa"):
        return QuerySource(geometry, partial(_subscribe_csa2, layer), unit_fp8=True)
    if type(layer).__name__ == "K3MLAAttention" and hasattr(layer, "_project_q_by_phase"):
        return QuerySource(geometry, partial(_observe, layer, "_project_q_by_phase", _first))
    if hasattr(layer, "_quant_scale_qkv") and hasattr(layer, "_attn_forward_gen"):
        subscribe = partial(_observe, layer, "_attn_forward_gen", partial(_v4, layer), before=True)
        return QuerySource(geometry, subscribe, unit_fp8=True)
    if hasattr(layer, "forward_absorption_context"):
        return QuerySource(geometry, partial(_subscribe_mla, layer))
    return None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The decode attention of a graphed AFD layer inside its CUDA graph.

A graphed layer (AFD_ATTN_GRAPH) replays its pre- and post-attention pieces
from graphs and runs the attention op eagerly in between: the metadata lookup,
the KV connector's layer hooks, the KV cache write and the FlashAttention call
with their argument handling, all host work on the Attention thread. With
AFD_ATTN_GRAPH_FULL=1, a stage whose micro-batch is decode only (one query
token per request) replays pre-attention, KV cache write, FlashAttention and
post-attention from one graph per (layer, micro-batch slot, padded rows). The
replay copies the micro-batch's sequence lengths, block table rows and slots
into static buffers the graph reads; padding rows get slot -1, which the KV
cache write skips, and their results are dropped. Any other stage (prefill
rows, cascade attention, another backend) runs as before.

FlashAttention 2 picks its KV split count from the batch when called eagerly
(``num_splits`` 0); a graph keeps the count it was recorded with, so the graph
runs one split. AFD_ATTN_FORCE_SPLITS=1 (a test switch) makes the eager
attention run one split too, so that both paths compute the same.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any

import torch

from afd_plugin.model_executor.models.segment_graphs import SegmentGraphs

ATTN_GRAPH_FULL = os.environ.get("AFD_ATTN_GRAPH_FULL", "0") == "1"
ATTN_FORCE_SPLITS = os.environ.get("AFD_ATTN_FORCE_SPLITS", "0") == "1"
# KV splits of the graphed FlashAttention call.
GRAPH_SPLITS = 1
# Index of the slots among the graph inputs (hidden states, residual,
# positions, sequence lengths, block table, slots).
SLOT_INPUT = 5


def _flash_attention_types() -> tuple[type, type] | None:
    try:
        from vllm.v1.attention.backends.flash_attn import (
            FlashAttentionImpl,
            FlashAttentionMetadata,
        )
    except ImportError:
        return None
    return FlashAttentionImpl, FlashAttentionMetadata


def decode_graph_inputs(
    attn_metadata: Any,
    slot_mapping: torch.Tensor | None,
    rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """(sequence lengths, block table rows, slots) of a decode-only
    micro-batch of ``rows`` tokens under FlashAttention metadata, or None
    when the stage cannot run from the graph."""
    types = _flash_attention_types()
    if types is None or not isinstance(attn_metadata, types[1]):
        return None
    if slot_mapping is None or attn_metadata.max_query_len != 1:
        return None
    if getattr(attn_metadata, "use_cascade", False):
        return None
    if attn_metadata.causal is not True:
        return None
    # vLLM's builder sets (-1, -1) for attention without a window.
    window = getattr(attn_metadata, "sliding_window", None)
    if window is not None and tuple(window) != (-1, -1):
        return None
    for name in (
        "mm_prefix_range_tensor",
        "rswa_prefix_lens",
        "dcp_context_kv_lens",
    ):
        if getattr(attn_metadata, name, None) is not None:
            return None
    # One query token per request: as many requests as tokens.
    if attn_metadata.num_actual_tokens != rows:
        return None
    if attn_metadata.seq_lens.shape[0] != rows:
        return None
    if slot_mapping.shape[0] < rows or attn_metadata.block_table.shape[0] < rows:
        return None
    return attn_metadata.seq_lens, attn_metadata.block_table[:rows], slot_mapping[:rows]


def force_one_split(attn_layer: Any) -> None:
    """AFD_ATTN_FORCE_SPLITS: the eager FlashAttention call of this step's
    micro-batch runs one KV split, as the graph does (no attention layer, as
    on the FFN role: nothing)."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    if attn_layer is None:
        return
    attn_metadata = get_attention_context(attn_layer.layer_name)[0]
    if hasattr(attn_metadata, "max_num_splits"):
        attn_metadata.max_num_splits = GRAPH_SPLITS


def kv_layer_connector(attn_metadata: Any) -> Any:
    """The v1 KV connector whose layer hooks the eager attention op calls
    (``maybe_transfer_kv_layer``), or None."""
    from vllm.distributed.kv_transfer import (
        get_kv_transfer_group,
        has_kv_transfer_group,
        is_v1_kv_transfer_group,
    )

    if attn_metadata is None or not has_kv_transfer_group():
        return None
    if not is_v1_kv_transfer_group():
        return None
    connector = get_kv_transfer_group()
    return connector if connector.has_connector_metadata() else None


class FullAttentionGraphs:
    """The graphs of AFD_ATTN_GRAPH_FULL, shared by the graphed layers."""

    def __init__(self, capture_stream: torch.cuda.Stream, max_seq_len: int) -> None:
        self.graphs = SegmentGraphs("attention_full", capture_stream, log_captures=True)
        # Passed as FlashAttention's max_seqlen_k: with the sequence lengths
        # in a tensor and one split, only a bound.
        self.max_seq_len = max_seq_len
        self._supported: dict[str, bool] = {}
        self._block_table_width: int | None = None
        self._query_start: dict[tuple[torch.device, int], torch.Tensor] = {}

    def supported(self, attn_layer: Any) -> bool:
        """FlashAttention 2 decoder attention with nothing the graph leaves
        out (decided at the layer's first stage, once its backend is set)."""
        name = attn_layer.layer_name
        known = self._supported.get(name)
        if known is None:
            known = self._supported[name] = _supported(attn_layer)
        return known

    def inputs(
        self,
        attn_metadata: Any,
        slot_mapping: torch.Tensor | None,
        rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """``decode_graph_inputs``, also None for a block table of another
        width than the static buffers'."""
        inputs = decode_graph_inputs(attn_metadata, slot_mapping, rows)
        if inputs is None:
            return None
        width = int(inputs[1].shape[1])
        if self._block_table_width is None:
            self._block_table_width = width
        elif width != self._block_table_width:
            return None
        return inputs

    def attention(
        self,
        attn_layer: Any,
        kv_cache: torch.Tensor,
        attn_metadata: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> torch.Tensor:
        """The attention op of ``Attention.forward`` (KV cache write, then
        FlashAttention) on the graph's static metadata, one KV split."""
        rows = int(q.shape[0])
        num_heads = attn_layer.num_heads
        head_size_v = attn_layer.head_size_v
        query = q.view(-1, num_heads, attn_layer.head_size)
        key = k.view(-1, attn_layer.num_kv_heads, attn_layer.head_size)
        value = v.view(-1, attn_layer.num_kv_heads, head_size_v)
        impl = attn_layer.impl
        impl.do_kv_cache_update(attn_layer, key, value, kv_cache, slot_mapping)
        changes = {
            "num_actual_tokens": rows,
            "query_start_loc": self._query_start_loc(rows, q.device),
            "seq_lens": seq_lens,
            "block_table": block_table,
            "slot_mapping": slot_mapping,
            "max_seq_len": self.max_seq_len,
            "max_num_splits": GRAPH_SPLITS,
            "scheduler_metadata": None,
        }
        fields = {f.name for f in dataclasses.fields(attn_metadata)}
        metadata = dataclasses.replace(
            attn_metadata, **{n: x for n, x in changes.items() if n in fields}
        )
        output = torch.empty(
            (rows, num_heads * head_size_v), dtype=q.dtype, device=q.device
        )
        impl.forward(
            attn_layer,
            query,
            key,
            value,
            kv_cache,
            metadata,
            output=output.view(-1, num_heads, head_size_v),
        )
        return output

    def _query_start_loc(self, rows: int, device: torch.device) -> torch.Tensor:
        key = (device, rows)
        loc = self._query_start.get(key)
        if loc is None:
            loc = self._query_start[key] = torch.arange(
                rows + 1, dtype=torch.int32, device=device
            )
        return loc


def _supported(attn_layer: Any) -> bool:
    types = _flash_attention_types()
    if types is None:
        return False
    impl = getattr(attn_layer, "impl", None)
    if not isinstance(impl, types[0]):
        return False
    return (
        getattr(impl, "vllm_flash_attn_version", None) == 2
        and getattr(impl, "dcp_world_size", 1) == 1
        and str(getattr(impl, "attn_type", "decoder")).lower().endswith("decoder")
        and getattr(impl, "alibi_slopes", None) is None
        and getattr(impl, "sinks", None) is None
        and tuple(getattr(impl, "sliding_window", (-1, -1)) or (-1, -1)) == (-1, -1)
        and getattr(impl, "kv_cache_dtype", "auto") == "auto"
        and getattr(attn_layer, "kv_sharing_target_layer_name", None) is None
        and not getattr(attn_layer, "calculate_kv_scales", False)
        and getattr(attn_layer, "query_quant", None) is None
    )

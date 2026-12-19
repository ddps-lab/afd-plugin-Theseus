# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_ATTN_GRAPH_GATHER=1: an Attention stage's returned partial sums
gathered, added to the delta states and summed per token by one CUDA graph
replay.

Eagerly (``NixlRoutedAFDConnector.recv_ffn_output``) the rows of every FFN
rank are copied from its region of the pinned receive buffer, decoded when the
combine is compressed, added to the delta states (delta dispatch) and summed
per token: about eight launches from Python per stage. Here the shapes are
fixed per stage: each FFN rank's region is read for ``t_pad`` rows (the
stage's tokens rounded up to ``GRAPH_ROW_STEP``, at most ``max_tokens``), and
its row ``j`` counts only when ``j`` is below the rank's row count. Before the
replay the host writes the row counts and the token count into a pinned
buffer of the slot, which the graph copies first, and copies the plan's
permutation into a static buffer.

A row that does not count adds -0.0 to row 0: x + (-0.0) is x for every x
(+0.0 and -0.0 included), and ``torch.where`` keeps the stale values of those
rows (NaN too) out. So the outputs and the delta states are bit for bit those
of the eager path when a token gets at most two partial sums (two FFN ranks);
with more, the eager sum is in the order of the atomics already.

The host may write a slot's counts again only once the replay has read them:
it does so at the slot's next combine, after the wait for that layer's plan,
and that plan's kernel follows this replay's output on the GPU.

Graphs are recorded per (slot, padded rows, combine format, delta states), not
per layer, on a side stream into one memory pool per slot. A capture runs no
kernel, so it leaves the delta states alone: the first time a (slot, padded
rows) shows up, the graphs of every combine format the levels can return are
recorded at once, and a later switch of format finds its graph ready (the step
the switch is meant to shorten does not pay for a capture). Before a capture
only the decode kernel runs, on zeros (to compile it); the replay right after
the captures handles the stage. All the graphs of a slot write the head of
one output buffer of ``max_tokens`` rows: a slot's output is read (added to
the shared experts' output) before its next replay.
Unset, or on CPU tensors, or for an empty stage, nothing here runs.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence

import torch
from vllm.logger import init_logger

from afd_plugin.delta_dispatch import decode_combine
from afd_plugin.model_executor.models.segment_graphs import (
    GRAPH_MIN_FREE_BYTES,
    GRAPH_ROW_STEP,
)

logger = init_logger(f"vllm.{__name__}")

ATTN_GRAPH_GATHER = os.environ.get("AFD_ATTN_GRAPH_GATHER", "0") == "1"


def combine_padded(
    rows: torch.Tensor,
    meta: torch.Tensor,
    perm: torch.Tensor,
    out: torch.Tensor,
    *,
    num_ffn: int,
    decode: Callable[[torch.Tensor], torch.Tensor] | None = None,
    back_dtype: torch.dtype | None = None,
    state: torch.Tensor | None = None,
    scale: float = 1.0,
) -> None:
    """Sum the returned rows of one stage into ``out`` (``[t_pad, hidden]``),
    as ``recv_ffn_output`` does eagerly, with fixed shapes.

    ``rows``: per FFN rank ``t_pad`` rows of its region, rank-major: the
    partial sums in the model dtype (``[num_ffn * t_pad, hidden]``), or with
    ``decode`` the compressed bytes (uint8 flat) that ``decode`` turns into
    fp32 ``[num_ffn * t_pad, hidden]``, then cast to ``back_dtype``.
    ``meta``: int64, the row count of every FFN rank, then the stage's tokens.
    ``perm``: the plan's permutation (token of every packed row, rank-major)
    at its head. ``state``: the delta states, row ``rank * tokens + token``,
    each counted row's fp32 partial sum added times ``scale``.
    """
    t_pad = out.shape[0]
    counts, tokens = meta[:num_ffn], meta[num_ffn]
    j = torch.arange(t_pad, device=meta.device)
    valid = j.unsqueeze(0) < counts.unsqueeze(1)
    start = torch.cumsum(counts, 0) - counts
    src = torch.where(valid, start.unsqueeze(1) + j.unsqueeze(0), 0)
    token = torch.where(valid, perm[src.view(-1)].view(num_ffn, t_pad), 0)
    mask = valid.view(-1, 1)
    if decode is not None:
        # The states take the rebuilt fp32 rows, the sum their model dtype.
        partials = torch.where(mask, decode(rows), -0.0)
        summed = partials.to(back_dtype or out.dtype).float()
    else:
        partials = summed = torch.where(mask, rows.float(), -0.0)
    if state is not None:
        # A masked row adds scale * (-0.0) to row 0: -0.0 (no change) only
        # for scale > 0 (the routed scaling factor).
        assert scale > 0, f"delta state scale {scale} must be positive"
        rank = torch.arange(num_ffn, device=meta.device).unsqueeze(1)
        state_rows = torch.where(valid, rank * tokens + token, 0)
        state.index_add_(0, state_rows.view(-1), partials, alpha=scale)
    acc = torch.zeros(out.shape, dtype=torch.float32, device=out.device)
    acc.index_add_(0, token.view(-1), summed)
    out.copy_(acc)


class CombineGraphs:
    """The graphs of one Attention connector (``ATTN_GRAPH_GATHER``)."""

    def __init__(
        self,
        num_slots: int,
        num_ffn: int,
        max_tokens: int,
        results: torch.Tensor,
        device: torch.device,
    ) -> None:
        """``results``: the pinned receive buffer, per (slot, FFN rank) a
        region of ``max_tokens`` rows."""
        self.num_ffn, self.max_tokens = num_ffn, max_tokens
        self.results, self.device = results, device
        self._meta = torch.zeros(
            (num_slots, num_ffn + 1), dtype=torch.int64, pin_memory=True
        )
        self._meta_host = self._meta.numpy()
        self._perm = torch.zeros(
            (num_slots, num_ffn * max_tokens), dtype=torch.int64, device=device
        )
        # Per (slot, padded rows, delta states, output dtype): the graph of
        # every combine format.
        self._graphs: dict[tuple, dict[tuple, torch.cuda.CUDAGraph]] = {}
        # Per (slot, output dtype): ``max_tokens`` rows, the head of which
        # every graph of the slot writes.
        self._out: dict[tuple[int, torch.dtype], torch.Tensor] = {}
        self._pools: dict[int, tuple[int, int]] = {}
        self._side = torch.cuda.Stream(device)
        self._stopped = False

    @property
    def num_graphs(self) -> int:
        return sum(len(graphs) for graphs in self._graphs.values())

    def run(
        self,
        slot: int,
        counts: Sequence[int],
        num_tokens: int,
        perm: torch.Tensor,
        out_dtype: torch.dtype,
        fmt: tuple,
        formats: Sequence[tuple],
        state: torch.Tensor | None = None,
        scale: float = 1.0,
    ) -> torch.Tensor | None:
        """The stage's summed partial sums (``[num_tokens, hidden]``, a view of
        the graphs' output), or None when no graph can be recorded (run it
        eagerly). ``fmt``: the stage's combine format, (row bytes, code,
        ``hardware_e4m3``), (0, None, False) for plain rows; ``formats``: every
        format the run can return, recorded together."""
        t_pad = min(-(-num_tokens // GRAPH_ROW_STEP) * GRAPH_ROW_STEP, self.max_tokens)
        key = (
            slot,
            t_pad,
            None if state is None else (state.data_ptr(), scale),
            out_dtype,
        )
        graphs = self._graphs.setdefault(key, {})
        if fmt not in graphs and not self._may_capture():
            return None
        self._meta_host[slot, : self.num_ffn] = counts
        self._meta_host[slot, self.num_ffn] = num_tokens
        self._perm[slot, : len(perm)].copy_(perm)
        out = self._out.get((slot, out_dtype))
        if out is None:
            out = self._out[slot, out_dtype] = torch.empty(
                (self.max_tokens, self.results.shape[1]),
                dtype=out_dtype,
                device=self.device,
            )
        if fmt not in graphs:
            start = time.perf_counter()
            todo = [f for f in dict.fromkeys([fmt, *formats]) if f not in graphs]
            for f in todo:
                graphs[f] = self._capture(slot, t_pad, f, state, scale, out[:t_pad])
            logger.info(
                "AFD combine graphs: slot %d, %d rows: %d graphs (combine row bytes "
                "%s, delta states %s) in %.1f ms of host time, %d graphs in all",
                slot,
                t_pad,
                len(todo),
                [f[0] for f in todo],
                state is not None,
                (time.perf_counter() - start) * 1e3,
                self.num_graphs,
            )
        graphs[fmt].replay()
        return out[:num_tokens]

    def _may_capture(self) -> bool:
        if self._stopped:
            return False
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if free_bytes >= GRAPH_MIN_FREE_BYTES:
            return True
        self._stopped = True
        logger.warning(
            "AFD combine graphs: %d MiB of GPU memory free, below "
            "AFD_ATTN_GRAPH_MIN_FREE_MIB; no more captures, new keys run eagerly "
            "(%d graphs kept)",
            free_bytes >> 20,
            self.num_graphs,
        )
        return False

    def _capture(
        self,
        slot: int,
        t_pad: int,
        fmt: tuple,
        state: torch.Tensor | None,
        scale: float,
        out: torch.Tensor,
    ) -> torch.cuda.CUDAGraph:
        num_ffn, max_tokens = self.num_ffn, self.max_tokens
        hidden = self.results.shape[1]
        row_bytes, code, hardware_e4m3 = fmt
        regions = [
            self.results[(slot * num_ffn + ffn) * max_tokens :][:max_tokens]
            for ffn in range(num_ffn)
        ]
        decode = None
        if row_bytes:
            assert code is not None
            sources = [
                r.view(torch.uint8).view(-1)[: t_pad * row_bytes] for r in regions
            ]
            shape: tuple[int, ...] = (num_ffn * t_pad * row_bytes,)
            dtype = torch.uint8
            chunk = t_pad * row_bytes

            def decode(data: torch.Tensor) -> torch.Tensor:
                partials = torch.empty(
                    (num_ffn * t_pad, hidden), dtype=torch.float32, device=data.device
                )
                decode_combine(code, data, partials, hardware_e4m3=hardware_e4m3)
                return partials

        else:
            sources = [r[:t_pad] for r in regions]
            shape, dtype, chunk = (num_ffn * t_pad, hidden), self.results.dtype, t_pad
        current = torch.cuda.current_stream(self.device)
        side = self._side
        side.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            if decode is not None:
                # Compile the decode kernel (no side effects).
                decode(torch.zeros(shape, dtype=dtype, device=self.device))
            graph.capture_begin(
                pool=self._pools.get(slot), capture_error_mode="thread_local"
            )
            try:
                meta = torch.empty(num_ffn + 1, dtype=torch.int64, device=self.device)
                meta.copy_(self._meta[slot], non_blocking=True)
                rows = torch.empty(shape, dtype=dtype, device=self.device)
                for ffn, source in enumerate(sources):
                    rows[ffn * chunk : (ffn + 1) * chunk].copy_(
                        source, non_blocking=True
                    )
                combine_padded(
                    rows,
                    meta,
                    self._perm[slot],
                    out,
                    num_ffn=num_ffn,
                    decode=decode,
                    back_dtype=self.results.dtype,
                    state=state,
                    scale=scale,
                )
            finally:
                graph.capture_end()
        current.wait_stream(side)
        if slot not in self._pools:
            self._pools[slot] = graph.pool()
        return graph

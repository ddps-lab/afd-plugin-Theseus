# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""CUDA graphs of the GPU-only pieces of an AFD Attention layer.

The routed connectors run the Attention role eagerly: between the host steps
of a layer (waiting for the combine, reading the dispatch counts, posting the
writes) every op is launched from Python one by one, and on a CPU-bound
Attention node that launch time sets the step time. A piece with no host step
inside (e.g. the shared experts) can be recorded once as a CUDA graph and
replayed with one launch.

``SegmentGraphs`` records one graph per (layer, micro-batch slot, padded row
count). The inputs are copied into static buffers (rows past the real ones
keep stale values; their results are dropped), the graph replays, and the
outputs are views of static buffers. The static buffers are per (slot, padded
rows) and shared by the layers: a slot finishes one layer (its outputs read
by the combine of that layer) before it replays the next one. The
intermediates of all the graphs of one ``SegmentGraphs`` share one memory
pool, so one instance must replay on one stream at a time.

Graphs are recorded the first time a key shows up, with
``capture_begin``/``capture_end`` on a side stream (``torch.cuda.graph`` would
synchronize the device and empty the caching allocator before every
capture).

A ``SegmentGraphVerifier`` (AFD_ATTN_GRAPH_FULL_VERIFY on the pre/post-
attention graphs) checks every replay against the eager piece on the same
padded inputs.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence

import torch
from vllm.logger import init_logger

logger = init_logger(f"vllm.{__name__}")

# Row counts are padded to a multiple of this, one graph per multiple
# (AFD_ATTN_GRAPH_ROW_STEP; 1 records one graph per row count, no padding).
GRAPH_ROW_STEP = int(os.environ.get("AFD_ATTN_GRAPH_ROW_STEP", "8"))
# Eager runs before a capture (lazy initialization, cuBLAS workspaces).
GRAPH_WARMUP_RUNS = 2
# The graphs live outside vLLM's memory budget (about 0.2 MiB per graph of
# a few kernels, measured on an RTX 3090). No capture starts with less GPU
# memory free than this (AFD_ATTN_GRAPH_MIN_FREE_MIB); keys seen after that
# run eagerly.
GRAPH_MIN_FREE_BYTES = int(os.environ.get("AFD_ATTN_GRAPH_MIN_FREE_MIB", "1024")) << 20
# Verification: mismatches logged one by one (then every 100th), and a
# summary every this many checked replays.
VERIFY_LOG_MISMATCHES = 10
VERIFY_LOG_EVERY = 1000


class SegmentGraphs:
    """One GPU-only piece of the Attention layer, replayed from CUDA graphs."""

    def __init__(
        self,
        name: str,
        capture_stream: torch.cuda.Stream,
        log_captures: bool = False,
        verifier: SegmentGraphVerifier | None = None,
    ) -> None:
        """``capture_stream``: the side stream the captures run on, one for
        all the instances of a model. cuBLAS keeps a workspace per stream, and
        ``torch.cuda.Stream()`` per capture cycles through a pool of 32
        streams: up to 32 workspaces (768 MiB measured on an RTX 3090).
        ``log_captures``: log every capture with its host time.
        ``verifier``: check every replay against the eager piece."""
        self.name = name
        self._log_captures = log_captures
        self.verifier = verifier
        self._capture_stream = capture_stream
        self._pool: tuple[int, int] | None = None
        self._graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._buffers: dict[
            tuple[int, int], tuple[list[torch.Tensor], list[torch.Tensor]]
        ] = {}
        # (slot, padded rows) -> the ``step`` and rows whose step inputs its
        # static buffers hold (``run``). Holding the objects keeps their
        # identity from being reused.
        self._step_inputs: dict[tuple[int, int], tuple[tuple[object, ...], int]] = {}
        self._capture_stopped = False

    @property
    def num_graphs(self) -> int:
        return len(self._graphs)

    def run(
        self,
        layer_idx: int,
        slot: int,
        fn: Callable[..., Sequence[torch.Tensor]],
        inputs: Sequence[torch.Tensor],
        fills: Mapping[int, int] | None = None,
        step: tuple[object, ...] | None = None,
        step_from: int = 0,
    ) -> tuple[torch.Tensor, ...]:
        """``fn(*inputs)`` from the graph of (``layer_idx``, ``slot``, padded
        rows). Every input and output has the rows on its first dimension.
        ``fills``: inputs (by index) whose padding rows hold this value instead
        of stale ones, also while a graph is recorded (e.g. -1 slots, which
        the KV cache write skips).
        ``step``: objects that stand for the contents of the inputs from index
        ``step_from`` on, which ``fn`` must not write: while a slot's replays
        come with the same ones (the layers of one step), those inputs are
        copied once. Compared by identity, ints (addresses) by value."""
        rows = int(inputs[0].shape[0])
        if rows == 0:
            return tuple(fn(*inputs))
        padded = -(-rows // GRAPH_ROW_STEP) * GRAPH_ROW_STEP
        graph = self._graphs.get((layer_idx, slot, padded))
        if graph is None:
            if self._capture_stopped:
                return tuple(fn(*inputs))
            free_bytes, _ = torch.cuda.mem_get_info()
            if free_bytes < GRAPH_MIN_FREE_BYTES:
                self._capture_stopped = True
                logger.warning(
                    "AFD attention graphs %s: %d MiB of GPU memory free, below "
                    "AFD_ATTN_GRAPH_MIN_FREE_MIB; no more captures, new row "
                    "counts run eagerly (%d graphs kept)",
                    self.name,
                    free_bytes >> 20,
                    len(self._graphs),
                )
                return tuple(fn(*inputs))
            graph = self._capture(layer_idx, slot, padded, fn, inputs, fills)
        static_in, static_out = self._buffers[(slot, padded)]
        # The inputs from here on are in the static buffers already.
        in_place = len(static_in)
        if step is not None:
            held = self._step_inputs.get((slot, padded))
            if (
                held is not None
                and held[1] == rows
                and len(held[0]) == len(step)
                and all(
                    a is b or (type(a) is int and a == b)
                    for a, b in zip(held[0], step, strict=True)
                )
            ):
                in_place = step_from
            else:
                self._step_inputs[(slot, padded)] = (step, rows)
        else:
            self._step_inputs.pop((slot, padded), None)
        for i, (buf, x) in enumerate(zip(static_in, inputs, strict=True)):
            if i < in_place:
                buf[:rows].copy_(x)
        if fills and rows < padded:
            for i, value in fills.items():
                if i < in_place:
                    static_in[i][rows:].fill_(value)
        verifier = self.verifier
        if verifier is not None:
            # The inputs the replay reads, before its in-place ops (the
            # residual norms) change them.
            padded_in = [buf.clone() for buf in static_in]
        graph.replay()
        if verifier is not None:
            verifier.check(
                layer_idx, slot, rows, padded, tuple(fn(*padded_in)), static_out
            )
        return tuple(out[:rows] for out in static_out)

    def _capture(
        self,
        layer_idx: int,
        slot: int,
        padded: int,
        fn: Callable[..., Sequence[torch.Tensor]],
        inputs: Sequence[torch.Tensor],
        fills: Mapping[int, int] | None,
    ) -> torch.cuda.CUDAGraph:
        start = time.perf_counter() if self._log_captures else 0.0
        fills = fills or {}
        bufs = self._buffers.get((slot, padded))
        if bufs is None:
            static_in = [
                torch.full(
                    (padded, *x.shape[1:]),
                    fills.get(i, 0),
                    dtype=x.dtype,
                    device=x.device,
                )
                for i, x in enumerate(inputs)
            ]
            static_out = [
                torch.zeros((padded, *y.shape[1:]), dtype=y.dtype, device=y.device)
                for y in fn(*static_in)
            ]
            bufs = self._buffers[(slot, padded)] = (static_in, static_out)
            logger.info(
                "AFD attention graphs %s: first capture for slot %d, %d rows "
                "(layer %d; %d graphs so far)",
                self.name,
                slot,
                padded,
                layer_idx,
                len(self._graphs),
            )
        static_in, static_out = bufs
        # The static inputs no longer hold a step's.
        self._step_inputs.pop((slot, padded), None)
        for i, value in fills.items():
            static_in[i].fill_(value)
        current = torch.cuda.current_stream()
        side = self._capture_stream
        side.wait_stream(current)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side):
            for _ in range(GRAPH_WARMUP_RUNS):
                fn(*static_in)
            # Other threads (the KV connector, the send thread) keep using
            # CUDA while this one records.
            graph.capture_begin(pool=self._pool, capture_error_mode="thread_local")
            try:
                for buf, y in zip(static_out, fn(*static_in), strict=True):
                    buf.copy_(y)
            finally:
                graph.capture_end()
        current.wait_stream(side)
        if self._pool is None:
            self._pool = graph.pool()
        self._graphs[(layer_idx, slot, padded)] = graph
        if self._log_captures:
            logger.info(
                "AFD attention graphs %s: captured layer %d, slot %d, %d rows in "
                "%.1f ms of host time (%d graphs)",
                self.name,
                layer_idx,
                slot,
                padded,
                (time.perf_counter() - start) * 1e3,
                len(self._graphs),
            )
        return graph


class SegmentGraphVerifier:
    """AFD_ATTN_GRAPH_FULL_VERIFY on one piece's graphs: after each replay the
    piece also runs eagerly on a copy of the padded inputs the replay read
    (same shapes as the recording, so the same kernels); the replay's outputs
    must equal the eager ones bit for bit on the real rows. Mismatches are
    counted and logged; the server goes on with the replay's outputs."""

    def __init__(self, name: str, outputs: Sequence[str]) -> None:
        """``outputs``: the names of the piece's outputs, for the log."""
        self.name = name
        self.outputs = tuple(outputs)
        self._lock = threading.Lock()
        self._first_layer: int | None = None
        self.replays = 0
        self.stages = 0
        self.stages_by_rows: dict[int, int] = {}
        self.mismatches = 0

    def check(
        self,
        layer_idx: int,
        slot: int,
        rows: int,
        padded: int,
        eager: Sequence[torch.Tensor],
        replay: Sequence[torch.Tensor],
    ) -> bool:
        """Count one replay; True when its first ``rows`` rows equal the
        eager piece's."""
        bad = [
            i
            for i, (a, b) in enumerate(zip(eager, replay, strict=True))
            if not torch.equal(a[:rows], b[:rows])
        ]
        with self._lock:
            if self._first_layer is None:
                self._first_layer = layer_idx
            self.replays += 1
            if layer_idx == self._first_layer:
                self.stages += 1
                self.stages_by_rows[padded] = self.stages_by_rows.get(padded, 0) + 1
            if bad:
                self.mismatches += 1
            n_bad = self.mismatches
            summary = self.replays % VERIFY_LOG_EVERY == 0 or self.replays == 1
            if summary:
                stats = self._summary()
        if bad and (n_bad <= VERIFY_LOG_MISMATCHES or n_bad % 100 == 0):
            logger.warning(
                "AFD attention graphs verify %s: mismatch %d at layer %d, slot "
                "%d, %d rows (padded %d): %s",
                self.name,
                n_bad,
                layer_idx,
                slot,
                rows,
                padded,
                ", ".join(
                    f"{self.outputs[i]} {max_diff(eager[i][:rows], replay[i][:rows])}"
                    for i in bad
                ),
            )
        if summary:
            logger.info("AFD attention graphs verify %s: %s", self.name, stats)
        return not bad

    def _summary(self) -> str:
        rows = " ".join(f"{r}:{n}" for r, n in sorted(self.stages_by_rows.items()))
        return (
            f"{self.stages} stages ({self.replays} layer replays), stages by "
            f"padded rows {rows}, mismatches {self.mismatches}"
        )


def max_diff(a: torch.Tensor, b: torch.Tensor) -> str:
    """How two tensors that are not equal differ, for a log line."""
    if a.shape != b.shape:
        return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    if not a.is_floating_point():
        return f"{int((a != b).sum())} of {a.numel()} differ"
    return f"max |diff| {float((a.float() - b.float()).abs().max()):.3e}"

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
"""

from __future__ import annotations

import os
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


class SegmentGraphs:
    """One GPU-only piece of the Attention layer, replayed from CUDA graphs."""

    def __init__(
        self,
        name: str,
        capture_stream: torch.cuda.Stream,
        log_captures: bool = False,
    ) -> None:
        """``capture_stream``: the side stream the captures run on, one for
        all the instances of a model. cuBLAS keeps a workspace per stream, and
        ``torch.cuda.Stream()`` per capture cycles through a pool of 32
        streams: up to 32 workspaces (768 MiB measured on an RTX 3090).
        ``log_captures``: log every capture with its host time."""
        self.name = name
        self._log_captures = log_captures
        self._capture_stream = capture_stream
        self._pool: tuple[int, int] | None = None
        self._graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self._buffers: dict[
            tuple[int, int], tuple[list[torch.Tensor], list[torch.Tensor]]
        ] = {}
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
    ) -> tuple[torch.Tensor, ...]:
        """``fn(*inputs)`` from the graph of (``layer_idx``, ``slot``, padded
        rows). Every input and output has the rows on its first dimension.
        ``fills``: inputs (by index) whose padding rows hold this value instead
        of stale ones, also while a graph is recorded (e.g. -1 slots, which
        the KV cache write skips)."""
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
        for buf, x in zip(static_in, inputs, strict=True):
            buf[:rows].copy_(x)
        if fills and rows < padded:
            for i, value in fills.items():
                static_in[i][rows:].fill_(value)
        graph.replay()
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

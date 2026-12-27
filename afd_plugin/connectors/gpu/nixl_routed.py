# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""One-hop routed AFD connector that moves the rows with NIXL.

``NixlRoutedAFDConnector`` keeps the routing of ``P2pNcclRoutedAFDConnector``
(Attention computes the gate and sends each token once to every FFN rank that
owns one of its experts, FFN runs its experts through the ``prerouted``
backend and returns the weighted partial sums) together with its control
plane. The rows travel as NIXL WRITEs followed by a notification, and the
row counts travel in those notifications (no count exchange):

    Attention a -> FFN f: rows into f's receive region of (stage, a).
    FFN f -> Attention a: partial sums into a's result region of (stage, f).

Every rank registers its receive buffers once at init, split into one region
of ``R = max_num_batched_tokens`` rows per (micro-batch stage, peer), so
nothing is registered per layer. The registered buffers are pinned host
memory (host staging, below). With two ranks per role and two stages:

    FFN f (written by Attention)              Attention a (written by FFN)
                  hidden  ids  weights                      results
    rows 0..R-1    <- stage 0, Attention 0    rows 0..R-1    <- stage 0, FFN 0
    rows R..2R-1   <- stage 0, Attention 1    rows R..2R-1   <- stage 0, FFN 1
    rows 2R..3R-1  <- stage 1, Attention 0    rows 2R..3R-1  <- stage 1, FFN 0
    rows 3R..4R-1  <- stage 1, Attention 1    rows 3R..4R-1  <- stage 1, FFN 1

Attention 1 sending 300 rows of stage 0 to FFN 0 writes rows R..R+299 of FFN
0's hidden, ids and weights buffers in one WRITE with three descriptors. A
region holds the share of any stage because a token goes to an FFN rank at
most once and a stage never has more than R tokens.

Row counts: every dispatch notification is ``d<seq>:<rows>``, and every
Attention rank sends one to every FFN rank for every stage (a bare
notification, without a WRITE, when it has no rows for that FFN), so an FFN
rank learns what each Attention rank sent when the rows arrive and no rank
waits for the others before sending. ``<seq>`` is the plan sequence number,
which advances identically on every rank (one plan per layer and stage). The
partial sums come back with ``c<seq>`` from the FFN ranks the rows went to;
Attention knows how many (the rows it sent).

A region is safe to rewrite without a barrier: an Attention rank sends a
stage's next rows to an FFN rank only after the partial sums of the rows it
sent that FFN before have come back, which the FFN posts after its experts
read the gathered rows; where it sent no rows, the FFN had nothing to read.
The result regions follow the same order the other way round.

Pipeline (the micro-batch stages of a layer overlap as four independent
resources: Attention GPU, Attention->FFN link, FFN GPU, FFN->Attention link,
and every step starts as soon as its input has arrived):

* Attention, per stage: plan (copy its own per-FFN counts to the host), pack
  (and copy into the pinned send buffers), WRITE, then the shared experts;
  ``recv_ffn_output`` hands the CPU to the other micro-batches once
  (``dbo_yield``) and polls for the
  partial sums when it gets it back. No receive has to be posted for a
  WRITE, so a stage's partial sums leave the FFN the moment its experts are
  done, whatever the other stages do (the NCCL parent has to post each
  result receive after the next dispatch).
* FFN, per stage: ``prefetch_attn_output`` only picks the stage's stream;
  ``recv_attn_output`` polls for every Attention rank's notification (it
  carries the row count) and gathers the rows onto the GPU on that stream;
  ``send_ffn_output`` copies the partial sums into the pinned send buffer and
  returns at once.
  The WRITE is posted from the polling loops as soon as that copy (so the
  experts kernel) has finished, so the FFN GPU goes straight from one
  stage's experts to the next while the previous partial sums are on the
  wire. ``flush_ffn_output`` (after the last MoE layer) posts what is left.

Every host wait is a polling loop that also drives the posted WRITEs to
completion, because NIXL sends the notification of a WRITE only when its
state is checked after it finished. ``AFD_NIXL_EAGER_NOTIF=1`` sends the
notification right after the WRITE is posted instead (see the setting).
``AFD_NIXL_SERIAL_WRITES=1`` makes the
same loops post the WRITEs to one peer one at a time (see the setting).
``AFD_NIXL_SEND_THREAD=1`` posts the dispatch WRITEs (Attention) and the
partial sums' WRITEs (FFN) from a send thread instead (see the setting);
``AFD_NIXL_SEND_SERVICE=1`` has that thread check them as well.
The NIXL agent runs NIXL's progress
thread as well (NIXL's default), unless ``AFD_NIXL_PROGRESS_THREAD=0``: that
thread polls the UCX worker with no pause and keeps a CPU busy even when
idle, which on a node with two physical cores slows the main thread's host
work; the polling loops above move the transfers on without it.
``AFD_NIXL_PTHR_DELAY_US`` keeps the thread but lets it sleep until the worker
has something to do (see the setting).

Host staging: the NIXL buffers are pinned host memory, and the connector
itself moves the rows between them and the GPU, with asynchronous copies on
its streams that CUDA events order like the kernels around them, so UCX only
sends host memory over TCP and makes no CUDA calls. With the buffers in GPU
memory UCX copies between the GPU and its TCP buffers itself, with a
synchronous CUDA copy inside ``transfer()``; one of those copies was seen
never to return, leaving the FFN stuck in ``transfer()``.

With the parent's fixed-size experts launch (unquantized Triton experts), the
FFN gathers the received rows into per-stage buffers of the regions' size
(Attention ranks x R rows) instead of tensors of the received size, so the
experts kernel always sees one shape; the regions themselves are not handed
over because their rows are not contiguous.

Delta dispatch (``connector_extra_config = {"delta_dispatch": {...}}``, see
``afd_plugin/delta_dispatch.py``): every row has its own format. The hidden
buffers are uint8 rows of the largest format; a stage's rows are packed back
to back in the dispatch order at their own sizes, a fourth buffer carries one
int32 word per row (token, format, Attention rank), and the dispatch
notification carries the stage's byte count after the row count. The
Attention side works out the formats and per-FFN byte counts right after the
plan (before the host waits for it, so no extra synchronization), encodes the
rows into the pack buffer, and adds each FFN rank's returned partial sums to
that rank's states before summing them. ``AFD_NIXL_PACK_DIRECT=1`` writes the
words and the routing columns straight into the pinned send buffers (see the
setting). The FFN side hands the words to the
FFN model, which rebuilds and normalizes the rows.

Combine compression (``connector_extra_config = {"combine": {...}}``, with
delta dispatch): the FFN model compresses each row's partial sum (int8 or int4,
error feedback by default; with int4, the ``early`` / ``late`` MoE layers in
int8, so the row size is the layer's) right after the experts; the connector
stages those bytes back to back at the head of the slot's result block and
WRITEs each
Attention rank's rows as one span at the head of its region. The Attention
side gathers each FFN rank's bytes, rebuilds the partial sums in fp32, adds
them to the states and sums them in the model dtype.

Limitations: unquantized rows, Attention TP=1.
"""

from __future__ import annotations

import contextlib
import faulthandler
import os
import queue
import signal
import struct
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
from nixl import nixl_agent, nixl_agent_config

# Not ``nixl.nixl_thread_sync_t``: that name is the raw binding, and the
# config only takes this enum.
from nixl._api import nixl_thread_sync_t
from vllm.distributed.device_communicators.p2p_nccl_all2all import (
    P2pAll2AllPlan,
)
from vllm.logger import init_logger

try:
    # Paced KV pull of a PD-disaggregated decode instance (a vLLM that has
    # it). Told when the partial sums of a stage have arrived, when this rank
    # starts waiting for the next ones and while it waits, it posts KV in
    # pieces where this rank could not use the partial sums anyway.
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_pacer import (
        on_inbound_gap as _kv_inbound_gap,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_pacer import (
        on_inbound_poll as _kv_inbound_poll,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_pacer import (
        on_inbound_wait as _kv_inbound_wait,
    )
except ImportError:

    def _kv_inbound_gap(nbytes: int) -> None:
        pass

    def _kv_inbound_poll() -> None:
        pass

    def _kv_inbound_wait() -> None:
        pass


try:
    # [theseus plan22] The paced pull's step-time model counts the bytes and
    # rows of every dispatch (a vLLM that has it, only while it counts them).
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        pull_pacer as _kv_pacer,
    )

    if not hasattr(_kv_pacer, "dispatch_counted"):
        _kv_pacer = None
except ImportError:
    _kv_pacer = None


from vllm.v1.worker.ubatching import (
    dbo_switch_to_comm_sync,
    dbo_switch_to_compute,
    dbo_yield,
)

from afd_plugin import hostlog
from afd_plugin.config import AFDConfig
from afd_plugin.connectors.base import ConnectorExtraInfo
from afd_plugin.connectors.gpu import link_pacer
from afd_plugin.connectors.gpu.combine_graph import (
    ATTN_GRAPH_GATHER,
    CombineGraphs,
)
from afd_plugin.connectors.gpu.format_switch import FormatSwitch, switch_positions
from afd_plugin.connectors.gpu.routed import (
    _IDS_DTYPE,
    _WEIGHTS_DTYPE,
    P2pNcclRoutedAFDConnector,
    RoutedPrefetch,
    RoutedTransferState,
)
from afd_plugin.connectors.metadata import AFDA2FTransferPayload, AFDTransferContext
from afd_plugin.delta_dispatch import (
    COMBINE_KEY,
    EXTRA_CONFIG_KEY,
    LEVELS_KEY,
    SWITCH_KEY,
    AttentionDeltaState,
    PackedDispatch,
    format_levels,
    gather_routing,
    switch_settings_from_vllm_config,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(f"vllm.{__name__}")
# [theseus plan22] two_slo: stages without rows logged per rank.
_ROWLESS_LOGGED = 10

# Same as the NCCL groups of the routed connector: a stalled peer surfaces
# as an error instead of a hang.
TRANSFER_TIMEOUT_S = 120.0
NIXL_BACKEND = "UCX"
# NIXL memory type of the buffers: pinned host memory, device id 0 (see "Host
# staging" in the module docstring).
NIXL_MEM_TYPE = "DRAM"
# AFD_NIXL_DEBUG=1: a host wait longer than _DEBUG_WAIT_S logs what it is
# still waiting for every _DEBUG_WAIT_S seconds, and SIGUSR1 dumps every
# thread's stack (no cost while nothing waits that long). =2 also logs every
# count exchange, WRITE and notification of the first _DEBUG_PLANS plans
# (adds host time on the hot path).
_DEBUG_LEVEL = int(os.environ.get("AFD_NIXL_DEBUG", "0") or 0)
_DEBUG = _DEBUG_LEVEL >= 1
_DEBUG_PLANS = 400
_DEBUG_WAIT_S = 5.0
# AFD_NIXL_PROGRESS_THREAD=0: create the NIXL agent without its progress
# thread (see the module docstring); the agent then uses NIXL_THREAD_SYNC_RW,
# which keeps the UCX worker thread-safe for the micro-batch threads that
# call it in turn. Unset or 1: NIXL's default, with the thread.
_PROGRESS_THREAD = os.environ.get("AFD_NIXL_PROGRESS_THREAD", "1") != "0"
# AFD_NIXL_PTHR_DELAY_US=<us>: NIXL's pthrDelay for that progress thread
# (nixl_agent always sets it to 0). Between two rounds of progress the thread
# waits in poll() on the UCX worker's event fd for at most this long: with 0
# it never waits and keeps a CPU busy even when idle; with a delay it sleeps
# until the worker has an event (a peer's rows or notification arrived, a
# socket can be written again) and costs CPU only for those. NIXL 1.3 rounds
# the delay up to whole milliseconds, so 1 to 1000 are the same setting, and
# the delay bounds how late an event the fd did not signal is seen, not how
# late every event is. What it adds is the wake-up of a sleeping thread on
# each event. Ignored with a warning without the progress thread. Unset or 0:
# no wait (the behaviour before this setting). The KV connector's agent has
# its own setting, VLLM_NIXL_PTHR_DELAY_US.
_PTHR_DELAY_ASKED_US = int(os.environ.get("AFD_NIXL_PTHR_DELAY_US") or 0)
if _PTHR_DELAY_ASKED_US < 0:
    raise ValueError(f"AFD_NIXL_PTHR_DELAY_US must be >= 0, got {_PTHR_DELAY_ASKED_US}")
_PTHR_DELAY_US = _PTHR_DELAY_ASKED_US if _PROGRESS_THREAD else 0
# AFD_NIXL_SERIAL_WRITES=1: keep at most one WRITE in flight per peer. NIXL
# sends the notification of a WRITE only after a flush of the endpoint that
# follows its rows, so with several WRITEs to one peer in flight the
# notification of the first waits behind the rows of the later ones and the
# peer sees the micro-batch stages arrive together. With this on, a WRITE to
# a peer that still has one in flight is queued and posted from the polling
# loops once that one is seen complete. Unset or 0: every WRITE is posted at
# once (the behaviour before this setting).
_SERIAL_WRITES = os.environ.get("AFD_NIXL_SERIAL_WRITES", "0") == "1"
# AFD_NIXL_EAGER_NOTIF=1: post a WRITE without a notification and send the
# notification with send_notif right after it. A notification that goes with
# the WRITE leaves only after the flush that follows the rows has completed,
# and over UCX's TCP transport that flush waits for the peer to acknowledge
# every row; the acknowledgement queues behind whatever the peer is sending
# to this side, and the notification also waits until this side checks the
# WRITE's state. So the peer learned of the rows late, and an FFN could not
# post its next partial sums (send buffers are reused per slot). The rows
# and the notification travel on the one UCX endpoint to the peer, in the
# order they were posted: checked over loopback (NIXL 1.3.1, UCX 1.21, one
# TCP lane for RMA and active messages), the rows were always in place when
# the notification was read, with and without the progress thread or the
# send thread. UCX does not document this order, so check it again on a new
# transport. The WRITE is still checked until complete before its send
# buffer is reused. Unset or 0: the notification goes with the WRITE (the
# behaviour before this setting).
_EAGER_NOTIF = os.environ.get("AFD_NIXL_EAGER_NOTIF", "0") == "1"

# AFD_NIXL_WAITLOG=<path prefix>: every _wait_until call appends (start, duration,
# kind) to <prefix>.<pid>.bin as three little-endian int64 (wall-clock ns, ns,
# index into <prefix>.<pid>.kinds), one os.write per wait. It gives the time
# spent waiting on the peers for every step without a profiler.
_WAITLOG_PATH = os.environ.get("AFD_NIXL_WAITLOG", "")


class _WaitLog:
    def __init__(self, prefix: str) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        self._fd = os.open(f"{prefix}.{os.getpid()}.bin", flags, 0o644)
        self._kinds_fd = os.open(f"{prefix}.{os.getpid()}.kinds", flags, 0o644)
        self._kinds: dict[str, int] = {}
        self._lock = threading.Lock()
        self._offset = time.time_ns() - time.monotonic_ns()

    def add(self, start_ns: int, what: str) -> None:
        duration = time.monotonic_ns() - start_ns
        name = what.split(" ", 1)[0]
        kind = self._kinds.get(name)
        if kind is None:
            with self._lock:
                kind = self._kinds.get(name)
                if kind is None:
                    kind = self._kinds[name] = len(self._kinds)
                    os.write(self._kinds_fd, f"{kind}\t{name}\n".encode())
        os.write(self._fd, struct.pack("<qqq", start_ns + self._offset, duration, kind))


_waitlog: _WaitLog | None = None


def _waitlog_add(start_ns: int, what: str) -> None:
    global _waitlog
    if _waitlog is None:
        _waitlog = _WaitLog(_WAITLOG_PATH)
    _waitlog.add(start_ns, what)


# AFD_NIXL_STAGELOG=<path prefix>: the time of every stage (one MoE layer of
# one micro-batch) on the GPU (CUDA events) and on the host (its thread's
# clock less the time it spent in _wait_until), appended to
# <prefix>.<pid>.bin as little-endian int64 records (STAGELOG_FIELDS) once
# the stage's events have completed (polled, never waited for).
# Attention: from the partial sums of the previous MoE layer received to the
# dispatch rows packed (gpu_ns, cpu_ns), and to the wait for this layer's
# partial sums (gpu_full_ns, cpu_full_ns: the shared experts included); the
# first MoE layer of a step is not timed (nothing is received before it).
# FFN: from the received rows on the compute stream to the partial sums
# staged (both pairs the same); the experts with at least one received row
# are counted before that start (AFD_NIXL_STAGELOG_COUNT_LATE: after the
# stage). Unset: no events, nothing else changes.
_STAGELOG_PATH = os.environ.get("AFD_NIXL_STAGELOG", "")
STAGELOG_FIELDS = (
    "role",  # 0 Attention, 1 FFN
    "layer",
    "slot",
    "seq",
    "start_ns",  # wall clock
    "cpu_ns",
    "cpu_full_ns",
    "wait_ns",  # waits taken out of cpu_full_ns
    "gpu_ns",
    "gpu_full_ns",
    "rows",  # Attention: tokens of the micro-batch; FFN: rows received
    "active_experts",  # FFN; -1 on the Attention side
    "level",  # format level of the rows
)
_STAGELOG_RECORD = struct.Struct(f"<{len(STAGELOG_FIELDS)}q")
# AFD_NIXL_STAGELOG_COUNT_LATE=1 (with AFD_NIXL_STAGELOG, FFN): count a
# stage's active experts after its partial sums are with the send thread (or
# queued), so the count holds up neither the stage nor its answer: the
# received ids are copied to pinned memory behind the partial sums' staging
# copy and counted on the host when the stage's record is written. The fields
# mean the same; start_ns and gpu_ns were already past the count, and cpu_ns
# no longer holds the host time of launching it, so it reads lower by that
# than in records without this setting. Unset or 0: counted on the compute
# stream before the stage starts (the behaviour before this setting).
_STAGELOG_COUNT_LATE = bool(_STAGELOG_PATH) and (
    os.environ.get("AFD_NIXL_STAGELOG_COUNT_LATE", "0") == "1"
)
# AFD_NIXL_FFN_TIMES_COUNT_LATE=1 (format rule two_slo, FFN): the same for
# the count that goes to the Attention ranks with a stage's GPU time
# (_FfnTimes). Which stage a notification carries and its active experts and
# rows stay the same: the stage is still chosen by its end on the GPU, and
# its ids, copied right behind that end, are waited for if they are not in
# yet. With both settings the ids are copied once. Unset or 0: counted on the
# compute stream before the stage starts.
_FFN_TIMES_COUNT_LATE = os.environ.get("AFD_NIXL_FFN_TIMES_COUNT_LATE", "0") == "1"
# AFD_NIXL_STAGELOG_SUB=1 (with AFD_NIXL_STAGELOG): an Attention stage's host
# clock at points between its start and its plan wait, appended to
# <prefix>-sub.<pid>.bin (STAGELOG_SUB_FIELDS: the stage's seq, layer, slot
# and start as in its STAGELOG record, then each point in ns after the start,
# -1 where the stage did not pass it). Points: the combine's KV inbound gap
# (begin, end), the received rows combined into the delta state and summed
# (combined, accumulated: the connector's part), the next layer's attention
# op (begin, end) and its post-attention graph done (the graphed layer only).
_STAGELOG_SUB = bool(_STAGELOG_PATH) and (
    os.environ.get("AFD_NIXL_STAGELOG_SUB", "0") == "1"
)
STAGELOG_SUB_MARKS = (
    "kv_gap_begin",
    "kv_gap_end",
    "combined",
    "accumulated",
    "attn_begin",
    "attn_end",
    "post_end",
)
STAGELOG_SUB_FIELDS = ("seq", "layer", "slot", "start_ns", *STAGELOG_SUB_MARKS)
_STAGELOG_SUB_RECORD = struct.Struct(f"<{len(STAGELOG_SUB_FIELDS)}q")
_STAGELOG_SUB_FLUSH = 64


@dataclass
class _OpenStage:
    """A stage being timed: its start on the GPU and on the host."""

    start: torch.cuda.Event
    start_ns: int
    waited_ns: int
    # Attention: the MoE layer whose partial sums started it, then the
    # stage's fields and dispatch event once its rows are packed.
    prev_layer: int = -1
    fields: list[int] | None = None
    end: torch.cuda.Event | None = None
    # FFN: where its active expert count lands (-1: none), the rows' level.
    active: int = -1
    level: int = 0
    # FFN, AFD_NIXL_STAGELOG_COUNT_LATE: the ids to count.
    topk_ids: torch.Tensor | None = None
    # Attention, AFD_NIXL_STAGELOG_SUB: host clock at STAGELOG_SUB_MARKS (0:
    # not passed).
    sub: list[int] | None = None


@dataclass
class _HostIds:
    """The late counts (AFD_NIXL_STAGELOG_COUNT_LATE,
    AFD_NIXL_FFN_TIMES_COUNT_LATE): a stage's ids on their way to the host."""

    block: torch.Tensor
    num_ids: int
    landed: torch.cuda.Event
    # Counts still to be taken from the block.
    users: int = 1

    def count(self, first: int = 0, end: int | None = None) -> int:
        """The experts in ``[first, end)`` the ids name (ids < 0 are
        padding), once landed."""
        ids = self.block[: self.num_ids].numpy()
        return int(np.count_nonzero(np.bincount(ids[ids >= 0])[first:end]))


class _HostIdBlocks:
    """Pinned blocks for the ids of the late counts, used again once counted."""

    _MIN_IDS = 4096

    def __init__(self, device: torch.device) -> None:
        self._pin = device.type == "cuda"
        self._free: list[torch.Tensor] = []
        self._lock = threading.Lock()

    def copy(
        self, topk_ids: torch.Tensor, stream: torch.cuda.Stream, users: int = 1
    ) -> _HostIds:
        """Enqueue the copy of ``topk_ids`` to the host on ``stream``, the
        current one (entering a stream context costs more than the copy), for
        ``users`` counts."""
        num_ids = topk_ids.numel()
        with self._lock:
            block = self._free.pop() if self._free else None
        if block is None or block.numel() < num_ids or block.dtype != topk_ids.dtype:
            size = max(self._MIN_IDS, 1 << num_ids.bit_length())
            block = torch.empty(size, dtype=topk_ids.dtype, pin_memory=self._pin)
        block[:num_ids].copy_(topk_ids.reshape(-1), non_blocking=True)
        topk_ids.record_stream(stream)
        landed = torch.cuda.Event()
        landed.record(stream)
        return _HostIds(block, num_ids, landed, users)

    def release(self, ids: _HostIds) -> None:
        """One of the block's counts is taken (or not wanted any more)."""
        with self._lock:
            ids.users -= 1
            if not ids.users:
                self._free.append(ids.block)


class _StageLog:
    """AFD_NIXL_STAGELOG: stages waiting for their events, written in order."""

    _ACTIVE_SLOTS = 4096

    def __init__(
        self, prefix: str, device: torch.device, blocks: _HostIdBlocks | None = None
    ) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        self._fd = os.open(f"{prefix}.{os.getpid()}.bin", flags, 0o644)
        self._offset = time.time_ns() - time.monotonic_ns()
        self._pending: deque[
            tuple[list[int], torch.cuda.Event, list[Any], int, _HostIds | None]
        ] = deque()
        self._lock = threading.Lock()
        self._local = threading.local()
        # FFN: active expert counts, copied to the host before the stage starts.
        self._active = torch.zeros(
            self._ACTIVE_SLOTS, dtype=torch.int64, pin_memory=device.type == "cuda"
        )
        self._next_active = 0
        # AFD_NIXL_STAGELOG_COUNT_LATE: where the ids of ``finish`` come from.
        self._id_blocks = blocks or _HostIdBlocks(device)
        # AFD_NIXL_STAGELOG_SUB: opened at the first record (Attention only).
        self._sub_path = f"{prefix}-sub.{os.getpid()}.bin" if _STAGELOG_SUB else ""
        self._sub_flags = flags
        self._sub_fd = -1
        self._sub_out: list[bytes] = []

    def waited(self) -> int:
        """Time the calling thread has spent in _wait_until (ns)."""
        return getattr(self._local, "ns", 0)

    def add_wait(self, ns: int) -> None:
        self._local.ns = self.waited() + ns

    def open(self, stream: torch.cuda.Stream, prev_layer: int = -1) -> _OpenStage:
        start = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        stage = _OpenStage(start, time.monotonic_ns(), self.waited(), prev_layer)
        if self._sub_path:
            stage.sub = [0] * len(STAGELOG_SUB_MARKS)
        return stage

    def add_sub(self, stage: _OpenStage) -> None:
        """AFD_NIXL_STAGELOG_SUB: queue the stage's points (written in
        batches of _STAGELOG_SUB_FLUSH)."""
        assert stage.sub is not None and stage.fields is not None
        start = stage.start_ns
        record = _STAGELOG_SUB_RECORD.pack(
            stage.fields[3],
            stage.fields[1],
            stage.fields[2],
            start + self._offset,
            *[t - start if t else -1 for t in stage.sub],
        )
        with self._lock:
            self._sub_out.append(record)
            if len(self._sub_out) < _STAGELOG_SUB_FLUSH:
                return
            out, self._sub_out = self._sub_out, []
            if self._sub_fd < 0:
                self._sub_fd = os.open(self._sub_path, self._sub_flags, 0o644)
        os.write(self._sub_fd, b"".join(out))

    def count_active(
        self, topk_ids: torch.Tensor, num_experts: int, stream: torch.cuda.Stream
    ) -> int:
        """Enqueue the count of the experts ``topk_ids`` names (ids < 0 are
        padding) and its copy to the host; returns where it lands."""
        slot = self._next_active
        self._next_active = (slot + 1) % self._ACTIVE_SLOTS
        with torch.cuda.stream(stream):
            hit = torch.zeros(
                num_experts + 1, dtype=torch.int32, device=topk_ids.device
            )
            hit.index_fill_(0, topk_ids.reshape(-1).long() + 1, 1)
            self._active[slot].copy_(hit[1:].sum(), non_blocking=True)
        return slot

    def finish(
        self,
        fields: list[int],
        start: torch.cuda.Event,
        ends: list[torch.cuda.Event],
        active: int = -1,
        ids: _HostIds | None = None,
    ) -> None:
        """Queue a stage: ``fields`` without its GPU times, its start and its
        end events (``gpu_ns``, ``gpu_full_ns``), and where its active experts
        come from (``active``: a count on its way; ``ids``: ids to count)."""
        with self._lock:
            self._pending.append((fields, start, ends, active, ids))
        self.drain()

    def drain(self, wait: bool = False) -> None:
        out = []
        with self._lock:
            while self._pending:
                fields, start, ends, active, ids = self._pending[0]
                events = ends if ids is None else [*ends, ids.landed]
                if wait:
                    for event in events:
                        event.synchronize()
                elif not all(event.query() for event in events):
                    break
                self._pending.popleft()
                fields[8] = round(start.elapsed_time(ends[0]) * 1e6)
                fields[9] = round(start.elapsed_time(ends[-1]) * 1e6)
                if active >= 0:
                    fields[11] = int(self._active[active])
                if ids is not None:
                    fields[11] = ids.count()
                    self._id_blocks.release(ids)
                fields[4] += self._offset
                out.append(_STAGELOG_RECORD.pack(*fields))
        if out:
            os.write(self._fd, b"".join(out))


@dataclass
class _FfnStage:
    """_FfnTimes: a stage being timed, and where its active experts are."""

    start: torch.cuda.Event
    # The count on its way to the host, or (AFD_NIXL_FFN_TIMES_COUNT_LATE) the
    # ids to count: on the GPU, then on their way to the host.
    slot: int = -1
    topk_ids: torch.Tensor | None = None
    ids: _HostIds | None = None
    end: torch.cuda.Event | None = None
    rows: int = 0


class _FfnTimes:
    """[theseus plan22] FFN, format rule two_slo: a stage's GPU time (from
    when its rows are in to when its partial sums are staged), its active
    experts (those of this FFN rank, ids ``[first, end)``, that a received row
    names) and its rows, for the paced KV pull of the Attention ranks. Each
    partial sums' notification carries the latest stage measured since the
    one before, if any. ``blocks`` (AFD_NIXL_FFN_TIMES_COUNT_LATE): the
    experts are counted on the host from a copy of the ids made after the
    stage (``copy_ids``), instead of on the compute stream before it."""

    _SLOTS = 64

    def __init__(
        self,
        device: torch.device,
        first: int,
        end: int,
        blocks: _HostIdBlocks | None = None,
    ) -> None:
        self._first, self._end = first, end
        self._active = torch.zeros(
            self._SLOTS, dtype=torch.int64, pin_memory=device.type == "cuda"
        )
        self._next = 0
        self._blocks = blocks
        self._open: dict[int, _FfnStage] = {}
        self._pending: deque[_FfnStage] = deque()

    def open(
        self,
        stage: int,
        topk_ids: torch.Tensor,
        num_experts: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """A stage's rows are in: count its experts and start its time on the
        compute stream (skipped while all slots wait)."""
        if len(self._pending) + len(self._open) >= self._SLOTS:
            return
        if self._blocks is not None:
            start = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            self._open[stage] = _FfnStage(start, topk_ids=topk_ids)
            return
        slot = self._next
        self._next = (slot + 1) % self._SLOTS
        with torch.cuda.stream(stream):
            hit = torch.zeros(
                num_experts + 1, dtype=torch.int32, device=topk_ids.device
            )
            hit.index_fill_(0, topk_ids.reshape(-1).long() + 1, 1)
            self._active[slot].copy_(
                hit[1 + self._first : 1 + self._end].sum(), non_blocking=True
            )
            start = torch.cuda.Event(enable_timing=True)
            start.record(stream)
        self._open[stage] = _FfnStage(start, slot)

    def close(self, stage: int, end: torch.cuda.Event, rows: int) -> None:
        """The stage's partial sums are staged (``end`` recorded after them)."""
        opened = self._open.pop(stage, None)
        if opened is not None:
            opened.end, opened.rows = end, rows
            self._pending.append(opened)

    def copy_ids(self, stream: torch.cuda.Stream, users: int = 1) -> _HostIds | None:
        """AFD_NIXL_FFN_TIMES_COUNT_LATE: copy the ids of the stage closed
        last to the host, for ``users`` counts (this one included); None when
        it is not timed or was reported already."""
        if self._blocks is None or not self._pending:
            return None
        stage = self._pending[-1]
        if stage.topk_ids is None:
            return None
        stage.ids = self._blocks.copy(stage.topk_ids[: stage.rows], stream, users)
        stage.topk_ids = None
        return stage.ids

    def _count(self, stage: _FfnStage) -> int:
        if self._blocks is None:
            return int(self._active[stage.slot])
        if stage.ids is None:
            # Done before ``copy_ids`` (a stage of next to no rows).
            assert stage.topk_ids is not None
            stage.ids = self._blocks.copy(
                stage.topk_ids[: stage.rows], torch.cuda.current_stream()
            )
        # Copied right behind the stage's end, which has passed.
        stage.ids.landed.synchronize()
        active = stage.ids.count(self._first, self._end)
        self._blocks.release(stage.ids)
        return active

    def last(self) -> str:
        """``:<GPU ns>:<active experts>:<rows>`` of the latest stage measured
        since the last call (``:-1:0:0``: none)."""
        latest = None
        while self._pending:
            end = self._pending[0].end
            assert end is not None
            if not end.query():
                break
            if latest is not None and latest.ids is not None:
                assert self._blocks is not None
                self._blocks.release(latest.ids)
            latest = self._pending.popleft()
        if latest is None:
            return ":-1:0:0"
        gpu_ns = round(latest.start.elapsed_time(latest.end) * 1e6)
        return f":{gpu_ns}:{self._count(latest)}:{latest.rows}"


# AFD_NIXL_SEND_THREAD=1: post the dispatch WRITEs (Attention) and the partial
# sums' WRITEs (FFN) from a send thread. The model thread records an event
# after the rows are copied into the pinned send buffers and hands the WRITEs
# over; the thread waits for the event (blocking sync, so it sleeps) and posts
# them at once, in the order they came. Over TCP, transfer() copies the rows
# into the socket on the calling thread and releases the GIL meanwhile, so the
# model thread goes on with its kernels instead of waiting for the packing and
# doing the copy. The agent and the WRITE bookkeeping are guarded by one lock.
# While a job is pending, the polling loops let go of the GIL on every pass:
# they never release it otherwise, so the thread would wait the switch
# interval (5 ms) to get it back after the event and after transfer(). Unset
# or 0: the model thread posts (the behaviour before this setting). The
# aggregated engine's VLLM_P2P_NIXL_SEND_THREAD does the same.
_SEND_THREAD = os.environ.get("AFD_NIXL_SEND_THREAD", "0") == "1"
# AFD_NIXL_SEND_UNLOCKED=1: the send thread takes the lock above only around
# the bookkeeping of a post (the link stamp, the slot's list of WRITEs), not
# around the NIXL calls that post the WRITEs and notifications. Over TCP a
# post returns only once most of the rows are in the sockets (NIXL's UCX post
# runs the worker's progress loop until it makes no more progress), so with
# the lock held the model thread's notification and WRITE polling waits about
# the wire time of the stage's rows. The NIXL calls may then run on both
# threads at once: with its progress thread the agent takes no lock of its own
# (NIXL_THREAD_SYNC_NONE), its UCX worker is created thread-safe and the
# backend guards its list of received notifications itself. Takes effect only
# with AFD_NIXL_SEND_THREAD=1, the progress thread (AFD_NIXL_PROGRESS_THREAD
# unset or 1) and without AFD_NIXL_SERIAL_WRITES: without the progress thread
# the agent's notification call takes the agent's lock against every post
# anyway, and the serial queue is decided before the post. Otherwise ignored
# with a warning. Unset or 0: the lock covers the whole post (the behaviour
# before this setting).
_SEND_UNLOCKED_ASKED = os.environ.get("AFD_NIXL_SEND_UNLOCKED", "0") == "1"
_SEND_UNLOCKED = (
    _SEND_UNLOCKED_ASKED and _SEND_THREAD and _PROGRESS_THREAD and not _SERIAL_WRITES
)
# AFD_NIXL_SEND_SERVICE=1: the send thread checks the WRITEs it posted and
# releases them once complete: right after each job, then every
# AFD_NIXL_SEND_SERVICE_US (default 100) microseconds while any is in flight;
# the host waits on the model thread leave them alone and only read the WRITE
# bookkeeping. A NIXL check runs the UCX worker's progress loop on the
# calling thread, under the worker's lock, even with NIXL's progress thread
# on (that thread polls the worker with no pause and moves the WRITEs on by
# itself): on the model thread the checks ran into the send thread's posts
# on that lock, with the connector lock held. One exception: while the send
# thread waits for a job's CUDA event, a slot wait (``_finish_writes``) takes
# the slot's WRITEs back and checks them itself, so it never waits for GPU
# work queued after them; otherwise a slot wait sees its WRITEs complete up
# to one interval (or the rest of a post) late. Without AFD_NIXL_EAGER_NOTIF
# a WRITE still in flight at its post sends its notification from a check,
# so up to one interval later than from the model thread's polling. Takes
# effect only with AFD_NIXL_SEND_THREAD=1,
# the progress thread (the checks run without the connector lock, like
# AFD_NIXL_SEND_UNLOCKED's posts) and without AFD_NIXL_SERIAL_WRITES (its
# queue is driven by the checks); otherwise ignored with a warning. Unset or
# 0: the host waits check every WRITE (the behaviour before this setting).
_SEND_SERVICE_ASKED = os.environ.get("AFD_NIXL_SEND_SERVICE", "0") == "1"
_SEND_SERVICE = (
    _SEND_SERVICE_ASKED and _SEND_THREAD and _PROGRESS_THREAD and not _SERIAL_WRITES
)
_SEND_SERVICE_US = int(os.environ.get("AFD_NIXL_SEND_SERVICE_US", "100"))
_SEND_SERVICE_S = _SEND_SERVICE_US * 1e-6
# AFD_NIXL_ATTN_POST_STAY_US (tests on one machine): an Attention rank stays
# this many microseconds before each dispatch WRITE's NIXL transfer, on the
# thread that posts it and holding what that post holds (the connector lock
# unless AFD_NIXL_SEND_UNLOCKED is in effect), so a stage's post lasts as long
# as on nodes where it takes longer than here (a slower link or CPU). The rows
# of each FFN rank land after its stay and the post ends with the last of
# them. The stay sleeps: the GIL is free, as in NIXL's post, and neither the
# agent's lock nor the UCX worker's is held, so it stands in for the connector
# lock's share of a long post only. Unset or 0: no stay.
_ATTN_POST_STAY_US = int(os.environ.get("AFD_NIXL_ATTN_POST_STAY_US", "0"))
_ATTN_POST_STAY_S = _ATTN_POST_STAY_US * 1e-6
# AFD_NIXL_HOST_GATHER=0: the FFN copies every Attention rank's share of every
# receive region to the GPU with a copy of its own (the behaviour before this
# setting: regions x Attention ranks copies per stage). Unset or 1: when the
# shares of a region are small, they are joined in a pinned host block first
# and go to the GPU in one copy. What a copy call costs on the host does not
# depend on its size, so joining pays as long as the host copy of the bytes
# is cheaper than the calls it saves. A join costs about what
# _HOST_GATHER_JOIN_COPIES copy calls cost, plus the host copy of the bytes:
# shares are joined when there are more of them than that and they hold at
# most _HOST_GATHER_BYTES_PER_COPY bytes per call saved beyond it (decided per
# region and stage from the sizes that came with the notifications, so the
# same code serves any number of ranks and any row size; few or large shares
# keep their direct copies). Same bytes on the GPU either way. The aggregated
# engine's VLLM_P2P_NIXL_HOST_GATHER does the same.
_HOST_GATHER = os.environ.get("AFD_NIXL_HOST_GATHER", "1") != "0"
# AFD_NIXL_PACK_DIRECT=1 (delta dispatch, Attention): the encode kernel writes
# a stage's words straight into the pinned send buffer and one kernel gathers
# both routing columns (ids, weights) into theirs, through the device mapping
# of the pinned memory; only the encoded rows still go through the GPU pack
# buffer and one copy. That leaves one kernel and one copy where the packing
# ran two index_select kernels and four copies, with the slicing around them,
# all host work on the Attention thread. The send buffers' views are sliced
# once per stage. Same bytes in the send buffers. A stage whose ids need the
# expert copies' mask packs as before. Unset or 0: the packing before this
# setting.
_PACK_DIRECT = os.environ.get("AFD_NIXL_PACK_DIRECT", "0") == "1"
# AFD_NIXL_WAIT_AT_PACK=1 (Attention): a stage's dispatch WRITEs are waited
# for right before the stage writes its next rows into the same send buffers
# (the next MoE layer, or the next step), not in recv_ffn_output. By the time
# its partial sums are back the FFN ranks have long had the rows, yet the
# wait held the micro-batch's turn while UCX finished the WRITEs; at the
# next pack they are done. The WRITEs' notifications still go out from every
# host wait's _service_writes, and close() waits for every WRITE. The send
# buffers are written only in the dispatch_write sections (the attention
# graphs write their own static buffers). Unset or 0: the wait in
# recv_ffn_output.
_WAIT_AT_PACK = os.environ.get("AFD_NIXL_WAIT_AT_PACK", "0") == "1"
_HOST_GATHER_BYTES_PER_COPY = 64 * 1024
_HOST_GATHER_JOIN_COPIES = 3
# AFD_NIXL_PACE_MBIT / AFD_NIXL_PACE_BURST: software link speed limit for
# ranks of one host talking over loopback (see link_pacer); set them on every
# rank, since a receiver holds back the stamped notifications only when it
# has the limit on itself. AFD_NIXL_XFERLOG: per-rank transfer log.
PACE_ENV_PREFIX = "AFD_NIXL"

# [theseus plan22] The KV pull's inbound link limit (srv3 tests).
RECV_PACE_ENV = "VLLM_NIXL_KV_RECV_PACE_MBIT"


def _kv_recv_link():
    """This rank's inbound link limit, set by its KV pull worker, or None."""
    if _kv_pacer is None or not hasattr(_kv_pacer, "recv_link"):
        return None
    return _kv_pacer.recv_link()


# States of a NIXL transfer (``transfer`` / ``check_xfer_state``).
XFER_IN_FLIGHT = "PROC"
XFER_DONE = "DONE"
XFER_FAILED = "ERR"
# State reported for a WRITE that is queued behind another one to its peer.
XFER_QUEUED = "QUEUED"
# AFD_HOSTLOG: what the polling loop of one peer wait did (hostlog kinds
# 24-26), summed over the wait in a list indexed by these.
_ACC_PASSES, _ACC_SERVICE, _ACC_LOCK, _ACC_CHECK, _ACC_NOTIFS, _ACC_LAST = range(6)
# AFD_HOSTLOG with AFD_NIXL_SEND_SERVICE: what the send thread's checks did
# between two jobs (hostlog kinds 14-15), summed in a list indexed by these.
_SVC_PASSES, _SVC_CHECK, _SVC_WALL, _SVC_CPU, _SVC_FIELDS = range(5)


def _agent_name(world_rank: int) -> str:
    return f"afd-routed-{world_rank}"


def _make_agent(name: str, config: Any) -> Any:
    """The NIXL agent, with ``AFD_NIXL_PTHR_DELAY_US`` as its progress
    thread's delay. ``nixl_agent`` takes no delay (it sets ``pthrDelay`` to 0
    just before it creates the agent), so the bindings' constructor is wrapped
    for this one call."""
    if not _PTHR_DELAY_US:
        return nixl_agent(name, config)
    bind = sys.modules[nixl_agent.__module__].nixlBind
    make = bind.nixlAgent

    def with_delay(agent_name: str, agent_config: Any) -> Any:
        agent_config.pthrDelay = _PTHR_DELAY_US
        return make(agent_name, agent_config)

    bind.nixlAgent = with_delay
    try:
        return nixl_agent(name, config)
    finally:
        bind.nixlAgent = make


def _profiling() -> bool:
    """Whether a profiler is recording. A ``record_function`` range costs
    several microseconds of host time even when none is, so the ranges of
    this module are opened only while one records."""
    return torch.autograd.profiler._is_profiler_enabled


def _profile_range(name: str) -> contextlib.AbstractContextManager:
    """``record_function(name)`` while a profiler records, else nothing."""
    if _profiling():
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()


def _mark(name: str) -> None:
    """A point in time in profiler traces: a range of zero length."""
    if _profiling():
        with torch.profiler.record_function(name):
            pass


@dataclass(frozen=True)
class NixlPrefetch:
    """FFN-side stage whose rows are not yet received.

    Returned by ``prefetch_attn_output``; ``recv_attn_output`` waits for the
    rows (and their counts) and turns it into a ``RoutedPrefetch``, gathering
    on ``stream``.
    """

    stage: int
    stream: torch.cuda.Stream


@dataclass(frozen=True)
class PendingCombineWrite:
    """FFN-side partial sums of one stage, staged but not yet WRITTEN.

    ``ready`` is recorded on the compute stream after the staging copy (so
    after the experts kernel); the WRITEs in ``shares`` (peer world rank,
    (address, row bytes) of the first staged row, row count, row of the
    peer's region) are posted once it has fired.
    """

    slot: int
    ready: torch.cuda.Event
    shares: list[tuple[int, tuple[int, int], int, int]]
    notif: bytes
    # Combine compression: the rows are packed bytes, WRITTEN as one span.
    packed: bool = False


@dataclass(frozen=True)
class QueuedWrite:
    """A WRITE held back while another one to the same peer is in flight
    (``AFD_NIXL_SERIAL_WRITES``): the NIXL descriptors of its source and
    destination and the notification the peer gets with it."""

    slot: int
    peer: int
    src: list[tuple[int, int, int]]
    dst: list[tuple[int, int, int]]
    notif: bytes


class _HostStaging:
    """A pinned host block in which the shares of several peers are joined
    before one copy to the GPU. ``unit`` is the size in bytes of one entry
    of the block's first dimension (a row, or a byte of a flat block), and
    ``copied`` the event recorded after the last copy out of the block: the
    block is not written again before that copy has run."""

    __slots__ = ("block", "unit", "copied")

    def __init__(self, block: torch.Tensor) -> None:
        self.block = block
        self.unit = block[0].numel() * block.element_size()
        self.copied: torch.cuda.Event | None = None

    def free(self) -> bool:
        return self.copied is None or self.copied.query()


class _SendThread:
    """``AFD_NIXL_SEND_THREAD``: posts the WRITEs handed over by
    ``NixlRoutedAFDConnector._hand_over`` in the order they came.

    ``AFD_NIXL_SEND_SERVICE``: also checks the WRITEs it posted until they
    complete, right after each job and every ``_SEND_SERVICE_S`` while it
    waits for the next. ``owned`` maps their handles to their slots;
    ``checking`` is set while the thread checks them without the connector
    lock. Both change only under that lock, so a slot wait can take WRITEs
    back (``take_back``) while they are not being checked; it does so only
    while the thread waits for a job's CUDA event (``waiting_gpu``), the one
    wait whose length the host does not bound."""

    def __init__(self, connector: NixlRoutedAFDConnector) -> None:
        self.connector = connector
        self.jobs: queue.SimpleQueue[
            tuple[int, torch.cuda.Event | None, Callable[[], None], int]
        ] = queue.SimpleQueue()
        self.owned: dict[int, int] = {}
        self.checking = False
        self.waiting_gpu = False
        # AFD_HOSTLOG: what the checks did since the previous job (_SVC_*).
        self._service_acc = [0] * _SVC_FIELDS
        self.thread = threading.Thread(
            target=self._run,
            name=f"afd-nixl-send-{connector.world_rank}",
            daemon=True,
        )
        self.thread.start()

    def take_back(self, slot: int | None) -> None:
        """Leave the owned WRITEs of ``slot`` (of every slot when None) to
        the host waits' checks while the thread waits for a job's CUDA event
        and is not checking them. Call with the connector lock held."""
        if self.checking or not self.waiting_gpu:
            return
        for handle, owner in list(self.owned.items()):
            if slot is None or owner == slot:
                del self.owned[handle]

    def _next_job(
        self,
    ) -> tuple[int, torch.cuda.Event | None, Callable[[], None], int]:
        """The next job, checking the owned WRITEs first and then every
        ``_SEND_SERVICE_S`` while any is in flight."""
        while True:
            if self.owned:
                self._service()
            if not self.owned:
                return self.jobs.get()
            try:
                return self.jobs.get(timeout=_SEND_SERVICE_S)
            except queue.Empty:
                pass

    def _service(self) -> None:
        """Check every owned WRITE once and release the completed ones from
        their slots. The checks run without the connector lock: with its
        progress thread the agent may be called from both threads at once."""
        connector = self.connector
        agent = connector.agent
        assert agent is not None
        with connector._lock:
            if not self.owned:
                return
            self.checking = True
            owned = list(self.owned.items())
        log = bool(hostlog.HOSTLOG_PATH)
        start = time.perf_counter_ns() if log else 0
        cpu = time.thread_time_ns() if log else 0
        checks = 0
        done: list[tuple[int, int]] = []
        failed: list[int] = []
        try:
            for handle, slot in owned:
                checked = time.perf_counter_ns() if log else 0
                state = agent.check_xfer_state(handle)
                if log:
                    checks += time.perf_counter_ns() - checked
                if state == XFER_DONE:
                    done.append((handle, slot))
                elif state != XFER_IN_FLIGHT:
                    failed.append(handle)
                    raise RuntimeError(f"NIXL WRITE ended in state {state}")
        except BaseException as e:  # noqa: BLE001 - re-raised by the waits
            connector._send_error = e
        finally:
            with connector._lock:
                for handle, slot in done:
                    del self.owned[handle]
                    agent.release_xfer_handle(handle)
                    handles = connector._writes[slot]
                    handles.remove(handle)
                    if not handles:
                        del connector._writes[slot]
                    _mark(f"afd_nixl.write_done[{slot}]")
                # A failed WRITE stays in its slot: the waits raise the error.
                for handle in failed:
                    del self.owned[handle]
                self.checking = False
        if log:
            acc = self._service_acc
            acc[_SVC_PASSES] += 1
            acc[_SVC_CHECK] += checks
            acc[_SVC_WALL] += time.perf_counter_ns() - start
            acc[_SVC_CPU] += time.thread_time_ns() - cpu

    def _run(self) -> None:
        connector = self.connector
        if connector.device.type == "cuda":
            torch.cuda.set_device(connector.device)
        log = bool(hostlog.HOSTLOG_PATH)
        while True:
            slot, event, post, seq = (
                self._next_job() if _SEND_SERVICE else self.jobs.get()
            )
            if log:
                hostlog.note(hostlog.SEND_TAKEN, slot, seq)
                if _SEND_SERVICE:
                    acc = self._service_acc
                    hostlog.note(
                        hostlog.SEND_SERVICE, acc[_SVC_PASSES], acc[_SVC_CHECK]
                    )
                    hostlog.note(
                        hostlog.SEND_SERVICE_TIME, acc[_SVC_WALL], acc[_SVC_CPU]
                    )
                    acc[:] = [0] * _SVC_FIELDS
            try:
                if event is not None:
                    with _profile_range(f"afd_nixl.send_wait[{slot}]"):
                        self.waiting_gpu = True
                        try:
                            event.synchronize()
                        finally:
                            self.waiting_gpu = False
                if log:
                    hostlog.note(hostlog.SEND_GPU_DONE, slot, seq)
                lock: contextlib.AbstractContextManager[Any] = connector._lock
                if _SEND_UNLOCKED:
                    # The post takes it around its bookkeeping only.
                    lock = contextlib.nullcontext()
                with _profile_range(f"afd_nixl.send_post[{slot}]"), lock:
                    if log:
                        hostlog.note(hostlog.SEND_LOCKED, slot, seq)
                    post()
                if log:
                    hostlog.note(hostlog.SEND_POSTED, slot, seq)
            except BaseException as e:  # noqa: BLE001 - re-raised by the waits
                connector._send_error = e
            finally:
                with connector._lock:
                    connector._sending[slot] -= 1
                    if not connector._sending[slot]:
                        del connector._sending[slot]


def agreed_level(wants: list[int | None], positions: int) -> int | None:
    """[theseus plan22] The two_slo position (a level, or a count of
    ``layer_order`` entries) the FFN ranks return with a stage's partial
    sums: the last one the Attention ranks want, None when none sends one."""
    known = [want for want in wants if want is not None]
    if not known:
        return None
    if len(known) < len(wants) or not 0 <= min(known) <= max(known) < positions:
        raise RuntimeError(f"wanted positions {wants} of {positions}")
    return max(known)


class NixlRoutedAFDConnector(P2pNcclRoutedAFDConnector):
    """``P2pNcclRoutedAFDConnector`` with the rows carried by NIXL WRITEs."""

    _carries_copies = True

    # AFD_NIXL_DEBUG: seq of the plan being handled, count exchanges posted
    # (class defaults so connectors built without __init__ in tests have them).
    _dbg_plan = -1
    _dbg_exchanges = 0
    # [theseus plan22] two_slo: stages this rank sent without rows.
    rowless_stages = 0

    @classmethod
    def parse_extra_config(
        cls,
        raw: Mapping[str, Any] | None,
    ) -> ConnectorExtraInfo:
        # Delta dispatch and combine compression are the extra settings of the
        # NIXL routed connector; anything else is rejected by the parent as
        # before.
        # [theseus p2p_nixl adaptive] Or several formats (levels) and the
        # switch that picks one per dispatch.
        rest = dict(raw or {})
        formats = {
            key: rest.pop(key)
            for key in (EXTRA_CONFIG_KEY, COMBINE_KEY, LEVELS_KEY)
            if key in rest
        }
        switch = rest.pop(SWITCH_KEY, None)
        levels = format_levels(formats)
        if any(lv.combine.enabled and not lv.dispatch.enabled for lv in levels):
            raise ValueError(
                "combine compression needs delta dispatch (its rows carry the "
                "tokens; mode full_bf16 sends the same bf16 x as off)",
            )
        if switch is not None and not levels[0].dispatch.enabled:
            raise ValueError(f"{SWITCH_KEY} needs delta dispatch")
        return super().parse_extra_config(rest)

    def __init__(
        self,
        rank: int,
        local_rank: int,
        vllm_config: VllmConfig,
        afd_config: AFDConfig,
        role_rank: int,
    ) -> None:
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        parallel = vllm_config.parallel_config
        if int(parallel.tensor_parallel_size) != 1:
            raise RuntimeError("NixlRoutedAFDConnector requires TP=1 on both roles")
        # Micro-batch stages a forward can have; every stage owns its regions.
        self.num_slots = max(1, int(parallel.num_ubatches))
        self.agent: nixl_agent | None = None
        # world rank -> NIXL agent name of the peers this rank writes to.
        self._peer_agents: dict[int, str] = {}
        # world rank -> (base address, row bytes) of every receive buffer of
        # the peer.
        self._peer_regions: dict[int, list[tuple[int, int]]] = {}
        # Attention: send rows (hidden, ids, weights) and the result regions;
        # FFN: receive regions (hidden, ids, weights) and the partial sums.
        # All of them hold num_slots blocks, one per stage, and are the
        # buffers registered with NIXL.
        self._rows: list[torch.Tensor] = []
        self._results: torch.Tensor | None = None
        # Attention: the GPU buffers a stage's rows are packed into before
        # they are copied into the pinned send buffers.
        self._pack: list[torch.Tensor] = []
        # slot -> WRITEs not yet seen complete: the NIXL handle of a posted
        # one, a QueuedWrite for one waiting for its peer.
        self._writes: dict[int, list[Any]] = {}
        # AFD_NIXL_SERIAL_WRITES: peer -> handle of its WRITE in flight, and
        # peer -> the WRITEs waiting behind it, in the order they were issued.
        self._active_write: dict[int, Any] = {}
        self._queued_writes: dict[int, deque[QueuedWrite]] = {}
        # Guards the agent and the WRITE bookkeeping (AFD_NIXL_SEND_THREAD
        # posts from another thread). AFD_NIXL_SEND_THREAD: the thread
        # (started on first use), slot -> jobs handed over and not yet run,
        # and the error a job raised.
        self._lock = threading.RLock()
        self._sender: _SendThread | None = None
        self._sending: dict[int, int] = {}
        self._send_error: BaseException | None = None
        self._notifs: dict[str, list[bytes]] = {}
        # Attention: stage -> plan of the dispatch whose results are pending.
        self._nixl_pending: dict[int, P2pAll2AllPlan] = {}
        # Delta dispatch. Attention: stage -> (states, packed dispatch, rows
        # sent) until the results are back. FFN: stage -> received words.
        self._delta_pending: dict[
            int, tuple[AttentionDeltaState, PackedDispatch, int]
        ] = {}
        self._delta_meta: dict[int, torch.Tensor] = {}
        # FFN: partial sums staged and waiting for their experts kernel.
        self._pending_combines: list[PendingCombineWrite] = []
        # FFN: slot -> event after the last experts kernel that read the
        # slot's gather buffers (the next gather into them waits for it).
        self._slot_consumed: dict[int, torch.cuda.Event] = {}
        # FFN, fixed-size experts launch: per slot, the buffers the received
        # rows are gathered into (empty when the launch is off).
        self._fixed_received: list[list[torch.Tensor]] = []
        # FFN: every Attention rank's share of each receive region, per stage
        # (cut once), and the host blocks small shares are joined in.
        self._recv_shares: list[list[list[torch.Tensor]]] = []
        self._recv_staging: list[list[_HostStaging | None]] = []
        # Software link limit and transfer log (link_pacer), off unless their
        # settings are given. With the limit on: stamped notifications that
        # are not due yet, as (arrival ns, peer agent name, notification).
        self._pacer = link_pacer.pacer_from_env(PACE_ENV_PREFIX)
        self._xferlog = link_pacer.log_from_env(PACE_ENV_PREFIX, f"rank{rank}")
        self._held_notifs: list[tuple[int, str, bytes]] | None = (
            [] if self._pacer is not None else None
        )
        # [theseus plan22] With the KV pull's inbound link limit on
        # (VLLM_NIXL_KV_RECV_PACE_MBIT, srv3 tests): stamps carry their bytes,
        # and a receiving rank also takes them through that limit, so its
        # partial sums queue behind its KV READs.
        self._stamp_bytes = self._pacer is not None and (
            float(os.environ.get(RECV_PACE_ENV, "0") or 0) > 0
        )
        # [theseus p2p_nixl adaptive] Attention: what picks the level of each
        # dispatch (None: always level 0, notifications without a level).
        # FFN: stage -> level of the rows received.
        self._switch: FormatSwitch | None = None
        self._switch_settings = switch_settings_from_vllm_config(vllm_config)
        self._delta_level: dict[int, int] = {}
        # [theseus plan22] FFN: plan seq -> position agreed for two_slo, and
        # how many positions there are (None: not yet read).
        self._agreed: dict[int, int] = {}
        self._switch_positions: int | None = None
        # [theseus plan22] MoE layer position -> combine row bytes per level.
        self._combine_level_rows: dict[int, list[int]] = {}
        # AFD_NIXL_STAGELOG (set up with the regions): the log, and the stages
        # being timed per slot. Attention: the MoE layer last dispatched. FFN:
        # (host clock, waits) when the rows' notifications were in.
        self._stagelog: _StageLog | None = None
        # [theseus plan22] FFN with the format rule two_slo: its stage times.
        self._ffn_times: _FfnTimes | None = None
        # The ids of the late counts of both.
        self._id_blocks = _HostIdBlocks(self.device)
        self._open_stages: dict[int, _OpenStage] = {}
        self._stage_layer: dict[int, int] = {}
        self._stage_host: dict[int, tuple[int, int]] = {}

    # ---------------------------------------------------------------- debug
    @property
    def _expert_shape(self) -> tuple[int, int, int]:
        """[theseus plan22] An FFN rank's experts, the model's, and the
        experts a token chooses, for the paced KV pull."""
        return self.num_local_experts, self.spec.num_experts, self.spec.top_k

    def _dbg(self, fmt: str, *args: Any) -> None:
        """Log while the first _DEBUG_PLANS plans are handled (AFD_NIXL_DEBUG=2)."""
        if _DEBUG_LEVEL >= 2 and self._dbg_plan < _DEBUG_PLANS:
            self._dbg_always(fmt, *args)

    def _dbg_always(self, fmt: str, *args: Any) -> None:
        if _DEBUG:
            logger.info(
                "nixl-debug[%s r%d plan%d] %s",
                self.afd_config.role,
                self.world_rank,
                self._dbg_plan,
                fmt % args,
            )

    # ------------------------------------------------------------ lifecycle
    def init_afd_connector(self) -> None:
        """Set up the NCCL groups and the engine, then the NIXL regions.

        Collective, like the parent: every Attention and FFN rank must call it.
        """
        if self._initialized:
            return
        super().init_afd_connector()
        if _STAGELOG_PATH:
            self._stagelog = _StageLog(_STAGELOG_PATH, self.device, self._id_blocks)
        if self.is_ffn and (self._switch_settings or {}).get("rule") == "two_slo":
            if self.expert_placement_file is not None:
                raise RuntimeError(
                    "format rule two_slo counts the active experts of an FFN "
                    "rank from its range of experts; a per-layer expert "
                    "placement file has none"
                )
            counts = self.expert_counts or [self.num_local_experts] * self.ffn_size
            first = sum(counts[: self.world_rank])
            self._ffn_times = _FfnTimes(
                self.device,
                first,
                first + counts[self.world_rank],
                self._id_blocks if _FFN_TIMES_COUNT_LATE else None,
            )
        spec = self.spec
        if spec.quantize_on_attention:
            raise RuntimeError(
                "NixlRoutedAFDConnector carries unquantized rows only; the FFN "
                f"experts kernel wants {spec.quant_mode} quantized inputs",
            )
        # One region of max_tokens rows per (stage, peer): FFN receives from
        # every Attention rank, Attention gets results back from every FFN
        # rank. The send buffers have the same size: Attention packs a
        # stage's tokens once per FFN rank they visit (up to ffn_size *
        # max_tokens rows per stage), FFN returns at most the rows of all
        # Attention ranks per stage.
        peers = self.attn_size if self.is_ffn else self.ffn_size
        rows = self.num_slots * peers * self.max_tokens
        # Pinned host memory (plain host memory when the connector runs on
        # CPU tensors in tests); see "Host staging" in the module docstring.
        pin = self.device.type == "cuda"

        def buffer(width: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.empty((rows, width), dtype=dtype, device="cpu", pin_memory=pin)

        delta = self.delta_dispatch
        if (
            delta.enabled
            and self.is_ffn
            and getattr(getattr(self._ffn_model, "model", None), "ffn_delta", None)
            is None
        ):
            raise RuntimeError("delta dispatch is not wired into the FFN model")
        if (
            delta.enabled
            and not self.is_ffn
            and (self._switch_settings is not None or len(self.levels) > 1)
        ):
            self._switch = FormatSwitch(
                [lv.name for lv in self.levels],
                self._switch_settings,
                self._pacer,
                self.role_rank,
            )
        self._rows = [
            buffer(
                max(lv.dispatch.max_row_bytes(spec.hidden_size) for lv in self.levels),
                torch.uint8,
            )
            if delta.enabled
            else buffer(spec.hidden_size, spec.act_dtype),
            buffer(spec.top_k, _IDS_DTYPE),
            buffer(spec.top_k, _WEIGHTS_DTYPE),
            # Delta dispatch: one word per row (token, format, Attention rank).
            *([buffer(1, torch.int32)] if delta.enabled else []),
        ]
        self._results = buffer(spec.hidden_size, spec.model_dtype)
        self._pack = (
            [
                torch.empty(t.shape, dtype=t.dtype, device=self.device)
                for t in self._rows
            ]
            if not self.is_ffn
            else []
        )
        if self.is_ffn and self._fixed_ok:
            # One set per stage: recv_attn_output masks the rows past the
            # received ones, and mask_rows_past tracks which rows still need
            # it per (slot, buffer address).
            self._fixed_received = [
                [
                    torch.empty(
                        (self._fixed_rows, *region.shape[1:]),
                        dtype=region.dtype,
                        device=self.device,
                    )
                    for region in self._rows
                ]
                for _ in range(self.num_slots)
            ]
        if self.is_ffn:
            # Delta dispatch: the rows region holds each rank's rows packed at
            # their own sizes, so its shares are cut as bytes.
            self._recv_shares = [
                [
                    [
                        (share.view(-1) if i == 0 and delta.enabled else share)
                        for share in (
                            region[(stage * peers + attn) * self.max_tokens :][
                                : self.max_tokens
                            ]
                            for attn in range(peers)
                        )
                    ]
                    for i, region in enumerate(self._rows)
                ]
                for stage in range(self.num_slots)
            ]
            if _HOST_GATHER:
                self._recv_staging = [
                    [self._host_staging(shares[0], peers, pin) for shares in regions]
                    for regions in self._recv_shares
                ]
        self.agent = _make_agent(
            _agent_name(self.world_rank),
            nixl_agent_config(
                backends=[NIXL_BACKEND],
                enable_prog_thread=_PROGRESS_THREAD,
                sync_mode=None
                if _PROGRESS_THREAD
                else nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
            ),
        )
        self.agent.register_memory([*self._rows, self._results])

        # Exchange agent metadata and region addresses over the dispatch
        # group. Peers write into FFN's receive rows and Attention's results.
        writable = self._rows if self.is_ffn else [self._results]
        layout = (self.max_tokens, self.num_slots)
        mine = (
            self.agent.get_agent_metadata(),
            [(t.data_ptr(), t[0].numel() * t.element_size()) for t in writable],
            layout,
        )
        everyone: list[Any] = [None] * self.world_size
        dist.all_gather_object(everyone, mine, group=self.dispatch_pg)
        if {info[2] for info in everyone} != {layout}:
            raise RuntimeError(
                "NixlRoutedAFDConnector needs the same max_num_batched_tokens "
                "and micro-batch count on every rank, got "
                f"{[info[2] for info in everyone]}",
            )
        peer_ranks = (
            range(self.ffn_size, self.world_size)
            if self.is_ffn
            else range(self.ffn_size)
        )
        for peer in peer_ranks:
            metadata, regions, _ = everyone[peer]
            # add_remote_agent returns the name as bytes while notifications
            # are keyed by str, so peers are addressed by the known name.
            self.agent.add_remote_agent(metadata)
            self._peer_agents[peer] = _agent_name(peer)
            self._peer_regions[peer] = regions
        logger.info(
            "NIXL routed AFD connector ready: role=%s world_rank=%d peers=%s "
            "region_rows=%d slots=%d backend=%s progress_thread=%s "
            "serial_writes=%s eager_notif=%s send_thread=%s send_unlocked=%s "
            "send_service=%s send_service_us=%d host_gather=%s pack_direct=%s "
            "wait_at_pack=%s graph_gather=%s attn_post_stay_us=%d "
            "stagelog_count_late=%s ffn_times_count_late=%s pthr_delay_us=%d",
            self.afd_config.role,
            self.world_rank,
            list(self._peer_agents),
            self.max_tokens,
            self.num_slots,
            NIXL_BACKEND,
            _PROGRESS_THREAD,
            _SERIAL_WRITES,
            _EAGER_NOTIF,
            _SEND_THREAD,
            _SEND_UNLOCKED,
            _SEND_SERVICE,
            _SEND_SERVICE_US,
            _HOST_GATHER,
            _PACK_DIRECT,
            _WAIT_AT_PACK,
            ATTN_GRAPH_GATHER,
            _ATTN_POST_STAY_US,
            _STAGELOG_COUNT_LATE,
            _FFN_TIMES_COUNT_LATE,
            _PTHR_DELAY_US,
        )
        if _PTHR_DELAY_ASKED_US and not _PROGRESS_THREAD:
            logger.warning(
                "AFD_NIXL_PTHR_DELAY_US=%d ignored: the NIXL agent runs without "
                "its progress thread (AFD_NIXL_PROGRESS_THREAD=0)",
                _PTHR_DELAY_ASKED_US,
            )
        for name, asked, active in (
            ("AFD_NIXL_SEND_UNLOCKED", _SEND_UNLOCKED_ASKED, _SEND_UNLOCKED),
            ("AFD_NIXL_SEND_SERVICE", _SEND_SERVICE_ASKED, _SEND_SERVICE),
        ):
            if asked and not active:
                logger.warning(
                    "%s=1 ignored: it needs AFD_NIXL_SEND_THREAD=1, the NIXL "
                    "progress thread and AFD_NIXL_SERIAL_WRITES=0 (send_thread=%s "
                    "progress_thread=%s serial_writes=%s)",
                    name,
                    _SEND_THREAD,
                    _PROGRESS_THREAD,
                    _SERIAL_WRITES,
                )
        if _DEBUG:
            # kill -USR1 <pid>: every thread's stack, the process keeps running.
            faulthandler.register(signal.SIGUSR1, all_threads=True)

    def close(self) -> None:
        if self.agent is not None:
            self.flush_ffn_output()
        self._nixl_pending.clear()
        self._slot_consumed.clear()
        xferlog = self.__dict__.get("_xferlog")
        if xferlog is not None:
            xferlog.flush()
        stagelog = self.__dict__.get("_stagelog")
        if stagelog is not None:
            stagelog.drain(wait=True)
        if self.rowless_stages:
            logger.warning(
                "AFD two_slo: %d stages with no rows on rank %d",
                self.rowless_stages,
                self.role_rank,
            )
        super().close()

    def reset_step_state(self) -> None:
        super().reset_step_state()
        xferlog = self.__dict__.get("_xferlog")
        if xferlog is not None:
            now = time.monotonic_ns()
            xferlog.add("T", now, now, -1, 0, b"")
        if self._nixl_pending:
            logger.warning(
                "NIXL routed AFD connector: %d dispatches of the previous step "
                "were never collected",
                len(self._nixl_pending),
            )
            self._nixl_pending.clear()

    # ------------------------------------------------------------- transfer
    def _region_row(self, stage: int, peers: int) -> int:
        """First row of this rank's region of ``stage`` in a peer's buffers.

        ``peers`` is how many ranks write into the peer (the receiver's view:
        Attention ranks for an FFN buffer, FFN ranks for an Attention one).
        """
        return (stage * peers + self.role_rank) * self.max_tokens

    def _write(
        self,
        slot: int,
        peer: int,
        local: list[tuple[int, int]],
        region_row: int,
        num_rows: int,
        notif: bytes,
    ) -> None:
        """WRITE ``num_rows`` rows from every ``(address, row bytes)`` of
        ``local`` into ``peer``'s receive buffers from ``region_row`` on.

        ``local`` holds the first row to send of one registered buffer per
        receive buffer of the peer (see the module docstring); ``region_row``
        is where this rank's region of the stage starts in them. The peer
        receives ``notif`` once all of it has landed and this side has seen
        the WRITE complete. The descriptors are built from addresses, which
        costs less host time than slicing the tensors for NIXL to read back.
        """
        assert self.agent is not None
        src = [(addr, num_rows * row_bytes, 0) for addr, row_bytes in local]
        dst = [
            (addr + region_row * row_bytes, num_rows * row_bytes, 0)
            for addr, row_bytes in self._peer_regions[peer]
        ]
        state = self._post_write(QueuedWrite(slot, peer, src, dst, notif))
        self._dbg(
            "WRITE posted slot=%d peer=%d rows=%d region_row=%d notif=%s -> %s",
            slot,
            peer,
            num_rows,
            region_row,
            notif,
            state,
        )

    def _write_spans(
        self,
        slot: int,
        peer: int,
        spans: list[tuple[int, int]],
        region_row: int,
        notif: bytes,
    ) -> None:
        """WRITE every ``(address, bytes)`` of ``spans`` into the matching
        receive buffer of ``peer`` at the start of this rank's region
        (``region_row`` rows into the peer's buffer); like ``_write`` for
        delta dispatch rows, whose sizes differ per row."""
        assert self.agent is not None
        src = [(addr, nbytes, 0) for addr, nbytes in spans]
        dst = [
            (addr + region_row * row_bytes, nbytes, 0)
            for (addr, row_bytes), (_, nbytes) in zip(
                self._peer_regions[peer], spans, strict=True
            )
        ]
        state = self._post_write(QueuedWrite(slot, peer, src, dst, notif))
        self._dbg(
            "WRITE posted slot=%d peer=%d bytes=%s region_row=%d notif=%s -> %s",
            slot,
            peer,
            [nbytes for _, nbytes in spans],
            region_row,
            notif,
            state,
        )

    def _stamp(self, peer: int, nbytes: int, notif: bytes) -> bytes:
        """``notif`` as sent with ``nbytes`` to world rank ``peer``: with the
        link limit on, stamped with its arrival time over the limited link.
        Logs the transfer when the transfer log is on."""
        pacer = self.__dict__.get("_pacer")
        xferlog = self.__dict__.get("_xferlog")
        if pacer is None and xferlog is None:
            return notif
        with self._post_lock():
            now = time.monotonic_ns()
            arrival = now if pacer is None else pacer.arrival_ns(nbytes, now)
            if xferlog is not None:
                xferlog.add("S", now, arrival, peer, nbytes, notif)
        if pacer is None:
            return notif
        return link_pacer.stamp(
            notif, arrival, nbytes if self.__dict__.get("_stamp_bytes") else None
        )

    def _post_write(self, write: QueuedWrite) -> str:
        """Post ``write`` now, or queue it behind the WRITE in flight to its
        peer when ``AFD_NIXL_SERIAL_WRITES`` is on. Either way it stays in
        ``_writes`` of its slot until it is seen complete, so the waits on a
        slot cover a queued WRITE as well. The link limit counts the WRITE's
        bytes when it is issued here, queued or not."""
        stamped = self._stamp(
            write.peer, sum(size for _, size, _ in write.src), write.notif
        )
        if stamped is not write.notif:
            write = replace(write, notif=stamped)
        if _SERIAL_WRITES and write.peer in self._active_write:
            self._queued_writes.setdefault(write.peer, deque()).append(write)
            self._writes.setdefault(write.slot, []).append(write)
            _mark(f"afd_nixl.write_queued[{write.slot}:{write.peer}]")
            return XFER_QUEUED
        return self._start_write(write)

    def _start_write(self, write: QueuedWrite) -> str:
        assert self.agent is not None
        handle = self.agent.initialize_xfer(
            "WRITE",
            self.agent.get_xfer_descs(write.src, NIXL_MEM_TYPE),
            self.agent.get_xfer_descs(write.dst, NIXL_MEM_TYPE),
            self._peer_agents[write.peer],
            b"" if _EAGER_NOTIF else write.notif,
        )
        if _ATTN_POST_STAY_S and not self.is_ffn:
            time.sleep(_ATTN_POST_STAY_S)
        log = bool(hostlog.HOSTLOG_PATH)
        start = time.perf_counter_ns() if log else 0
        state = self.agent.transfer(handle)
        post_ns = time.perf_counter_ns() - start if log else 0
        if _EAGER_NOTIF and state != XFER_FAILED:
            self.agent.send_notif(self._peer_agents[write.peer], write.notif)
        if log:
            hostlog.note(hostlog.WRITE_POSTED, write.peer, post_ns)
        notif = write.notif.decode()
        _mark(f"afd_nixl.write_post[{write.slot}:{notif}:{write.peer}]")
        if state == XFER_FAILED:
            raise RuntimeError(f"NIXL WRITE to world rank {write.peer} failed to post")
        with self._post_lock():
            self._writes.setdefault(write.slot, []).append(handle)
            # AFD_NIXL_SEND_SERVICE: the send thread checks what it posts.
            if _SEND_SERVICE:
                sender = self._sender
                if sender is not None and threading.get_ident() == sender.thread.ident:
                    sender.owned[handle] = write.slot
        # A WRITE that completed at the post has sent its notification already
        # (NIXL sends it there; AFD_NIXL_EAGER_NOTIF: just above), so it holds
        # nothing back.
        if _SERIAL_WRITES and state != XFER_DONE:
            self._active_write[write.peer] = handle
        return state

    def _post_lock(self) -> contextlib.AbstractContextManager[Any]:
        """The lock around the bookkeeping of a post: the connector lock when
        the send thread posts without holding it (AFD_NIXL_SEND_UNLOCKED; a
        caller on the model thread holds it already and takes it again, the
        lock being reentrant), else nothing, the caller holding it."""
        if _SEND_UNLOCKED:
            return self._lock
        return contextlib.nullcontext()

    def _start_queued_writes(self, done: list[Any]) -> None:
        """``AFD_NIXL_SERIAL_WRITES``: the WRITEs of ``done`` have completed;
        post the queued WRITEs of each of their peers, in the order they were
        issued, up to the first that stays in flight."""
        for peer, handle in list(self._active_write.items()):
            if not any(handle is finished for finished in done):
                continue
            del self._active_write[peer]
            queue = self._queued_writes.get(peer)
            while queue and peer not in self._active_write:
                write = queue.popleft()
                waiting = self._writes[write.slot]
                waiting.remove(write)
                if not waiting:
                    del self._writes[write.slot]
                self._start_write(write)

    def _service_writes(self, acc: list[int] | None = None) -> None:
        """Make progress without blocking: post the partial sums whose experts
        kernel has finished and release the WRITEs that have completed.

        NIXL sends the notification of a WRITE that was still in flight when
        it was posted only once its state is checked, so every host wait
        calls this in its loop and the peers see the rows promptly.
        ``acc``: a peer wait's sums for AFD_HOSTLOG (``_ACC_*``).
        """
        if acc is None:
            with self._lock:
                self._service_writes_locked()
            return
        start = time.perf_counter_ns()
        with self._lock:
            locked = time.perf_counter_ns()
            self._service_writes_locked(acc)
        acc[_ACC_LOCK] += locked - start
        acc[_ACC_SERVICE] += time.perf_counter_ns() - start

    def _service_writes_locked(self, acc: list[int] | None = None) -> None:
        assert self.agent is not None
        # The staging copies are in stage order on one compute stream, so
        # the first unfinished one blocks the later ones as well.
        while self._pending_combines and self._pending_combines[0].ready.query():
            self._post_combine(self._pending_combines.pop(0))
        done: list[Any] = []
        # AFD_NIXL_SEND_SERVICE: the send thread checks the WRITEs it owns.
        owned = self._sender.owned if _SEND_SERVICE and self._sender is not None else {}
        for slot, handles in list(self._writes.items()):
            remaining: list[Any] = []
            for handle in handles:
                if isinstance(handle, QueuedWrite) or (owned and handle in owned):
                    remaining.append(handle)
                    continue
                if acc is None:
                    state = self.agent.check_xfer_state(handle)
                else:
                    checked = time.perf_counter_ns()
                    state = self.agent.check_xfer_state(handle)
                    acc[_ACC_CHECK] += time.perf_counter_ns() - checked
                if state == XFER_IN_FLIGHT:
                    remaining.append(handle)
                elif state == XFER_DONE:
                    self.agent.release_xfer_handle(handle)
                    done.append(handle)
                    _mark(f"afd_nixl.write_done[{slot}]")
                else:
                    raise RuntimeError(f"NIXL WRITE ended in state {state}")
            if remaining:
                self._writes[slot] = remaining
            else:
                del self._writes[slot]
        if _SERIAL_WRITES and done:
            self._start_queued_writes(done)

    def _wait_until(
        self, done: Callable[[], bool], what: str, acc: list[int] | None = None
    ) -> None:
        """Poll ``done`` (servicing the WRITEs meanwhile) until it holds.
        ``acc`` (AFD_HOSTLOG, a peer wait): sums what the passes did and writes
        them when the wait ends (hostlog kinds 24-26)."""
        start = time.monotonic()
        deadline = start + TRANSFER_TIMEOUT_S
        report = start + _DEBUG_WAIT_S
        start_ns = time.monotonic_ns() if _WAITLOG_PATH or _STAGELOG_PATH else 0
        while True:
            if acc is None:
                self._service_writes()
                finished = done()
            else:
                passed = time.perf_counter_ns()
                acc[_ACC_PASSES] += 1
                self._service_writes(acc)
                finished = done()
                acc[_ACC_LAST] = time.perf_counter_ns() - passed
            # After done(): a send thread job it saw finish has recorded its
            # error by then.
            if self._send_error is not None:
                raise RuntimeError(
                    "NIXL routed connector: the send thread failed"
                ) from self._send_error
            if finished:
                if acc is not None:
                    hostlog.note(
                        hostlog.WAIT_PASSES, acc[_ACC_PASSES], acc[_ACC_SERVICE]
                    )
                    hostlog.note(hostlog.WAIT_LOCKS, acc[_ACC_LOCK], acc[_ACC_CHECK])
                    hostlog.note(hostlog.WAIT_NOTIFS, acc[_ACC_NOTIFS], acc[_ACC_LAST])
                if _WAITLOG_PATH:
                    _waitlog_add(start_ns, what)
                stagelog = self.__dict__.get("_stagelog")
                if stagelog is not None:
                    stagelog.add_wait(time.monotonic_ns() - start_ns)
                if _DEBUG and time.monotonic() - start > _DEBUG_WAIT_S:
                    self._dbg_always(
                        "%s done after %.1f s", what, time.monotonic() - start
                    )
                return
            sender = self._sender if _SEND_SERVICE else None
            if self._sending or (sender is not None and sender.owned):
                # Let a send thread job (or its checks) take the GIL (see the
                # settings).
                time.sleep(0)
            if _DEBUG and time.monotonic() > report:
                report += _DEBUG_WAIT_S
                agent = self.agent
                owned = sender.owned if sender is not None else {}
                with self._lock:
                    writes = (
                        {
                            slot: [
                                XFER_QUEUED
                                if isinstance(h, QueuedWrite)
                                # The send thread may be checking it right now.
                                else "SENDER"
                                if h in owned
                                else agent.check_xfer_state(h)
                                for h in hs
                            ]
                            for slot, hs in self._writes.items()
                        }
                        if agent is not None
                        else {}
                    )
                    sending = dict(self._sending)
                self._dbg_always(
                    "still waiting %s for %.1f s: writes=%s pending_combines=%s "
                    "sending=%s unconsumed_notifs=%s",
                    what,
                    time.monotonic() - start,
                    writes,
                    [
                        (p.slot, p.notif, p.ready.query())
                        for p in self._pending_combines
                    ],
                    sending,
                    {k: v for k, v in self._notifs.items() if v},
                )
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"NIXL routed connector: {what} did not finish in time"
                )

    def _wait_event(self, event: torch.cuda.Event, what: str) -> None:
        self._wait_until(event.query, what)

    def _finish_writes(self, slot: int | None = None) -> None:
        """Wait until the WRITEs of ``slot`` (or of every slot) have completed,
        those still with the send thread included."""

        def done() -> bool:
            with self._lock:
                if _SEND_SERVICE and self._sender is not None:
                    # Check them here instead of waiting for the send thread,
                    # which may be waiting for a later job's CUDA event.
                    self._sender.take_back(slot)
                if slot is None:
                    return not self._writes and not self._sending
                return slot not in self._writes and slot not in self._sending

        self._wait_until(done, "WRITE")

    def _hand_over(self, slot: int, post: Callable[[], None], seq: int = -1) -> None:
        """``AFD_NIXL_SEND_THREAD``: have the send thread run ``post`` once the
        work queued so far on the current stream has run (``seq``: the plan
        seq, for AFD_HOSTLOG)."""
        event = None
        if self.device.type == "cuda":
            event = torch.cuda.Event(blocking=True)
            event.record(torch.cuda.current_stream(self.device))
        if self._sender is None:
            self._sender = _SendThread(self)
        with self._lock:
            self._sending[slot] = self._sending.get(slot, 0) + 1
        self._sender.jobs.put((slot, event, post, seq))

    def _collect_notifs(self, acc: list[int] | None = None) -> None:
        """Move the notifications NIXL has received into ``_notifs``. With the
        link limit on, a stamped notification goes in only once its arrival
        time has come (until then the rows it announces count as still on the
        link). ``acc``: a peer wait's sums for AFD_HOSTLOG (``_ACC_*``)."""
        assert self.agent is not None
        held = self.__dict__.get("_held_notifs")
        xferlog = self.__dict__.get("_xferlog")
        if acc is None:
            with self._lock:
                new = self.agent.get_new_notifs()
        else:
            start = time.perf_counter_ns()
            with self._lock:
                locked = time.perf_counter_ns()
                new = self.agent.get_new_notifs()
            acc[_ACC_LOCK] += locked - start
            acc[_ACC_NOTIFS] += time.perf_counter_ns() - locked
        for name, notifs in new.items():
            self._dbg("notifs from %s: %s", name, notifs)
            for notif in notifs:
                _mark(f"afd_nixl.notif_in[{notif.decode()}:{name}]")
            if held is None and xferlog is None:
                self._notifs.setdefault(name, []).extend(notifs)
                continue
            for notif in notifs:
                body, arrival, nbytes = link_pacer.split_bytes(notif)
                if held is not None and arrival is not None:
                    if nbytes and (recv := _kv_recv_link()) is not None:
                        if getattr(recv, "share", 0) and self._pacer is not None:
                            # VLLM_NIXL_KV_RECV_PACE_SHARE: a share of the link
                            # next to the KV READs; the peer sends at this
                            # rank's own pace setting.
                            arrival = recv.share_arrival_ns(
                                nbytes, arrival, self._pacer.rate
                            )
                            held.append((arrival, name, body))
                            continue
                        # On the inbound link from when its first byte would
                        # have come, behind what the link carries before.
                        start = arrival - int(nbytes / recv.rate)
                        arrival = max(arrival, recv.arrival_ns(nbytes, start))
                    held.append((arrival, name, body))
                    continue
                if xferlog is not None:
                    now = time.monotonic_ns()
                    xferlog.add("R", now, now, name, 0, body)
                self._notifs.setdefault(name, []).append(body)
        if held:
            now = time.monotonic_ns()
            due = [item for item in held if item[0] <= now]
            if due:
                held[:] = [item for item in held if item[0] > now]
                for arrival, name, body in due:
                    if xferlog is not None:
                        xferlog.add("R", now, arrival, name, 0, body)
                    self._notifs.setdefault(name, []).append(body)

    def _wait_notifs(
        self,
        expected: dict[int, bytes],
        kv_gap: bool = False,
        values: dict[int, bytes] | None = None,
    ) -> None:
        """Wait for ``expected[peer]`` from every listed peer (world rank).

        ``kv_gap``: this is an Attention rank waiting for partial sums; the
        paced KV pull is told (see ``_kv_inbound_wait``). ``values``: the
        notifications are ``<expected[peer]>:<fields>``, the fields go to
        ``values[peer]``.
        """
        missing = {self._peer_agents[peer]: notif for peer, notif in expected.items()}
        peers = {self._peer_agents[peer]: peer for peer in expected}
        if values is not None:
            missing = {name: notif + b":" for name, notif in missing.items()}
        if kv_gap:
            _kv_inbound_wait()
        acc = [0] * (_ACC_LAST + 1) if hostlog.HOSTLOG_PATH else None

        def done() -> bool:
            self._collect_notifs(acc)
            if values is None:
                for name in [
                    n for n in missing if missing[n] in self._notifs.get(n, [])
                ]:
                    self._notifs[name].remove(missing.pop(name))
                    if acc is not None:
                        hostlog.note(hostlog.NOTIF_SEEN, peers[name], acc[_ACC_PASSES])
            else:
                for name in list(missing):
                    head = missing[name]
                    notifs = self._notifs.get(name, [])
                    for notif in notifs:
                        if notif.startswith(head):
                            notifs.remove(notif)
                            values[peers[name]] = notif[len(head) :]
                            del missing[name]
                            if acc is not None:
                                hostlog.note(
                                    hostlog.NOTIF_SEEN, peers[name], acc[_ACC_PASSES]
                                )
                            break
            if kv_gap and missing:
                _kv_inbound_poll()
            return not missing

        self._wait_until(done, f"notification from {sorted(missing)}", acc)

    def _wait_counts(
        self, prefix: bytes, peers: list[int]
    ) -> dict[int, tuple[int, int | None, int | None, int | None]]:
        """Wait for the notification ``<prefix><rows>[:<bytes>[:<level>
        [:<wanted level>]]]`` from every world rank of ``peers`` and return
        the row count and, for delta dispatch rows, the bytes, the format
        level and the level wanted for the next step (two_slo) each one
        announced."""
        missing = {self._peer_agents[peer]: peer for peer in peers}
        counts: dict[int, tuple[int, int | None, int | None, int | None]] = {}
        acc = [0] * (_ACC_LAST + 1) if hostlog.HOSTLOG_PATH else None

        def done() -> bool:
            self._collect_notifs(acc)
            for name in list(missing):
                notifs = self._notifs.get(name, [])
                for notif in notifs:
                    if notif.startswith(prefix):
                        notifs.remove(notif)
                        fields = [int(f) for f in notif[len(prefix) :].split(b":")]
                        size = fields[1] if len(fields) > 1 else None
                        level = fields[2] if len(fields) > 2 else None
                        want = fields[3] if len(fields) > 3 else None
                        peer = missing.pop(name)
                        counts[peer] = (fields[0], size, level, want)
                        if acc is not None:
                            hostlog.note(hostlog.NOTIF_SEEN, peer, acc[_ACC_PASSES])
                        break
            return not missing

        self._wait_until(done, f"notification {prefix!r} from {sorted(missing)}", acc)
        return counts

    def _gather_rows(self, parts: list[torch.Tensor], out: torch.Tensor) -> None:
        """Copy ``parts`` (regions of the pinned NIXL buffers) one after
        another into ``out`` on the current stream, asynchronously like a
        kernel."""
        offset = 0
        for part in parts:
            out[offset : offset + part.shape[0]].copy_(part, non_blocking=True)
            offset += part.shape[0]

    # ------------------------------------------------- attention data path
    @staticmethod
    def _host_staging(
        share: torch.Tensor, peers: int, pin: bool
    ) -> _HostStaging | None:
        """The host block for the shares shaped like ``share`` of ``peers``
        peers: as many entries as joining can ever pay for (None if none)."""
        unit = share[0].numel() * share.element_size()
        entries = min(
            share.shape[0] * peers,
            _HOST_GATHER_BYTES_PER_COPY * (peers - _HOST_GATHER_JOIN_COPIES) // unit,
        )
        if entries <= 0:
            return None
        return _HostStaging(
            torch.empty(
                (entries, *share.shape[1:]),
                dtype=share.dtype,
                device="cpu",
                pin_memory=pin,
            )
        )

    def _gather_shares(
        self,
        shares: list[torch.Tensor],
        sizes: list[int],
        out: torch.Tensor,
        staging: _HostStaging | None,
    ) -> None:
        """Copy the first ``sizes[p]`` entries (rows, or bytes of a flat
        share) of every peer's share one after another into the head of
        ``out`` on the current stream, asynchronously like a kernel.

        With ``staging``, more than ``_HOST_GATHER_JOIN_COPIES`` shares that
        are small enough (``_HOST_GATHER_BYTES_PER_COPY`` per copy call saved
        beyond those) are joined in the host block first and take one copy; a
        block whose previous copy has not run yet is left alone and the shares
        go one by one, as without ``staging``."""
        live = [(share, n) for share, n in zip(shares, sizes, strict=True) if n]
        if not live:
            return
        saved = len(live) - _HOST_GATHER_JOIN_COPIES
        if staging is not None and saved > 0:
            total = sum(n for _, n in live)
            if (
                total * staging.unit <= _HOST_GATHER_BYTES_PER_COPY * saved
                and total <= staging.block.shape[0]
                and staging.free()
            ):
                host = staging.block.narrow(0, 0, total)
                torch.cat([share.narrow(0, 0, n) for share, n in live], out=host)
                out.narrow(0, 0, total).copy_(host, non_blocking=True)
                if out.is_cuda:
                    if staging.copied is None:
                        staging.copied = torch.cuda.Event()
                    staging.copied.record(torch.cuda.current_stream(out.device))
                return
        offset = 0
        for share, n in live:
            out.narrow(0, offset, n).copy_(share.narrow(0, 0, n), non_blocking=True)
            offset += n

    # ---------------------------------------------------- AFD_NIXL_STAGELOG
    def _stage_received(self, stage: int) -> None:
        """Attention: the partial sums of the stage's last MoE layer are in;
        the stage of the next MoE layer starts."""
        assert self._stagelog is not None
        self._open_stages[stage] = self._stagelog.open(
            torch.cuda.current_stream(self.device),
            self._stage_layer.get(stage, -2),
        )

    def _stage_dispatched(
        self,
        stage: int,
        layer: int,
        plan: P2pAll2AllPlan,
        level: int,
        stream: torch.cuda.Stream,
    ) -> None:
        """Attention: the stage's rows are packed on ``stream``."""
        stagelog = self._stagelog
        assert stagelog is not None
        self._stage_layer[stage] = layer
        stage_open = self._open_stages.pop(stage, None)
        if stage_open is None or stage_open.prev_layer + 1 != layer:
            # The first MoE layer of a step: nothing was received before it.
            return
        stage_open.end = torch.cuda.Event(enable_timing=True)
        stage_open.end.record(stream)
        waited = stagelog.waited() - stage_open.waited_ns
        cpu = time.monotonic_ns() - stage_open.start_ns - waited
        stage_open.fields = [
            0, layer, stage, plan.seq, stage_open.start_ns, cpu,
            0, 0, 0, 0, plan.num_tokens, -1, level,
        ]  # fmt: skip
        self._open_stages[stage] = stage_open

    def _stage_waiting(self, stage: int) -> None:
        """Attention: the stage is about to wait for its partial sums (its
        shared experts are enqueued)."""
        stagelog = self._stagelog
        assert stagelog is not None
        stage_open = self._open_stages.pop(stage, None)
        if stage_open is None or stage_open.end is None:
            return
        assert stage_open.fields is not None
        end_full = torch.cuda.Event(enable_timing=True)
        end_full.record(torch.cuda.current_stream(self.device))
        waited = stagelog.waited() - stage_open.waited_ns
        stage_open.fields[6] = time.monotonic_ns() - stage_open.start_ns - waited
        stage_open.fields[7] = waited
        if stage_open.sub is not None:
            stagelog.add_sub(stage_open)
        stagelog.finish(stage_open.fields, stage_open.start, [stage_open.end, end_full])

    def stage_mark(self, stage: int, mark: int) -> None:
        """AFD_NIXL_STAGELOG_SUB: the host clock at STAGELOG_SUB_MARKS[mark]
        for the open stage of ``stage`` (also called by the model)."""
        stage_open = self._open_stages.get(stage)
        if stage_open is not None and stage_open.sub is not None:
            stage_open.sub[mark] = time.monotonic_ns()

    def _post_packed(
        self,
        stage: int,
        stream: torch.cuda.Stream,
        post: Callable[[], None],
        seq: int = -1,
    ) -> None:
        """Run ``post`` (the stage's WRITEs) once the packing queued on
        ``stream`` has landed in the pinned send buffers: on the send thread
        (``AFD_NIXL_SEND_THREAD``), else here after polling for it."""
        if _SEND_THREAD:
            self._hand_over(stage, post, seq)
            return
        packed_done = torch.cuda.Event()
        packed_done.record(stream)
        self._wait_event(packed_done, "packing")
        with self._lock:
            post()

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        """Pack this stage's rows by FFN rank and WRITE each FFN its share."""
        if self.engine is None:
            raise RuntimeError("routed connector is not initialized")
        topk_ids: torch.Tensor | None = kwargs.get("topk_ids")
        topk_weights: torch.Tensor | None = kwargs.get("topk_weights")
        if topk_ids is None or topk_weights is None:
            raise ValueError("routed send_attn_output needs topk_ids and topk_weights")
        stage = int(context.metadata.stage_idx)
        if stage in self._nixl_pending:
            raise RuntimeError(f"stage {stage} already has a dispatch in flight")
        if stage >= self.num_slots:
            raise RuntimeError(
                f"stage {stage} but the connector has {self.num_slots} micro-batch "
                "slots (--enable-dbo / --ubatch-size)",
            )
        # A token goes to an FFN rank at most once, so a peer's region of
        # max_tokens rows holds the share of any stage up to max_tokens.
        if hidden_states.shape[0] > self.max_tokens:
            raise RuntimeError(
                f"{hidden_states.shape[0]} tokens exceed the NIXL regions of "
                f"{self.max_tokens} rows (max_num_batched_tokens)",
            )
        if self.delta_dispatch.enabled:
            self._send_attn_delta(hidden_states, stage, topk_ids, topk_weights, kwargs)
            return
        tensors = [
            hidden_states,
            topk_ids.to(_IDS_DTYPE),
            topk_weights.to(_WEIGHTS_DTYPE),
        ]
        engine = self.engine
        # Under micro-batching the plan and the packing go on the
        # communication stream (after this stage's attention), so the other
        # stages' attention kernels on the compute stream are not queued
        # behind them. Without it: no-ops.
        dbo_switch_to_comm_sync()
        stream = torch.cuda.current_stream(self.device)
        # The plan is the only dependency of the dispatch on this stage's
        # attention; the host waits for its kernels here (polling, so the
        # WRITEs of the other stages keep completing), copies its own per-FFN
        # counts and never hands the CPU away before the rows are on the
        # wire. The FFN ranks learn the counts from the notifications.
        if hostlog.HOSTLOG_PATH and hostlog.first_plan_pending:
            hostlog.first_plan(stage, int(context.metadata.layer_idx))
        pending = self._begin_plan(tensors[1], stage, context.metadata.layer_idx)
        planned = torch.cuda.Event()
        planned.record(stream)
        with _profile_range(f"afd_nixl.plan_wait[{stage}]"):
            self._wait_event(planned, "plan")
        plan = engine.finish_plan_local(pending)
        self._dbg_plan = plan.seq
        self._dbg(
            "A send stage=%d seq=%d tokens=%d send=%s",
            stage,
            plan.seq,
            plan.num_tokens,
            plan.send_counts,
        )
        # This stage's block of the send buffers: a token is packed once per
        # FFN rank it visits, so a stage packs up to ffn_size * max_tokens
        # rows. Its previous WRITEs were completed in recv_ffn_output before
        # the stage came round again, or (AFD_NIXL_WAIT_AT_PACK) just below
        # (and the copy out of its pack buffers before those WRITEs were
        # posted).
        block_rows = self.ffn_size * self.max_tokens
        block = slice(stage * block_rows, (stage + 1) * block_rows)
        send_rows = [t[block] for t in self._rows]
        pack_rows = [t[block] for t in self._pack]
        if _WAIT_AT_PACK:
            with _profile_range(f"afd_nixl.dispatch_finish[{stage}]"):
                self._finish_writes(stage)
        with _profile_range(f"afd_nixl.dispatch_write[{stage}]"):
            # Destination-major packing, as the NCCL engine's dispatch does,
            # into the GPU pack buffers, then copied into the pinned send
            # buffers on the same stream.
            n = plan.num_send
            for i, (src, packed, sent) in enumerate(
                zip(tensors, pack_rows, send_rows, strict=True)
            ):
                torch.index_select(src, 0, plan.perm, out=packed[:n])
                if i == 1:
                    self._mask_copied_ids(packed, stage, plan, pending)
                sent[:n].copy_(packed[:n], non_blocking=True)
            # (address, row bytes) of the first row of the stage's block.
            sources = [
                (t.data_ptr(), t.stride(0) * t.element_size()) for t in send_rows
            ]
            if _kv_pacer is not None and _kv_pacer.dispatch_counted:
                _kv_pacer.on_outbound_dispatch(
                    n * sum(rb for _, rb in sources),
                    n,
                    self.attn_size,
                    self.ffn_size,
                    *self._expert_shape,
                )

            def post() -> None:
                offset = 0
                for ffn in range(self.ffn_size):
                    count = plan.send_counts[ffn]
                    # Every FFN rank hears from every Attention rank for every
                    # stage; the notification carries the row count.
                    notif = f"d{plan.seq}:{count}".encode()
                    if count:
                        self._write(
                            stage,
                            ffn,
                            [(addr + offset * rb, rb) for addr, rb in sources],
                            self._region_row(stage, self.attn_size),
                            count,
                            notif,
                        )
                    else:
                        assert self.agent is not None
                        self.agent.send_notif(
                            self._peer_agents[ffn], self._stamp(ffn, 0, notif)
                        )
                        _mark(f"afd_nixl.write_post[{stage}:{notif.decode()}:{ffn}]")
                    offset += count

            if self.__dict__.get("_stagelog") is not None:
                self._stage_dispatched(
                    stage, int(context.metadata.layer_idx), plan, 0, stream
                )
            self._post_packed(stage, stream, post, plan.seq)
        # Back to the compute stream: the shared experts run while the rows
        # are on the wire.
        dbo_switch_to_compute()
        self._nixl_pending[stage] = plan

    def _delta_pack_views(
        self, stage: int, block: slice
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """The stage's block of the pack buffers, and its bytes and words
        flat, sliced once per stage (the aggregated engine's ``delta_packs``).
        Built on first use, so connectors set up without ``__init__`` in the
        tests have it as well."""
        views = self.__dict__.setdefault("_pack_views", {})
        got = views.get(stage)
        if got is None:
            rows = [t[block] for t in self._pack]
            got = views[stage] = (rows, rows[0].view(-1), rows[3].view(-1))
        return got

    def _send_views(
        self, stage: int, block: slice
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """``AFD_NIXL_PACK_DIRECT``: the stage's block of the send buffers,
        and its bytes and words flat, sliced once per stage."""
        views = self.__dict__.setdefault("_send_block_views", {})
        got = views.get(stage)
        if got is None:
            rows = [t[block] for t in self._rows]
            got = views[stage] = (rows, rows[0].view(-1), rows[3].view(-1))
        return got

    def _delta_row_range(self, level: int = 0) -> tuple[int, int]:
        """The smallest and largest row of the delta dispatch format
        ``level``, worked out once per level (the aggregated
        prepare/finalize's ``level_row_bytes``)."""
        ranges = self.__dict__.setdefault("_row_ranges", {})
        got = ranges.get(level)
        if got is None:
            fmt = self.levels[level].dispatch
            hidden = self.spec.hidden_size
            got = ranges[level] = (fmt.min_row_bytes(hidden), fmt.max_row_bytes(hidden))
        return got

    def _note_rowless_stage(self, seq: int) -> None:
        """[theseus plan22] two_slo: a stage that sends no rows gets no
        partial sums, so no agreed position. Every token sends a row, so it
        should not happen; the first ten are logged, all are counted (the
        count is logged on close)."""
        self.rowless_stages += 1
        if self.rowless_stages <= _ROWLESS_LOGGED:
            logger.warning(
                "AFD two_slo: stage with no rows on rank %d (seq %d)%s",
                self.role_rank,
                seq,
                "; later ones are only counted"
                if self.rowless_stages == _ROWLESS_LOGGED
                else "",
            )

    def _send_attn_delta(
        self,
        hidden_states: torch.Tensor,
        stage: int,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        kwargs: dict[str, Any],
    ) -> None:
        """Delta dispatch variant of ``send_attn_output``: same plan, packing
        streams and WRITEs, with the hidden rows encoded per row format."""
        assert self.engine is not None
        delta = self.delta_dispatch
        state: AttentionDeltaState | None = kwargs.get("delta")
        layer_idx = kwargs.get("layer_idx")
        src = hidden_states if delta.sends_x else kwargs.get("h_prime")
        if state is None or layer_idx is None or src is None:
            raise RuntimeError(
                "delta dispatch needs the model's states, the layer and h' "
                "(RoutedExpertsProxy passes them)",
            )
        ids = topk_ids.to(_IDS_DTYPE)
        weights = topk_weights.to(_WEIGHTS_DTYPE)
        engine = self.engine
        dbo_switch_to_comm_sync()
        stream = torch.cuda.current_stream(self.device)
        if hostlog.HOSTLOG_PATH and hostlog.first_plan_pending:
            hostlog.first_plan(stage, int(layer_idx))
        pending = self._begin_plan(ids, stage, int(layer_idx))
        # [theseus p2p_nixl adaptive] The level of this dispatch (the rows
        # are not counted yet: at most a row per token and FFN rank visited).
        level = 0
        switch = self.__dict__.get("_switch")
        if switch is not None:
            layer = int(layer_idx)
            rows = pending.num_tokens * min(self.spec.top_k, self.ffn_size)
            level = switch.choose(
                state.layers.position(layer),
                stage,
                lambda: state.level_bytes(layer, rows),
            )
        # Formats, byte offsets and per-FFN byte counts on the same stream,
        # before the event the host waits for anyway: the counts are in host
        # memory once it fires (no extra synchronization). With one row size
        # there is nothing to do here (the encode kernel picks the formats).
        packed = state.prepare(
            int(layer_idx), stage, pending.order, pending.num_tokens, level
        )
        planned = torch.cuda.Event()
        planned.record(stream)
        with _profile_range(f"afd_nixl.plan_wait[{stage}]"):
            self._wait_event(planned, "plan")
        plan = engine.finish_plan_local(pending)
        if (
            switch is not None
            and switch.wants_combine
            and not any(plan.send_counts[: self.ffn_size])
        ):
            self._note_rowless_stage(plan.seq)
        # Bytes per FFN rank: with one row size the row counts times the size
        # (no device work), else the totals ``prepare`` copied to host memory.
        totals = state.ffn_bytes(packed, plan.send_counts[: self.ffn_size])
        self._dbg_plan = plan.seq
        self._dbg(
            "A send stage=%d seq=%d tokens=%d send=%s bytes=%s",
            stage,
            plan.seq,
            plan.num_tokens,
            plan.send_counts,
            totals,
        )
        block_rows = self.ffn_size * self.max_tokens
        block = slice(stage * block_rows, (stage + 1) * block_rows)
        # AFD_NIXL_PACK_DIRECT: the words and the routing columns go straight
        # into the send buffers, unless the ids need the expert copies' mask.
        direct = _PACK_DIRECT and stage not in self._copy_rank_of
        if direct:
            send_rows, send_bytes, send_words = self._send_views(stage, block)
        else:
            send_rows = [t[block] for t in self._rows]
            send_bytes = send_rows[0].view(-1)
        pack_rows, pack_bytes, pack_words = self._delta_pack_views(stage, block)
        n, total = plan.num_send, sum(totals)
        if _kv_pacer is not None and _kv_pacer.dispatch_counted:
            _kv_pacer.on_outbound_dispatch(
                total + n * sum(t.stride(0) * t.element_size() for t in send_rows[1:]),
                n,
                self.attn_size,
                self.ffn_size,
                *self._expert_shape,
            )
        if _WAIT_AT_PACK:
            # Before anything is written into the stage's send buffers (the
            # copies, or the kernels of AFD_NIXL_PACK_DIRECT).
            with _profile_range(f"afd_nixl.dispatch_finish[{stage}]"):
                self._finish_writes(stage)
        with _profile_range(f"afd_nixl.dispatch_write[{stage}]"):
            if direct:
                # Rows packed destination-major into the GPU pack buffer and
                # copied over, their words and the routing columns written
                # into the send buffers by the kernels themselves.
                state.encode(packed, src, n, pack_bytes, send_words, self.role_rank)
                send_bytes[:total].copy_(pack_bytes[:total], non_blocking=True)
                gather_routing(plan.perm, ids, weights, send_rows[1], send_rows[2])
            else:
                # Rows (and their words) packed destination-major in one
                # kernel into the GPU pack buffers, the routing columns as in
                # the plain path, then everything copied into the pinned send
                # buffers.
                state.encode(packed, src, n, pack_bytes, pack_words, self.role_rank)
                send_bytes[:total].copy_(pack_bytes[:total], non_blocking=True)
                for i, column in ((1, ids), (2, weights)):
                    torch.index_select(column, 0, plan.perm, out=pack_rows[i][:n])
                    if i == 1:
                        self._mask_copied_ids(pack_rows[1], stage, plan, pending)
                    send_rows[i][:n].copy_(pack_rows[i][:n], non_blocking=True)
                send_rows[3][:n].copy_(pack_rows[3][:n], non_blocking=True)

            def post() -> None:
                row_offset = byte_offset = 0
                for ffn in range(self.ffn_size):
                    count, nbytes = plan.send_counts[ffn], totals[ffn]
                    notif = f"d{plan.seq}:{count}:{nbytes}".encode()
                    if switch is not None:
                        notif += f":{level}".encode()
                        if switch.wants_combine:
                            # [theseus plan22] two_slo: the position it wants.
                            notif += f":{switch.want}".encode()
                    if count:
                        spans = [(send_bytes.data_ptr() + byte_offset, nbytes)] + [
                            (
                                t.data_ptr()
                                + row_offset * t.stride(0) * t.element_size(),
                                count * t.stride(0) * t.element_size(),
                            )
                            for t in send_rows[1:]
                        ]
                        self._write_spans(
                            stage,
                            ffn,
                            spans,
                            self._region_row(stage, self.attn_size),
                            notif,
                        )
                    else:
                        assert self.agent is not None
                        self.agent.send_notif(
                            self._peer_agents[ffn], self._stamp(ffn, 0, notif)
                        )
                        _mark(f"afd_nixl.write_post[{stage}:{notif.decode()}:{ffn}]")
                    row_offset += count
                    byte_offset += nbytes

            if self.__dict__.get("_stagelog") is not None:
                self._stage_dispatched(stage, int(layer_idx), plan, level, stream)
            self._post_packed(stage, stream, post, plan.seq)
        dbo_switch_to_compute()
        self._nixl_pending[stage] = plan
        self._delta_pending[stage] = (state, packed, n)

    def recv_ffn_output(
        self,
        ref_tensor: torch.Tensor,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Wait for the partial sums of this stage and accumulate them."""
        if self.engine is None or self._results is None:
            raise RuntimeError("routed connector is not initialized")
        # Let the other micro-batches compute and dispatch while this stage's
        # rows travel and its experts run; the shared experts of this stage
        # are already enqueued. Without micro-batches this is a no-op.
        stagelog = self.__dict__.get("_stagelog")
        if stagelog is not None:
            self._stage_waiting(int(ubatch_idx))
        dbo_yield()
        stage = int(ubatch_idx)
        plan = self._nixl_pending.pop(stage, None)
        if plan is None:
            raise RuntimeError(f"no dispatch in flight for stage {stage}")
        if ref_tensor.shape[0] != plan.num_tokens:
            raise ValueError(
                f"ref_tensor has {ref_tensor.shape[0]} rows, stage {stage} "
                f"dispatched {plan.num_tokens}",
            )
        if not _WAIT_AT_PACK:
            with _profile_range(f"afd_nixl.dispatch_finish[{stage}]"):
                self._finish_writes(stage)
        self._dbg("A wait combine stage=%d seq=%d", stage, plan.seq)
        with _profile_range(f"afd_nixl.combine_wait[{stage}]"):
            notif = f"c{plan.seq}".encode()
            # [theseus plan22] two_slo: the FFN ranks return the agreed
            # position with an FFN stage's time, its active experts and rows
            # (``:<ns>:<experts>:<rows>``, ns -1: none).
            switch = self.__dict__.get("_switch")
            returned: dict[int, bytes] | None = (
                {} if switch is not None and switch.wants_combine else None
            )
            if hostlog.HOSTLOG_PATH:
                hostlog.note(hostlog.COMBINE_WAIT, stage, plan.seq)
            self._wait_notifs(
                {ffn: notif for ffn in range(self.ffn_size) if plan.send_counts[ffn]},
                kv_gap=True,
                values=returned,
            )
            if hostlog.HOSTLOG_PATH:
                hostlog.note(hostlog.COMBINE_WAITED, stage, plan.seq)
            if returned and switch is not None:
                agreed = []
                for value in returned.values():
                    fields = [int(field) for field in value.split(b":")]
                    agreed.append(fields[0])
                    if len(fields) == 4 and _kv_pacer is not None:
                        _kv_pacer.on_ffn_sample(*fields[1:])
                switch.on_agreed(max(agreed))
        if stagelog is not None:
            self._stage_received(stage)
        sub = self._open_stages[stage].sub if _STAGELOG_SUB and stagelog else None
        # Gather the result regions of the stage back into the packed
        # (``plan.perm``) order, on the GPU.
        rows_per_region = self.max_tokens
        counts = plan.send_counts[: self.ffn_size]
        delta_pending = (
            self._delta_pending.pop(stage) if self.delta_dispatch.enabled else None
        )
        row_bytes = 0
        plain_row_bytes = self._results.shape[1] * self._results.element_size()
        # [theseus plan22] With the two_slo rule: the rows' bytes at every
        # level, for the paced KV pull's view of the positions.
        if delta_pending is not None:
            # The rows come back in the level they were sent with.
            state, packed, sent = delta_pending
            row_bytes = state.combine_row_bytes(packed.layer_pos, packed.level)
            switch = self.__dict__.get("_switch")
            if switch is not None and switch.wants_combine:
                sizes = self._combine_level_rows.get(packed.layer_pos)
                if sizes is None:
                    sizes = [
                        state.combine_row_bytes(packed.layer_pos, level)
                        or plain_row_bytes
                        for level in range(len(self.levels))
                    ]
                    self._combine_level_rows[packed.layer_pos] = sizes
                rows = sum(counts)
                level_bytes = [rows * size for size in sizes]
                switch.on_combine(level_bytes, packed.layer_pos)
        if row_bytes:
            # Combine compression: each FFN rank's rows are packed bytes at
            # the head of its region (the row size of this MoE layer); rebuilt
            # in fp32, they go into its states as they are, and are summed in
            # the model dtype.
            if sub is not None:
                sub[0] = time.monotonic_ns()
            _kv_inbound_gap(sum(counts) * row_bytes)
            if sub is not None:
                sub[1] = time.monotonic_ns()
            if ATTN_GRAPH_GATHER:
                graphed = self._combine_graphed(
                    stage, plan, counts, ref_tensor, delta_pending, sub
                )
                if graphed is not None:
                    return graphed
            data = torch.empty(
                sum(counts) * row_bytes, dtype=torch.uint8, device=self.device
            )
            self._gather_rows(
                [
                    self._results[(stage * self.ffn_size + ffn) * rows_per_region :][
                        :rows_per_region
                    ]
                    .view(torch.uint8)
                    .view(-1)[: count * row_bytes]
                    for ffn, count in enumerate(counts)
                ],
                data,
            )
            if packed.flat.is_cuda:
                # Allocated on the communication stream like ``perm`` below.
                packed.flat.record_stream(torch.cuda.current_stream(self.device))
            partials = state.decode_combine(
                stage, data, sent, packed.layer_pos, packed.level
            )
            state.after_combine(packed, sent, partials)
            back = partials.to(self._results.dtype)
        else:
            row_bytes = plain_row_bytes
            if sub is not None:
                sub[0] = time.monotonic_ns()
            _kv_inbound_gap(sum(counts) * row_bytes)
            if sub is not None:
                sub[1] = time.monotonic_ns()
            if ATTN_GRAPH_GATHER:
                graphed = self._combine_graphed(
                    stage, plan, counts, ref_tensor, delta_pending, sub
                )
                if graphed is not None:
                    return graphed
            back = torch.empty(
                (sum(counts), self._results.shape[1]),
                dtype=self._results.dtype,
                device=self.device,
            )
            self._gather_rows(
                [
                    self._results[(stage * self.ffn_size + ffn) * rows_per_region :][
                        :count
                    ]
                    for ffn, count in enumerate(counts)
                ],
                back,
            )
            if delta_pending is not None:
                # Delta dispatch: each FFN rank's partial sums into its
                # states, before they are summed.
                if packed.flat.is_cuda:
                    packed.flat.record_stream(torch.cuda.current_stream(self.device))
                state.after_combine(packed, sent, back)
        if sub is not None:
            sub[2] = time.monotonic_ns()
        output = torch.empty_like(ref_tensor)
        if plan.perm.is_cuda:
            # ``perm`` was allocated on the communication stream; the plan
            # may be released before the compute stream reads it below.
            plan.perm.record_stream(torch.cuda.current_stream(self.device))
        self.engine.combine_accumulate(plan, back, output)
        if sub is not None:
            sub[3] = time.monotonic_ns()
        return output

    def _combine_graphed(
        self,
        stage: int,
        plan: P2pAll2AllPlan,
        counts: list[int],
        ref_tensor: torch.Tensor,
        delta_pending: tuple[Any, Any, int] | None,
        sub: list[int] | None,
    ) -> torch.Tensor | None:
        """AFD_ATTN_GRAPH_GATHER: the rest of ``recv_ffn_output`` (gather,
        decode, delta states, sum) as one CUDA graph replay; None: do it
        eagerly (CPU tensors, no tokens, no more captures)."""
        if self.device.type != "cuda" or not plan.num_tokens:
            return None
        assert self._results is not None
        graphs = self.__dict__.get("_combine_graphs")
        if graphs is None:
            graphs = self._combine_graphs = CombineGraphs(
                self.num_slots,
                self.ffn_size,
                self.max_tokens,
                self._results,
                self.device,
            )
        fmt: tuple[int, int | None, bool] = (0, None, False)
        formats: list[tuple[int, int | None, bool]] = [fmt]
        state = None
        scale = 1.0
        if delta_pending is not None:
            delta_state, packed, _ = delta_pending
            fmt = delta_state.combine_format(packed.layer_pos, packed.level)
            formats = delta_state.combine_formats()
            state = delta_state.state_rows(packed.stage)
            scale = delta_state.scale
        if plan.perm.is_cuda:
            # Allocated on the communication stream, copied on this one.
            plan.perm.record_stream(torch.cuda.current_stream(self.device))
        output = graphs.run(
            stage,
            counts,
            plan.num_tokens,
            plan.perm,
            ref_tensor.dtype,
            fmt,
            formats,
            state,
            scale,
        )
        if output is not None and sub is not None:
            sub[2] = sub[3] = time.monotonic_ns()
        return output

    # ------------------------------------------------------- ffn data path
    def prefetch_attn_output(  # type: ignore[override]
        self, ubatch_idx: int = 0
    ) -> NixlPrefetch:
        """Pick the stage's stream and return without waiting; the counts
        come with the rows, which ``recv_attn_output`` waits for."""
        if self.engine is None:
            raise RuntimeError("routed connector is not initialized")
        stage = int(ubatch_idx)
        if stage >= self.num_slots:
            raise RuntimeError(
                f"stage {stage} but the connector has {self.num_slots} micro-batch "
                "slots (--enable-dbo / --ubatch-size)",
            )
        self._dbg_exchanges += 1
        self._dbg("F prefetch stage=%d #%d", stage, self._dbg_exchanges)
        self._service_writes()
        return NixlPrefetch(stage=stage, stream=self._stage_stream(stage))

    def _complete_prefetch(self, prefetched: NixlPrefetch) -> RoutedPrefetch:
        """Wait for every Attention rank's rows of the stage (their counts come
        with the notifications) and gather them on the stage stream."""
        assert self.engine is not None
        stage, stream = prefetched.stage, prefetched.stream
        # Plans are numbered identically on every rank (one per layer and
        # stage), so this stage's notifications carry this number.
        seq = self.engine.next_plan_seq()
        self._dbg_plan = seq
        if hostlog.HOSTLOG_PATH:
            hostlog.note(hostlog.DISPATCH_WAIT, stage, seq)
        with _profile_range(f"afd_nixl.dispatch_wait[{stage}]"):
            counts = self._wait_counts(
                f"d{seq}:".encode(),
                [self.ffn_size + attn for attn in range(self.attn_size)],
            )
        if hostlog.HOSTLOG_PATH:
            hostlog.note(hostlog.DISPATCH_WAITED, stage, seq)
        stagelog = self.__dict__.get("_stagelog")
        if stagelog is not None:
            # AFD_NIXL_STAGELOG: the FFN stage starts on the host.
            self._stage_host[stage] = (time.monotonic_ns(), stagelog.waited())
        attn_counts = [
            counts[self.ffn_size + attn][0] for attn in range(self.attn_size)
        ]
        # Delta dispatch: the byte count of every Attention rank's rows.
        attn_bytes = [counts[self.ffn_size + attn][1] for attn in range(self.attn_size)]
        delta = self.delta_dispatch.enabled
        if any((nbytes is None) == delta for nbytes in attn_bytes):
            raise RuntimeError(
                f"dispatch byte counts {attn_bytes} with delta dispatch "
                f"{self.delta_dispatch.mode}",
            )
        if delta:
            # [theseus p2p_nixl adaptive] One level for the rows of every
            # Attention rank that sent some.
            sent_levels = {
                counts[self.ffn_size + attn][2] or 0
                for attn, count in enumerate(attn_counts)
                if count
            }
            if len(sent_levels) > 1:
                raise NotImplementedError(
                    f"stage {stage} seq {seq}: rows in levels "
                    f"{sorted(sent_levels)} from several Attention ranks",
                )
            level = sent_levels.pop() if sent_levels else 0
            if level >= len(self.levels):
                raise RuntimeError(f"stage {stage} seq {seq}: level {level} sent")
            self._delta_level[stage] = level
            # [theseus plan22] two_slo: the last position wanted by the
            # Attention ranks, returned with the partial sums.
            positions = self.__dict__.get("_switch_positions")
            if positions is None:
                positions = switch_positions(
                    self._switch_settings, [lv.name for lv in self.levels]
                )
                self._switch_positions = positions
            agreed = agreed_level(
                [counts[self.ffn_size + attn][3] for attn in range(self.attn_size)],
                positions,
            )
            if agreed is not None:
                self._agreed[seq] = agreed
            # The rows' sizes lie between the level's smallest and largest
            # format (a host check, no GPU sync).
            low, high = self._delta_row_range(level)
            for count, nbytes in zip(attn_counts, attn_bytes, strict=True):
                assert nbytes is not None
                if not count * low <= nbytes <= count * high:
                    raise RuntimeError(
                        f"stage {stage} seq {seq}: {count} rows of {nbytes} bytes "
                        f"cannot be {self.levels[level].name} rows",
                    )
        plan = self.engine.recv_plan(stage, seq, [0] * self.ffn_size + attn_counts)
        self._dbg("F recv stage=%d seq=%d counts=%s", stage, plan.seq, attn_counts)
        # Gather the stage's receive regions into one block on the GPU grouped
        # by source rank, the order the NCCL engine's dispatch returns. With the
        # fixed-size launch the block is the head of the stage's fixed-size
        # buffer and the whole buffer goes on (recv_attn_output masks the
        # rest); the regions together are that size, so the block always
        # fits. The buffer is free once the experts of its previous use are
        # done (``_slot_consumed``).
        fixed = bool(self._fixed_received)
        received: list[torch.Tensor] = []
        with torch.cuda.stream(stream):
            consumed = self._slot_consumed.get(stage)
            if consumed is not None:
                stream.wait_event(consumed)
            for i, shares in enumerate(self._recv_shares[stage]):
                region = self._rows[i]
                staging = self._recv_staging[stage][i] if self._recv_staging else None
                if i == 0 and delta:
                    # Each Attention rank's rows are packed at the head of its
                    # region, at their own sizes.
                    sizes = [int(nbytes or 0) for nbytes in attn_bytes]
                    total = sum(sizes)
                    gather = (
                        self._fixed_received[stage][i].view(-1)
                        if fixed
                        else torch.empty(total, dtype=region.dtype, device=self.device)
                    )
                    self._gather_shares(shares, sizes, gather, staging)
                    received.append(gather[:total])
                    continue
                if fixed:
                    gather = self._fixed_received[stage][i]
                else:
                    gather = torch.empty(
                        (plan.num_recv, *region.shape[1:]),
                        dtype=region.dtype,
                        device=self.device,
                    )
                self._gather_shares(shares, attn_counts, gather, staging)
                received.append(gather)
                if i == 3 and delta:
                    self._delta_meta[stage] = gather[: plan.num_recv].view(-1)
            ready = torch.cuda.Event()
            ready.record(stream)
        return RoutedPrefetch(
            stage=stage,
            plan=plan,
            received=received,
            stream=stream,
            ready=ready,
            fixed=fixed,
        )

    def recv_attn_output(
        self,
        ubatch_idx: int = 0,
        prefetched: NixlPrefetch | RoutedPrefetch | None = None,
        **kwargs: Any,
    ) -> AFDA2FTransferPayload:
        stage = int(ubatch_idx)
        if prefetched is None:
            prefetched = self.prefetch_attn_output(stage)
        if isinstance(prefetched, NixlPrefetch):
            if prefetched.stage != stage:
                raise RuntimeError(
                    f"prefetched stage {prefetched.stage} consumed as stage {stage}",
                )
            prefetched = self._complete_prefetch(prefetched)
        payload = super().recv_attn_output(
            ubatch_idx=stage, prefetched=prefetched, **kwargs
        )
        level = self._delta_level.get(stage, 0)
        if self.delta_dispatch.enabled:
            # The words of the rows; the FFN model rebuilds the rows from them.
            assert self._ffn_model is not None
            self._ffn_model.model.ffn_delta.receive(
                stage, self._delta_meta.pop(stage), self._delta_level.pop(stage, 0)
            )
        stagelog = self.__dict__.get("_stagelog")
        if stagelog is not None and payload.topk_ids is not None:
            # AFD_NIXL_STAGELOG: the experts with a received row, counted
            # before the stage starts on the compute stream (the rows are in),
            # or in send_ffn_output (AFD_NIXL_STAGELOG_COUNT_LATE).
            stream = torch.cuda.current_stream(self.device)
            active = -1
            if not _STAGELOG_COUNT_LATE:
                active = stagelog.count_active(
                    payload.topk_ids, self.spec.num_experts, stream
                )
            stage_open = stagelog.open(stream)
            if _STAGELOG_COUNT_LATE:
                stage_open.topk_ids = payload.topk_ids
            host = self._stage_host.pop(stage, None)
            if host is not None:
                stage_open.start_ns, stage_open.waited_ns = host
            stage_open.active, stage_open.level = active, level
            self._open_stages[stage] = stage_open
        times = self.__dict__.get("_ffn_times")
        if times is not None and payload.topk_ids is not None:
            times.open(
                stage,
                payload.topk_ids,
                self.spec.num_experts,
                torch.cuda.current_stream(self.device),
            )
        return payload

    def _post_combine(self, pending: PendingCombineWrite) -> None:
        self._dbg("F post combine slot=%d notif=%s", pending.slot, pending.notif)
        with _profile_range(f"afd_nixl.combine_post[{pending.slot}]"):
            for peer, rows, num_rows, region_row in pending.shares:
                if pending.packed:
                    addr, row_bytes = rows
                    self._write_spans(
                        pending.slot,
                        peer,
                        [(addr, num_rows * row_bytes)],
                        region_row,
                        pending.notif,
                    )
                else:
                    self._write(
                        pending.slot, peer, [rows], region_row, num_rows, pending.notif
                    )

    def _flush_combines(self, slot: int | None = None) -> None:
        """Post the staged partial sums of ``slot`` (of every slot when None)
        and those staged before them, waiting for their experts kernels, then
        complete the slot's WRITEs."""
        targets = [
            pending
            for pending in self._pending_combines
            if slot is None or pending.slot == slot
        ]
        if targets:
            last = targets[-1]
            while True:
                head = self._pending_combines.pop(0)
                self._wait_event(head.ready, "experts kernel")
                with self._lock:
                    self._post_combine(head)
                if head is last:
                    break
        self._finish_writes(slot)

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        context: AFDTransferContext,
        **kwargs: Any,
    ) -> None:
        """Stage this stage's partial sums; they are WRITTEN once computed."""
        if self._results is None:
            raise RuntimeError("routed connector is not initialized")
        state = context.states
        if not isinstance(state, RoutedTransferState):
            raise RuntimeError("send_ffn_output needs the state of recv_attn_output")
        plan = state.plan
        if ffn_output.shape[0] > plan.num_recv:
            # Fixed-size launch: only the first num_recv rows are real.
            ffn_output = ffn_output[: plan.num_recv]
        if ffn_output.shape[0] != plan.num_recv:
            raise ValueError(
                f"ffn_output has {ffn_output.shape[0]} rows, stage "
                f"{plan.slot} received {plan.num_recv}",
            )
        slot = plan.slot
        # The slot's previous partial sums must have left the send buffer
        # before the staging copy is enqueued (long done: Attention has
        # consumed them before it sent this stage's rows).
        self._flush_combines(slot)
        base = slot * self.attn_size * self.max_tokens
        # The bytes of a compressed row of this layer, in the level the rows
        # came in (0: plain rows; no FFN-side states: delta dispatch off).
        ffn_delta = getattr(getattr(self._ffn_model, "model", None), "ffn_delta", None)
        row_bytes = 0 if ffn_delta is None else ffn_delta.combine_row_bytes(slot)
        if row_bytes:
            # The FFN model compressed the rows after the experts: stage the
            # bytes back to back at the head of the slot's block.
            assert self._ffn_model is not None
            data = self._ffn_model.model.ffn_delta.combine_bytes(slot, plan.num_recv)
            block = self._results[base : base + self.attn_size * self.max_tokens]
            staged = block.view(torch.uint8).view(-1)[: data.numel()]
        else:
            data = ffn_output
            staged = self._results[base : base + plan.num_recv]
        with _profile_range(f"afd_nixl.combine_stage[{slot}]"):
            # Under host staging into pinned host memory: asynchronous,
            # ``ready`` fires once it has landed.
            staged.copy_(data, non_blocking=True)
            stagelog = self.__dict__.get("_stagelog")
            times = self.__dict__.get("_ffn_times")
            ready = torch.cuda.Event(
                enable_timing=stagelog is not None or times is not None
            )
            ready.record(torch.cuda.current_stream(self.device))
            if times is not None:
                times.close(slot, ready, plan.num_recv)
        # The experts kernel that read the slot's gather buffers precedes
        # this copy on the compute stream.
        self._slot_consumed[slot] = ready
        shares: list[tuple[int, tuple[int, int], int, int]] = []
        addr = staged.data_ptr()
        packed = bool(row_bytes)
        if not packed:
            row_bytes = staged.stride(0) * staged.element_size()
        offset = 0
        for attn, count in enumerate(plan.recv_counts[self.ffn_size :]):
            if count:
                shares.append(
                    (
                        self.ffn_size + attn,
                        (addr + offset * row_bytes, row_bytes),
                        count,
                        self._region_row(slot, self.ffn_size),
                    )
                )
            offset += count
        agreed = self._agreed.pop(plan.seq, None)
        notif = f"c{plan.seq}"
        if agreed is not None:
            # two_slo: the agreed position and the latest stage measured.
            notif += f":{agreed}{times.last() if times is not None else ''}"
        pending = PendingCombineWrite(
            slot=slot,
            ready=ready,
            shares=shares,
            notif=notif.encode(),
            packed=packed,
        )
        if _SEND_THREAD:
            # The current stream is the one ``ready`` was recorded on.
            self._hand_over(slot, lambda: self._post_combine(pending), plan.seq)
        else:
            self._pending_combines.append(pending)
        self._dbg(
            "F staged combine slot=%d seq=%d rows=%d", slot, plan.seq, plan.num_recv
        )
        self._service_writes()
        stage_open = self._open_stages.pop(slot, None) if stagelog is not None else None
        waited = cpu = 0
        if stage_open is not None:
            assert stagelog is not None
            waited = stagelog.waited() - stage_open.waited_ns
            cpu = time.monotonic_ns() - stage_open.start_ns - waited
        # The late counts share one copy of the stage's ids.
        log_ids = None if stage_open is None else stage_open.topk_ids
        stream = torch.cuda.current_stream(self.device)
        ids = None
        if times is not None:
            ids = times.copy_ids(stream, users=1 if log_ids is None else 2)
        if ids is None and log_ids is not None:
            ids = self._id_blocks.copy(log_ids[: plan.num_recv], stream)
        if ids is not None:
            # The next gather into the slot's buffers waits for this copy.
            self._slot_consumed[slot] = ids.landed
        if stage_open is not None:
            assert stagelog is not None
            stagelog.finish(
                [
                    1,
                    int(context.metadata.layer_idx),
                    slot,
                    plan.seq,
                    stage_open.start_ns,
                    cpu,
                    cpu,
                    waited,
                    0,
                    0,
                    plan.num_recv,
                    -1,
                    stage_open.level,
                ],  # fmt: skip
                stage_open.start,
                [ready],
                stage_open.active,
                ids if log_ids is not None else None,
            )

    def flush_ffn_output(self) -> None:
        """Post every staged partial sum and complete every WRITE.

        Called after the last MoE layer of a forward (nothing polls after
        it) and at close.
        """
        if self.agent is None:
            return
        with _profile_range("afd_nixl.combine_flush"):
            self._flush_combines()


__all__ = ["NixlPrefetch", "NixlRoutedAFDConnector", "PendingCombineWrite"]

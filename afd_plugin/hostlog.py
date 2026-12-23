# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_HOSTLOG=<path prefix> (a measurement; unset: nothing changes): host
times of the Attention step boundary and of the NIXL send thread.

Every event is a record ``"<6q"``: kind, native thread id, wall-clock ns
(the clock of AFD_NIXL_WAITLOG and VLLM_UBATCH_TURNLOG), the thread's CPU
ns, a, b; appended to ``<prefix>.<pid>.bin``, kept in memory and written
4096 records at a time (and at exit).

Attention step boundary (``AFDAttentionModelRunner``, ``AFDUBatchWrapper``,
the routed NIXL connector):
  1  execute_model begins (the scheduler output is in; a = scheduled tokens)
  2  _prepare_inputs returned (the step's inputs are prepared)
  3  _run_ubatches begins (the micro-batch threads are about to start)
  4  the step's first dispatch plan begins (a = stage, b = MoE layer)
  5  sample_tokens returned (sampling done)
  6  execute_model returns
NIXL send thread (``_SendThread``, Attention and FFN; a = slot, b = the
plan seq of the stage's dispatch or combine, -1 for other jobs):
  10 a job is taken off the queue (the thread woke up)
  11 the job's CUDA event has completed (the GPU work it follows is done)
  12 the connector lock is held
  13 the job's post returned
With AFD_NIXL_SEND_SERVICE, what the send thread did between its previous
job and this one (written right after the job's 10; ns of
``time.perf_counter_ns`` and ``time.thread_time_ns``):
  14 a = passes over the WRITEs it posted, b = ns in the NIXL WRITE checks
     (``check_xfer_state``, which run without the GIL)
  15 a = wall ns of those passes, b = the thread's CPU ns in them (wall
     minus the checks bounds the time the passes held the GIL)
Every WRITE, by the thread that posts it (inside its job's 12 .. 13 for the
send thread):
  16 the WRITE is posted, its notification sent (a = the peer's world rank,
     b = ns in the NIXL post, ``transfer``)
The routed NIXL connector's waits for the peers (a = stage, b = plan seq):
  20 / 21 Attention: the wait for a stage's partial sums begins / ends
  22 / 23 FFN: the wait for a stage's rows (their counts) begins / ends
A stage's dispatch and combine on the two sides share the plan seq, so the
host times of one round trip can be matched across the processes.
What the waiting thread did during one of those waits (written right before
its 21 / 23, so they belong to the wait that ends there; ns of
``time.perf_counter_ns``):
  24 a = passes of the polling loop, b = ns in the WRITE servicing
     (``_service_writes``: the connector lock and the WRITE checks)
  25 a = ns waiting for the connector lock (WRITE servicing and notification
     collecting), b = ns in the NIXL WRITE checks (``check_xfer_state``)
  26 a = ns in the NIXL notification call (``get_new_notifs``), b = ns of the
     last pass (the one that found the last notification)
  27 a peer's notification was found (a = the peer's world rank, b = the pass
     it was found in); one per peer, before the wait's 24
"""

from __future__ import annotations

import atexit
import os
import struct
import threading
import time

HOSTLOG_PATH = os.environ.get("AFD_HOSTLOG", "")
_RECORD = struct.Struct("<6q")
_FLUSH_RECORDS = 4096

STEP_BEGIN = 1
INPUTS_READY = 2
UBATCH_START = 3
FIRST_PLAN = 4
SAMPLED = 5
STEP_END = 6
SEND_TAKEN = 10
SEND_GPU_DONE = 11
SEND_LOCKED = 12
SEND_POSTED = 13
SEND_SERVICE = 14
SEND_SERVICE_TIME = 15
WRITE_POSTED = 16
COMBINE_WAIT = 20
COMBINE_WAITED = 21
DISPATCH_WAIT = 22
DISPATCH_WAITED = 23
WAIT_PASSES = 24
WAIT_LOCKS = 25
WAIT_NOTIFS = 26
NOTIF_SEEN = 27

_buf: list[bytes] = []
_lock = threading.Lock()
_fd: int | None = None
# Set at a step's begin, cleared by its first dispatch plan.
first_plan_pending = False


def flush() -> None:
    global _fd
    with _lock:
        # Records appended by other threads meanwhile stay for the next one.
        n = len(_buf)
        if not n:
            return
        data = b"".join(_buf[:n])
        del _buf[:n]
        if _fd is None:
            _fd = os.open(
                f"{HOSTLOG_PATH}.{os.getpid()}.bin",
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o644,
            )
        os.write(_fd, data)


def note(kind: int, a: int = 0, b: int = 0) -> None:
    """Append one record (call only with AFD_HOSTLOG set)."""
    _buf.append(
        _RECORD.pack(
            kind,
            threading.get_native_id(),
            time.time_ns(),
            time.thread_time_ns(),
            a,
            b,
        )
    )
    if len(_buf) >= _FLUSH_RECORDS:
        flush()


def step_begin(tokens: int) -> None:
    global first_plan_pending
    first_plan_pending = True
    note(STEP_BEGIN, tokens)


def first_plan(stage: int, layer: int) -> None:
    global first_plan_pending
    first_plan_pending = False
    note(FIRST_PLAN, stage, layer)


if HOSTLOG_PATH:
    atexit.register(flush)

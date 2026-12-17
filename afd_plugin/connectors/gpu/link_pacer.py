# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Software link speed limit and transfer log for the NIXL connectors.

Meant for a single host whose ranks talk over loopback TCP, where the kernel
shaper (``tc``) is not available without root. Every rank keeps one token
bucket for everything it sends (the shape of a NIC send limit): the bucket
fills at ``rate`` and holds at most ``burst`` bytes, and a transfer of ``n``
bytes takes ``n`` tokens, going into debt when there are fewer. The time the
debt is paid back is when the transfer would have reached the peer over a
link of that rate. The sender stamps that time on the transfer's
notification (``<notification>@<monotonic ns>``) and the receiver treats the
notification as not yet arrived until its own monotonic clock reaches it.
``time.monotonic_ns`` reads ``CLOCK_MONOTONIC``, which every process of one
host shares, so the stamp means the same on both sides; across hosts it does
not, and the limit must not be used there.

Nothing on the send side waits: the WRITE is posted at once and only the
receiver's view of its arrival is held back, so the sender's compute keeps
overlapping its transfers as with a real link. The sender's buffers become
free when the real (loopback) WRITE completes, earlier than over the slow
link.

The vLLM fork keeps a copy of this module for the aggregated ``p2p_nixl``
engine (``vllm/distributed/device_communicators/link_pacer.py``, prefix
``VLLM_P2P_NIXL``); keep the two copies in step.

Settings (read once per connector; ``<prefix>`` is ``AFD_NIXL`` for the AFD
connector):

* ``<prefix>_PACE_MBIT``: link rate in Mbit/s; unset or 0 turns the limit off
  and leaves the notifications as they were.
* ``<prefix>_PACE_BURST``: bucket size in bytes (default 0: every transfer
  waits for all its bytes at the link rate).
* ``<prefix>_XFERLOG``: path prefix of a transfer log; each rank writes
  ``<prefix>.<tag>.tsv`` with one line per sent transfer (``S``), received
  notification (``R``) and step boundary (``T``), times in monotonic ns.
"""

from __future__ import annotations

import atexit
import os
import threading
import time

STAMP_SEP = b"@"
BYTES_SEP = b":"


class LinkPacer:
    """Token bucket of one sending rank (see the module docstring)."""

    def __init__(self, mbit: float, burst_bytes: int = 0) -> None:
        if mbit <= 0:
            raise ValueError(f"link rate must be positive, not {mbit} Mbit/s")
        if burst_bytes < 0:
            raise ValueError(f"burst must be >= 0 bytes, not {burst_bytes}")
        self.mbit = float(mbit)
        self.burst = int(burst_bytes)
        # Bytes per nanosecond.
        self.rate = self.mbit * 1e6 / 8 / 1e9
        self._tokens = float(self.burst)
        self._last = time.monotonic_ns()
        self._lock = threading.Lock()
        # Totals for live reports (format_switch): bytes taken, transfers and
        # the sum of their delays (arrival - issue).
        self.sent_bytes = 0
        self.sends = 0
        self.delay_ns = 0

    def _refill(self, now: int) -> None:
        if now > self._last:
            self._tokens = min(
                float(self.burst), self._tokens + (now - self._last) * self.rate
            )
            self._last = now

    def arrival_ns(self, nbytes: int, now_ns: int | None = None) -> int:
        """Take ``nbytes`` from the bucket at ``now_ns`` (default: now) and
        return when they would have reached the peer."""
        with self._lock:
            now = time.monotonic_ns() if now_ns is None else int(now_ns)
            self._refill(now)
            self._tokens -= nbytes
            if self._tokens >= 0:
                arrival = now
            else:
                arrival = self._last + int(-self._tokens / self.rate + 0.5)
            self.sent_bytes += nbytes
            self.sends += 1
            self.delay_ns += arrival - now
            return arrival

    def backlog_ns(self, now_ns: int | None = None) -> int:
        """How long the bytes taken so far still hold the link at ``now_ns``
        (default: now): what a transfer issued then waits before its own
        bytes start (0 while the bucket is not in debt)."""
        with self._lock:
            now = time.monotonic_ns() if now_ns is None else int(now_ns)
            self._refill(now)
            if self._tokens >= 0:
                return 0
            return int(-self._tokens / self.rate + 0.5)

    def set_rate(self, mbit: float, burst_bytes: int | None = None) -> None:
        """Change the rate (and the bucket size) from now on; the bytes
        taken before keep the arrival times they were given."""
        if mbit <= 0:
            raise ValueError(f"link rate must be positive, not {mbit} Mbit/s")
        if burst_bytes is not None and burst_bytes < 0:
            raise ValueError(f"burst must be >= 0 bytes, not {burst_bytes}")
        with self._lock:
            self._refill(time.monotonic_ns())
            self.mbit = float(mbit)
            self.rate = self.mbit * 1e6 / 8 / 1e9
            if burst_bytes is not None:
                self.burst = int(burst_bytes)
                self._tokens = min(self._tokens, float(self.burst))


def pacer_from_env(prefix: str) -> LinkPacer | None:
    """``<prefix>_PACE_MBIT`` / ``<prefix>_PACE_BURST``; None when off."""
    mbit = float(os.environ.get(f"{prefix}_PACE_MBIT", "0") or 0)
    if mbit <= 0:
        return None
    burst = int(float(os.environ.get(f"{prefix}_PACE_BURST", "0") or 0))
    return LinkPacer(mbit, burst)


def stamp(notif: bytes, arrival_ns: int, nbytes: int | None = None) -> bytes:
    """``notif`` stamped with its arrival time and, for a receiver that limits
    its inbound link as well (``VLLM_NIXL_KV_RECV_PACE_MBIT``), its bytes."""
    tail = str(int(arrival_ns)).encode()
    if nbytes is not None:
        tail += BYTES_SEP + str(int(nbytes)).encode()
    return notif + STAMP_SEP + tail


def split_bytes(notif: bytes) -> tuple[bytes, int | None, int]:
    """``(notification, arrival ns, bytes)``; the time is None when not
    stamped, the bytes 0 when not given."""
    body, sep, tail = notif.rpartition(STAMP_SEP)
    arrival, _, nbytes = tail.partition(BYTES_SEP)
    if not sep or not arrival.isdigit() or (nbytes and not nbytes.isdigit()):
        return notif, None, 0
    return body, int(arrival), int(nbytes or 0)


def split(notif: bytes) -> tuple[bytes, int | None]:
    """``(notification, arrival ns)``; the time is None when not stamped."""
    body, arrival, _ = split_bytes(notif)
    return body, arrival


class TransferLog:
    """Lines kept in memory and written in batches, so the hot path only
    appends a tuple."""

    FLUSH_EVERY = 4096

    def __init__(self, path: str) -> None:
        self.path = path
        self._lines: list[str] = []
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write("kind\tt_ns\tarrival_ns\tpeer\tbytes\tnotif\n")
        # The lines still in memory when the process ends.
        atexit.register(self.flush)

    def add(
        self,
        kind: str,
        t_ns: int,
        arrival_ns: int,
        peer: int | str,
        nbytes: int,
        notif: bytes,
    ) -> None:
        text = notif.decode(errors="replace")
        line = f"{kind}\t{t_ns}\t{arrival_ns}\t{peer}\t{nbytes}\t{text}\n"
        with self._lock:
            self._lines.append(line)
            if len(self._lines) >= self.FLUSH_EVERY:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if self._lines:
            with open(self.path, "a") as f:
                f.writelines(self._lines)
            self._lines.clear()


def log_from_env(prefix: str, tag: str) -> TransferLog | None:
    path = os.environ.get(f"{prefix}_XFERLOG", "")
    if not path:
        return None
    return TransferLog(f"{path}.{tag}.tsv")

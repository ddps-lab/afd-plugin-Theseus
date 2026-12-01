# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_SEND_THREAD: the WRITEs handed over to the
send thread are covered by the slot waits, its errors surface in the waits,
and the polling loops let it take the GIL."""

from __future__ import annotations

import statistics
import sys
import threading
import time

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

import torch  # noqa: E402

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector  # noqa: E402


class FakeAgent:
    def check_xfer_state(self, handle):
        return nixl_routed.XFER_DONE

    def release_xfer_handle(self, handle):
        pass


def _connector(monkeypatch) -> NixlRoutedAFDConnector:
    monkeypatch.setattr(nixl_routed, "_SEND_THREAD", True)
    connector = object.__new__(NixlRoutedAFDConnector)
    connector.agent = FakeAgent()
    connector.device = torch.device("cpu")
    connector.world_rank = 0
    connector._writes = {}
    connector._active_write = {}
    connector._queued_writes = {}
    connector._pending_combines = []
    connector._lock = threading.RLock()
    connector._sender = None
    connector._sending = {}
    connector._send_error = None
    return connector


def test_send_thread_errors_reach_the_waits(monkeypatch):
    """A post that fails on the send thread surfaces in the next host wait."""
    connector = _connector(monkeypatch)

    def broken():
        raise ValueError("post failed")

    connector._hand_over(0, broken)
    with pytest.raises(RuntimeError, match="send thread failed") as info:
        connector._finish_writes(0)
    assert isinstance(info.value.__cause__, ValueError)


@pytest.mark.parametrize("slot", [1, None])
def test_slot_waits_cover_the_send_thread(monkeypatch, slot):
    """A slot's WRITE wait (and the wait for every slot) returns only after
    the send thread has run what was handed over for that slot (the send
    buffers are reused after it)."""
    connector = _connector(monkeypatch)
    gate, done = threading.Event(), []

    def slow():
        gate.wait(timeout=10)
        done.append(1)

    connector._hand_over(1, slow)
    timer = threading.Timer(0.2, gate.set)
    timer.start()
    connector._finish_writes(slot)
    assert done == [1]
    assert not connector._sending
    timer.join()


def test_waits_let_the_send_thread_take_the_gil(monkeypatch):
    """A send thread job that waits without the GIL (the event, transfer())
    gets it back promptly while the model thread polls: the polling loops
    would otherwise hold it for the switch interval (5 ms) each time."""
    connector = _connector(monkeypatch)
    nap = 0.001
    took = []
    for _ in range(15):
        start = time.perf_counter()
        connector._hand_over(0, lambda: time.sleep(nap))
        connector._finish_writes(0)
        took.append(time.perf_counter() - start)
    # Each job takes the GIL back twice (from the queue, after its nap); a
    # loop that holds it costs at least one switch interval.
    assert statistics.median(took) < nap + sys.getswitchinterval() / 2, took


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_send_thread_posts_after_the_staging_copy_on_cuda(monkeypatch):
    """The job runs only once the work queued on the current stream before
    the hand-over (a slow kernel, then the copy into pinned host memory) has
    run: what it reads from the pinned buffer is the copied value."""
    connector = _connector(monkeypatch)
    connector.device = torch.device("cuda", torch.cuda.current_device())
    seen = []
    for value in range(1, 6):
        src = torch.zeros(1 << 20, device=connector.device)
        staged = torch.zeros(1 << 20, pin_memory=True)
        stream = torch.cuda.current_stream(connector.device)
        torch.cuda._sleep(50_000_000)  # well over the hand-over's host time
        src.fill_(float(value))
        staged.copy_(src, non_blocking=True)

        def post(staged=staged, value=value):
            seen.append((value, float(staged[0]), float(staged[-1])))

        connector._hand_over(0, post)
        assert not stream.query()
        connector._finish_writes(0)
    assert seen == [(v, float(v), float(v)) for v in range(1, 6)]

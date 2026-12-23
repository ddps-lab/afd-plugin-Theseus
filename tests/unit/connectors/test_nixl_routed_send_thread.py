# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_SEND_THREAD: the WRITEs handed over to the
send thread are covered by the slot waits, its errors surface in the waits,
and the polling loops let it take the GIL. AFD_NIXL_SEND_SERVICE: the send
thread checks and releases what it posted, the host waits leave those WRITEs
alone, and a slot wait takes them back while the thread waits for the GPU.
AFD_NIXL_ATTN_POST_STAY_US: an Attention rank's WRITE reaches NIXL's transfer
after the stay, which holds what the post holds."""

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


class PostingAgent:
    """Posts WRITEs that reach ``final`` at their ``checks_to_done``-th check
    and records the threads that check and release them."""

    def __init__(self, checks_to_done: int, final: str = nixl_routed.XFER_DONE):
        self.checks_to_done = checks_to_done
        self.final = final
        self.handles = 0
        self.checks: dict[int, int] = {}
        self.checkers: set[int] = set()
        self.released: list[tuple[int, int]] = []
        self.lock = threading.Lock()

    def get_xfer_descs(self, descs, mem_type):
        return descs

    def initialize_xfer(self, operation, src, dst, peer, notif):
        with self.lock:
            self.handles += 1
            return self.handles

    def transfer(self, handle):
        return nixl_routed.XFER_IN_FLIGHT

    def send_notif(self, peer, notif):
        pass

    def check_xfer_state(self, handle):
        with self.lock:
            self.checkers.add(threading.get_ident())
            checks = self.checks[handle] = self.checks.get(handle, 0) + 1
        if checks >= self.checks_to_done:
            return self.final
        return nixl_routed.XFER_IN_FLIGHT

    def release_xfer_handle(self, handle):
        with self.lock:
            self.released.append((handle, threading.get_ident()))


class BlockingEvent:
    """A job's CUDA event that fires once ``gate`` is set."""

    def __init__(self) -> None:
        self.gate = threading.Event()

    def synchronize(self) -> None:
        assert self.gate.wait(timeout=10)


def _service_connector(monkeypatch, agent: PostingAgent) -> NixlRoutedAFDConnector:
    connector = _connector(monkeypatch)
    monkeypatch.setattr(nixl_routed, "_SEND_SERVICE", True)
    monkeypatch.setattr(nixl_routed, "_SEND_SERVICE_S", 0.0002)
    connector.agent = agent
    connector._peer_agents = {1: "peer-1"}
    return connector


def _post_write(connector: NixlRoutedAFDConnector, slot: int):
    write = nixl_routed.QueuedWrite(slot, 1, [(0, 8, 0)], [(0, 8, 0)], b"d0:1")
    return lambda: connector._post_write(write)


def _until(cond, what: str) -> None:
    deadline = time.monotonic() + 10
    while not cond():
        assert time.monotonic() < deadline, what
        time.sleep(0.001)


def test_send_service_checks_and_releases_on_the_send_thread(monkeypatch):
    """The send thread checks the WRITE it posted until it completes and
    releases it from its slot, with no host wait polling meanwhile."""
    agent = PostingAgent(checks_to_done=3)
    connector = _service_connector(monkeypatch, agent)
    connector._hand_over(0, _post_write(connector, 0))
    _until(lambda: not connector._writes and not connector._sending, "release")
    sender = connector._sender
    assert agent.checkers == {sender.thread.ident}
    assert agent.released == [(1, sender.thread.ident)]
    assert agent.checks == {1: 3}
    assert not sender.owned


def test_send_service_host_waits_leave_its_writes_alone(monkeypatch):
    """The host waits do not check a WRITE the send thread owns, and the slot
    wait returns once the send thread has seen it complete."""
    agent = PostingAgent(checks_to_done=10**9)
    connector = _service_connector(monkeypatch, agent)
    connector._hand_over(0, _post_write(connector, 0))
    _until(lambda: connector._sender.owned, "owned")
    for _ in range(50):
        connector._service_writes()
    assert threading.get_ident() not in agent.checkers
    agent.checks_to_done = 0
    connector._finish_writes(0)
    assert threading.get_ident() not in agent.checkers
    assert [thread for _, thread in agent.released] == [connector._sender.thread.ident]


def test_slot_wait_takes_back_while_the_send_thread_waits_for_the_gpu(monkeypatch):
    """While the send thread waits for a later job's CUDA event, a slot wait
    checks the slot's WRITEs itself instead of waiting for the event."""
    agent = PostingAgent(checks_to_done=10**9)
    connector = _service_connector(monkeypatch, agent)
    connector._hand_over(0, _post_write(connector, 0))
    sender = connector._sender
    _until(lambda: sender.owned, "owned")
    event = BlockingEvent()
    with connector._lock:
        connector._sending[1] = 1
    sender.jobs.put((1, event, lambda: None, -1))
    _until(lambda: sender.waiting_gpu, "waiting for the event")
    agent.checks_to_done = 0
    connector._finish_writes(0)
    assert not event.gate.is_set()
    assert agent.released == [(1, threading.get_ident())]
    assert not sender.owned
    event.gate.set()
    connector._finish_writes()


def test_send_service_errors_reach_the_waits(monkeypatch):
    """A WRITE the send thread sees fail makes the next slot wait raise."""
    agent = PostingAgent(checks_to_done=1, final=nixl_routed.XFER_FAILED)
    connector = _service_connector(monkeypatch, agent)
    connector._hand_over(0, _post_write(connector, 0))
    _until(lambda: connector._send_error is not None, "error")
    with pytest.raises(RuntimeError, match="NIXL"):
        connector._finish_writes(0)


def test_send_service_hostlog(monkeypatch):
    """AFD_HOSTLOG: the job after some checks logs their passes and check
    time (kind 14) and their wall and CPU time (kind 15)."""
    records: list[tuple[int, int, int]] = []
    monkeypatch.setattr(nixl_routed.hostlog, "HOSTLOG_PATH", "unused")
    monkeypatch.setattr(
        nixl_routed.hostlog, "note", lambda kind, a=0, b=0: records.append((kind, a, b))
    )
    agent = PostingAgent(checks_to_done=3)
    connector = _service_connector(monkeypatch, agent)
    connector._hand_over(0, _post_write(connector, 0))
    _until(lambda: not connector._writes and not connector._sending, "release")
    connector._hand_over(0, lambda: None)
    connector._finish_writes(0)
    service = [r for r in records if r[0] == nixl_routed.hostlog.SEND_SERVICE]
    times = [r for r in records if r[0] == nixl_routed.hostlog.SEND_SERVICE_TIME]
    assert len(service) == len(times) == 2
    assert service[0][1:] == (0, 0) and times[0][1:] == (0, 0)
    assert service[1][1] == 3 and service[1][2] > 0
    assert times[1][1] >= service[1][2] > 0


def test_every_write_is_logged_with_its_peer(monkeypatch):
    """AFD_HOSTLOG: one record per WRITE (kind 16) between the job's 11 and
    13, with the peer and the time of the NIXL post."""
    records: list[tuple[int, int, int]] = []
    monkeypatch.setattr(nixl_routed.hostlog, "HOSTLOG_PATH", "unused")
    monkeypatch.setattr(
        nixl_routed.hostlog, "note", lambda kind, a=0, b=0: records.append((kind, a, b))
    )
    connector = _service_connector(monkeypatch, PostingAgent(checks_to_done=1))
    post = _post_write(connector, 0)

    def twice() -> None:
        post()
        post()

    connector._hand_over(0, twice, seq=7)
    connector._finish_writes(0)
    _until(lambda: records and records[-1][0] == nixl_routed.hostlog.SEND_POSTED, "13")
    kinds = [kind for kind, _, _ in records]
    writes = [r for r in records if r[0] == nixl_routed.hostlog.WRITE_POSTED]
    assert len(writes) == 2
    assert all(peer == 1 and post_ns > 0 for _, peer, post_ns in writes)
    first = kinds.index(nixl_routed.hostlog.WRITE_POSTED)
    assert kinds.index(nixl_routed.hostlog.SEND_GPU_DONE) < first
    assert kinds[-1] == nixl_routed.hostlog.SEND_POSTED


class OrderAgent(PostingAgent):
    """Records its transfers in ``events``."""

    def __init__(self, events: list[object]) -> None:
        super().__init__(checks_to_done=1)
        self.events = events

    def transfer(self, handle):
        self.events.append("transfer")
        return super().transfer(handle)


def _held_elsewhere(lock) -> bool:
    """Whether a thread other than a new one holds ``lock``."""
    got: list[bool] = []

    def attempt() -> None:
        got.append(lock.acquire(blocking=False))
        if got[0]:
            lock.release()

    probe = threading.Thread(target=attempt)
    probe.start()
    probe.join()
    return not got[0]


@pytest.mark.parametrize(
    ("is_ffn", "unlocked", "expected"),
    [
        (False, False, [("stay", True), "transfer"]),
        (False, True, [("stay", False), "transfer"]),
        (True, False, ["transfer"]),
    ],
)
def test_attn_post_stay(monkeypatch, is_ffn, unlocked, expected):
    """AFD_NIXL_ATTN_POST_STAY_US: an Attention rank's WRITE reaches NIXL's
    transfer after the stay, which holds the connector lock unless
    AFD_NIXL_SEND_UNLOCKED is in effect; an FFN rank's WRITE does not stay."""
    stay = 0.003
    events: list[object] = []
    connector = _connector(monkeypatch)
    monkeypatch.setattr(nixl_routed, "_SEND_UNLOCKED", unlocked)
    monkeypatch.setattr(nixl_routed, "_ATTN_POST_STAY_S", stay)
    connector.agent = OrderAgent(events)
    connector._peer_agents = {1: "peer-1"}
    connector.is_ffn = is_ffn
    sleep = time.sleep

    def watched(seconds: float) -> None:
        if seconds == stay:
            events.append(("stay", _held_elsewhere(connector._lock)))
        sleep(seconds)

    monkeypatch.setattr(nixl_routed.time, "sleep", watched)
    connector._hand_over(0, _post_write(connector, 0))
    _until(lambda: not connector._sending, "post")
    assert events == expected

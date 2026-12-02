# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Software link limit (link_pacer): token bucket arithmetic, notification
stamps, and the NIXL routed connector stamping and holding notifications."""

from __future__ import annotations

import threading

import pytest

from afd_plugin.connectors.gpu.link_pacer import LinkPacer, TransferLog, split, stamp

MBIT_8000 = 8000.0  # 1 byte per ns
NS_PER_S = 1_000_000_000


def test_no_burst_serializes_at_the_rate() -> None:
    pacer = LinkPacer(MBIT_8000, 0)
    assert pacer.rate == pytest.approx(1.0)
    pacer._last = 0
    # 1,000 bytes at 1 B/ns: arrive 1,000 ns after the start.
    assert pacer.arrival_ns(1000, now_ns=0) == 1000
    # Issued at once behind it: queued, 1,000 ns more.
    assert pacer.arrival_ns(1000, now_ns=0) == 2000
    # A notification without rows still waits for the bytes before it.
    assert pacer.arrival_ns(0, now_ns=500) == 2000
    # After the link drained, a new transfer starts from its own time.
    assert pacer.arrival_ns(500, now_ns=10_000) == 10_500


def test_burst_passes_at_once_then_rate() -> None:
    pacer = LinkPacer(MBIT_8000, 4000)
    pacer._last = 0
    assert pacer.arrival_ns(3000, now_ns=0) == 0
    # 1,000 tokens left: 3,000 bytes go 2,000 ns into debt.
    assert pacer.arrival_ns(3000, now_ns=0) == 2000
    # Refilled up to the bucket size, never above it.
    assert pacer.arrival_ns(4000, now_ns=100 * NS_PER_S) == 100 * NS_PER_S


def test_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        LinkPacer(0)
    with pytest.raises(ValueError):
        LinkPacer(1.0, -1)


def test_stamp_round_trip() -> None:
    assert split(stamp(b"d12:3:6348", 123456789)) == (b"d12:3:6348", 123456789)
    assert split(b"d12:3:6348") == (b"d12:3:6348", None)
    assert split(b"c7") == (b"c7", None)


def test_transfer_log(tmp_path) -> None:
    log = TransferLog(str(tmp_path / "x.rank0.tsv"))
    log.add("S", 1, 2, 8, 64, b"d1:1:64")
    log.flush()
    lines = (tmp_path / "x.rank0.tsv").read_text().splitlines()
    assert lines[0].split("\t")[0] == "kind"
    assert lines[1] == "S\t1\t2\t8\t64\td1:1:64"


# --------------------------------------------------- connector (fake NIXL)
pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import (  # noqa: E402
    XFER_IN_FLIGHT,
    NixlRoutedAFDConnector,
    QueuedWrite,
)

FFN_0 = 8


class FakeHandle:
    def __init__(self, peer: str, notif: bytes) -> None:
        self.peer = peer
        self.notif = notif


class FakeAgent:
    def __init__(self) -> None:
        self.posted: list[FakeHandle] = []
        self.inbox: dict[str, list[bytes]] = {}

    def get_xfer_descs(self, descs, _mem_type):
        return descs

    def initialize_xfer(self, _op, _src, _dst, peer, notif):
        return FakeHandle(peer, notif)

    def transfer(self, handle):
        self.posted.append(handle)
        return XFER_IN_FLIGHT

    def get_new_notifs(self):
        out, self.inbox = self.inbox, {}
        return out


def _connector(pacer: LinkPacer | None) -> tuple[NixlRoutedAFDConnector, FakeAgent]:
    connector = object.__new__(NixlRoutedAFDConnector)
    agent = FakeAgent()
    connector.agent = agent
    connector._writes = {}
    connector._active_write = {}
    connector._queued_writes = {}
    connector._pending_combines = []
    connector._notifs = {}
    connector._peer_agents = {FFN_0: "ffn-0"}
    connector._pacer = pacer
    connector._xferlog = None
    connector._held_notifs = [] if pacer is not None else None
    connector._lock = threading.RLock()
    return connector, agent


def _write(nbytes: int) -> QueuedWrite:
    return QueuedWrite(0, FFN_0, [(0, nbytes, 0)], [(64, nbytes, 0)], b"c3")


def test_off_leaves_the_notification(monkeypatch) -> None:
    connector, agent = _connector(None)
    connector._post_write(_write(100))
    assert agent.posted[0].notif == b"c3"
    agent.inbox = {"ffn-0": [b"c3"]}
    connector._collect_notifs()
    assert connector._notifs == {"ffn-0": [b"c3"]}


def test_on_stamps_and_holds_until_arrival(monkeypatch) -> None:
    clock = {"now": 0}
    monkeypatch.setattr(nixl_routed.time, "monotonic_ns", lambda: clock["now"])
    pacer = LinkPacer(MBIT_8000, 0)
    pacer._last = 0
    connector, agent = _connector(pacer)
    connector._post_write(_write(1000))
    sent = agent.posted[0].notif
    assert split(sent) == (b"c3", 1000)
    agent.inbox = {"attn-0": [sent]}
    clock["now"] = 999
    connector._collect_notifs()
    assert connector._notifs.get("attn-0", []) == []
    clock["now"] = 1000
    connector._collect_notifs()
    assert connector._notifs == {"attn-0": [b"c3"]}
    assert connector._held_notifs == []

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_HOSTLOG: a peer wait writes what its polling
loop did (kinds 24-27) and nothing without the log."""

from __future__ import annotations

import threading

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

import torch  # noqa: E402

from afd_plugin import hostlog  # noqa: E402
from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector  # noqa: E402

PEER = 1
NOTIF = b"c5"
# get_new_notifs calls before the notification shows up, and WRITE checks
# before the slot's WRITE completes.
EMPTY_CALLS = 3
IN_FLIGHT_CHECKS = 2


class FakeAgent:
    def __init__(self) -> None:
        self.notif_calls = 0
        self.checks = 0
        self.released: list[object] = []

    def get_new_notifs(self):
        self.notif_calls += 1
        if self.notif_calls <= EMPTY_CALLS:
            return {}
        if self.notif_calls == EMPTY_CALLS + 1:
            return {nixl_routed._agent_name(PEER): [NOTIF]}
        return {}

    def check_xfer_state(self, handle):
        self.checks += 1
        if self.checks <= IN_FLIGHT_CHECKS:
            return nixl_routed.XFER_IN_FLIGHT
        return nixl_routed.XFER_DONE

    def release_xfer_handle(self, handle):
        self.released.append(handle)


def _connector() -> NixlRoutedAFDConnector:
    connector = object.__new__(NixlRoutedAFDConnector)
    connector.agent = FakeAgent()
    connector.device = torch.device("cpu")
    connector.world_rank = 0
    connector._writes = {0: [object()]}
    connector._active_write = {}
    connector._queued_writes = {}
    connector._pending_combines = []
    connector._lock = threading.RLock()
    connector._sender = None
    connector._sending = {}
    connector._send_error = None
    connector._notifs = {}
    connector._peer_agents = {PEER: nixl_routed._agent_name(PEER)}
    return connector


def _records(monkeypatch, path: str) -> list[tuple[int, int, int]]:
    records: list[tuple[int, int, int]] = []
    monkeypatch.setattr(hostlog, "HOSTLOG_PATH", path)
    monkeypatch.setattr(
        hostlog, "note", lambda kind, a=0, b=0: records.append((kind, a, b))
    )
    return records


def test_peer_wait_writes_its_polling(monkeypatch):
    records = _records(monkeypatch, "/unused")
    connector = _connector()
    connector._wait_notifs({PEER: NOTIF})
    kinds = [kind for kind, _, _ in records]
    assert kinds == [
        hostlog.NOTIF_SEEN,
        hostlog.WAIT_PASSES,
        hostlog.WAIT_LOCKS,
        hostlog.WAIT_NOTIFS,
    ]
    seen, passes, locks, notifs = records
    # Found in the pass that first got it; that pass was the last one.
    assert seen[1:] == (PEER, EMPTY_CALLS + 1)
    assert passes[1] == EMPTY_CALLS + 1
    # Every duration is a non-negative ns sum; the WRITE checks ran inside
    # the WRITE servicing.
    assert passes[2] >= locks[2] >= 0
    assert notifs[1] >= 0 and notifs[2] > 0
    assert connector.agent.checks == IN_FLIGHT_CHECKS + 1
    assert connector._writes == {}


def test_peer_wait_without_the_log_writes_nothing(monkeypatch):
    records = _records(monkeypatch, "")
    connector = _connector()
    connector._wait_notifs({PEER: NOTIF})
    assert records == []
    assert connector._writes == {}

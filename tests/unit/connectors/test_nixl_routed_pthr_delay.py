# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_PTHR_DELAY_US: the delay reaches the agent
NIXL creates, the bindings are left as they were, and the agent's progress
thread sleeps while idle and still delivers notifications."""

from __future__ import annotations

import os
import sys
import time

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

from nixl import nixl_agent, nixl_agent_config  # noqa: E402

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402

BIND = sys.modules[nixl_agent.__module__].nixlBind


@pytest.mark.parametrize("delay_us", [0, 10])
def test_the_delay_reaches_the_agent(monkeypatch, delay_us):
    """0 leaves NIXL's own value (0); the wrapper is gone after the call, also
    when the agent cannot be created."""
    seen = []

    def make(name, config):
        seen.append(config.pthrDelay)
        raise RuntimeError("stop here")

    monkeypatch.setattr(BIND, "nixlAgent", make)
    monkeypatch.setattr(nixl_routed, "_PTHR_DELAY_US", delay_us)
    with pytest.raises(RuntimeError, match="stop here"):
        nixl_routed._make_agent("a", nixl_agent_config(backends=["UCX"]))
    assert seen == [delay_us]
    assert BIND.nixlAgent is make


def _cpu_s(tid: str) -> float:
    with open(f"/proc/self/task/{tid}/stat") as stat:
        fields = stat.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_an_idle_progress_thread_sleeps_and_wakes_up(monkeypatch):
    """With a delay the agent's threads use (almost) no CPU while nothing
    happens, and a notification still arrives without any call that drives
    the receiver's UCX worker."""
    monkeypatch.setattr(nixl_routed, "_PTHR_DELAY_US", 10)
    before = set(os.listdir("/proc/self/task"))
    config = nixl_agent_config(backends=["UCX"], enable_prog_thread=True)
    rx = nixl_routed._make_agent("pthr-rx", config)
    tx = nixl_routed._make_agent("pthr-tx", config)
    threads = set(os.listdir("/proc/self/task")) - before
    tx.add_remote_agent(rx.get_agent_metadata())
    for i in range(20):
        tx.send_notif("pthr-rx", b"%d" % i)
        deadline = time.monotonic() + 5
        got: dict[str, list[bytes]] = {}
        while not got and time.monotonic() < deadline:
            got = rx.get_new_notifs()
        assert got == {"pthr-tx": [b"%d" % i]}
    used = {tid: _cpu_s(tid) for tid in threads}
    time.sleep(1)
    assert sum(_cpu_s(tid) - used[tid] for tid in threads) < 0.3

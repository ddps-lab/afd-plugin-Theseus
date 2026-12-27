# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_HOSTLOG: unset, the runner and the micro-batch wrapper define no extra
methods and nothing is written; set, the step boundary and the send thread
records come in order and in the documented format, the send jobs carry their
plan seq, and the waits for the peers are bracketed by their records."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")


@pytest.mark.skipif(bool(os.environ.get("AFD_HOSTLOG")), reason="AFD_HOSTLOG set")
def test_off_adds_nothing(tmp_path):
    from afd_plugin import hostlog

    assert not hostlog.HOSTLOG_PATH
    from afd_plugin.v1.worker.attention_model_runner import AFDAttentionModelRunner
    from afd_plugin.v1.worker.ubatch_wrapper import AFDUBatchWrapper

    assert "_prepare_inputs" not in AFDAttentionModelRunner.__dict__
    assert "sample_tokens" not in AFDAttentionModelRunner.__dict__
    assert "_run_ubatches" not in AFDUBatchWrapper.__dict__
    assert not list(tmp_path.iterdir())


_ON = textwrap.dedent(
    """
    import struct, sys, threading, time
    import torch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_ubatch_wrapper import UBatchWrapper
    from afd_plugin import hostlog
    from afd_plugin.connectors.gpu import nixl_routed
    from afd_plugin.v1.worker import attention_model_runner as amr
    from afd_plugin.v1.worker.ubatch_wrapper import AFDUBatchWrapper

    calls = []

    def native_execute(self, scheduler_output, intermediate_tensors=None):
        self._prepare_inputs(scheduler_output, None)
        AFDUBatchWrapper._run_ubatches(wrapper, [1, 2], None)
        if hostlog.first_plan_pending:
            hostlog.first_plan(0, 3)
        if hostlog.first_plan_pending:  # a later plan of the step: no record
            hostlog.first_plan(1, 3)
        return None

    GPUModelRunner.execute_model = native_execute
    GPUModelRunner._prepare_inputs = lambda self, *a, **k: calls.append("prep")
    GPUModelRunner.sample_tokens = lambda self, *a, **k: calls.append("sample")
    UBatchWrapper._run_ubatches = lambda self, m, model: calls.append("ubatch")
    wrapper = object.__new__(AFDUBatchWrapper)
    runner = object.__new__(amr.AFDAttentionModelRunner)
    runner.prof = None
    runner._cpu_pin = None
    amr.step_afd_gpu_profiler = lambda prof: None

    class Out:
        total_num_scheduled_tokens = 7

    for _ in range(2):
        runner.execute_model(Out())
        runner.sample_tokens(None)
    assert calls == ["prep", "ubatch", "sample"] * 2, calls

    # The send thread, on a CPU connector.
    conn = object.__new__(nixl_routed.NixlRoutedAFDConnector)
    conn.device = torch.device("cpu")
    conn.world_rank = 0
    conn._lock = threading.RLock()
    conn._sender, conn._sending, conn._send_error = None, {}, None
    posted = threading.Event()
    conn._hand_over(2, posted.set, 9)
    assert posted.wait(10)
    for _ in range(1000):
        if not conn._sending:
            break
        time.sleep(0.001)

    # Cost of one record.
    n = 20000
    start = time.perf_counter_ns()
    for i in range(n):
        hostlog.note(99, i)
    print("ns_per_record", (time.perf_counter_ns() - start) // n)
    hostlog.flush()
    """
)


def test_on_records_in_order(tmp_path):
    prefix = str(tmp_path / "h")
    env = dict(os.environ, AFD_HOSTLOG=prefix, CUDA_VISIBLE_DEVICES="")
    out = subprocess.run(
        [sys.executable, "-c", _ON],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    files = list(tmp_path.glob("h.*.bin"))
    assert len(files) == 1
    data = files[0].read_bytes()
    import struct

    size = struct.calcsize("<6q")
    assert len(data) % size == 0
    records = [struct.unpack_from("<6q", data, i) for i in range(0, len(data), size)]
    kinds = [r[0] for r in records if r[0] != 99]
    assert kinds == [1, 2, 3, 4, 6, 5] * 2 + [10, 11, 12, 13], kinds
    step = [r for r in records if r[0] in (1, 3, 4)]
    assert step[0][4] == 7 and step[1][4] == 2 and step[2][4:] == (0, 3)
    send = [r for r in records if r[0] >= 10 and r[0] != 99]
    assert {(r[4], r[5]) for r in send} == {(2, 9)}
    assert len({r[1] for r in send}) == 1 and send[0][1] != records[0][1]
    times = [r[2] for r in records]
    assert times == sorted(times)
    assert sum(r[0] == 99 for r in records) == 20000
    cost = [line for line in out.stdout.splitlines() if line.startswith("ns_")]
    print(cost[0])


@pytest.fixture
def hostlog_on(monkeypatch, tmp_path):
    pytest.importorskip("nixl")
    from afd_plugin import hostlog

    monkeypatch.setattr(hostlog, "HOSTLOG_PATH", str(tmp_path / "h"))
    monkeypatch.setattr(hostlog, "_buf", [])
    monkeypatch.setattr(hostlog, "_fd", None)
    return hostlog


def _kinds(hostlog) -> list[tuple[int, int, int]]:
    """(kind, a, b) of the records in memory."""
    import struct

    return [
        (r[0], r[4], r[5]) for r in (struct.unpack("<6q", rec) for rec in hostlog._buf)
    ]


@pytest.mark.parametrize("mode", ["plain", "delta", "direct"])
def test_dispatch_send_job_carries_its_plan_seq(monkeypatch, hostlog_on, mode):
    from tests.unit.connectors.test_nixl_routed_wait_at_pack import (
        _connector,
        _two_layers,
    )

    conn = _connector(
        monkeypatch, polls=1, wait_at_pack=False, send_thread=True, mode=mode
    )
    _two_layers(conn, mode)
    send = [k for k in _kinds(hostlog_on) if 10 <= k[0] <= 13]
    assert send == [(kind, 0, seq) for seq in (1, 2) for kind in (10, 11, 12, 13)]


def test_combine_wait_records_bracket_the_wait(monkeypatch, hostlog_on):
    import torch

    from afd_plugin.connectors.gpu import nixl_routed
    from tests.unit.connectors.test_nixl_routed_wait_at_pack import (
        FFN,
        HIDDEN,
        MAX_TOKENS,
        SLOTS,
        TOKENS,
        _connector,
    )

    conn = _connector(
        monkeypatch, polls=1, wait_at_pack=False, send_thread=False, mode="plain"
    )
    conn._results = torch.zeros(SLOTS * FFN * MAX_TOKENS, HIDDEN)
    conn._nixl_pending[1] = SimpleNamespace(
        num_tokens=TOKENS,
        seq=7,
        send_counts=[TOKENS] * FFN,
        perm=torch.arange(TOKENS).repeat(FFN),
    )
    monkeypatch.setattr(conn, "_finish_writes", lambda slot=None: None)
    monkeypatch.setattr(nixl_routed, "dbo_yield", lambda: None)
    monkeypatch.setattr(nixl_routed, "_kv_inbound_gap", lambda nbytes: None)
    conn.engine.combine_accumulate = lambda plan, back, out: out
    seen = []
    monkeypatch.setattr(
        conn, "_wait_notifs", lambda *a, **k: seen.append(_kinds(hostlog_on))
    )
    conn.recv_ffn_output(torch.zeros(TOKENS, HIDDEN), ubatch_idx=1)
    assert seen == [[(20, 1, 7)]]
    assert _kinds(hostlog_on) == [(20, 1, 7), (21, 1, 7)]


def test_dispatch_wait_records_bracket_the_wait(monkeypatch, hostlog_on):
    from afd_plugin.connectors.gpu.nixl_routed import NixlPrefetch
    from tests.unit.connectors.test_nixl_routed_wait_at_pack import FFN, _connector

    conn = _connector(
        monkeypatch, polls=1, wait_at_pack=False, send_thread=False, mode="plain"
    )
    conn.engine.next_plan_seq = lambda: 11
    conn.delta_dispatch.mode = "off"
    seen = []

    def wait_counts(*args, **kwargs):
        seen.append(_kinds(hostlog_on))
        # Byte counts with delta dispatch off: the stage stops right after.
        return {FFN: (3, 100)}

    monkeypatch.setattr(conn, "_wait_counts", wait_counts)
    with pytest.raises(RuntimeError, match="dispatch byte counts"):
        conn._complete_prefetch(NixlPrefetch(stage=1, stream=None))
    assert seen == [[(22, 1, 11)]]
    assert _kinds(hostlog_on) == [(22, 1, 11), (23, 1, 11)]

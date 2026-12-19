# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Switching the dispatch format while a server runs: the switch (a rule, a
control file), the level in the dispatch notification and the connector
settings that list the formats."""

from __future__ import annotations

import threading

import pytest

from afd_plugin.connectors.gpu.format_switch import FormatSwitch


class FakePacer:
    def __init__(self, mbit: float, backlog_ns: int = 0) -> None:
        self.mbit, self.rate = mbit, mbit * 1e6 / 8 / 1e9
        self.backlog = backlog_ns
        self.calls: list[tuple[float, int | None]] = []
        self.sent_bytes = self.sends = self.delay_ns = 0

    def backlog_ns(self, now_ns: int | None = None) -> int:
        return self.backlog

    def set_rate(self, mbit: float, burst_bytes: int | None = None) -> None:
        self.calls.append((mbit, burst_bytes))
        self.mbit, self.rate = mbit, mbit * 1e6 / 8 / 1e9


def test_control_file_applies_from_the_next_dispatch(tmp_path) -> None:
    control = tmp_path / "switch.json"
    pacer = FakePacer(800.0)
    switch = FormatSwitch(
        ["bf16", "int8", "nvfp4"], {"control": str(control), "log_s": 0}, pacer, 0
    )

    def sizes() -> list[int]:
        return [100, 50, 30]

    assert switch.choose(0, 0, sizes) == 0
    control.write_text('{"level": "nvfp4", "mbit": 400, "burst": 1000}')
    assert switch.choose(1, 0, sizes) == 2
    assert pacer.calls == [(400.0, 1000)]
    # A file that does not parse keeps the last settings.
    control.write_text('{"level": ')
    assert switch.choose(2, 0, sizes) == 2
    control.write_text('{"rule": "layer_budget", "target_ms": 0.0005}')
    # 400 Mbit: 50 bytes per microsecond; 0.5 us holds 25 bytes, none fits.
    assert switch.choose(3, 0, sizes) == 2
    control.write_text('{"rule": "layer_budget", "target_ms": 0.0015}')
    assert switch.choose(4, 0, sizes) == 1


pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector  # noqa: E402

LEVELS = [
    {"name": "bf16", "delta_dispatch": {"mode": "bf16_state"}},
    {
        "name": "nvfp4",
        "delta_dispatch": {"mode": "delta_nvfp4", "first": "nvfp4"},
        "combine": {"mode": "nvfp4"},
    },
]


class FakeAgent:
    def __init__(self, inbox: dict[str, list[bytes]]) -> None:
        self.inbox = inbox

    def get_new_notifs(self) -> dict[str, list[bytes]]:
        out, self.inbox = self.inbox, {}
        return out


def test_dispatch_notifications_carry_the_level() -> None:
    connector = object.__new__(NixlRoutedAFDConnector)
    # two_slo appends the position the Attention rank wants.
    connector.agent = FakeAgent(
        {
            "a0": [b"d3:2:100:1"],
            "a1": [b"d3:0:0"],
            "a2": [b"d3:5"],
            "a3": [b"d3:4:80:2:3"],
        }
    )
    connector._writes = {}
    connector._pending_combines = []
    connector._notifs = {}
    connector._held_notifs = None
    connector._xferlog = None
    connector._peer_agents = {8: "a0", 9: "a1", 10: "a2", 11: "a3"}
    connector._lock = threading.RLock()
    connector._sending, connector._send_error = {}, None
    got = connector._wait_counts(b"d3:", [8, 9, 10, 11])
    assert got == {
        8: (2, 100, 1, None),
        9: (0, 0, None, None),
        10: (5, None, None, None),
        11: (4, 80, 2, 3),
    }


def test_connector_settings_take_the_levels_and_the_switch() -> None:
    NixlRoutedAFDConnector.parse_extra_config(
        {"levels": LEVELS, "switch": {"rule": "cycle_layer"}}
    )
    with pytest.raises(ValueError, match="combine compression needs"):
        NixlRoutedAFDConnector.parse_extra_config(
            {"levels": [{"combine": {"mode": "int8"}}]}
        )
    with pytest.raises(ValueError, match="needs delta dispatch"):
        NixlRoutedAFDConnector.parse_extra_config({"switch": {}})


# [theseus plan22] two_slo with several Attention ranks: each rank sends the
# position it wants with its dispatches, the FFN ranks return the last one
# (agreed_level) with the partial sums to the ranks that sent them rows, and
# every rank uses it from its next step on. The FFN ranks refuse a stage whose
# rows come in several levels, so the ranks must pick the same level.
def _two_slo_ranks(
    monkeypatch, wants, has_rows, steps=6, layers=3, stages=3, real=None
):
    """Run ``len(wants)`` ranks' switches through ``steps`` steps;
    ``wants[r](step)``: the position rank r's paced KV pull wants,
    ``has_rows[r](step)``: whether it sends rows, ``real[r](step)``: whether
    the step runs its KV connector (else a dummy step: the pacer's decision
    stays that of its last real step). Returns the levels per step and rank
    and the stages whose rows came in several levels."""
    from types import SimpleNamespace

    from afd_plugin.connectors.gpu.nixl_routed import agreed_level

    monkeypatch.setenv("VLLM_NIXL_KV_PULL_PACE", "two_slo")
    names = ["bf16", "int8", "nvfp4"]
    switches = []
    real = real or [lambda step: True] * len(wants)

    def decision(switch, want, is_real):
        done = [k for k in range(switch.step + 1) if is_real(k)]
        return SimpleNamespace(
            want=want(done[-1] if done else 0), tpot_room=0, steps=len(done)
        )

    for rank, want in enumerate(wants):
        switch = FormatSwitch(names, {"rule": "two_slo", "log_s": 0}, None, rank)
        switch._kv_decision = lambda s=switch, w=want, x=real[rank]: decision(s, w, x)
        switches.append(switch)
    levels: list[list[set[int]]] = [[set() for _ in wants] for _ in range(steps)]
    mixed = []
    for step in range(steps):
        for layer in range(layers):
            for stage in range(stages):
                sent = [
                    sw.choose(layer, stage, lambda: [100, 50, 30]) for sw in switches
                ]
                assert all(sw.step == step for sw in switches)
                for rank, level in enumerate(sent):
                    levels[step][rank].add(level)
                with_rows = [r for r in range(len(wants)) if has_rows[r](step)]
                if len({sent[r] for r in with_rows}) > 1:
                    mixed.append((step, layer, stage))
                agreed = agreed_level(
                    [sw.want for sw in switches], switches[0].positions
                )
                for r in with_rows:
                    switches[r].on_agreed(agreed)
    return levels, mixed


def test_two_slo_ranks_take_the_agreed_position_from_the_next_step(monkeypatch):
    """Rank 0 wants bf16, rank 1 nvfp4 from step 2: both use nvfp4 from step 3."""
    levels, mixed = _two_slo_ranks(
        monkeypatch,
        wants=[lambda s: 0, lambda s: 2 if s >= 2 else 0],
        has_rows=[lambda s: True, lambda s: True],
    )
    assert mixed == []
    assert levels == [[{0}, {0}]] * 3 + [[{2}, {2}]] * 3


def test_two_slo_one_rank_moves_both(monkeypatch):
    """Rank 0 alone wants int8 at step 2: both use it at step 3 only."""
    levels, mixed = _two_slo_ranks(
        monkeypatch,
        wants=[lambda s: 1 if s == 2 else 0, lambda s: 0],
        has_rows=[lambda s: True, lambda s: True],
    )
    assert mixed == []
    assert [lv[0] for lv in levels] == [{0}, {0}, {0}, {1}, {0}, {0}]
    assert [lv[1] for lv in levels] == [lv[0] for lv in levels]


@pytest.mark.xfail(
    strict=True,
    reason="a rank that sends no rows in a step gets no partial sums, so no "
    "agreed position: it uses its old one for one more step",
)
def test_two_slo_rank_without_rows_keeps_up(monkeypatch):
    """Rank 1 sends no rows in step 2, when rank 0 wants nvfp4: it hears the
    agreed position one step late."""
    levels, mixed = _two_slo_ranks(
        monkeypatch,
        wants=[lambda s: 2 if s >= 2 else 0, lambda s: 0],
        has_rows=[lambda s: True, lambda s: s != 2],
    )
    assert mixed == []


def test_two_slo_rowless_stage_is_logged_and_counted(monkeypatch):
    """The model sends a row per token, so the gap above should not open; a
    stage without rows is logged (the first ten) and counted, so a run that
    hit it shows it."""
    from afd_plugin.connectors.gpu import nixl_routed

    lines: list[str] = []
    monkeypatch.setattr(
        nixl_routed.logger, "warning", lambda msg, *args: lines.append(msg % args)
    )
    conn = NixlRoutedAFDConnector.__new__(NixlRoutedAFDConnector)
    conn.role_rank = 1
    for seq in range(12):
        conn._note_rowless_stage(seq)
    assert conn.rowless_stages == 12
    assert len(lines) == 10
    assert lines[0] == "AFD two_slo: stage with no rows on rank 1 (seq 0)"
    assert lines[-1].endswith("(seq 9); later ones are only counted")


# Rank 1 has one real step that wants nvfp4 (step 1), then only dummy steps
# (an idle data-parallel rank): its pacer's decision stays that of step 1.
_IDLE = dict(
    wants=[lambda step: 0, lambda step: 2 if step == 1 else 0],
    has_rows=[lambda step: True] * 2,
    real=[lambda step: True, lambda step: step <= 1],
)


def test_two_slo_idle_rank_holds_its_last_want(monkeypatch):
    monkeypatch.delenv("VLLM_NIXL_KV_PULL_PACE_IDLE_WANT", raising=False)
    levels, mixed = _two_slo_ranks(monkeypatch, **_IDLE)
    assert [lv[0] for lv in levels] == [{0}, {0}, {2}, {2}, {2}, {2}]
    assert not mixed


def test_two_slo_idle_want_lets_the_others_go_back(monkeypatch):
    monkeypatch.setenv("VLLM_NIXL_KV_PULL_PACE_IDLE_WANT", "1")
    levels, mixed = _two_slo_ranks(monkeypatch, **_IDLE)
    # Step 2 uses what step 1 agreed (nvfp4); rank 1's dummy step 2 wants
    # bf16, so both ranks are back at bf16 from step 3 on.
    assert [lv[0] for lv in levels] == [{0}, {0}, {2}, {0}, {0}, {0}]
    assert all(lv[0] == lv[1] for lv in levels)
    assert not mixed


def test_two_slo_idle_want_changes_nothing_without_dummy_steps(monkeypatch):
    wants = [
        lambda step: 2 if step in (1, 2) else 0,
        lambda step: 1 if step == 3 else 0,
    ]
    has_rows = [lambda step: True] * 2
    monkeypatch.delenv("VLLM_NIXL_KV_PULL_PACE_IDLE_WANT", raising=False)
    off = _two_slo_ranks(monkeypatch, wants, has_rows)
    monkeypatch.setenv("VLLM_NIXL_KV_PULL_PACE_IDLE_WANT", "1")
    assert _two_slo_ranks(monkeypatch, wants, has_rows) == off

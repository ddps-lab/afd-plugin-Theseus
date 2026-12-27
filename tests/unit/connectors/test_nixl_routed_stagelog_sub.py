# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_STAGELOG_SUB: an Attention stage's points
between its start and its plan wait are written next to its STAGELOG record,
with the same seq, layer, slot and start, in ns after the start (-1 where the
stage did not pass)."""

from __future__ import annotations

import os
import time

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

import torch  # noqa: E402

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector  # noqa: E402


def _stage(seq: int, layer: int, slot: int) -> nixl_routed._OpenStage:
    stage = nixl_routed._OpenStage(None, time.monotonic_ns(), 0, layer - 1)
    stage.sub = [0] * len(nixl_routed.STAGELOG_SUB_MARKS)
    stage.fields = [0, layer, slot, seq, stage.start_ns, 0, 0, 0, 0, 0, 5, -1, 0]
    return stage


def test_marks_reach_the_sub_log_in_batches(monkeypatch, tmp_path):
    monkeypatch.setattr(nixl_routed, "_STAGELOG_SUB", True)
    log = nixl_routed._StageLog(str(tmp_path / "stage"), torch.device("cpu"))
    connector = object.__new__(NixlRoutedAFDConnector)
    connector._open_stages = {}
    n = nixl_routed._STAGELOG_SUB_FLUSH
    for i in range(n):
        stage = _stage(seq=100 + i, layer=1 + i % 3, slot=i % 3)
        connector._open_stages[stage.fields[2]] = stage
        for mark in range(len(nixl_routed.STAGELOG_SUB_MARKS)):
            if mark != 5 or i % 2:  # every other stage skips one point
                connector.stage_mark(stage.fields[2], mark)
        log.add_sub(stage)
        # Nothing is written (no file) until a batch is full; the stage
        # records' file names stay apart (p22-stage.<pid>.bin).
        files = {p.name for p in tmp_path.iterdir()}
        assert files == {f"stage.{os.getpid()}.bin"} | (
            {f"stage-sub.{os.getpid()}.bin"} if i == n - 1 else set()
        )
    path = tmp_path / f"stage-sub.{os.getpid()}.bin"
    assert path.stat().st_size == n * 88
    record = nixl_routed._STAGELOG_SUB_RECORD
    assert record.size == 88
    rows = [record.unpack_from(path.read_bytes(), i * record.size) for i in range(n)]
    for i, row in enumerate(rows):
        seq, layer, slot, start, *marks = row
        assert (seq, layer, slot) == (100 + i, 1 + i % 3, i % 3)
        assert abs(start - time.time_ns()) < 60e9
        assert marks[5] == (-1 if i % 2 == 0 else marks[5])
        got = [m for m in marks if m != -1]
        assert got == sorted(got) and got[0] >= 0


def test_marks_without_an_open_stage_are_dropped(monkeypatch):
    connector = object.__new__(NixlRoutedAFDConnector)
    connector._open_stages = {0: nixl_routed._OpenStage(None, 0, 0)}
    connector.stage_mark(0, 4)  # the stage has no points (switch off)
    connector.stage_mark(1, 4)  # no stage open on slot 1
    assert connector._open_stages[0].sub is None

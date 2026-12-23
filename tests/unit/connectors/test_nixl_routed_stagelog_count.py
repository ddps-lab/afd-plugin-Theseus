# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_STAGELOG_COUNT_LATE: an FFN stage's active
experts, counted on the host after its partial sums are handed over, equal the
count on the compute stream before the stage, and the ids stay in place until
they are copied."""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

import torch  # noqa: E402

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector  # noqa: E402
from afd_plugin.connectors.gpu.routed import RoutedTransferState  # noqa: E402

ACTIVE = nixl_routed.STAGELOG_FIELDS.index("active_experts")
SEQ = nixl_routed.STAGELOG_FIELDS.index("seq")
NUM_EXPERTS = 64
TOP_K = 6

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Event:
    """A CUDA event that has or has not completed."""

    def __init__(self, done: bool = True) -> None:
        self.done = done

    def query(self) -> bool:
        return self.done

    def elapsed_time(self, end: Event) -> float:
        return 1.0


def _records(tmp_path) -> list[tuple[int, ...]]:
    data = (tmp_path / f"stage.{os.getpid()}.bin").read_bytes()
    return list(nixl_routed._STAGELOG_RECORD.iter_unpack(data))


def _fields(seq: int) -> list[int]:
    return [1, 1, 0, seq, 0, 0, 0, 0, 0, 0, 5, -1, 0]


def _ids(rows: int, padding: int, seed: int) -> torch.Tensor:
    """``rows`` rows of ids, some of them -1, then ``padding`` rows of -1."""
    ids = torch.randint(
        -1,
        NUM_EXPERTS // 2,
        (rows, TOP_K),
        dtype=torch.int32,
        generator=torch.Generator().manual_seed(seed),
    )
    return torch.cat([ids, torch.full((padding, TOP_K), -1, dtype=torch.int32)])


@needs_cuda
def test_the_late_count_equals_the_count_before_the_stage(tmp_path):
    log = nixl_routed._StageLog(str(tmp_path / "stage"), torch.device("cuda"))
    stream = torch.cuda.current_stream()
    shapes = [(66, 0), (66, 190), (1, 7), (0, 8), (3000, 0), (17, 0)]
    for seq, (rows, padding) in enumerate(shapes):
        ids = _ids(rows, padding, seed=seq).cuda()
        early = log.open(stream)
        early.active = log.count_active(ids, NUM_EXPERTS, stream)
        end = torch.cuda.Event(enable_timing=True)
        end.record(stream)
        log.finish(_fields(2 * seq), early.start, [end], early.active)
        host_ids = log.copy_ids(ids[:rows], stream)
        log.finish(_fields(2 * seq + 1), early.start, [end], -1, host_ids)
    log.drain(wait=True)
    counts = {r[SEQ]: r[ACTIVE] for r in _records(tmp_path)}
    assert len(counts) == 2 * len(shapes)
    for seq, (rows, _) in enumerate(shapes):
        assert counts[2 * seq] == counts[2 * seq + 1], shapes[seq]
        assert (counts[2 * seq] > 0) == (rows > 0)


def test_a_record_waits_for_its_ids_and_then_returns_their_block(tmp_path):
    log = nixl_routed._StageLog(str(tmp_path / "stage"), torch.device("cpu"))
    block = torch.tensor([3, -1, 3, 9, 7, 7], dtype=torch.int32)
    ids = nixl_routed._HostIds(block, 4, Event(done=False))
    log.finish(_fields(1), Event(), [Event()], -1, ids)
    log.finish(_fields(2), Event(), [Event()])
    # The ids have not landed: neither this record nor a later one is written.
    assert _records(tmp_path) == [] and log._id_blocks == []
    ids.landed.done = True
    log.drain()
    assert [(r[SEQ], r[ACTIVE]) for r in _records(tmp_path)] == [(1, 2), (2, -1)]
    assert len(log._id_blocks) == 1 and log._id_blocks[0] is block


@needs_cuda
@pytest.mark.parametrize("late", [False, True])
def test_the_next_gather_waits_for_the_ids_copy(monkeypatch, tmp_path, late):
    """send_ffn_output: the partial sums' event is the stage's end, and the
    slot's buffers are free only once the ids have been copied."""
    monkeypatch.setattr(nixl_routed, "_SEND_THREAD", False)
    rows, slot = 5, 1
    connector = object.__new__(NixlRoutedAFDConnector)
    connector.device = torch.device("cuda")
    connector.world_rank = 0
    connector.attn_size = connector.ffn_size = 1
    connector.max_tokens = 8
    connector._results = torch.zeros(2 * 8, 4, device="cuda")
    connector._ffn_model = None
    connector._lock = threading.RLock()
    connector._pending_combines = []
    connector._slot_consumed = {}
    connector._agreed = {}
    connector._stagelog = log = nixl_routed._StageLog(
        str(tmp_path / "stage"), connector.device
    )
    monkeypatch.setattr(connector, "_flush_combines", lambda slot: None, raising=False)
    monkeypatch.setattr(connector, "_service_writes", lambda: None, raising=False)
    monkeypatch.setattr(connector, "_region_row", lambda *a: 0, raising=False)
    stage = log.open(torch.cuda.current_stream())
    ids = _ids(rows, padding=3, seed=0).cuda()
    if late:
        stage.topk_ids = ids
    else:
        stage.active = log.count_active(ids, NUM_EXPERTS, torch.cuda.current_stream())
    connector._open_stages = {slot: stage}
    plan = SimpleNamespace(slot=slot, seq=7, num_recv=rows, recv_counts=[0, rows])
    context = SimpleNamespace(
        states=object.__new__(RoutedTransferState),
        metadata=SimpleNamespace(layer_idx=2),
    )
    object.__setattr__(context.states, "plan", plan)
    connector.send_ffn_output(torch.ones(8, 4, device="cuda"), context)
    ready = connector._pending_combines[0].ready
    assert (connector._slot_consumed[slot] is ready) != late
    log.drain(wait=True)
    (record,) = _records(tmp_path)
    assert record[SEQ] == 7
    assert record[ACTIVE] == len({int(i) for i in ids.flatten() if i >= 0})

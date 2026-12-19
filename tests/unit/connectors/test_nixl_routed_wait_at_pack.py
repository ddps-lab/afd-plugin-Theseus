# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_WAIT_AT_PACK: an Attention stage writes its
send buffers only once the WRITEs out of them have completed, on the plain,
delta and AFD_NIXL_PACK_DIRECT packing paths, with the WRITEs held back on
purpose; recv_ffn_output waits for the WRITEs only with the setting off."""

from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

import torch  # noqa: E402

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector  # noqa: E402

TOKENS, HIDDEN, TOP_K, FFN, SLOTS, MAX_TOKENS = 3, 8, 2, 2, 2, 4
DELTA_ROW = 16  # bytes per delta dispatch row


class HeldAgent:
    """A WRITE copies its source when it completes, ``polls`` state checks
    after it was posted: rows packed into the source before then are what
    the peer gets."""

    def __init__(self, polls: int) -> None:
        self.polls = polls
        self.left: dict[int, int] = {}
        self.writes: dict[int, list[tuple[int, int, int]]] = {}
        self.delivered: list[list[bytes]] = []
        self.count = 0

    def get_xfer_descs(self, descs, mem_type):
        return list(descs)

    def initialize_xfer(self, op, src, dst, peer, notif):
        assert op == "WRITE"
        self.count += 1
        self.writes[self.count] = [
            (s_addr, d_addr, size)
            for (s_addr, size, _), (d_addr, _, _) in zip(src, dst, strict=True)
        ]
        return self.count

    def transfer(self, handle):
        self.left[handle] = self.polls
        return nixl_routed.XFER_IN_FLIGHT

    def check_xfer_state(self, handle):
        if handle not in self.left:
            return nixl_routed.XFER_DONE
        self.left[handle] -= 1
        if self.left[handle] > 0:
            return nixl_routed.XFER_IN_FLIGHT
        del self.left[handle]
        spans = []
        for s_addr, d_addr, size in self.writes[handle]:
            spans.append(ctypes.string_at(s_addr, size))
            ctypes.memmove(d_addr, s_addr, size)
        self.delivered.append(spans)
        return nixl_routed.XFER_DONE

    def release_xfer_handle(self, handle):
        pass

    def send_notif(self, peer, notif):
        pass

    def get_new_notifs(self):
        return {}


class FakeEvent:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def record(self, stream=None) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass


class FakeEngine:
    """Every token goes to both FFN ranks: the rows FFN-major."""

    def __init__(self) -> None:
        self.seq = 0

    def begin_plan(self, topk_ids, slot, rank_of=None):
        return SimpleNamespace(num_tokens=topk_ids.shape[0], order=None)

    def finish_plan_local(self, pending):
        self.seq += 1
        n = pending.num_tokens
        return SimpleNamespace(
            seq=self.seq,
            num_tokens=n,
            send_counts=[n] * FFN,
            num_send=n * FFN,
            perm=torch.arange(n).repeat(FFN),
        )


class FakeDeltaState:
    """Delta rows of DELTA_ROW bytes, every byte (and every word) the first
    value of the source rows."""

    def prepare(self, layer, stage, order, num_tokens, level):
        return SimpleNamespace()

    def ffn_bytes(self, packed, counts):
        return [count * DELTA_ROW for count in counts]

    def encode(self, packed, src, n, out_bytes, out_words, role_rank):
        value = int(src[0, 0])
        out_bytes[: n * DELTA_ROW].fill_(value)
        out_words[:n] = value


def _connector(monkeypatch, *, polls, wait_at_pack, send_thread, mode):
    monkeypatch.setattr(nixl_routed, "_WAIT_AT_PACK", wait_at_pack)
    monkeypatch.setattr(nixl_routed, "_SEND_THREAD", send_thread)
    monkeypatch.setattr(nixl_routed, "_PACK_DIRECT", mode == "direct")
    monkeypatch.setattr(nixl_routed, "_EAGER_NOTIF", False)
    monkeypatch.setattr(nixl_routed, "_SERIAL_WRITES", False)
    monkeypatch.setattr(nixl_routed, "_kv_pacer", None)
    monkeypatch.setattr(nixl_routed, "dbo_switch_to_comm_sync", lambda: None)
    monkeypatch.setattr(nixl_routed, "dbo_switch_to_compute", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    conn = object.__new__(NixlRoutedAFDConnector)
    conn.agent = HeldAgent(polls)
    conn.device = torch.device("cpu")
    conn.world_rank = conn.role_rank = 0
    conn.attn_size, conn.ffn_size = 1, FFN
    conn.num_slots, conn.max_tokens = SLOTS, MAX_TOKENS
    conn._writes, conn._active_write, conn._queued_writes = {}, {}, {}
    conn._pending_combines, conn._notifs = [], {}
    conn._lock, conn._sender, conn._sending = threading.RLock(), None, {}
    conn._send_error = None
    conn._nixl_pending, conn._delta_pending = {}, {}
    conn._copy_router, conn._layer_owner, conn._copy_rank_of = None, None, {}
    conn.engine = FakeEngine()
    delta = mode != "plain"
    conn.delta_dispatch = SimpleNamespace(enabled=delta, sends_x=True)
    rows = SLOTS * FFN * MAX_TOKENS
    columns = [
        (DELTA_ROW, torch.uint8) if delta else (HIDDEN, torch.float32),
        (TOP_K, nixl_routed._IDS_DTYPE),
        (TOP_K, nixl_routed._WEIGHTS_DTYPE),
        *([(1, torch.int32)] if delta else []),
    ]
    conn._rows = [torch.zeros(rows, w, dtype=d) for w, d in columns]
    conn._pack = [torch.zeros(rows, w, dtype=d) for w, d in columns]
    # FFN receive buffers: per (stage, Attention rank) a region of max_tokens
    # rows.
    conn.ffn_buffers = {
        ffn: [torch.zeros(SLOTS * MAX_TOKENS, w, dtype=d) for w, d in columns]
        for ffn in range(FFN)
    }
    conn._peer_agents = {ffn: f"ffn-{ffn}" for ffn in range(FFN)}
    conn._peer_regions = {
        ffn: [(t.data_ptr(), t.stride(0) * t.element_size()) for t in bufs]
        for ffn, bufs in conn.ffn_buffers.items()
    }
    return conn


def _send(conn, layer: int, value: float, mode: str) -> None:
    hidden = torch.full((TOKENS, HIDDEN), value)
    ids = torch.arange(TOKENS * TOP_K).view(TOKENS, TOP_K)
    weights = torch.full((TOKENS, TOP_K), value)
    context = SimpleNamespace(metadata=SimpleNamespace(stage_idx=0, layer_idx=layer))
    extra = {} if mode == "plain" else {"delta": FakeDeltaState(), "layer_idx": layer}
    conn.send_attn_output(hidden, context, topk_ids=ids, topk_weights=weights, **extra)


def _first_values(conn, mode: str) -> list[float]:
    """The value of each delivered WRITE's rows (its first span)."""
    out = []
    for spans in conn.agent.delivered:
        if mode == "plain":
            got = torch.frombuffer(bytearray(spans[0]), dtype=torch.float32)
        else:
            got = torch.frombuffer(bytearray(spans[0]), dtype=torch.uint8).float()
        assert torch.all(got == got[0]), "a WRITE mixed two layers' rows"
        out.append(float(got[0]))
    return out


def _two_layers(conn, mode: str) -> None:
    """Layer 0 of stage 0, its partial sums back (recv_ffn_output's
    bookkeeping without its waits), then layer 1 of the same stage."""
    _send(conn, 0, 1.0, mode)
    conn._nixl_pending.pop(0)
    conn._delta_pending.pop(0, None)
    _send(conn, 1, 2.0, mode)
    conn._finish_writes()


@pytest.mark.parametrize("mode", ["plain", "delta", "direct"])
@pytest.mark.parametrize("send_thread", [False, True])
def test_pack_waits_for_the_writes_in_flight(monkeypatch, mode, send_thread):
    conn = _connector(
        monkeypatch, polls=25, wait_at_pack=True, send_thread=send_thread, mode=mode
    )
    _two_layers(conn, mode)
    # Layer 0's WRITEs (one per FFN rank) delivered layer 0's rows.
    assert _first_values(conn, mode) == [1.0] * FFN + [2.0] * FFN
    assert not conn._writes and not conn._sending


@pytest.mark.parametrize("mode", ["plain", "delta", "direct"])
def test_without_a_wait_the_pack_overwrites_a_write_in_flight(monkeypatch, mode):
    """The check above can fail: with nobody waiting between the layers (the
    setting off and recv_ffn_output's wait skipped), the held WRITEs of layer
    0 deliver layer 1's rows."""
    conn = _connector(
        monkeypatch, polls=25, wait_at_pack=False, send_thread=False, mode=mode
    )
    _two_layers(conn, mode)
    assert _first_values(conn, mode)[:FFN] == [2.0] * FFN


@pytest.mark.parametrize("wait_at_pack", [False, True])
def test_recv_waits_for_the_writes_only_when_off(monkeypatch, wait_at_pack):
    conn = _connector(
        monkeypatch, polls=1, wait_at_pack=wait_at_pack, send_thread=False, mode="plain"
    )
    conn._results = torch.zeros(1)
    conn._nixl_pending[0] = SimpleNamespace(
        num_tokens=TOKENS, seq=1, send_counts=[TOKENS] * FFN
    )
    finished = []
    monkeypatch.setattr(conn, "_finish_writes", lambda slot=None: finished.append(slot))
    monkeypatch.setattr(nixl_routed, "dbo_yield", lambda: None)

    class ReachedError(Exception):
        pass

    def combine_wait(*args, **kwargs):
        raise ReachedError

    monkeypatch.setattr(conn, "_wait_notifs", combine_wait)
    with pytest.raises(ReachedError):
        conn.recv_ffn_output(torch.zeros(TOKENS, HIDDEN), ubatch_idx=0)
    assert finished == ([] if wait_at_pack else [0])

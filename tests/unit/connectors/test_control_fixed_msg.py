# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_CTRL_FIXED_MSG: one fixed-size control message per destination."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

import afd_plugin.connectors.metadata as md  # noqa: E402
from afd_plugin.connectors.metadata import (  # noqa: E402
    AFDControlPayload,
    AFDDPMetadata,
    decode_control_payload,
    encode_control_payload,
)


def _payload(stage_tokens, dp_size=1, **flags):
    return AFDControlPayload(
        dp_metadata_list={
            idx: AFDDPMetadata(
                num_tokens_across_dp_cpu=torch.tensor(
                    [tokens] * dp_size, dtype=torch.int32
                ),
                max_tokens_across_dp_cpu=torch.tensor(tokens, dtype=torch.int32),
            )
            for idx, tokens in enumerate(stage_tokens)
        },
        is_graph_capturing=flags.get("capturing", False),
        is_warmup=flags.get("warmup", False),
        is_graph_replaying=flags.get("replaying", False),
        is_profile=flags.get("profile", False),
    )


def _payloads():
    return [
        _payload([7]),
        _payload([3, 5]),
        _payload([40, 40, 41]),
        _payload([64, 64, 64, 63], dp_size=2),
        _payload([1, 2, 3, 4], capturing=True, warmup=True),
        _payload([9, 9], replaying=True, profile=True),
        _payload([256]),
    ]


def _as_plain(payload: AFDControlPayload):
    return (
        {
            int(idx): (
                [int(v) for v in meta.num_tokens_across_dp_cpu.tolist()],
                int(meta.max_tokens_across_dp_cpu),
            )
            for idx, meta in payload.dp_metadata_list.items()
        },
        payload.is_graph_capturing,
        payload.is_warmup,
        payload.is_graph_replaying,
        payload.is_profile,
    )


# --------------------------------------------------------------- the message


def test_pack_unpack_keeps_payload_bytes():
    buf = np.full(md.CONTROL_MSG_BYTES, 0xAB, dtype=np.uint8)
    for payload in _payloads():
        data = encode_control_payload(payload)
        md.pack_control_message(data, buf)
        assert md.unpack_control_message(buf) == data
        assert not buf[8 + len(data) :].any()
        assert _as_plain(decode_control_payload(md.unpack_control_message(buf))) == (
            _as_plain(payload)
        )


def test_shorter_payload_after_longer_one_leaves_no_stale_bytes():
    buf = np.zeros(md.CONTROL_MSG_BYTES, dtype=np.uint8)
    md.pack_control_message(b"x" * 300, buf)
    md.pack_control_message(b"yy", buf)
    assert md.unpack_control_message(buf) == b"yy"
    assert not buf[10:].any()


def test_payload_over_the_limit_stops():
    buf = np.zeros(md.CONTROL_MSG_BYTES, dtype=np.uint8)
    limit = md.CONTROL_MAX_PAYLOAD_BYTES
    assert limit == 4088
    md.pack_control_message(b"z" * limit, buf)
    assert md.unpack_control_message(buf) == b"z" * limit
    with pytest.raises(ValueError, match="does not fit"):
        md.pack_control_message(b"z" * (limit + 1), buf)


@pytest.mark.parametrize("length", [-1, md.CONTROL_MAX_PAYLOAD_BYTES + 1, 10**6])
def test_unpack_rejects_a_bad_length(length):
    buf = np.zeros(md.CONTROL_MSG_BYTES, dtype=np.uint8)
    buf[:8] = np.frombuffer(np.int64(length).tobytes(), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="payload length"):
        md.unpack_control_message(buf)


def test_unpack_rejects_a_message_of_another_size():
    with pytest.raises(RuntimeError, match="expected"):
        md.unpack_control_message(np.zeros(8, dtype=np.uint8))


# ------------------------------------------ the pinned buffer and its event


class _Stream:
    """Work queued on a fake CUDA stream, run in order when synchronized."""

    def __init__(self):
        self.queue = []

    def run_until(self, marker):
        while self.queue:
            item = self.queue.pop(0)
            if item is marker:
                return
            item()

    def run_all(self):
        while self.queue:
            item = self.queue.pop(0)
            if callable(item):
                item()


class _Event:
    def __init__(self, stream):
        self.stream = stream
        self.marker = None

    def record(self, _stream=None):
        self.marker = object()
        self.stream.queue.append(self.marker)

    def synchronize(self):
        if self.marker is not None and self.marker in self.stream.queue:
            self.stream.run_until(self.marker)


class _DeviceBuffer:
    """A device buffer whose copies and sends run when the stream does."""

    def __init__(self, stream):
        self.stream = stream
        self.data = np.zeros(md.CONTROL_MSG_BYTES, dtype=np.uint8)

    def copy_(self, host, non_blocking=False):
        assert non_blocking
        self.stream.queue.append(
            lambda: self.data.__setitem__(slice(None), host.numpy())
        )


def _fake_cuda_sender(monkeypatch, stream):
    monkeypatch.setattr(torch.cuda, "Event", lambda: _Event(stream))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device=None: stream)
    sender = object.__new__(md._FixedControlSender)
    sender.device = torch.device("cuda", 0)
    sender.cuda = True
    sender.host = torch.zeros(md.CONTROL_MSG_BYTES, dtype=torch.uint8)
    sender.host_np = sender.host.numpy()
    sender.wire = _DeviceBuffer(stream)
    sender.copied = None
    return sender


def _send_back_to_back(sender, stream, payloads):
    """Stage and 'send' each payload with nothing run in between; the sends
    run on the stream after the copies queued before them, as NCCL does."""
    received = []
    for payload in payloads:
        wire = sender.stage(encode_control_payload(payload))
        stream.queue.append(lambda w=wire: received.append(w.data.copy()))
    stream.run_all()
    return [md.unpack_control_message(message) for message in received]


def test_pinned_buffer_waits_for_the_previous_copy(monkeypatch):
    stream = _Stream()
    sender = _fake_cuda_sender(monkeypatch, stream)
    payloads = _payloads()
    got = _send_back_to_back(sender, stream, payloads)
    assert got == [encode_control_payload(p) for p in payloads]


def test_without_the_event_wait_back_to_back_steps_would_mix(monkeypatch):
    """The fake stream is able to show the race the event wait prevents."""
    stream = _Stream()
    sender = _fake_cuda_sender(monkeypatch, stream)

    class _NoWait(_Event):
        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "Event", lambda: _NoWait(stream))
    payloads = _payloads()[:2]
    got = _send_back_to_back(sender, stream, payloads)
    assert got[0] != encode_control_payload(payloads[0])


# ------------------------------------------- real messages over a gloo group


def _control_worker(rank, world, init_file, fixed, out_dir):
    md.CTRL_FIXED_MSG = fixed
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", world_size=world, rank=rank
    )
    sends = []
    real_send = dist.send

    def counting_send(tensor, dst, group=None):
        sends.append(int(tensor.numel()))
        return real_send(tensor, dst=dst, group=group)

    dist.send = counting_send
    ffn_size = world - 1
    payloads = _payloads()
    cpu = torch.device("cpu")
    try:
        if rank == ffn_size:
            for payload in payloads:
                md.send_control_payload(
                    payload,
                    dst=list(range(ffn_size)),
                    group=dist.group.WORLD,
                    device=cpu,
                )
            result = {"sends": sends}
        else:
            got = [
                encode_control_payload(
                    md.recv_control_payload(
                        src=ffn_size, group=dist.group.WORLD, device=cpu
                    )
                ).decode()
                for _ in payloads
            ]
            result = {"got": got}
        with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
            json.dump(result, f)
    finally:
        dist.send = real_send
        dist.destroy_process_group()


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("ffn_size", [1, 2, 3])
def test_ffn_decodes_the_same_bytes(tmp_path, ffn_size, fixed):
    world = ffn_size + 1
    mp.spawn(
        _control_worker,
        args=(world, str(tmp_path / "init"), fixed, str(tmp_path)),
        nprocs=world,
        join=True,
    )
    want = [encode_control_payload(p).decode() for p in _payloads()]
    for ffn in range(ffn_size):
        with open(tmp_path / f"rank{ffn}.json") as f:
            assert json.load(f)["got"] == want
    with open(tmp_path / f"rank{ffn_size}.json") as f:
        sends = json.load(f)["sends"]
    if fixed:
        assert sends == [md.CONTROL_MSG_BYTES] * (len(want) * ffn_size)
    else:
        assert len(sends) == 2 * len(want) * ffn_size

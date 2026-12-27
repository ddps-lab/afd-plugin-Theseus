# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_CTRL_FIXED_MSG: the micro-batch DP metadata is built once per step."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.forward_context import BatchDescriptor, ForwardContext  # noqa: E402

import afd_plugin.v1.worker.attention_metadata as am  # noqa: E402
import afd_plugin.v1.worker.ubatch_wrapper as uw  # noqa: E402
from afd_plugin.v1.worker.attention_model_runner import (  # noqa: E402
    AFDAttentionModelRunner,
)
from afd_plugin.v1.worker.ubatch_wrapper import AFDUBatchWrapper  # noqa: E402

# ------------------------------------ the micro-batch DP metadata, built once


def _parallel_config():
    return SimpleNamespace(
        data_parallel_size=1,
        data_parallel_rank=0,
        is_moe_model=True,
        prefill_context_parallel_size=1,
        tensor_parallel_size=1,
        use_ubatching=True,
        num_ubatches=2,
        dbo_decode_token_threshold=2,
        dbo_prefill_token_threshold=12,
    )


class _Slice:
    def __init__(self, start, stop):
        self.token_slice = slice(start, stop)
        self.request_slice = slice(start, stop)

    @property
    def num_tokens(self):
        return self.token_slice.stop - self.token_slice.start


class _Connector:
    def __init__(self):
        self.sent = []
        self.control_plane = self

    def update_state_from_dp_metadata(self, payload):
        pass

    def send_dp_metadata_list(self, payload):
        self.sent.append(payload.dp_metadata_list)


def _runner():
    runner = object.__new__(AFDAttentionModelRunner)
    runner.vllm_config = SimpleNamespace(parallel_config=_parallel_config())
    runner.connector = _Connector()
    runner._is_warmup = False
    runner._afd_is_graph_capturing = False
    runner._afd_suppress_metadata_send = False
    runner._afd_pending_metadata = None
    runner._afd_transaction_counter = 0
    return runner


def _forward_context(ubatch_slices):
    return ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
        dp_metadata=None,
        ubatch_slices=ubatch_slices,
        batch_descriptor=BatchDescriptor(num_tokens=8),
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )


@pytest.mark.parametrize("fixed", [False, True])
def test_install_hands_the_sent_list_to_the_wrapper_only_when_on(monkeypatch, fixed):
    monkeypatch.setattr(am, "CTRL_FIXED_MSG", fixed)
    runner = _runner()
    slices = [_Slice(0, 3), _Slice(3, 8)]
    forward_context = _forward_context(slices)
    runner.install_afd_metadata_on_forward_context(forward_context)
    sent = runner.connector.sent[0]
    handed = forward_context.additional_kwargs.get(am.UBATCH_DP_METADATA_KEY)
    if fixed:
        assert handed is not None and [m is sent[i] for i, m in enumerate(handed)] == [
            True,
            True,
        ]
    else:
        assert handed is None
    assert [int(sent[i].num_tokens_across_dp_cpu[0]) for i in (0, 1)] == [3, 5]


def test_install_hands_nothing_without_micro_batches(monkeypatch):
    monkeypatch.setattr(am, "CTRL_FIXED_MSG", True)
    runner = _runner()
    forward_context = _forward_context(None)
    forward_context.dp_metadata = SimpleNamespace(num_tokens_across_dp_cpu=[8])
    runner.install_afd_metadata_on_forward_context(forward_context)
    assert am.UBATCH_DP_METADATA_KEY not in forward_context.additional_kwargs


def _call_wrapper(monkeypatch, forward_context):
    wrapper = object.__new__(AFDUBatchWrapper)
    wrapper.vllm_config = SimpleNamespace(parallel_config=_parallel_config())
    wrapper.cudagraphs = {}
    wrapper.sm_control = nullcontext()
    wrapper.runnable = None
    wrapper._afd_metadata_installer = None
    captured = {}

    def make(**kwargs):
        captured.update(kwargs)
        return "ubatch-metadata"

    wrapper._make_ubatch_metadata = make
    wrapper._run_ubatches = lambda metadata, model: metadata
    monkeypatch.setattr(uw, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(uw.torch.cuda, "current_stream", lambda *_a: None)
    out = AFDUBatchWrapper.__call__(
        wrapper,
        input_ids=None,
        positions=None,
        inputs_embeds=None,
        intermediate_tensors=None,
    )
    assert out == "ubatch-metadata"
    return captured["dp_metadata"]


@pytest.mark.parametrize("fixed", [False, True])
def test_wrapper_reuses_the_sent_list_and_drops_it(monkeypatch, fixed):
    monkeypatch.setattr(am, "CTRL_FIXED_MSG", fixed)
    monkeypatch.setattr(uw, "CTRL_FIXED_MSG", fixed)
    runner = _runner()
    slices = [_Slice(0, 3), _Slice(3, 8)]
    forward_context = _forward_context(slices)
    runner.install_afd_metadata_on_forward_context(forward_context)
    dp_metadata = _call_wrapper(monkeypatch, forward_context)
    sent = runner.connector.sent[0]
    assert [int(m.num_tokens_across_dp_cpu[0]) for m in dp_metadata] == [3, 5]
    assert [int(m.max_tokens_across_dp_cpu[0]) for m in dp_metadata] == [3, 5]
    assert all((dp_metadata[i] is sent[i]) == fixed for i in (0, 1))
    assert am.UBATCH_DP_METADATA_KEY not in forward_context.additional_kwargs

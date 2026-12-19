# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Delta dispatch through the DeepSeek wrapper's glue code.

The Attention side's ``ResidualRecordingRMSNorm``, ``RoutedExpertsProxy`` and
``routed_moe_forward``, the model's ``_init_delta_dispatch`` and the FFN
side's ``compute_routed_experts_output`` run on CPU as in the server, with one
or four FFN models; the wire is a loopback doing the connector's steps on the
real dispatch plan (``P2pAll2AllEngine``), and the experts are a stand-in.
The CPU norm rounds the residual sum to the model dtype before normalizing,
as vLLM's CUDA kernels do (the torch reference normalizes the fp32 sum, which
the FFN rank cannot rebuild); that the FFN-side call reproduces the CUDA
kernel bit for bit is checked on CUDA.
"""

from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import torch
    from torch import nn
else:
    torch = pytest.importorskip("torch")
    nn = torch.nn
pytest.importorskip("vllm")

from vllm.config import (  # noqa: E402
    CompilationConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CompilationMode  # noqa: E402
from vllm.distributed.device_communicators.p2p_nccl_all2all import (  # noqa: E402
    P2pAll2AllEngine,
)
from vllm.model_executor.layers.layernorm import RMSNorm  # noqa: E402

from afd_plugin.config import AFDConfig  # noqa: E402
from afd_plugin.connectors.gpu import routed as routed_connector  # noqa: E402
from afd_plugin.delta_dispatch import (  # noqa: E402
    CODE_MASK,
    CODE_SHIFT,
    D_INT3,
    D_INT4,
    D_INT8,
    H_BF16,
    H_INT4,
    QUANT_GROUP_SIZE,
    row_bytes,
)
from afd_plugin.expert_copies import CopyRouter, placement_has_copies  # noqa: E402
from afd_plugin.model_executor.models import deepseek_v2 as adapter  # noqa: E402
from afd_plugin.model_executor.models import routed_moe  # noqa: E402

HIDDEN = 256
TOKENS = 5
LAYERS = 7  # layer 0 dense, layers 1-6 MoE
MOE_LAYERS = tuple(range(1, LAYERS))
TOP_K = 2
NUM_EXPERTS = 8
EPS = 1e-6
SCALE = 2.5
PAD_ROWS = 3  # fixed-size experts launch: rows past the received ones


def _rounded_sum_norm(self, x, residual=None):
    """vLLM's CUDA RMSNorm arithmetic: residual sum rounded to the model
    dtype, then ``x * rsqrt(mean(x^2) + eps) * w`` in fp32, rounded once."""
    if residual is not None:
        residual = (x.float() + residual.float()).to(x.dtype)
        x = residual
    xf = x.float()
    scale = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
    out = (xf * scale * self.weight.float()).to(x.dtype)
    return out if residual is None else (out, residual)


@pytest.fixture
def cpu_config(monkeypatch):
    monkeypatch.setattr(RMSNorm, "forward_native", _rounded_sum_norm)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        yield


@pytest.fixture
def context(monkeypatch):
    """The forward context the proxy and the FFN model read the stage from."""
    ctx = SimpleNamespace(
        forward=SimpleNamespace(ubatch_idx=0),
        afd=SimpleNamespace(stage_idx=0, connector=None),
    )
    monkeypatch.setattr(routed_moe, "get_forward_context", lambda: ctx.forward)
    for module in (routed_moe, adapter):
        monkeypatch.setattr(
            module, "get_afd_metadata_from_forward_context", lambda: ctx.afd
        )
    monkeypatch.setattr(adapter, "get_tensor_model_parallel_world_size", lambda: 1)
    return ctx


def _vllm_config(delta: dict | None, combine: dict | None = None) -> SimpleNamespace:
    extra = {} if delta is None else {"delta_dispatch": delta}
    if combine is not None:
        extra["combine"] = combine
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, enforce_eager=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=TOKENS),
        additional_config={"afd": {"connector_extra_config": extra}},
    )


def _afd_config(role: str, num_ffn: int, connector: str) -> AFDConfig:
    return AFDConfig(
        role=role,
        connector=connector,
        compute_gate_on_attention=True,
        num_attention_ranks=1,
        num_ffn_ranks=num_ffn,
    )


def _routed_shell(cls: Any, layer_idx: int) -> nn.Module:
    """A routed MoE module without its native construction (the delta wiring
    only looks at its type and, on Attention, its proxy)."""
    mlp = cls.__new__(cls)
    nn.Module.__init__(mlp)
    if cls is adapter.AFDDeepseekV2RoutedAttentionMoE:
        mlp.experts = routed_moe.RoutedExpertsProxy(layer_idx=layer_idx)
    return mlp


def _expert(x: torch.Tensor, expert: int) -> torch.Tensor:
    return torch.tanh(x.float() * (0.5 + 0.1 * expert))


class _FFNLayer(nn.Module):
    """FFN rank ``ffn`` of ``num_ffn``: holds the experts ``held`` marks
    (default: ``ffn * E/F`` onwards, the plan's contiguous placement) and,
    like the experts kernel, computes the row's ids it holds (-1: none);
    records its experts' inputs and the experts it computed."""

    def __init__(
        self, layer_idx: int, ffn: int, num_ffn: int, held: torch.Tensor | None
    ) -> None:
        super().__init__()
        if layer_idx in MOE_LAYERS:
            self.mlp = _routed_shell(adapter.AFDDeepseekV2RoutedFFNMoE, layer_idx)
        else:
            self.mlp = nn.Identity()
        self.post_attention_layernorm = RMSNorm(HIDDEN, eps=EPS)
        if held is None:
            held = torch.arange(NUM_EXPERTS) // (NUM_EXPERTS // num_ffn) == ffn
        self.layer_idx, self.held = layer_idx, held
        self.inputs: list[torch.Tensor] = []
        self.computed: list[int] = []

    def compute_routed_experts_output(
        self, x, topk_weights, topk_ids, a1q_scale=None
    ) -> torch.Tensor:
        assert x.shape[0] == topk_ids.shape[0] and a1q_scale is None
        real = int((topk_ids >= 0).any(-1).sum())
        self.inputs.append(x[:real].clone())
        out = torch.zeros(x.shape[0], HIDDEN)
        for r in range(real):
            # The plan sends a row only to the ranks holding its experts, and a
            # real row has no -1 id (vLLM's Triton experts would sum its slot).
            assert all(e >= 0 for e in topk_ids[r].tolist())
            assert any(bool(self.held[e]) for e in topk_ids[r].tolist())
            for k in range(TOP_K):
                e = int(topk_ids[r, k])
                if e >= 0 and bool(self.held[e]):
                    out[r] += topk_weights[r, k] * _expert(x[r], e)
                    self.computed.append(e)
        return out.to(x.dtype)


class _AttnLayer(nn.Module):
    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        if layer_idx in MOE_LAYERS:
            self.mlp = _routed_shell(adapter.AFDDeepseekV2RoutedAttentionMoE, layer_idx)
        else:
            self.mlp = nn.Identity()
        self.post_attention_layernorm = RMSNorm(HIDDEN, eps=EPS)


def _model(
    role: str,
    delta: dict | None,
    num_ffn: int = 1,
    ffn: int = 0,
    connector: str = "NixlRoutedAFDConnector",
    held: dict[int, torch.Tensor] | None = None,
    combine: dict | None = None,
):
    """The parts of AFDDeepseekV2Model the delta wiring and the FFN compute use."""
    vllm_config = _vllm_config(delta, combine)
    layers = [
        _AttnLayer(idx)
        if role == "attention"
        else _FFNLayer(idx, ffn, num_ffn, None if held is None else held.get(idx))
        for idx in range(LAYERS)
    ]
    model = SimpleNamespace(
        start_layer=0,
        end_layer=LAYERS,
        layers=layers,
        config=SimpleNamespace(
            rms_norm_eps=EPS, routed_scaling_factor=SCALE, hidden_size=HIDDEN
        ),
        hidden_size=HIDDEN,
        ffn_delta=None,
        vllm_config=vllm_config,
    )
    cfg = adapter.DeltaDispatchConfig.from_vllm_config(vllm_config)
    if cfg.enabled:
        adapter.AFDDeepseekV2Model._init_delta_dispatch(
            model,
            cfg,
            vllm_config,
            _afd_config(role, num_ffn, connector),
            adapter.CombineConfig.from_vllm_config(vllm_config),
        )
    return model, cfg


class _Loopback:
    """The NIXL connector's steps between the ranks (``_send_attn_delta``,
    ``_complete_prefetch``, ``recv_attn_output``, ``recv_ffn_output``) on the
    real dispatch plan, handing each FFN model its rows. The plan starts with
    the connector's own ``_begin_plan`` (per-layer expert placement, copies)
    and each FFN rank gets the rows' ids its ``_mask_copied_ids`` leaves."""

    def __init__(self, cfg, ffns, ctx, owners=None, router=None, combine=None) -> None:
        self.delta_dispatch, self.ffns, self.ctx = cfg, ffns, ctx
        self.combine = combine or adapter.CombineConfig()
        # Per dispatch: the FFN ranks' exact partial sums and the received ones.
        self.returned: list[tuple[torch.Tensor, torch.Tensor]] = []
        num_ffn = len(ffns)
        self.engine = P2pAll2AllEngine(
            None, num_ffn, num_ffn + 1, NUM_EXPERTS // num_ffn, TOKENS, "cpu"
        )
        placed = owners is not None or router is not None
        self.expert_placement_file = "test" if placed else None
        self._layer_owner, self._copy_router = owners, router
        self._copy_rank_of: dict[int, torch.Tensor] = {}
        self.sent: list[dict] = []

    def quantize_for_dispatch(self, hidden_states):
        return hidden_states, None

    def send_attn_output(
        self,
        hidden_states,
        context,
        *,
        topk_weights,
        topk_ids,
        a1q_scale,
        delta=None,
        h_prime=None,
        layer_idx=None,
    ):
        cfg = self.delta_dispatch
        stage = context.metadata.stage_idx
        assert self.ctx.afd.stage_idx == stage
        pending = routed_connector.P2pNcclRoutedAFDConnector._begin_plan(
            self, topk_ids, stage, context.metadata.layer_idx
        )
        packed = None
        if cfg.enabled:
            packed = delta.prepare(layer_idx, stage, pending.order, pending.num_tokens)
        plan = self.engine.finish_plan_local(pending)
        n = plan.num_send
        if cfg.enabled:
            totals = delta.ffn_bytes(packed, plan.send_counts[: delta.num_ffn])
            data = torch.zeros(sum(totals), dtype=torch.uint8)
            words = torch.zeros(n, dtype=torch.int32)
            src = hidden_states if cfg.sends_x else h_prime
            delta.encode(packed, src, n, data, words, 0)
            self.sent.append(
                {
                    "layer": layer_idx,
                    "stage": stage,
                    "codes": ((words >> CODE_SHIFT) & CODE_MASK).tolist(),
                    "bytes": totals,
                    "x": hidden_states[plan.perm].clone(),
                }
            )
        ids, weights = topk_ids[plan.perm], topk_weights[plan.perm]
        routed_connector.P2pNcclRoutedAFDConnector._mask_copied_ids(
            self, ids, stage, plan, pending
        )
        rows = hidden_states[plan.perm]
        partials, compressed, row, byte = [], [], 0, 0
        for f, model in enumerate(self.ffns):
            count = plan.send_counts[f]
            launch_ids = torch.cat(
                [ids[row : row + count], torch.full((PAD_ROWS, TOP_K), -1)]
            ).to(topk_ids.dtype)
            launch_weights = torch.cat(
                [weights[row : row + count], torch.zeros(PAD_ROWS, TOP_K)]
            )
            if cfg.enabled:
                received = data[byte : byte + totals[f]]
                model.ffn_delta.receive(stage, words[row : row + count])
                byte += totals[f]
            else:
                received = torch.cat(
                    [rows[row : row + count], torch.zeros(PAD_ROWS, HIDDEN)]
                ).to(rows.dtype)
            out = adapter.AFDDeepseekV2Model.compute_routed_experts_output(
                model, received, context.metadata.layer_idx, launch_weights, launch_ids
            )
            partials.append(out[:count])
            if self.combine.enabled:
                # The FFN model compressed its rows after the experts.
                compressed.append(model.ffn_delta.combine_bytes(stage, count).clone())
            row += count
        self._pending = (plan, torch.cat(partials), packed, delta, compressed)

    def recv_ffn_output(self, ref_tensor, ubatch_idx):
        plan, back, packed, delta, compressed = self._pending
        exact = back
        if self.combine.enabled:
            # The connector's steps: bytes gathered in FFN rank order,
            # rebuilt in fp32, into the states, summed in the model dtype.
            assert packed is not None
            data = torch.cat(compressed)
            received = delta.decode_combine(
                ubatch_idx, data, plan.num_send, packed.layer_pos
            )
            delta.after_combine(packed, plan.num_send, received)
            back = received.to(back.dtype)
        elif self.delta_dispatch.enabled:
            delta.after_combine(packed, plan.num_send, back)
        self.returned.append((exact.float(), back.float()))
        out = torch.empty_like(ref_tensor)
        self.engine.combine_accumulate(plan, back, out)
        return out


class _Router:
    def __init__(self, gen) -> None:
        self.gen = gen

    def select_experts(self, *, hidden_states, router_logits, topk_indices_dtype):
        n = hidden_states.shape[0]
        scores = torch.rand(n, NUM_EXPERTS, generator=self.gen)
        ids = scores.topk(TOP_K, dim=-1).indices  # distinct experts per token
        weights = torch.rand(n, TOP_K, generator=self.gen)
        return weights, ids.to(topk_indices_dtype)


def _run(
    delta: dict | None,
    ctx,
    stages: int,
    num_ffn: int,
    placement: dict[int, list[list[int]]] | None = None,
    home: dict[int, list[int]] | None = None,
    combine: dict | None = None,
) -> dict:
    """One forward over the MoE layers, ``stages`` micro-batches interleaved
    per layer like the pipeline; returns what every FFN rank's experts saw,
    the final hidden states, the dispatched rows and the models. With
    ``placement`` (per MoE layer, the experts of each FFN rank, copies on
    several) the plan and the FFN ranks follow it."""
    owners = router = held = None
    if placement is not None:
        held = [
            {
                layer: torch.isin(torch.arange(NUM_EXPERTS), torch.tensor(ranks[f]))
                for layer, ranks in placement.items()
            }
            for f in range(num_ffn)
        ]
        if placement_has_copies(placement):
            router = CopyRouter(
                placement, home, NUM_EXPERTS, num_ffn, TOP_K, TOKENS, stages, "cpu"
            )
        else:
            owners = routed_connector.expert_owner_tables(placement, NUM_EXPERTS, "cpu")
    attn, cfg = _model("attention", delta, num_ffn, combine=combine)
    ffns = [
        _model(
            "ffn",
            delta,
            num_ffn,
            f,
            held=None if held is None else held[f],
            combine=combine,
        )[0]
        for f in range(num_ffn)
    ]
    gen = torch.Generator().manual_seed(0)
    # Same loaded norm weights on all ranks (the norm is a both-roles weight).
    for idx in range(LAYERS):
        weight = 1.0 + 0.1 * torch.randn(HIDDEN, generator=gen)
        with torch.no_grad():
            for model in (attn, *ffns):
                model.layers[idx].post_attention_layernorm.weight.copy_(weight)
    wire = _Loopback(
        cfg,
        ffns,
        ctx,
        owners,
        router,
        adapter.CombineConfig.from_mapping(combine),
    )
    ctx.afd.connector = wire
    router = _Router(gen)
    residual = [
        torch.randn(TOKENS, HIDDEN, generator=gen).bfloat16() for _ in range(stages)
    ]
    hidden = [
        torch.randn(TOKENS, HIDDEN, generator=gen).bfloat16() for _ in range(stages)
    ]
    for layer_idx in MOE_LAYERS:
        layer = attn.layers[layer_idx]
        for stage in range(stages):
            ctx.forward.ubatch_idx = stage
            ctx.afd.stage_idx = stage
            attn_out = (hidden[stage].float() * 0.5).bfloat16()
            x, residual[stage] = layer.post_attention_layernorm(
                attn_out, residual[stage]
            )
            hidden[stage] = routed_moe.routed_moe_forward(
                x,
                gate=lambda h: (torch.zeros(h.shape[0], NUM_EXPERTS), None),
                router=router,
                proxy=layer.mlp.experts,
                shared_experts=lambda h: (h.float() * 0.1).bfloat16(),
                routed_scaling_factor=SCALE,
                tp_size=1,
            )
    return {
        "inputs": [
            x for f in ffns for layer in f.layers for x in getattr(layer, "inputs", [])
        ],
        "hidden": hidden,
        "sent": wire.sent,
        "returned": wire.returned,
        "attn": attn,
        "ffns": ffns,
    }


def _offline_quantize(x: torch.Tensor, bits: int) -> torch.Tensor:
    sh = x.shape
    g = x.reshape(*sh[:-1], sh[-1] // QUANT_GROUP_SIZE, QUANT_GROUP_SIZE)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    n = 2**bits - 1
    s = ((hi - lo).clamp_min(1e-12) / n).half().float()
    lo = lo.half().float()
    return (torch.round((g - lo) / s).clamp(0, n) * s + lo).reshape(sh)


@pytest.mark.parametrize("num_ffn", [1, 4])
@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize("mode", ["full_bf16", "delta_fp32"])
def test_uncompressed_modes_reproduce_off(cpu_config, context, mode, stages, num_ffn):
    off = _run(None, context, stages, num_ffn)
    on = _run({"mode": mode}, context, stages, num_ffn)
    assert len(on["inputs"]) == len(off["inputs"]) >= len(MOE_LAYERS) * stages
    # Every FFN rank's experts get exactly the off path's x at every layer and
    # stage, so the whole forward is the same.
    for x_on, x_off in zip(on["inputs"], off["inputs"], strict=True):
        assert torch.equal(x_on, x_off)
    for h_on, h_off in zip(on["hidden"], off["hidden"], strict=True):
        assert torch.equal(h_on, h_off)


def test_off_mode_keeps_native_modules(cpu_config, context):
    run = _run(None, context, 1, 4)
    for layer in run["attn"].layers:
        assert type(layer.post_attention_layernorm) is RMSNorm
        if layer.mlp.__class__ is adapter.AFDDeepseekV2RoutedAttentionMoE:
            assert layer.mlp.experts.delta is None
    assert all(f.ffn_delta is None for f in run["ffns"])
    assert run["sent"] == []


class _ReplayGraphs:
    """``SegmentGraphs`` on CPU: the first call of a key stands for the
    capture (the piece runs on other inputs, its Python side effects
    included), every call then for a replay (the piece's tensors only: the
    norm's record of h' does not run)."""

    def __init__(self, norms: list[nn.Module]) -> None:
        self._norms = norms
        self._seen: set[tuple[int, int, int]] = set()

    def run(self, layer_idx, slot, fn, inputs):
        key = (layer_idx, slot, int(inputs[0].shape[0]))
        if key not in self._seen:
            self._seen.add(key)
            fn(*[torch.full_like(x, 0.25) for x in inputs])
        records = [norm.record for norm in self._norms]
        for norm in self._norms:
            norm.record = lambda residual: None
        try:
            return tuple(fn(*inputs))
        finally:
            for norm, record in zip(self._norms, records, strict=True):
                norm.record = record


def _graphed_layer(layer: nn.Module, graphs: _ReplayGraphs) -> SimpleNamespace:
    """The parts of AFDDeepseekV2DecoderLayer its graphed forward uses, around
    the delta-wired ``layer`` (stand-in projections, rope and attention)."""
    kv = HIDDEN // 4
    attn = SimpleNamespace(
        q_size=HIDDEN,
        kv_size=kv,
        qkv_proj=lambda x: (torch.cat([x, x[:, :kv] * 2, x[:, kv : 2 * kv]], -1), None),
        rotary_emb=lambda positions, q, k: (q, k),
        attn=lambda q, k, v: torch.tanh(q),
        o_proj=lambda x: (x * 0.5, None),
    )
    mlp = layer.mlp
    mlp.gate = lambda h: (h[:, :NUM_EXPERTS].float(), None)
    mlp.router = SimpleNamespace(
        select_experts=lambda hidden_states, router_logits, topk_indices_dtype: (
            lambda w, i: (w, i.to(topk_indices_dtype))
        )(*torch.topk(router_logits.softmax(-1), TOP_K))
    )
    fake = SimpleNamespace(
        layer_idx=layer.mlp.experts.layer_idx,
        attn_graphs=(graphs, graphs),
        self_attn=attn,
        input_layernorm=RMSNorm(HIDDEN, eps=EPS),
        post_attention_layernorm=layer.post_attention_layernorm,
        mlp=mlp,
    )
    cls = adapter.AFDDeepseekV2DecoderLayer
    fake._graphed_pre_attention = cls._graphed_pre_attention.__get__(fake)
    fake._graphed_post_attention = cls._graphed_post_attention.__get__(fake)
    return fake


@pytest.mark.parametrize("stages", [1, 2])
def test_graphed_layer_records_the_eager_h_prime(cpu_config, context, stages):
    """AFD_ATTN_GRAPH_DELTA: the graphed layer records, for every stage and
    every routed layer (the first, which starts the delta states, included),
    the h' the eager post-attention norm records, not the one its capture
    left."""
    model, _ = _model("attention", {"mode": "delta_fp32"})
    routed = [model.layers[idx] for idx in MOE_LAYERS]
    graphs = _ReplayGraphs([layer.post_attention_layernorm for layer in routed])
    gen = torch.Generator().manual_seed(11)
    positions = torch.arange(TOKENS)
    for step in range(2):
        for stage in range(stages):
            context.forward.ubatch_idx = stage
            context.afd.stage_idx = stage
            hidden = torch.randn(TOKENS, HIDDEN, generator=gen).bfloat16()
            residual = torch.randn(TOKENS, HIDDEN, generator=gen).bfloat16()
            for layer in routed:
                fake = _graphed_layer(layer, graphs)
                proxy = layer.mlp.experts
                # Eager: the layer's pieces with the norm's own record.
                q, k, v, res = fake._graphed_pre_attention(hidden, residual, positions)
                eager = fake._graphed_post_attention(fake.self_attn.attn(q, k, v), res)
                eager_h = proxy.h_prime.pop(stage)
                assert torch.equal(eager_h, eager[1])
                # Graphed: the replay leaves no record; the layer records h'.
                seen: list[torch.Tensor] = []

                def record_h_prime(h, w, i, p=proxy, s=stage, out=seen):
                    out.append(p.h_prime.pop(s))
                    return h

                layer.mlp.forward_routed = record_h_prime
                hidden, residual = adapter.AFDDeepseekV2DecoderLayer.forward(
                    fake, positions, hidden, residual
                )
                del layer.mlp.forward_routed
                assert len(seen) == 1
                assert torch.equal(seen[0], eager_h), (step, stage, fake.layer_idx)
                assert stage not in proxy.h_prime


@pytest.mark.parametrize("stages", [1, 2])
@pytest.mark.parametrize(
    "num_ffn,mode,first,revisit",
    [
        (1, "delta_int4", "bf16", "int4"),
        (4, "delta_int4", "bf16", "int4"),
        (4, "delta_int4", "bf16", "int8"),
        (4, "delta_int4", "int4", "int8"),
        (1, "delta_int3", "int4", "int4"),
        (4, "delta_int3", "bf16", "int3"),
        (4, "delta_int3", "int4", "int4"),
    ],
)
def test_quantized_rows_keep_both_states_identical(
    cpu_config, context, stages, num_ffn, mode, first, revisit
):
    delta = {
        "mode": mode,
        "early": 2,
        "late": 1,
        "revisit": revisit,
        "first": first,
    }
    first_code = {"bf16": H_BF16, "int4": H_INT4}[first]
    own = {"delta_int4": D_INT4, "delta_int3": D_INT3}[mode]
    on = _run(delta, context, stages, num_ffn)
    attn_layers = on["attn"].layers
    proxies = [attn_layers[idx].mlp.experts for idx in MOE_LAYERS]
    # One state shared by the routed layers; their norms record h'.
    assert all(p.delta is proxies[0].delta for p in proxies)
    for idx in MOE_LAYERS:
        assert isinstance(
            attn_layers[idx].post_attention_layernorm,
            routed_moe.ResidualRecordingRMSNorm,
        )
    assert type(attn_layers[0].post_attention_layernorm) is RMSNorm
    # Closed loop: FFN rank f holds the Attention side's copy of its states.
    attn_state = proxies[0].delta._state
    for f, model in enumerate(on["ffns"]):
        for stage in range(stages):
            assert torch.equal(
                model.ffn_delta._state[stage][:TOKENS],
                attn_state[stage][f * TOKENS : (f + 1) * TOKENS],
            )
    # Formats: first MoE layer h' (bf16 or int4); early (2 first) and late
    # (last) MoE layers d_int8; else the mode's own; with several FFN ranks
    # also first visits and revisits.
    for sent in on["sent"]:
        pos = MOE_LAYERS.index(sent["layer"])
        codes = set(sent["codes"])
        if pos == 0:
            assert codes == {first_code}
        elif pos < 2 or pos == len(MOE_LAYERS) - 1:
            assert codes <= {first_code, D_INT8}
        elif num_ffn == 1:
            assert codes == {own}
        sizes = [row_bytes(c, HIDDEN) for c in sent["codes"]]
        assert sum(sent["bytes"]) == sum(sizes)
    all_codes = {c for sent in on["sent"] for c in sent["codes"]}
    if num_ffn == 4:
        assert {first_code, own, D_INT8} <= all_codes


@pytest.mark.parametrize(
    "mode,code,bits", [("x_int4", D_INT4, 4), ("x_int8", D_INT8, 8)]
)
def test_x_modes_send_the_plainly_quantized_x(cpu_config, context, mode, code, bits):
    on = _run({"mode": mode}, context, 1, 4)
    sent = iter(on["sent"])
    inputs = iter(on["inputs"])
    # The FFN models' inputs, per layer FFN rank by FFN rank, are the plan's x
    # rows quantized to int4 / int8 (no state, no FFN-side norm).
    by_layer: dict[int, list[torch.Tensor]] = {}
    for model in on["ffns"]:
        for idx in MOE_LAYERS:
            by_layer.setdefault(idx, []).extend(model.layers[idx].inputs)
    for item in sent:
        assert set(item["codes"]) == {code}
        want = _offline_quantize(item["x"].float(), bits).to(torch.bfloat16)
        got = torch.cat(by_layer[item["layer"]])
        assert torch.equal(got, want)
    assert next(inputs, None) is not None


def _shuffled_placement(num_ffn: int, seed: int = 3) -> dict[int, list[list[int]]]:
    """Per MoE layer its own expert -> FFN rank split (E/F experts each)."""
    gen = torch.Generator().manual_seed(seed)
    per = NUM_EXPERTS // num_ffn
    placement = {}
    for layer in MOE_LAYERS:
        perm = torch.randperm(NUM_EXPERTS, generator=gen).tolist()
        placement[layer] = [
            sorted(perm[r * per : (r + 1) * per]) for r in range(num_ffn)
        ]
    return placement


def test_contiguous_placement_table_routes_like_the_default(cpu_config, context):
    per = NUM_EXPERTS // 4
    contiguous = {
        layer: [list(range(r * per, (r + 1) * per)) for r in range(4)]
        for layer in MOE_LAYERS
    }
    for delta in (None, {"mode": "delta_int4"}):
        default = _run(delta, context, 2, 4)
        table = _run(delta, context, 2, 4, contiguous)
        for a, b in zip(table["inputs"], default["inputs"], strict=True):
            assert torch.equal(a, b)
        for a, b in zip(table["hidden"], default["hidden"], strict=True):
            assert torch.equal(a, b)
        assert [s["bytes"] for s in table["sent"]] == [
            s["bytes"] for s in default["sent"]
        ]


@pytest.mark.parametrize("mode", ["full_bf16", "delta_fp32"])
def test_per_layer_placement_uncompressed_modes_reproduce_off(
    cpu_config, context, mode
):
    placement = _shuffled_placement(4)
    off = _run(None, context, 2, 4, placement)
    on = _run({"mode": mode}, context, 2, 4, placement)
    # The rows follow the placement (each FFN rank checks it owns one of the
    # row's experts), and the delta path gives every rank the off path's x.
    assert len(on["inputs"]) == len(off["inputs"])
    for x_on, x_off in zip(on["inputs"], off["inputs"], strict=True):
        assert torch.equal(x_on, x_off)
    for h_on, h_off in zip(on["hidden"], off["hidden"], strict=True):
        assert torch.equal(h_on, h_off)


def test_per_layer_placement_keeps_both_int4_states_identical(cpu_config, context):
    placement = _shuffled_placement(4)
    delta = {"mode": "delta_int4", "early": 1, "late": 1, "revisit": "int8"}
    on = _run(delta, context, 2, 4, placement)
    attn_state = on["attn"].layers[MOE_LAYERS[0]].mlp.experts.delta._state
    for f, model in enumerate(on["ffns"]):
        for stage in range(2):
            assert torch.equal(
                model.ffn_delta._state[stage][:TOKENS],
                attn_state[stage][f * TOKENS : (f + 1) * TOKENS],
            )


def _copies_placement(num_ffn: int = 4):
    """The shuffled placement plus a copy of about half the experts on one
    other rank, per layer; returns (placement, home)."""
    base = _shuffled_placement(num_ffn)
    gen = torch.Generator().manual_seed(11)
    placement, home = {}, {}
    for layer, ranks in base.items():
        home[layer] = [
            next(r for r in range(num_ffn) if e in ranks[r]) for e in range(NUM_EXPERTS)
        ]
        lists = [list(r) for r in ranks]
        for e in range(NUM_EXPERTS):
            if float(torch.rand(1, generator=gen)) < 0.5:
                other = (
                    home[layer][e]
                    + 1
                    + int(torch.randint(0, num_ffn - 1, (1,), generator=gen))
                ) % num_ffn
                lists[other].append(e)
        placement[layer] = [sorted(r) for r in lists]
    assert placement_has_copies(placement)
    return placement, home


def test_copies_compute_each_expert_once(cpu_config, context):
    placement, home = _copies_placement()
    base = {
        layer: [
            sorted(e for e in range(NUM_EXPERTS) if home[layer][e] == r)
            for r in range(4)
        ]
        for layer in placement
    }
    copies = _run(None, context, 2, 4, placement, home)
    single = _run(None, context, 2, 4, base)
    # Some experts are computed by a copy, none twice: the output is the one
    # of the placement without copies up to the order of the partial sums.
    by_copy = sum(
        1
        for f, model in enumerate(copies["ffns"])
        for layer in model.layers[1:]
        for e in layer.computed
        if home[layer.layer_idx][e] != f
    )

    def computed(run):
        return sum(len(layer.computed) for m in run["ffns"] for layer in m.layers)

    assert computed(copies) == computed(single)
    assert by_copy > 0
    for a, b in zip(copies["hidden"], single["hidden"], strict=True):
        torch.testing.assert_close(a.float(), b.float(), rtol=0.02, atol=0.02)


@pytest.mark.parametrize("mode", ["full_bf16", "delta_fp32"])
def test_copies_uncompressed_modes_reproduce_off(cpu_config, context, mode):
    placement, home = _copies_placement()
    off = _run(None, context, 2, 4, placement, home)
    on = _run({"mode": mode}, context, 2, 4, placement, home)
    assert len(on["inputs"]) == len(off["inputs"])
    for x_on, x_off in zip(on["inputs"], off["inputs"], strict=True):
        assert torch.equal(x_on, x_off)
    for h_on, h_off in zip(on["hidden"], off["hidden"], strict=True):
        assert torch.equal(h_on, h_off)


def test_copies_keep_both_int4_states_identical(cpu_config, context):
    placement, home = _copies_placement()
    delta = {"mode": "delta_int4", "early": 1, "late": 1, "revisit": "int8"}
    on = _run(delta, context, 2, 4, placement, home)
    attn_state = on["attn"].layers[MOE_LAYERS[0]].mlp.experts.delta._state
    for f, model in enumerate(on["ffns"]):
        for stage in range(2):
            assert torch.equal(
                model.ffn_delta._state[stage][:TOKENS],
                attn_state[stage][f * TOKENS : (f + 1) * TOKENS],
            )


@pytest.mark.parametrize("ef", [True, False])
def test_combine_keeps_both_states_identical_with_copies(cpu_config, context, ef):
    # Combine compression on top of int4 deltas and a placement with copies:
    # every FFN rank adds what the Attention side received to its states.
    placement, home = _copies_placement()
    delta = {"mode": "delta_int4", "revisit": "int8"}
    on = _run(delta, context, 2, 4, placement, home, {"mode": "int4", "ef": ef})
    attn_state = on["attn"].layers[MOE_LAYERS[0]].mlp.experts.delta._state
    for f, model in enumerate(on["ffns"]):
        for stage in range(2):
            assert torch.equal(
                model.ffn_delta._state[stage][:TOKENS],
                attn_state[stage][f * TOKENS : (f + 1) * TOKENS],
            )
    assert len(on["returned"]) == len(MOE_LAYERS) * 2
    for exact, received in on["returned"]:
        err = (received - exact).abs().max()
        assert 0 < float(err) < 0.2


def test_combine_int8_stays_close_to_off(cpu_config, context):
    off = _run(None, context, 2, 4)
    on = _run({"mode": "delta_fp32"}, context, 2, 4, combine={"mode": "int8"})
    for h_on, h_off in zip(on["hidden"], off["hidden"], strict=True):
        torch.testing.assert_close(h_on.float(), h_off.float(), rtol=0.03, atol=0.03)


def test_model_refuses_combine_without_delta_dispatch():
    on = _vllm_config({"mode": "full_bf16"}, {"mode": "int4"})
    delta, combine = adapter.delta_dispatch_configs(on)
    assert delta.mode == "full_bf16" and combine.mode == "int4"
    with pytest.raises(ValueError, match="needs delta dispatch"):
        adapter.delta_dispatch_configs(_vllm_config(None, {"mode": "int8"}))


def test_nixl_connector_combine_needs_delta_dispatch():
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector

    NixlRoutedAFDConnector.parse_extra_config(
        {"delta_dispatch": {"mode": "full_bf16"}, "combine": {"mode": "int4"}}
    )
    with pytest.raises(ValueError, match="needs delta dispatch"):
        NixlRoutedAFDConnector.parse_extra_config({"combine": {"mode": "int8"}})
    with pytest.raises(ValueError):
        NixlRoutedAFDConnector.parse_extra_config(
            {"delta_dispatch": {"mode": "delta_int4"}, "combine": {"mode": "fp8"}}
        )


def test_delta_dispatch_needs_the_routed_connector(cpu_config, context):
    with pytest.raises(ValueError, match="routed connector"):
        _model("ffn", {"mode": "delta_fp32"}, connector="P2pNcclAFDConnector")


def test_unwired_model_is_an_error(cpu_config, context):
    attn, _ = _model("attention", None)
    ffn, _ = _model("ffn", {"mode": "delta_fp32"})
    context.afd.connector = _Loopback(
        adapter.DeltaDispatchConfig(mode="delta_fp32"), [ffn], context
    )
    layer = attn.layers[MOE_LAYERS[0]]
    x = torch.zeros(TOKENS, HIDDEN, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="not wired"):
        layer.mlp.experts(
            x,
            torch.ones(TOKENS, TOP_K),
            torch.zeros(TOKENS, TOP_K, dtype=torch.int32),
        )


def test_nixl_connector_accepts_delta_dispatch_only():
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector

    NixlRoutedAFDConnector.parse_extra_config(
        {"delta_dispatch": {"mode": "delta_int4", "early": 4, "revisit": "int8"}}
    )
    NixlRoutedAFDConnector.parse_extra_config({})
    with pytest.raises(ValueError):
        NixlRoutedAFDConnector.parse_extra_config({"delta_dispatch": {"mode": "x"}})
    with pytest.raises(ValueError):
        NixlRoutedAFDConnector.parse_extra_config({"other": 1})


def test_norm_from_residual_writes_norm_and_keeps_h(cpu_config):
    norm = RMSNorm(HIDDEN, eps=EPS)
    gen = torch.Generator().manual_seed(3)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.1 * torch.randn(HIDDEN, generator=gen))
    h = torch.randn(TOKENS, HIDDEN, generator=gen).bfloat16()
    before = h.clone()
    out = torch.full((TOKENS, HIDDEN), 7.0, dtype=torch.bfloat16)
    adapter.norm_from_residual(norm, out, h)
    assert torch.equal(out, norm(before))
    assert torch.equal(h, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("tokens", [1, 7, 64, 255, 256, 300])
def test_cuda_norm_from_residual_matches_attention_norm(tokens):
    # The Attention side's fused add + norm and the FFN side's call on the
    # rebuilt h' give the same bits (same kernel, launch and reduction).
    # Eager like the server (--enforce-eager), with the IR op priority the
    # worker applies at start: the CUDA kernels, not the torch reference.
    config = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))
    priority = config.kernel_config.ir_op_priority
    assert priority.fused_add_rms_norm[0] == "vllm_c"
    with set_current_vllm_config(config), priority.set_priority():
        norm = RMSNorm(2048, eps=EPS).to(device="cuda", dtype=torch.bfloat16)
        gen = torch.Generator(device="cuda").manual_seed(4)
        with torch.no_grad():
            norm.weight.copy_(
                1.0 + 0.1 * torch.randn(2048, generator=gen, device="cuda")
            )
        attn_out = torch.randn(tokens, 2048, generator=gen, device="cuda").bfloat16()
        residual = (
            4 * torch.randn(tokens, 2048, generator=gen, device="cuda")
        ).bfloat16()
        x, h_prime = norm(attn_out, residual)
        x, h_prime = x.clone(), h_prime.clone()
        out = torch.empty_like(x)
        adapter.norm_from_residual(norm, out, h_prime.clone())
        assert torch.equal(out, x)


class _HostAgent:
    """NIXL agent stand-in: a WRITE is a host memcpy, notifications queue up."""

    def __init__(self) -> None:
        self.posted: list[tuple[str, bytes]] = []
        self.inbox: dict[str, list[bytes]] = {}

    def get_xfer_descs(self, descs, mem_type):
        return list(descs)

    def initialize_xfer(self, op, src, dst, peer, notif):
        assert op == "WRITE"
        return src, dst, peer, notif

    def transfer(self, handle):
        src, dst, peer, notif = handle
        for (src_addr, size, _), (dst_addr, dst_size, _) in zip(src, dst, strict=True):
            assert size == dst_size
            ctypes.memmove(dst_addr, src_addr, size)
        self.posted.append((peer, notif))
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def release_xfer_handle(self, handle):
        pass

    def get_new_notifs(self):
        inbox, self.inbox = self.inbox, {}
        return inbox


def _host_connector(nixl_routed, *, role_rank: int, max_tokens: int):
    conn = nixl_routed.NixlRoutedAFDConnector.__new__(
        nixl_routed.NixlRoutedAFDConnector
    )
    conn.agent = _HostAgent()
    conn.role_rank, conn.max_tokens = role_rank, max_tokens
    conn.world_rank = role_rank
    conn._writes, conn._pending_combines, conn._notifs = {}, [], {}
    conn._active_write, conn._queued_writes = {}, {}
    conn._lock, conn._sender, conn._sending, conn._send_error = (
        threading.RLock(),
        None,
        {},
        None,
    )
    conn._peer_agents, conn._peer_regions = {}, {}
    conn._delta_level, conn._agreed = {}, {}
    conn._switch_settings = None
    conn.combine = adapter.CombineConfig()
    return conn


def test_nixl_spans_land_where_the_ffn_reads_them():
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu import nixl_routed

    max_tokens, attn_size, slots, max_row = 8, 2, 2, 4096
    # FFN receive buffers: per (stage, Attention rank) a region of max_tokens
    # rows of the largest row size, and one word per row.
    region = torch.zeros(slots * attn_size * max_tokens, max_row, dtype=torch.uint8)
    words = torch.zeros(slots * attn_size * max_tokens, 1, dtype=torch.int32)
    gen = torch.Generator().manual_seed(5)
    sent = {}
    for stage in range(slots):
        for attn in range(attn_size):
            count = 3 + attn + stage
            sizes = [(4096, 2112, 1088)[(i + attn) % 3] for i in range(count)]
            conn = _host_connector(nixl_routed, role_rank=attn, max_tokens=max_tokens)
            conn._peer_agents[0] = "ffn-0"
            conn._peer_regions[0] = [
                (region.data_ptr(), max_row),
                (words.data_ptr(), 4),
            ]
            # Attention: rows of mixed sizes packed back to back, and words.
            data = torch.randint(
                0, 256, (sum(sizes),), generator=gen, dtype=torch.uint8
            )
            meta = torch.randint(
                0, 1 << 20, (count, 1), generator=gen, dtype=torch.int32
            )
            sent[stage, attn] = (data, meta)
            conn._write_spans(
                stage,
                0,
                [(data.data_ptr(), data.numel()), (meta.data_ptr(), count * 4)],
                conn._region_row(stage, attn_size),
                f"d{stage}:{count}:{data.numel()}".encode(),
            )
    # FFN: each Attention rank's bytes at the head of its region (the slicing
    # of NixlRoutedAFDConnector._complete_prefetch).
    for (stage, attn), (data, meta) in sent.items():
        first = (stage * attn_size + attn) * max_tokens
        got = region[first:][:max_tokens].view(-1)[: data.numel()]
        assert torch.equal(got, data)
        assert torch.equal(words[first:][: meta.shape[0]], meta)


def test_nixl_delta_pack_views_match_per_call_slicing():
    """The stage's pack buffer views (sliced once, the bytes and words flat)
    point at the same memory as slicing the buffers on every send, and the
    row size range is the mode's smallest and largest row."""
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu import nixl_routed
    from afd_plugin.delta_dispatch import DeltaDispatchConfig

    conn = _host_connector(nixl_routed, role_rank=0, max_tokens=8)
    conn.ffn_size, slots = 2, 3
    rows = slots * conn.ffn_size * conn.max_tokens
    conn._pack = [
        torch.zeros(rows, 4096, dtype=torch.uint8),
        torch.zeros(rows, 6, dtype=torch.int32),
        torch.zeros(rows, 6, dtype=torch.float32),
        torch.zeros(rows, 1, dtype=torch.int32),
    ]
    block_rows = conn.ffn_size * conn.max_tokens
    for stage in range(slots):
        block = slice(stage * block_rows, (stage + 1) * block_rows)
        views, flat_bytes, flat_words = conn._delta_pack_views(stage, block)
        for got, want in zip(views, [t[block] for t in conn._pack], strict=True):
            assert got.data_ptr() == want.data_ptr()
            assert got.shape == want.shape and got.stride() == want.stride()
        for flat, rows_view in ((flat_bytes, views[0]), (flat_words, views[3])):
            assert flat.data_ptr() == rows_view.data_ptr()
            assert flat.numel() == rows_view.numel() and flat.dim() == 1
        assert conn._delta_pack_views(stage, block)[0] is views
    conn.delta_dispatch = DeltaDispatchConfig(mode="delta_int3", first="int4")
    conn.spec = SimpleNamespace(hidden_size=2048)
    want = (
        conn.delta_dispatch.min_row_bytes(2048),
        conn.delta_dispatch.max_row_bytes(2048),
    )
    assert conn._delta_row_range() == want
    assert conn._delta_row_range() is conn._delta_row_range()


def test_nixl_dispatch_notification_carries_the_byte_count():
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu import nixl_routed

    conn = _host_connector(nixl_routed, role_rank=0, max_tokens=8)
    conn._peer_agents = {1: "attn-0", 2: "attn-1"}
    # Delta dispatch: row count and byte count of the stage's rows.
    conn.agent.inbox = {"attn-0": [b"d7:3:5248"], "attn-1": [b"c7:1", b"d7:0:0"]}
    assert conn._wait_counts(b"d7:", [1, 2]) == {
        1: (3, 5248, None, None),
        2: (0, 0, None, None),
    }
    conn.agent.inbox = {"attn-0": [b"d8:5"], "attn-1": [b"d8:2"]}
    assert conn._wait_counts(b"d8:", [1, 2]) == {
        1: (5, None, None, None),
        2: (2, None, None, None),
    }


@pytest.mark.parametrize(
    "rows,nbytes,fits",
    [
        (3, 3 * 832, True),
        (3, 3 * 1088, True),
        (3, 2 * 832 + 1088, True),
        (3, 3 * 832 - 1, False),
        (3, 3 * 1088 + 1, False),
        (3, 3 * 4096, False),
        (0, 0, True),
        (0, 832, False),
    ],
)
def test_nixl_byte_counts_must_fit_the_row_formats(rows, nbytes, fits):
    # delta_int3 with int4 first visits: every row is 832 (d_int3) or 1088
    # (h_int4) bytes at hidden 2048, so an Attention rank's byte count must
    # lie between rows * 832 and rows * 1088 (checked before the plan).
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu import nixl_routed
    from afd_plugin.delta_dispatch import DeltaDispatchConfig

    class _PlanReachedError(Exception):
        pass

    def recv_plan(*args):
        raise _PlanReachedError

    conn = _host_connector(nixl_routed, role_rank=0, max_tokens=8)
    conn.ffn_size, conn.attn_size = 1, 2
    conn.delta_dispatch = DeltaDispatchConfig(mode="delta_int3", first="int4")
    conn.spec = SimpleNamespace(hidden_size=2048)
    conn.engine = SimpleNamespace(next_plan_seq=lambda: 7, recv_plan=recv_plan)
    conn._peer_agents = {1: "attn-0", 2: "attn-1"}
    conn.agent.inbox = {
        "attn-0": [f"d7:{rows}:{nbytes}".encode()],
        "attn-1": [b"d7:1:832"],
    }
    prefetch = nixl_routed.NixlPrefetch(stage=0, stream=None)
    if fits:
        with pytest.raises(_PlanReachedError):
            conn._complete_prefetch(prefetch)
    else:
        with pytest.raises(RuntimeError, match="cannot be delta_int3 rows"):
            conn._complete_prefetch(prefetch)


@pytest.mark.parametrize(
    "mode,stage,int8_layers,pos",
    [
        ("full_bf16", 0, 0, 0),
        ("delta_fp32", 1, 0, 0),
        # int8 layers of the int4 mode (combine early / late): a wide layer
        # and a narrow one between them.
        ("delta_fp32", 1, 1, 0),
        ("full_bf16", 0, 1, 3),
    ],
)
@pytest.mark.parametrize("send", [False, True])
def test_nixl_combine_bytes_reach_every_attention_rank(
    monkeypatch, mode, stage, int8_layers, pos, send
):
    # The connector's own combine path with a host-memory NIXL stand-in: two
    # FFN ranks stage their compressed rows (send_ffn_output, _post_combine,
    # _write_spans) into two Attention ranks' result regions, which gather and
    # rebuild them (recv_ffn_output). Each Attention rank must get, in its
    # dispatch order, exactly what every FFN rank compressed. With
    # AFD_NIXL_SEND_THREAD the send thread posts the WRITEs.
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu import nixl_routed

    monkeypatch.setattr(nixl_routed, "_SEND_THREAD", send)
    from afd_plugin.connectors.gpu.routed import RoutedTransferState
    from afd_plugin.delta_dispatch import (
        AttentionDeltaState,
        CombineConfig,
        DeltaDispatchConfig,
        FFNDeltaState,
    )

    class _Event:
        def __init__(self, enable_timing=False):
            pass

        def record(self, stream=None):
            pass

        def query(self):
            return True

    monkeypatch.setattr(nixl_routed.torch.cuda, "Event", _Event)
    monkeypatch.setattr(
        nixl_routed.torch.cuda, "current_stream", lambda device=None: None
    )
    num_ffn, num_attn, max_tokens, tokens, slots = 2, 2, 4, 3, 2
    cfg = DeltaDispatchConfig(mode=mode)
    combine = CombineConfig(mode="int4", early=int8_layers, late=int8_layers)
    gen = torch.Generator().manual_seed(12)
    attn, ffn, plans, states = [], [], [], []
    for a in range(num_attn):
        conn = _host_connector(nixl_routed, role_rank=a, max_tokens=max_tokens)
        conn.is_ffn, conn.device = False, torch.device("cpu")
        conn.ffn_size, conn.attn_size = num_ffn, num_attn
        conn.delta_dispatch, conn.combine = cfg, combine
        conn.engine = P2pAll2AllEngine(
            None, num_ffn + a, num_ffn + num_attn, 2, max_tokens, "cpu"
        )
        conn._results = torch.zeros(
            slots * num_ffn * max_tokens, HIDDEN, dtype=torch.bfloat16
        )
        conn._peer_agents = {f: f"ffn-{f}" for f in range(num_ffn)}
        ids = torch.stack([torch.randperm(4, generator=gen)[:2] for _ in range(tokens)])
        pending = conn.engine.begin_plan(ids, slot=stage)
        state = AttentionDeltaState(
            cfg, MOE_LAYERS, SCALE, num_ffn, max_tokens, HIDDEN, combine
        )
        packed = state.prepare(MOE_LAYERS[pos], stage, pending.order, tokens)
        plan = conn.engine.finish_plan_local(pending)
        conn._nixl_pending = {stage: plan}
        conn._delta_pending = {stage: (state, packed, plan.num_send)}
        attn.append(conn)
        plans.append(plan)
        states.append(state)
    for f in range(num_ffn):
        conn = _host_connector(nixl_routed, role_rank=f, max_tokens=max_tokens)
        conn.is_ffn, conn.device = True, torch.device("cpu")
        conn.ffn_size, conn.attn_size, conn.combine = num_ffn, num_attn, combine
        conn._results = torch.zeros(
            slots * num_attn * max_tokens, HIDDEN, dtype=torch.bfloat16
        )
        conn._slot_consumed = {}
        conn._peer_agents = {num_ffn + a: f"attn-{a}" for a in range(num_attn)}
        conn._peer_regions = {
            num_ffn + a: [(attn[a]._results.data_ptr(), HIDDEN * 2)]
            for a in range(num_attn)
        }
        # Rows received from each Attention rank, Attention rank major.
        counts = [plans[a].send_counts[f] for a in range(num_attn)]
        starts = [sum(plans[a].send_counts[:f]) for a in range(num_attn)]
        rows = torch.cat(
            [
                a * max_tokens + plans[a].perm[starts[a] : starts[a] + counts[a]]
                for a in range(num_attn)
            ]
        )
        delta = FFNDeltaState(
            cfg, MOE_LAYERS, SCALE, HIDDEN, num_attn, max_tokens, combine
        )
        delta._rows[stage] = rows
        delta._pos[stage] = pos
        if cfg.stateful:
            delta._state[stage] = torch.zeros(num_attn * max_tokens, HIDDEN)
        launch = rows.numel() + 2  # fixed-size launch: two padding rows
        partial = torch.randn(launch, HIDDEN, generator=gen).to(torch.bfloat16)
        delta.after_experts(stage, partial)
        conn._ffn_model = SimpleNamespace(model=SimpleNamespace(ffn_delta=delta))
        engine = P2pAll2AllEngine(None, f, num_ffn + num_attn, 2, max_tokens, "cpu")
        plan = engine.recv_plan(stage, 0, [0] * num_ffn + counts)
        conn.send_ffn_output(
            partial, SimpleNamespace(states=RoutedTransferState(plan=plan, stream=None))
        )
        assert not conn._pending_combines
        conn.flush_ffn_output()
        assert not conn._sending and not conn._writes
        for peer, notif in conn.agent.posted:
            a = int(peer.split("-")[1])
            attn[a].agent.inbox.setdefault(f"ffn-{f}", []).append(notif)
        ffn.append((rows, delta._deq[stage][: rows.numel()].clone(), delta))
        wide = pos < int8_layers or pos >= len(MOE_LAYERS) - int8_layers
        # int8: a byte per value, int4: half; plus an fp16 (lo, step) per group.
        data = HIDDEN if wide else HIDDEN // 2
        assert delta.combine_row_bytes(stage) == data + 4 * (HIDDEN // 128)
    for a, conn in enumerate(attn):
        out = conn.recv_ffn_output(torch.zeros(tokens, HIDDEN), stage)
        # What every FFN rank compressed for this Attention rank, in the
        # dispatch order (FFN rank major, token order), rebuilt bit for bit.
        want = torch.cat([deq[rows // max_tokens == a] for rows, deq, _ in ffn])
        assert want.shape[0] == plans[a].num_send
        assert torch.equal(states[a]._back[stage][: want.shape[0]], want)
        summed = torch.zeros(tokens, HIDDEN)
        summed.index_add_(0, plans[a].perm, want.to(torch.bfloat16).float())
        torch.testing.assert_close(out.float(), summed, rtol=0.01, atol=0.02)
        assert conn._delta_pending == {} and conn._nixl_pending == {}
        if cfg.stateful:
            # Both sides added the received values: attention's copy of every
            # FFN rank's states equals that rank's states.
            for f, (_, _, delta) in enumerate(ffn):
                # Attention rows: FFN rank * tokens + token; FFN rows:
                # Attention rank * max_tokens + token.
                assert torch.equal(
                    states[a]._state[stage][f * tokens : (f + 1) * tokens],
                    delta._state[stage][a * max_tokens : a * max_tokens + tokens],
                )


def _dispatch_rows(nixl_routed, monkeypatch, mode, send, serial) -> tuple:
    """Two Attention ranks dispatch two stages to two FFN ranks through the
    connector's own ``send_attn_output`` (host-memory NIXL stand-in); returns
    the FFN ranks' receive buffers and every notification each one got, in
    order. With the send thread, its jobs only run once every stage has been
    handed over (the lock is held meanwhile), so they see later stages. Every
    FFN rank's region of each (stage, Attention rank) must hold that rank's
    share of the stage: its rows in the plan's order (the routing columns
    of the tokens, and the packed bytes and words of delta dispatch)."""
    from afd_plugin.delta_dispatch import (
        AttentionDeltaState,
        CombineConfig,
        DeltaDispatchConfig,
    )

    class _Event:
        def __init__(self, blocking=False):
            pass

        def record(self, stream=None):
            pass

        def query(self):
            return True

    monkeypatch.setattr(nixl_routed, "_SEND_THREAD", send)
    monkeypatch.setattr(nixl_routed, "_SERIAL_WRITES", serial)
    monkeypatch.setattr(nixl_routed.torch.cuda, "Event", _Event)
    monkeypatch.setattr(
        nixl_routed.torch.cuda, "current_stream", lambda device=None: None
    )
    monkeypatch.setattr(nixl_routed, "dbo_switch_to_comm_sync", lambda: None)
    monkeypatch.setattr(nixl_routed, "dbo_switch_to_compute", lambda: None)
    num_ffn, num_attn, max_tokens, tokens, slots = 2, 2, 4, 3, 2
    cfg = DeltaDispatchConfig(mode=mode) if mode else DeltaDispatchConfig()
    hidden_bytes = cfg.max_row_bytes(HIDDEN) if cfg.enabled else HIDDEN * 2

    def buffers(rows: int) -> list:
        return [
            torch.zeros(rows, hidden_bytes, dtype=torch.uint8)
            if cfg.enabled
            else torch.zeros(rows, HIDDEN, dtype=torch.bfloat16),
            torch.zeros(rows, TOP_K, dtype=routed_connector._IDS_DTYPE),
            torch.zeros(rows, TOP_K, dtype=routed_connector._WEIGHTS_DTYPE),
            *([torch.zeros(rows, 1, dtype=torch.int32)] if cfg.enabled else []),
        ]

    received = [buffers(slots * num_attn * max_tokens) for _ in range(num_ffn)]
    gen = torch.Generator().manual_seed(21)
    conns = []
    sent: dict[tuple[int, int], tuple] = {}
    for a in range(num_attn):
        conn = _host_connector(nixl_routed, role_rank=a, max_tokens=max_tokens)
        conn.is_ffn, conn.device = False, torch.device("cpu")
        conn.ffn_size, conn.attn_size, conn.num_slots = num_ffn, num_attn, slots
        conn.delta_dispatch, conn.combine = cfg, CombineConfig()
        conn.engine = P2pAll2AllEngine(
            None,
            num_ffn + a,
            num_ffn + num_attn,
            NUM_EXPERTS // num_ffn,
            max_tokens,
            "cpu",
        )
        conn._copy_router = conn._layer_owner = None
        conn._copy_rank_of, conn._nixl_pending, conn._delta_pending = {}, {}, {}
        conn._rows = buffers(slots * num_ffn * max_tokens)
        conn._pack = [torch.zeros_like(t) for t in conn._rows]
        conn._peer_agents = {f: f"ffn-{f}" for f in range(num_ffn)}
        conn._peer_regions = {
            f: [(t.data_ptr(), t.stride(0) * t.element_size()) for t in received[f]]
            for f in range(num_ffn)
        }
        state = (
            AttentionDeltaState(cfg, MOE_LAYERS, SCALE, num_ffn, max_tokens, HIDDEN)
            if cfg.enabled
            else None
        )
        with conn._lock:
            for stage in range(slots):
                x = torch.randn(tokens, HIDDEN, generator=gen).bfloat16()
                ids = torch.stack(
                    [
                        torch.randperm(NUM_EXPERTS, generator=gen)[:TOP_K]
                        for _ in range(tokens)
                    ]
                )
                weights = torch.rand(tokens, TOP_K, generator=gen)
                context = SimpleNamespace(
                    metadata=SimpleNamespace(stage_idx=stage, layer_idx=MOE_LAYERS[0])
                )
                extra = (
                    {"delta": state, "layer_idx": MOE_LAYERS[0], "h_prime": x}
                    if cfg.enabled
                    else {}
                )
                conn.send_attn_output(
                    x, context, topk_ids=ids, topk_weights=weights, **extra
                )
                sent[a, stage] = (x, ids, weights)
            if send:
                # Nothing posted yet: the jobs wait for the lock.
                assert not conn.agent.posted and sum(conn._sending.values()) == slots
        conn._finish_writes()
        assert not conn._sending and not conn._writes
        assert sorted(conn._nixl_pending) == list(range(slots))
        conns.append(conn)
        block_rows = num_ffn * max_tokens
        for stage in range(slots):
            plan = conn._nixl_pending[stage]
            x, ids, weights = sent[a, stage]
            counts = plan.send_counts[:num_ffn]
            if cfg.enabled:
                state, packed, _ = conn._delta_pending[stage]
                totals = state.ffn_bytes(packed, counts)
                block = slice(stage * block_rows, (stage + 1) * block_rows)
                send_bytes = conn._rows[0][block].view(-1)
                words = conn._rows[3][block]
            for f in range(num_ffn):
                first, n = sum(counts[:f]), counts[f]
                region = (stage * num_attn + a) * max_tokens
                rows = plan.perm[first : first + n]
                got = [t[region : region + n] for t in received[f]]
                assert torch.equal(got[1], ids[rows].to(got[1].dtype))
                assert torch.equal(got[2], weights[rows])
                if cfg.enabled:
                    start = sum(totals[:f])
                    want = send_bytes[start : start + totals[f]]
                    head = received[f][0][region:][:max_tokens].view(-1)
                    assert torch.equal(head[: totals[f]], want)
                    assert torch.equal(got[3], words[first : first + n])
                else:
                    assert torch.equal(got[0], x[rows])
    notifs = {
        f"ffn-{f}": [
            (a, notif)
            for a, conn in enumerate(conns)
            for peer, notif in conn.agent.posted
            if peer == f"ffn-{f}"
        ]
        for f in range(num_ffn)
    }
    return received, notifs


@pytest.mark.parametrize("mode", [None, "delta_fp32"])
@pytest.mark.parametrize("send,serial", [(False, True), (True, False), (True, True)])
def test_nixl_dispatch_with_the_send_thread_lands_the_same_rows(
    monkeypatch, mode, send, serial
):
    # The connector's own dispatch path: with the WRITEs posted by the send
    # thread (after later stages were handed over) or one at a time per FFN
    # rank, the FFN ranks' receive buffers and notifications are those of
    # posting at once from the model thread.
    pytest.importorskip("nixl")
    from afd_plugin.connectors.gpu import nixl_routed

    want_rows, want_notifs = _dispatch_rows(
        nixl_routed, monkeypatch, mode, False, False
    )
    got_rows, got_notifs = _dispatch_rows(nixl_routed, monkeypatch, mode, send, serial)
    assert any(t.any() for rows in want_rows for t in rows)
    for want, got in zip(want_rows, got_rows, strict=True):
        for w, g in zip(want, got, strict=True):
            assert torch.equal(w, g)
    assert got_notifs == want_notifs

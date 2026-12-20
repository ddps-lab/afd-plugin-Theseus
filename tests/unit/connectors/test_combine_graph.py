# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_ATTN_GRAPH_GATHER: the fixed-shape sum a combine graph records gives,
bit for bit, what the eager path of ``recv_ffn_output`` gives with the real
functions (the delta state's ``decode_combine`` / ``after_combine``, the
engine's ``combine_accumulate``): plain and compressed partial sums, with and
without delta states, stale values (NaN) in the rows past the counts, token
counts off the row step, uneven and empty row counts, two and three FFN ranks.
On a GPU, ``CombineGraphs`` itself (captures, shared pools and buffers, the
first replay of a graph recorded for another format) against the same eager
functions.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

import torch  # noqa: E402
from vllm.distributed.device_communicators.p2p_nccl_all2all import (  # noqa: E402
    P2pAll2AllEngine,
    P2pAll2AllPlan,
)

from afd_plugin.connectors.gpu.combine_graph import (  # noqa: E402
    CombineGraphs,
    combine_padded,
)
from afd_plugin.delta_dispatch import (  # noqa: E402
    D_INT8,
    D_NVFP4,
    AttentionDeltaState,
    decode_combine,
    encode_combine_reference,
    format_levels,
    row_bytes,
)

HIDDEN, MAX_TOKENS, SLOTS, STAGE = 256, 16, 2, 1
MOE_LAYERS = (1, 2, 3, 4)
ROUTED_SCALE = 1.5
# The formats of the Plan 22 runs: plain partial sums, int8 and nvfp4 combine.
LEVELS = [
    {"name": "bf16", "delta_dispatch": {"mode": "bf16_state"}},
    {
        "name": "int8",
        "delta_dispatch": {"mode": "delta_int8", "first": "int8"},
        "combine": {"mode": "int8", "ef": True},
    },
    {
        "name": "nvfp4",
        "delta_dispatch": {"mode": "delta_nvfp4", "first": "nvfp4"},
        "combine": {"mode": "nvfp4", "ef": True},
    },
]


def _state(num_ffn: int) -> AttentionDeltaState:
    levels = format_levels({"levels": LEVELS})
    return AttentionDeltaState(
        levels[0].dispatch,
        MOE_LAYERS,
        ROUTED_SCALE,
        num_ffn,
        MAX_TOKENS,
        HIDDEN,
        levels[0].combine,
        levels,
    )


def _engine(device: torch.device | None = None) -> P2pAll2AllEngine:
    engine = object.__new__(P2pAll2AllEngine)
    engine._buffers, engine.capacity = {}, 0
    engine.device, engine.rank = device or torch.device("cpu"), 0
    return engine


def _order(gen: torch.Generator, num_ffn: int, tokens: int, empty: int | None):
    """``begin_plan``'s destination-major order (FFN rank * tokens + token,
    padded with world * tokens; one Attention rank after the FFN ranks)."""
    world = num_ffn + 1
    dest = torch.rand(world, tokens, generator=gen) < 0.7
    dest[num_ffn] = False
    if empty is not None:
        dest[empty] = False
    order = torch.nonzero_static(
        dest.view(-1), size=world * tokens, fill_value=world * tokens
    ).view(-1)
    return order, dest.sum(dim=1).tolist()[:num_ffn]


def _results(gen: torch.Generator, num_ffn: int) -> torch.Tensor:
    """The receive buffer, every row stale: NaN, or bytes that decode to
    anything."""
    rows = torch.full((SLOTS * num_ffn * MAX_TOKENS, HIDDEN), float("nan"))
    rows = rows.to(torch.bfloat16)
    noise = torch.randint(0, 256, rows.view(torch.uint8).shape, generator=gen)
    half = rows.shape[0] // 2
    rows.view(torch.uint8)[half:] = noise[half:].to(torch.uint8)
    return rows


@pytest.mark.parametrize("level", [0, 1, 2])
@pytest.mark.parametrize("num_ffn", [2, 3])
@pytest.mark.parametrize("tokens", [5, 8])
@pytest.mark.parametrize("with_states", [True, False])
@pytest.mark.parametrize("empty", [None, 0])
def test_padded_sum_matches_the_eager_path(level, num_ffn, tokens, with_states, empty):
    gen = torch.Generator().manual_seed(level * 100 + num_ffn * 10 + tokens)
    state = _state(num_ffn)
    layer_pos = 2
    order, counts = _order(gen, num_ffn, tokens, empty)
    packed = state.prepare(MOE_LAYERS[layer_pos], STAGE, order, tokens, level)
    states = state.state_rows(STAGE)
    assert states is not None
    states.copy_(torch.randn(states.shape, generator=gen))
    # Row 0 takes the rows that do not count: -0.0 there must stay -0.0.
    states[0, :8] = -0.0
    n = sum(counts)
    perm = order[:n] % tokens
    results = _results(gen, num_ffn)
    fmt = state.combine_format(layer_pos, level)
    size, code, hardware = fmt
    assert size == state.combine_row_bytes(layer_pos, level)
    # What the FFN ranks WRITE: each rank's partial sums at the head of its
    # region, plain or compressed.
    regions = [
        results[(STAGE * num_ffn + ffn) * MAX_TOKENS :][:MAX_TOKENS]
        for ffn in range(num_ffn)
    ]
    for ffn, count in enumerate(counts):
        partial = torch.randn(count, HIDDEN, generator=gen) * 3
        if size:
            region = regions[ffn].view(torch.uint8).view(-1)
            encode_combine_reference(
                code,
                partial,
                torch.arange(count),
                None,
                region[: count * size],
                torch.empty(count, HIDDEN),
            )
        else:
            regions[ffn][:count] = partial.to(results.dtype)
    plan = P2pAll2AllPlan(
        slot=STAGE,
        num_tokens=tokens,
        send_counts=[*counts, 0],
        recv_counts=None,
        num_send=n,
        num_recv=None,
        perm=perm,
    )
    before = states.clone()

    # Eager, as recv_ffn_output does it.
    if size:
        data = torch.cat(
            [
                r.view(torch.uint8).view(-1)[: c * size]
                for r, c in zip(regions, counts, strict=True)
            ]
        )
        partials = state.decode_combine(STAGE, data, n, packed.layer_pos, packed.level)
        if with_states:
            state.after_combine(packed, n, partials)
        back = partials.to(results.dtype)
    else:
        back = torch.cat([r[:c] for r, c in zip(regions, counts, strict=True)])
        if with_states:
            state.after_combine(packed, n, back)
    eager = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16)
    _engine().combine_accumulate(plan, back, eager)

    # Fixed shapes, as the graph records it.
    t_pad = 8 if tokens <= 8 else 16
    decode: Callable[[torch.Tensor], torch.Tensor] | None = None
    if size:
        rows = torch.cat(
            [r.view(torch.uint8).view(-1)[: t_pad * size] for r in regions]
        )

        def decode_rows(raw: torch.Tensor) -> torch.Tensor:
            out = torch.empty(num_ffn * t_pad, HIDDEN)
            decode_combine(code, raw, out, hardware_e4m3=hardware)
            return out

        decode = decode_rows
    else:
        rows = torch.cat([r[:t_pad] for r in regions])
    stale = torch.randint(10**6, 10**7, (num_ffn * MAX_TOKENS,), generator=gen)
    perm_buf = stale.clone()
    perm_buf[:n] = perm
    graphed_states = before.clone()
    out = torch.empty(t_pad, HIDDEN, dtype=torch.bfloat16)
    combine_padded(
        rows,
        torch.tensor([*counts, tokens]),
        perm_buf,
        out,
        num_ffn=num_ffn,
        decode=decode,
        back_dtype=results.dtype,
        state=graphed_states if with_states else None,
        scale=state.scale,
    )
    assert torch.equal(out[:tokens].view(torch.int16), eager.view(torch.int16))
    expected = states if with_states else before
    assert torch.equal(graphed_states.view(torch.int32), expected.view(torch.int32))


def test_formats_of_the_plan22_levels():
    state = _state(2)
    int8, nvfp4 = row_bytes(D_INT8, HIDDEN), row_bytes(D_NVFP4, HIDDEN)
    assert state.combine_formats() == [
        (0, None, False),
        (min(int8, nvfp4), D_NVFP4 if nvfp4 < int8 else D_INT8, False),
        (max(int8, nvfp4), D_INT8 if nvfp4 < int8 else D_NVFP4, False),
    ]
    assert state.combine_format(0, 0) == (0, None, False)
    assert state.combine_format(1, 1) == (int8, D_INT8, False)
    assert state.combine_format(3, 2) == (nvfp4, D_NVFP4, False)


def test_cpu_connector_runs_eagerly(monkeypatch):
    from types import SimpleNamespace

    from afd_plugin.connectors.gpu.nixl_routed import NixlRoutedAFDConnector

    conn = object.__new__(NixlRoutedAFDConnector)
    conn.device = torch.device("cpu")
    plan = SimpleNamespace(num_tokens=4)
    assert conn._combine_graphed(0, plan, [4], torch.zeros(4, 8), None, None) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("num_ffn", [2, 3])
def test_combine_graphs_replay_matches_the_eager_path_cuda(num_ffn):
    """Stages in an order that goes back to a padded row count seen before,
    switches the combine format (the first replay of a graph recorded with
    another format), alternates the two slots and has an FFN rank without
    rows. Outputs bit for bit with two FFN ranks; with three the eager sum
    depends on the order of the fp32 atomics, so nearly all values must match
    (rounding to bf16 after every partial sum, as bf16 atomics do, changes
    about a fifth of the values of a token with three partial sums). The
    delta states match bit for bit in both."""
    dev = torch.device("cuda")
    gen = torch.Generator().manual_seed(num_ffn)
    eager_state, graph_state = _state(num_ffn), _state(num_ffn)
    results = torch.empty(
        (SLOTS * num_ffn * MAX_TOKENS, HIDDEN), dtype=torch.bfloat16, pin_memory=True
    )
    graphs = CombineGraphs(SLOTS, num_ffn, MAX_TOKENS, results, dev)
    engine = _engine(dev)
    # (slot, tokens, level, MoE layer position, FFN rank without rows)
    steps = [
        (0, 5, 1, 1, None),
        (1, 13, 1, 1, None),
        (0, 5, 2, 2, None),
        (0, 13, 0, 0, None),
        (1, 3, 2, 3, 0),
        (0, 5, 1, 1, None),
        (1, 13, 0, 2, None),
    ]
    for slot, tokens, level, pos, empty in steps:
        torch.cuda.synchronize()
        results.copy_(_results(gen, num_ffn))
        order, counts = _order(gen, num_ffn, tokens, empty)
        order = order.to(dev)
        packed = eager_state.prepare(MOE_LAYERS[pos], slot, order, tokens, level)
        graph_state.prepare(MOE_LAYERS[pos], slot, order, tokens, level)
        n = sum(counts)
        perm = order[:n] % tokens
        fmt = graph_state.combine_format(pos, level)
        size, code, _ = fmt
        regions = [
            results[(slot * num_ffn + ffn) * MAX_TOKENS :][:MAX_TOKENS]
            for ffn in range(num_ffn)
        ]
        for ffn, count in enumerate(counts):
            partial = torch.randn(count, HIDDEN, generator=gen) * 3
            if size:
                encode_combine_reference(
                    code,
                    partial,
                    torch.arange(count),
                    None,
                    regions[ffn].view(torch.uint8).view(-1)[: count * size],
                    torch.empty(count, HIDDEN),
                )
            else:
                regions[ffn][:count] = partial.to(results.dtype)
        plan = P2pAll2AllPlan(
            slot=slot,
            num_tokens=tokens,
            send_counts=[*counts, 0],
            recv_counts=None,
            num_send=n,
            num_recv=None,
            perm=perm,
        )
        if size:
            data = torch.cat(
                [
                    r.view(torch.uint8).view(-1)[: c * size]
                    for r, c in zip(regions, counts, strict=True)
                ]
            ).to(dev)
            partials = eager_state.decode_combine(slot, data, n, pos, level)
            eager_state.after_combine(packed, n, partials)
            back = partials.to(results.dtype)
        else:
            back = torch.cat([r[:c] for r, c in zip(regions, counts, strict=True)]).to(
                dev
            )
            eager_state.after_combine(packed, n, back)
        eager = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device=dev)
        engine.combine_accumulate(plan, back, eager)
        out = graphs.run(
            slot,
            counts,
            tokens,
            perm,
            torch.bfloat16,
            fmt,
            graph_state.combine_formats(),
            graph_state.state_rows(slot),
            graph_state.scale,
        )
        assert out is not None
        torch.cuda.synchronize()
        if num_ffn == 2:
            assert torch.equal(out.view(torch.int16), eager.view(torch.int16))
        else:
            differ = (out.view(torch.int16) != eager.view(torch.int16)).float().mean()
            assert differ < 0.01, (slot, tokens, level, float(differ))
        expected, got = eager_state.state_rows(slot), graph_state.state_rows(slot)
        assert torch.equal(got.view(torch.int32), expected.view(torch.int32))
    # Every format at the first use of (slot 0, 8), (1, 16), (0, 16), (1, 8).
    assert graphs.num_graphs == 4 * len(graph_state.combine_formats())

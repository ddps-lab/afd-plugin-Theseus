# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD_ATTN_GRAPH_FULL: which stages run their attention from the graph.

Only a decode-only micro-batch (one query token per request) under
FlashAttention metadata may; every other stage keeps the eager attention op.
On CUDA, the padding rows of the graph's slots hold -1 (skipped by the KV
cache write), also while a graph is recorded.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
flash_attn = pytest.importorskip("vllm.v1.attention.backends.flash_attn")

from afd_plugin.model_executor.models import segment_graphs  # noqa: E402
from afd_plugin.model_executor.models.attention_full_graph import (  # noqa: E402
    FullAttentionGraphs,
    FullGraphVerifier,
    decode_graph_inputs,
    step_key,
)
from afd_plugin.model_executor.models.segment_graphs import (  # noqa: E402
    SegmentGraphs,
    SegmentGraphVerifier,
)

_REQUIRED_DEFAULTS: dict[str, Any] = {"use_cascade": False, "common_prefix_len": 0}


def _metadata(rows: int, query_len: int = 1, width: int = 4, **changes: Any) -> Any:
    """FlashAttentionMetadata of ``rows`` requests with ``query_len`` tokens
    each (the fields of the installed vLLM; the others at their defaults)."""
    cls = flash_attn.FlashAttentionMetadata
    tokens = rows * query_len
    values: dict[str, Any] = {
        "num_actual_tokens": tokens,
        "max_query_len": query_len,
        "query_start_loc": torch.arange(0, tokens + 1, query_len, dtype=torch.int32),
        "max_seq_len": 64,
        "seq_lens": torch.full((rows,), 10, dtype=torch.int32),
        "block_table": torch.arange(rows * width, dtype=torch.int32).view(rows, width),
        "slot_mapping": torch.arange(tokens, dtype=torch.int64),
        # What vLLM's builder sets for attention without a window.
        "sliding_window": (-1, -1),
    }
    for field in dataclasses.fields(cls):
        no_default = (
            field.default is dataclasses.MISSING
            and field.default_factory is dataclasses.MISSING
        )
        if field.name not in values and no_default:
            values[field.name] = _REQUIRED_DEFAULTS.get(field.name)
    values.update(changes)
    names = {field.name for field in dataclasses.fields(cls)}
    return cls(**{name: x for name, x in values.items() if name in names})


def test_decode_only_micro_batch_runs_from_the_graph() -> None:
    meta = _metadata(3)
    slots = torch.arange(5, dtype=torch.int64)  # longer than the rows
    inputs = decode_graph_inputs(meta, slots, 3)
    assert inputs is not None
    seq_lens, block_table, slot_rows = inputs
    assert seq_lens is meta.seq_lens
    assert torch.equal(block_table, meta.block_table)
    assert torch.equal(slot_rows, slots[:3])


@pytest.mark.parametrize(
    "case",
    ["prefill", "rows", "no_slots", "not_flash", "cascade", "window"],
)
def test_other_stages_keep_the_eager_attention(case: str) -> None:
    meta = _metadata(3)
    slots = meta.slot_mapping
    rows = 3
    if case == "prefill":
        meta = _metadata(3, query_len=2)
        slots = meta.slot_mapping
        rows = 6
    elif case == "rows":
        rows = 4
    elif case == "no_slots":
        slots = None
    elif case == "not_flash":
        meta = object()
    elif case == "cascade":
        if not hasattr(meta, "use_cascade"):
            pytest.skip("no cascade attention in this vLLM")
        meta.use_cascade = True
    elif case == "window":
        meta.sliding_window = (8, 0)
    assert decode_graph_inputs(meta, slots, rows) is None


def test_block_table_of_another_width_keeps_the_eager_attention() -> None:
    graphs = FullAttentionGraphs(None, max_seq_len=64)  # type: ignore[arg-type]
    meta = _metadata(2, width=4)
    assert graphs.inputs(meta, meta.slot_mapping, 2) is not None
    wider = _metadata(2, width=8)
    assert graphs.inputs(wider, wider.slot_mapping, 2) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_padding_slots_are_minus_one_while_recorded_and_replayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(segment_graphs, "GRAPH_ROW_STEP", 8)
    graphs = SegmentGraphs("test", torch.cuda.Stream())
    seen: list[torch.Tensor] = []

    def fn(x: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Eager runs (buffers, warm-up) see the slots the recording sees.
        if not torch.cuda.is_current_stream_capturing():
            seen.append(slots.clone())
        return (x * 2, slots + 0)

    x = torch.ones(3, 4, device="cuda")
    slots = torch.tensor([7, 8, 9], dtype=torch.int64, device="cuda")
    out, out_slots = graphs.run(0, 0, fn, [x, slots], fills={1: -1})
    assert torch.equal(out, x * 2)
    assert out_slots.tolist() == [7, 8, 9]
    assert seen and all((s == -1).all() for s in seen)
    static_slots = graphs._buffers[(0, 8)][0][1]
    assert static_slots.tolist() == [7, 8, 9] + [-1] * 5
    # A later replay with fewer rows refills the padding.
    graphs.run(0, 0, fn, [x[:2], slots[:2]], fills={1: -1})
    assert static_slots.tolist() == [7, 8] + [-1] * 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_step_inputs_are_copied_once_per_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run`` with ``step``: the inputs from ``step_from`` on go into the
    static buffers at the slot's first replay of a step; another step, row
    count or a recording since then copies them again."""
    monkeypatch.setattr(segment_graphs, "GRAPH_ROW_STEP", 8)
    graphs = SegmentGraphs("test", torch.cuda.Stream())

    def fn(x: torch.Tensor, slots: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (x + slots[:, None], slots + 0)

    def run(layer: int, rows: int, first: int, step: tuple[object, ...] | None):
        """Replay with slots from ``first`` on; the slots the graph read."""
        x = torch.full((rows, 4), float(layer), device="cuda")
        slots = torch.arange(first, first + rows, device="cuda")
        out, read = graphs.run(
            layer, 0, fn, [x, slots], fills={1: -1}, step=step, step_from=1
        )
        # The other inputs are copied at every replay.
        assert torch.equal(out, x + read[:, None])
        assert graphs._buffers[(0, 8)][0][1][rows:].tolist() == [-1] * (8 - rows)
        return read.tolist()

    one, two, shared = object(), object(), object()
    assert run(0, 3, 10, (one, shared)) == [10, 11, 12]
    # A layer recorded in the step: the recording overwrote the slots.
    assert run(1, 3, 10, (one, shared)) == [10, 11, 12]
    # The same step: the slots stay as they are (other values show it).
    assert run(0, 3, 50, (one, shared)) == [10, 11, 12]
    assert run(1, 3, 50, (one, shared)) == [10, 11, 12]
    # Another step, then another row count of it, then no step given.
    assert run(0, 3, 20, (two, shared)) == [20, 21, 22]
    assert run(1, 2, 30, (two, shared)) == [30, 31]
    assert run(0, 3, 40, None) == [40, 41, 42]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_step_key_holds_across_the_slices_vllm_cuts_per_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The layers of a micro-batch get equal slices of the step's slots, each
    a tensor of its own (gpu_model_runner's slot mappings per ubatch): the key
    holds for them, and not for another micro-batch, metadata or context."""
    monkeypatch.setattr(segment_graphs, "GRAPH_ROW_STEP", 8)
    graphs = SegmentGraphs("test", torch.cuda.Stream())
    slots = torch.arange(16, device="cuda")
    context, metadata = object(), object()

    def run(layer: int, part: slice, key: tuple[object, ...]) -> list[int]:
        read = graphs.run(
            layer, 0, lambda x: (x + 0,), [slots[part]], step=key, step_from=0
        )
        return read[0].tolist()

    first, second = slice(0, 4), slice(4, 8)
    for layer in (0, 1, 0):
        assert run(layer, first, step_key(context, metadata, slots[first])) == [
            0,
            1,
            2,
            3,
        ]
    slots += 100  # not something a step does: shows which replays copy
    assert run(1, first, step_key(context, metadata, slots[first])) == [0, 1, 2, 3]
    assert run(1, second, step_key(context, metadata, slots[second])) == [
        104,
        105,
        106,
        107,
    ]
    assert run(1, first, step_key(context, object(), slots[first])) == [
        100,
        101,
        102,
        103,
    ]
    slots += 100
    assert run(1, first, step_key(object(), metadata, slots[first])) == [
        200,
        201,
        202,
        203,
    ]


def test_verifier_reads_the_entries_the_kv_cache_write_put_at_the_slots() -> None:
    """The entries compared are where FlashAttention's cache write puts a
    token's K and V (logical shape blocks, KV heads, block size, 2 x head)."""
    blocks, heads, block_size, head = 3, 2, 4, 3
    kv_cache = torch.zeros(blocks, heads, block_size, 2 * head)
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head, dim=-1)
    key_cache[1, 1] = 1.0  # slot 5
    value_cache[1, 1] = 2.0
    entries = FullGraphVerifier.cache_entries(kv_cache, torch.tensor([5, -1]))
    assert entries.shape == (1, heads, 2 * head)
    assert torch.equal(entries[0, :, :head], torch.ones(heads, head))
    assert torch.equal(entries[0, :, head:], torch.full((heads, head), 2.0))


def test_verifier_counts_stages_by_padded_rows_and_mismatches() -> None:
    """A replay equal to the eager path passes; a differing output or cache
    entry is a mismatch. Stages are counted on the first layer checked."""
    verifier = FullGraphVerifier()
    out = (torch.ones(3, 2), torch.ones(3, 2), torch.ones(3, 1), torch.zeros(3, 1))
    kv = torch.ones(3, 2, 4)
    assert verifier.check(1, 0, out, out, kv, kv)
    assert verifier.check(2, 0, out, out, kv, kv)
    other = (out[0], out[1], out[2], torch.ones(3, 1, dtype=torch.int32))
    assert not verifier.check(1, 1, out, other, kv, kv)
    assert not verifier.check(2, 1, out, out, kv, kv + 1)
    assert (verifier.stages, verifier.replays) == (2, 4)
    assert verifier.stages_by_rows == {8: 2}
    assert (verifier.mismatches, verifier.kv_mismatches) == (2, 1)


def test_segment_verifier_compares_the_real_rows() -> None:
    """A pre/post-attention replay passes when its real rows equal the eager
    piece's (padding rows are dropped); stages are counted on the first layer
    checked."""
    verifier = SegmentGraphVerifier("pre_attention", ("x", "ids"))
    eager = (torch.ones(8, 2), torch.zeros(8, 1, dtype=torch.int32))
    padding_differs = (torch.cat([torch.ones(3, 2), torch.full((5, 2), 9.0)]), eager[1])
    real_row_differs = (
        eager[0],
        torch.cat([torch.ones(1, 1), torch.zeros(7, 1)]).int(),
    )
    wide = (torch.ones(16, 2), torch.zeros(16, 1, dtype=torch.int32))
    assert verifier.check(1, 0, 3, 8, eager, padding_differs)
    assert verifier.check(2, 0, 3, 8, eager, eager)
    assert verifier.check(1, 1, 9, 16, wide, wide)
    assert not verifier.check(1, 1, 3, 8, eager, real_row_differs)
    assert (verifier.stages, verifier.replays, verifier.mismatches) == (3, 4, 1)
    assert verifier.stages_by_rows == {8: 2, 16: 1}


class _Replay:
    """Stands in for a recorded graph: a replay runs the piece on the static
    buffers (``wrong``: and changes its first output)."""

    def __init__(
        self,
        fn: Any,
        static_in: list[torch.Tensor],
        static_out: list[torch.Tensor],
        wrong: bool,
    ) -> None:
        self.fn, self.static_in, self.static_out = fn, static_in, static_out
        self.wrong = wrong

    def replay(self) -> None:
        outputs = self.fn(*self.static_in)
        for i, (buf, y) in enumerate(zip(self.static_out, outputs, strict=True)):
            buf.copy_(y + 1 if self.wrong and i == 0 else y)


@pytest.mark.parametrize("wrong", [False, True])
def test_replay_is_checked_on_a_copy_of_the_padded_inputs(
    monkeypatch: pytest.MonkeyPatch, wrong: bool
) -> None:
    """The piece changes its residual input in place, as the residual norms
    do: the eager check runs on the inputs as they were before the replay."""
    monkeypatch.setattr(segment_graphs, "GRAPH_ROW_STEP", 8)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 40, 1 << 40))
    verifier = SegmentGraphVerifier("pre_attention", ("out", "residual"))
    graphs = SegmentGraphs("test", None, verifier=verifier)  # type: ignore[arg-type]

    def capture(
        layer_idx: int, slot: int, padded: int, fn: Any, inputs: Any, fills: Any
    ) -> _Replay:
        static_in = [torch.zeros((padded, *x.shape[1:])) for x in inputs]
        static_out = [torch.zeros_like(y) for y in fn(*[b.clone() for b in static_in])]
        graphs._buffers[(slot, padded)] = (static_in, static_out)
        graph = graphs._graphs[(layer_idx, slot, padded)] = _Replay(
            fn, static_in, static_out, wrong
        )
        return graph  # type: ignore[return-value]

    monkeypatch.setattr(graphs, "_capture", capture)

    def fn(x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, ...]:
        residual.add_(x)
        return residual * 2, residual

    x, residual = torch.ones(3, 4), torch.full((3, 4), 2.0)
    for rows in (3, 2):
        out, new_residual = graphs.run(1, 0, fn, [x[:rows], residual[:rows]])
        assert torch.equal(out, torch.full((rows, 4), 6.0 + wrong))
        assert torch.equal(new_residual, torch.full((rows, 4), 3.0))
    assert (verifier.replays, verifier.mismatches) == (2, 2 if wrong else 0)

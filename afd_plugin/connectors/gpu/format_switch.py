# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Switch the dispatch format while a server runs.

A run lists the formats it may send with as levels (``p2p_delta.format_levels``,
most accurate first). Before every MoE layer's dispatch, each rank asks its
``FormatSwitch`` for the level; the receivers learn it from the dispatch
notification and return the combine in the same level, so the choice can
change from one MoE layer to the next, within a step or between steps.

The choice comes from a rule. The settings (the extra config's ``switch``
mapping) name the rule and its values; a control file, when given, holds
the same keys and overrides them: it is checked before every dispatch and
read again whenever it changes, so an edit (by a person or a script) applies
from the next MoE layer on. A control file that does not parse keeps the last
settings (the error is logged once per version of the file).

Keys:

* ``rule``: ``fixed`` (default), ``cycle_step``, ``cycle_layer``,
  ``layer_budget``, ``kv_slo``, ``two_slo`` or ``<module>:<function>``.
* ``level``: the level of ``fixed`` (a name or an index, default 0).
* ``layers``: ``{MoE layer position: level}``, per-layer levels of ``fixed``.
* ``target_ms``: ``layer_budget``'s limit of a dispatch's time on the link.
* ``raise_steps``: ``kv_slo``'s steps in a row before it wants one level
  more accurate (default 8); ``two_slo``'s steps in a row that want a more
  accurate position before it raises (default 1).
* ``lowest``: ``two_slo``'s least accurate level allowed (default the last);
  ``layer_order`` entries lowering past it are left out.
* ``raise_bound``: ``two_slo`` raises within ``T_P x B`` (``tpot``, default)
  or ``T_rest x B`` (``rest``).
* ``lower_chunk``: ``two_slo`` lowers to a multiple of this many positions
  (default 1).
* ``layer_order``: ``kv_slo``'s and ``two_slo``'s order of lowering the
  MoE layers, a JSON
  file's path (or the list itself) of ``[MoE layer position, level]``
  entries, each lowering one layer by one level (the least sensitive first),
  settings only. Without it all MoE layers use one level.
* ``mbit`` / ``burst``: a new software link rate / bucket size (link_pacer),
  control file only.
* ``control``: the control file's path (settings only).
* ``log_s``: seconds between live report lines (default 1, 0: none) and
  ``log_path``: a path prefix for the same lines as TSV
  (``<log_path>.rank<r>.tsv``), settings only.

Rules:

* ``fixed``: ``layers`` [position], else ``level``.
* ``cycle_step``: step % levels (every step a different level).
* ``cycle_layer``: (step + MoE layer position) % levels (switching inside a
  step).
* ``layer_budget``: the most accurate level whose rows fit: the link's
  backlog + the dispatch's bytes / rate <= ``target_ms`` (the least accurate
  one when none fits). Needs the software link limit.
* ``kv_slo`` ([theseus plan22]): picks a position: a level for all MoE
  layers, or with ``layer_order`` how many of its entries apply (each MoE
  layer at the last level they give it, else level 0). Once a step, each
  rank wants the first position, not before the step before's, whose partial
  sums are smaller by the paced KV pull's ``cut`` (``pull_pacer.decision()``,
  the ``knobs`` policy) than in the position of the step before, per the rows
  of that step (``on_combine``); the last one when none is. The FFN ranks
  return the last position wanted (``on_agreed``), which every rank uses for
  its next step. A rank wants the position one back once the KV pull's case
  1 (its deadlines fit in the room) held ``raise_steps`` steps in a row
  without a cut, the room less the partial sums that position adds (per
  the step before's rows) still holds what the deadlines need, and the TPOT
  slack still holds those partial sums (the step stays within the TPOT
  limit). Once a step it writes the position in use and the one it wants
  into the decision (``position``, ``want``).
* ``two_slo`` ([theseus plan22]): positions as ``kv_slo``'s. At every step's
  start the paced KV pull (``VLLM_NIXL_KV_PULL_PACE=two_slo``) reads the
  step before's partial sums at every position, the position of this step
  and the settings above (``set_format_view``) and decides the position the
  rank wants (``pull_pacer.two_slo_decision()``, kept as it is with
  ``ACT=0``); the rank sends it with its dispatches, the FFN ranks return
  the last one wanted and every rank uses it from its next step on.
* ``<module>:<function>``: ``function(ctx: SwitchContext) -> int`` (a level
  index), imported once.

A step starts at the first MoE layer of a forward (position 0) of the first
micro-batch seen there again.

The vLLM fork keeps a copy of this module for the aggregated ``p2p_nixl``
engine (``vllm/distributed/device_communicators/format_switch.py``); keep the
two copies in step. Here the Attention ranks pick the levels (the NIXL routed
connector).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vllm.logger import init_logger

# Under the vllm logger, as the connector's, so the lines reach the server log.
logger = init_logger(f"vllm.{__name__}")

RULES = ("fixed", "cycle_step", "cycle_layer", "layer_budget", "kv_slo", "two_slo")
KEYS = {
    "rule",
    "level",
    "layers",
    "target_ms",
    "mbit",
    "burst",
    "raise_steps",
    "lowest",
    "raise_bound",
    "lower_chunk",
}
SETTINGS_ONLY = {"control", "log_s", "log_path", "layer_order"}
CONTROL_ONLY = {"mbit", "burst"}
NS_PER_MS = 1_000_000
NS_PER_S = 1_000_000_000
# How long after its last change the control file is still read on every
# check (see _poll_control).
RECENT_NS = 50 * NS_PER_MS


@dataclasses.dataclass
class SwitchContext:
    """What a rule sees for one dispatch."""

    step: int
    layer_pos: int
    stage: int
    names: list[str]
    # Bytes of the dispatch at every level (computed on first use).
    level_bytes: Callable[[], list[int]]
    # Software link: bytes per ms (None: no limit) and backlog in ms.
    rate_bytes_per_ms: float | None
    backlog_ms: float
    settings: dict[str, Any]


class FormatSwitch:
    """Picks the level of each dispatch of one rank (see the module
    docstring). ``pacer``: the rank's software link limit (``LinkPacer``) or
    None."""

    def __init__(
        self,
        names: Sequence[str],
        settings: Mapping[str, Any] | None,
        pacer: Any,
        rank: int,
    ) -> None:
        self.names = list(names)
        self.pacer = pacer
        self.rank = rank
        raw = dict(settings or {})
        unknown = set(raw) - KEYS - SETTINGS_ONLY
        if unknown:
            raise ValueError(f"switch: unknown keys {sorted(unknown)}")
        self.control = raw.pop("control", None)
        self.log_ns = int(float(raw.pop("log_s", 1.0)) * NS_PER_S)
        log_path = raw.pop("log_path", None)
        order = raw.pop("layer_order", None)
        if CONTROL_ONLY & set(raw):
            raise ValueError(
                "switch: mbit / burst go in the control file; the starting "
                "link limit comes from the link_pacer environment"
            )
        # kv_slo: the paced KV pull's decision (set by _make_rule).
        self._kv_decision: Callable[[], Any] | None = None
        # two_slo: the paced KV pull's FormatView (set by _make_rule).
        self._view_type: Any = None
        self._base = self._checked(raw)
        self._settings = dict(self._base)
        self._rule = self._make_rule(self._settings)
        # kv_slo: layer_order's entries and, per position, the MoE layers'
        # levels (None: a position is the level of all MoE layers).
        self._order: list[tuple[int, int]] | None = None
        self._order_levels: list[dict[int, int]] = []
        if order is not None:
            if self._base["rule"] not in ("kv_slo", "two_slo"):
                raise ValueError("switch: layer_order needs the kv_slo or two_slo rule")
            self._order = load_layer_order(order, self.names)
            if self._base["rule"] == "two_slo":
                lowest = self._base["lowest"]
                self._order = [e for e in self._order if e[1] <= lowest]
            levels: dict[int, int] = {}
            self._order_levels.append(levels)
            for layer_pos, level in self._order:
                levels = {**levels, layer_pos: level}
                self._order_levels.append(levels)
        self.positions = len(self._order_levels) or len(self.names)
        # two_slo: the least accurate position allowed.
        self._lowest_position = self.positions - 1
        if self._order is None and self._base["rule"] == "two_slo":
            self._lowest_position = self._base["lowest"]
        self._file_key: tuple[int, int, int] | None = None
        self._file_text: str | None = None
        self.step = 0
        self._step_stages: set[int] = set()
        self.level = 0
        # kv_slo: per MoE layer position, the partial sums' bytes at every
        # level, of the step so far and of the step before (None: not yet),
        # and the step's position. The ranks that share the FFN ranks use one
        # position: each sends the position it wants for its step with its
        # dispatches (``want``), the FFN ranks return the last of them with
        # the partial sums (``on_agreed``) and every rank uses it from its
        # next step on.
        self._combine_now: dict[int, list[int]] = {}
        self._combine_last: dict[int, list[int]] | None = None
        self._kv_step = -1
        self._kv_pos = 0
        self.want = 0
        self._agreed: int | None = None
        # kv_slo: steps in a row of case 1 without a cut.
        self._calm = 0
        # Live report: dispatches per level and bytes since the last line.
        self._window_start = time.monotonic_ns()
        self._counts = [0] * len(self.names)
        self._pacer_mark = self._pacer_totals()
        self._tsv = None
        if log_path:
            path = f"{log_path}.rank{rank}.tsv"
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self._tsv = open(path, "w")  # noqa: SIM115 - open for the run
            self._tsv.write(
                "t_ns\tstep\tlevel\trule\tdispatches\tbytes\tlink_use\t"
                "mean_delay_ms\tbacklog_ms\tmbit\n"
            )
        if self.control:
            self._poll_control()

    # ---------------------------------------------------------------- choice
    def choose(
        self,
        layer_pos: int,
        stage: int,
        level_bytes: Callable[[], list[int]],
    ) -> int:
        """The level of this rank's dispatch of MoE layer position
        ``layer_pos`` for micro-batch ``stage``; ``level_bytes()`` gives
        its bytes at every level."""
        if layer_pos == 0:
            if stage in self._step_stages:
                self.step += 1
                self._step_stages.clear()
                if self.wants_combine and any(map(any, self._combine_now.values())):
                    self._combine_last = self._combine_now
                    self._combine_now = {}
            self._step_stages.add(stage)
        if self.control:
            self._poll_control()
        now = time.monotonic_ns()
        backlog = self.pacer.backlog_ns(now) / NS_PER_MS if self.pacer else 0.0
        ctx = SwitchContext(
            step=self.step,
            layer_pos=layer_pos,
            stage=stage,
            names=self.names,
            level_bytes=level_bytes,
            rate_bytes_per_ms=self.pacer.rate * NS_PER_MS if self.pacer else None,
            backlog_ms=backlog,
            settings=self._settings,
        )
        level = int(self._rule(ctx))
        if not 0 <= level < len(self.names):
            raise ValueError(
                f"switch rule {self._settings.get('rule')!r} chose level "
                f"{level} of {len(self.names)}"
            )
        self.level = level
        self._counts[level] += 1
        if self.log_ns and now - self._window_start >= self.log_ns:
            self._report(now)
        return level

    @property
    def wants_combine(self) -> bool:
        """Whether the rule needs ``on_combine``."""
        return self._settings["rule"] in ("kv_slo", "two_slo")

    def on_combine(self, level_bytes: Sequence[int], layer_pos: int) -> None:
        """Partial sums of MoE layer position ``layer_pos`` just received;
        ``level_bytes``: their bytes at every level."""
        now = self._combine_now.setdefault(layer_pos, [0] * len(self.names))
        for level, nbytes in enumerate(level_bytes):
            now[level] += nbytes

    # ------------------------------------------------------------------ rules
    def on_agreed(self, position: int) -> None:
        """kv_slo, two_slo: the position the FFN ranks returned with partial
        sums of this step (every rank's ``want``, the last)."""
        if not 0 <= position < self.positions:
            raise ValueError(f"switch: agreed position {position} of {self.positions}")
        self._agreed = position

    def _position_bytes(self) -> list[int] | None:
        """kv_slo: the step before's partial sums at every position (None:
        not yet)."""
        return self._bytes_by_position(self._combine_last)

    def _bytes_by_position(self, last: dict[int, list[int]] | None) -> list[int] | None:
        """A step's partial sums (per MoE layer position, at every level) at
        every position (None: no step)."""
        if not last:
            return None
        if self._order is None:
            return [
                sum(row[pos] for row in last.values()) for pos in range(self.positions)
            ]
        out = [sum(row[0] for row in last.values())]
        for layer_pos, level in self._order:
            row = last.get(layer_pos)
            if row is None:
                raise ValueError(
                    f"switch: layer_order lowers MoE layer {layer_pos}, which "
                    f"returned no partial sums (layers {sorted(last)})"
                )
            out.append(out[-1] + row[level] - row[level - 1])
        return out

    def _position_name(self, position: int) -> str:
        if self._order is None:
            return self.names[position]
        levels = sorted(self._order_levels[position].items())
        return f"{position} ({' '.join(f'{k}:{self.names[v]}' for k, v in levels)})"

    def _kv_slo(self, ctx: SwitchContext) -> int:
        if ctx.step != self._kv_step:
            self._kv_step = ctx.step
            d = self._kv_decision() if self._kv_decision is not None else None
            cut = d.cut if d is not None else 0
            pos = self._kv_pos if self._agreed is None else self._agreed
            want = pos
            sizes = self._position_bytes()
            if cut > 0:
                # Against the position of the step the cut was measured in,
                # and not before this step's.
                want = max(kv_slo_level(self._kv_pos, sizes, cut), pos)
            # Case 1 without a cut in a row, counted from the first step
            # measured in this position; it wants the one back until it is.
            calm = d is not None and d.case == 1 and cut <= 0
            if pos != self._kv_pos:
                self._calm = 0
            else:
                self._calm = self._calm + 1 if calm else 0
            if (
                want == pos > 0
                and self._calm >= int(self._settings.get("raise_steps", 8))
                and sizes is not None
                and d is not None
                and d.gap - (sizes[pos - 1] - sizes[pos]) >= d.need
                and sizes[pos - 1] - sizes[pos] <= d.slack
            ):
                want = pos - 1
            if d is not None:
                d.position = pos
                d.want = want
            if want != self.want or pos != self._kv_pos:
                logger.info(
                    "format switch rank %d: kv_slo step %d, cut %d bytes "
                    "(decision %d), wants %s, level %s -> %s",
                    self.rank,
                    ctx.step,
                    cut,
                    d.steps if d is not None else -1,
                    self._position_name(want),
                    self._position_name(self._kv_pos),
                    self._position_name(pos),
                )
            self.want = want
            self._kv_pos = pos
        if self._order is None:
            return self._kv_pos
        return self._order_levels[self._kv_pos].get(ctx.layer_pos, 0)

    def _two_slo(self, ctx: SwitchContext) -> int:
        if ctx.step != self._kv_step:
            self._kv_step = ctx.step
            pos = self._position_now()
            d = self._kv_decision() if self._kv_decision is not None else None
            if pos != self._kv_pos:
                logger.info(
                    "format switch rank %d: two_slo step %d, position %s -> %s, "
                    "T_P x B - K_need %s bytes (decision %s)",
                    self.rank,
                    ctx.step,
                    self._position_name(self._kv_pos),
                    self._position_name(pos),
                    d.tpot_room if d is not None else "-",
                    d.steps if d is not None else "-",
                )
            self.want = d.want if d is not None else pos
            self._kv_pos = pos
        if self._order is None:
            return self._kv_pos
        return self._order_levels[self._kv_pos].get(ctx.layer_pos, 0)

    def _position_now(self) -> int:
        """two_slo: the position of the step about to start: the one the FFN
        ranks returned last."""
        return self._kv_pos if self._agreed is None else self._agreed

    def _two_slo_view(self) -> Any:
        """two_slo: what the paced KV pull reads at a step's start (before
        its first dispatch): the step before's partial sums at every position
        and the position of the step."""
        last = self._combine_now if any(map(any, self._combine_now.values())) else None
        settings = self._settings
        return self._view_type(
            position_bytes=self._bytes_by_position(last or self._combine_last),
            position=self._position_now(),
            lowest=self._lowest_position,
            raise_steps=int(settings.get("raise_steps", 1)),
            raise_rest=settings.get("raise_bound", "tpot") == "rest",
            lower_chunk=int(settings.get("lower_chunk", 1)),
        )

    def _level_index(self, value: Any) -> int:
        return level_index(value, self.names)

    def _checked(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        """``raw`` with its levels as indices; raises on what cannot be used."""
        unknown = set(raw) - KEYS
        if unknown:
            raise ValueError(f"switch: unknown keys {sorted(unknown)}")
        out = dict(raw)
        out.setdefault("rule", "fixed")
        out["level"] = self._level_index(out.get("level", 0))
        layers = out.get("layers") or {}
        if not isinstance(layers, Mapping):
            raise ValueError("switch: layers must map MoE layer positions to levels")
        out["layers"] = {int(k): self._level_index(v) for k, v in layers.items()}
        for rule, policy in (("kv_slo", "knobs"), ("two_slo", "two_slo")):
            if (
                out["rule"] == rule
                and os.environ.get("VLLM_NIXL_KV_PULL_PACE", "").split(":")[0] != policy
            ):
                raise ValueError(
                    f"switch: {rule} needs the paced KV pull's {policy} policy "
                    f"(VLLM_NIXL_KV_PULL_PACE={policy})"
                )
        if int(out.get("raise_steps", 8)) < 1:
            raise ValueError("switch: raise_steps must be 1 or more")
        if out["rule"] == "two_slo":
            out["lowest"] = self._level_index(out.get("lowest", len(self.names) - 1))
            if out.get("raise_bound", "tpot") not in ("tpot", "rest"):
                raise ValueError("switch: raise_bound must be tpot or rest")
            if int(out.get("lower_chunk", 1)) < 1:
                raise ValueError("switch: lower_chunk must be 1 or more")
        if out["rule"] == "layer_budget":
            if self.pacer is None:
                raise ValueError("switch: layer_budget needs the software link limit")
            if float(out.get("target_ms", 0)) <= 0:
                raise ValueError("switch: layer_budget needs target_ms > 0")
        for key in ("mbit", "burst"):
            if key in out and self.pacer is None:
                raise ValueError(f"switch: {key} needs the software link limit")
        return out

    def _make_rule(self, settings: Mapping[str, Any]) -> Callable[[SwitchContext], int]:
        rule = settings["rule"]
        if rule == "fixed":
            return lambda c: c.settings["layers"].get(c.layer_pos, c.settings["level"])
        if rule == "cycle_step":
            return lambda c: c.step % len(c.names)
        if rule == "cycle_layer":
            return lambda c: (c.step + c.layer_pos) % len(c.names)
        if rule == "layer_budget":
            return _layer_budget
        if rule == "kv_slo":
            # Imported here: the KV connector's package imports much more.
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_pacer import (
                decision,
            )

            self._kv_decision = decision
            return self._kv_slo
        if rule == "two_slo":
            from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
                pull_pacer,
            )

            self._kv_decision = pull_pacer.two_slo_decision
            self._view_type = pull_pacer.FormatView
            pull_pacer.set_format_view(self._two_slo_view)
            return self._two_slo
        module, sep, name = str(rule).partition(":")
        if not sep:
            raise ValueError(
                f"switch: unknown rule {rule!r} ({RULES} or module:function)"
            )
        return getattr(importlib.import_module(module), name)

    # ----------------------------------------------------------- control file
    def _poll_control(self) -> None:
        try:
            st = os.stat(self.control)
        except OSError:
            return
        key = (st.st_mtime_ns, st.st_size, st.st_ino)
        # The kernel stamps modification times from a coarse clock: two
        # edits of one size within a tick keep the key, so a file changed
        # within the last RECENT_NS is read and compared every time.
        recent = time.time_ns() - st.st_mtime_ns < RECENT_NS
        if key == self._file_key and not recent:
            return
        try:
            with open(self.control) as f:
                text = f.read()
        except OSError:
            return
        if text == self._file_text:
            self._file_key = key
            return
        self._file_key, self._file_text = key, text
        try:
            raw = json.loads(text)
            if not isinstance(raw, Mapping):
                raise ValueError("the control file must hold a JSON object")
            settings = self._checked({**self._base, **raw})
            rule = self._make_rule(settings)
        except Exception as e:  # noqa: BLE001 - keep serving with the last settings
            logger.warning(
                "format switch rank %d: control file %s not applied (%s)",
                self.rank,
                self.control,
                e,
            )
            return
        if self.pacer is not None and ("mbit" in raw or "burst" in raw):
            self.pacer.set_rate(
                float(settings.get("mbit", self.pacer.mbit)),
                int(settings["burst"]) if "burst" in settings else None,
            )
        self._settings, self._rule = settings, rule
        logger.info(
            "format switch rank %d: control file %s applied at step %d: %s",
            self.rank,
            self.control,
            self.step,
            {k: v for k, v in settings.items() if k in raw},
        )

    # ------------------------------------------------------------ live report
    def _pacer_totals(self) -> tuple[int, int, int]:
        if self.pacer is None:
            return (0, 0, 0)
        return (self.pacer.sent_bytes, self.pacer.sends, self.pacer.delay_ns)

    def _report(self, now: int) -> None:
        window = max(now - self._window_start, 1)
        totals = self._pacer_totals()
        sent, sends, delay = (
            a - b for a, b in zip(totals, self._pacer_mark, strict=True)
        )
        counts = ", ".join(
            f"{name} {n}" for name, n in zip(self.names, self._counts, strict=True) if n
        )
        mbit = self.pacer.mbit if self.pacer else 0.0
        use = sent / (self.pacer.rate * window) if self.pacer else 0.0
        mean_delay = delay / max(sends, 1) / NS_PER_MS
        backlog = self.pacer.backlog_ns(now) / NS_PER_MS if self.pacer else 0.0
        rule = self._settings["rule"]
        logger.info(
            "format switch rank %d: step %d, level %s (%s), last %.1f s: "
            "dispatches %s; sent %.2f MB, link use %.3f of %g Mbit, "
            "mean delay %.2f ms, backlog %.2f ms",
            self.rank,
            self.step,
            self.names[self.level],
            rule,
            window / NS_PER_S,
            counts or "none",
            sent / 1e6,
            use,
            mbit,
            mean_delay,
            backlog,
        )
        if self._tsv is not None:
            per_level = json.dumps(dict(zip(self.names, self._counts, strict=True)))
            self._tsv.write(
                f"{now}\t{self.step}\t{self.names[self.level]}\t{rule}\t"
                f"{per_level}\t{sent}\t{use:.4f}\t{mean_delay:.4f}\t"
                f"{backlog:.4f}\t{mbit:g}\n"
            )
            self._tsv.flush()
        self._window_start = now
        self._counts = [0] * len(self.names)
        self._pacer_mark = totals


def kv_slo_level(last: int, combine: Sequence[int] | None, cut: int) -> int:
    """The first position (a level, or a count of ``layer_order`` entries)
    from ``last`` on whose bytes (``combine``: per position, of the step
    before) are ``cut`` below those of ``last``, else the last one; ``last``
    when nothing is to cut or nothing is known."""
    if cut <= 0 or not combine or combine[last] <= 0:
        return last
    for level in range(last, len(combine)):
        if combine[last] - combine[level] >= cut:
            return level
    return len(combine) - 1


def level_index(value: Any, names: Sequence[str]) -> int:
    """A level given by name or index, as an index into ``names``."""
    if isinstance(value, str) and value in names:
        return list(names).index(value)
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < len(names)
    ):
        return value
    raise ValueError(f"switch: unknown level {value!r} (levels {list(names)})")


def load_layer_order(value: Any, names: Sequence[str]) -> list[tuple[int, int]]:
    """``layer_order`` (a JSON file's path or the list) as (MoE layer
    position, level index) entries; each lowers one MoE layer by one level."""
    entries = value
    if isinstance(value, str):
        with open(value) as f:
            entries = json.load(f)
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            "switch: layer_order must list [MoE layer position, level] entries"
        )
    reached: dict[int, int] = {}
    order = []
    for entry in entries:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"switch: layer_order entry {entry!r}")
        layer_pos, level = entry[0], level_index(entry[1], names)
        if (
            isinstance(layer_pos, bool)
            or not isinstance(layer_pos, int)
            or layer_pos < 0
        ):
            raise ValueError(f"switch: layer_order entry {entry!r}")
        if level != reached.get(layer_pos, 0) + 1:
            raise ValueError(
                f"switch: layer_order entry {entry!r} does not lower MoE layer "
                f"{layer_pos} by one level from {names[reached.get(layer_pos, 0)]}"
            )
        reached[layer_pos] = level
        order.append((layer_pos, level))
    return order


def switch_positions(settings: Mapping[str, Any] | None, names: Sequence[str]) -> int:
    """How many positions ``kv_slo`` and ``two_slo`` ranks may want with these
    settings: ``layer_order``'s entries (``two_slo``: those not past
    ``lowest``) + 1, else the levels."""
    settings = settings or {}
    order = settings.get("layer_order")
    if order is None:
        return len(names)
    entries = load_layer_order(order, names)
    if settings.get("rule") == "two_slo":
        lowest = level_index(settings.get("lowest", len(names) - 1), names)
        entries = [e for e in entries if e[1] <= lowest]
    return len(entries) + 1


def _layer_budget(ctx: SwitchContext) -> int:
    """The most accurate level whose bytes leave the link within
    ``target_ms`` (backlog included), else the least accurate one."""
    assert ctx.rate_bytes_per_ms is not None
    room = float(ctx.settings["target_ms"]) - ctx.backlog_ms
    sizes = ctx.level_bytes()
    for level, nbytes in enumerate(sizes):
        if nbytes / ctx.rate_bytes_per_ms <= room:
            return level
    return len(sizes) - 1


__all__ = [
    "FormatSwitch",
    "SwitchContext",
    "kv_slo_level",
    "level_index",
    "load_layer_order",
    "switch_positions",
]

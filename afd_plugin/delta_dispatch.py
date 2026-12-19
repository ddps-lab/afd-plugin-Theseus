# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Delta dispatch for the one-hop routed path (any number of FFN ranks).

Instead of the MoE input ``x = Norm(h')`` the Attention side sends, for every
(token, FFN rank) row of the dispatch, what that FFN rank does not know yet
about ``h'`` (the residual right after attention). Every FFN rank keeps, per
(Attention rank, stage, token), a fp32 state ``S``: the ``h'`` it rebuilt the
last time the token visited it in this forward plus ``routed_scaling_factor``
times the partial sum it returned then. The Attention side keeps a copy of
every FFN rank's states. At a MoE layer, for a row of FFN rank ``f``:

    first visit of the forward:  send h' in bf16,              S_f = h'
      (first "int4" / "int8"):   send Q(h'),                   S_f = deq(Q(h'))
    later visit:                 d = h' - S_f, send Q(d),      S_f += deq(Q(d))

the FFN rank normalizes ``S_f`` itself (``x = Norm(S_f in bf16)``), and after
the experts / before the combine sums the partials both sides do
``S_f += routed_scaling_factor * partial sum of f``. The state is rebuilt from
what was sent (closed loop), so wire errors do not accumulate. A token that
does not visit ``f`` at a layer keeps its older ``S_f``; the next visit's
difference also carries what changed in between.

Rows, one per (token, FFN rank) pair in the dispatch order (FFN rank major,
token order inside, as ``P2pAll2AllEngine.begin_plan`` orders them), are
packed back to back at the size of their format code:

* ``0`` ``h_bf16``: ``h'`` in bf16 (2 * hidden bytes).
* ``1`` ``d_fp32``: ``d`` in fp32 (4 * hidden bytes); rebuilds ``h'`` exactly
  whenever ``S + (h' - S)`` rounds back to ``h'`` in fp32, which holds for the
  bf16 values of a model (a check mode, not a compression).
* ``2`` ``d_int8`` / ``3`` ``d_int4``: ``d`` quantized per group of
  ``QUANT_GROUP_SIZE`` values, asymmetric: per group the minimum ``lo`` and the
  step ``(max - lo) / (2^bits - 1)``, both rounded to fp16, and
  ``q = round((d - lo) / step)`` clamped to ``[0, 2^bits - 1]`` (the offline
  experiment's ``compress.py`` arithmetic). A row is the packed values (int4:
  two per byte, even index in the low nibble; int3: value ``i`` at bit ``3 i``
  of the row's bytes read little-endian, so every 8 values fill 3 bytes and a
  group 48) followed by the ``(lo, step)`` fp16 pairs of its groups.
* ``4`` ``h_int4``: ``h'`` itself quantized like ``d_int4`` (a first visit
  with ``first: "int4"``); the state becomes the dequantized value.
* ``5`` ``d_int3``: ``d`` quantized like ``d_int4`` in 3 bits.
* ``6`` ``h_int8``: ``h'`` itself quantized like ``d_int8`` (a first visit
  with ``first: "int8"``); the state becomes the dequantized value.
* ``8`` ``d_nvfp4``: ``d`` in NVFP4 (the offline experiment's ``nvfp4``): per
  row the scale ``gs = max |d| / (E4M3_MAX * E2M1_MAX)`` in fp32, per block of
  ``NVFP4_BLOCK`` values the scale ``bs = (block max |d| / E2M1_MAX) / gs``
  rounded to E4M3, and each value ``d / (bs * gs)`` rounded to the nearest
  E2M1 value (sign + 3 bits, saturating at ``E2M1_MAX``, ties to the even
  code). A row is the 4-bit codes (two per byte, even index in the low
  nibble), the E4M3 bytes of its blocks and the fp32 ``gs``.
* ``7`` ``h_nvfp4``: ``h'`` itself in NVFP4 (a first visit with ``first:
  "nvfp4"``); the state becomes the dequantized value.

Each row also carries a 4-byte word ``token | code << CODE_SHIFT | rank <<
RANK_SHIFT``: the token's index in the Attention rank's batch (22 bits), the
row's format (4 bits) and the sending Attention rank (5 bits), so the FFN rank
finds the state without the per-rank row counts on the GPU.

Codes by mode (``connector_extra_config = {"delta_dispatch": {...}}``):

* ``off``: the existing path (``x`` in the wire dtype), untouched.
* ``full_bf16``: every row ``h_bf16``, no state (checks the FFN-side norm and
  the byte rows).
* ``bf16_state``: every row ``h_bf16`` and both sides' states follow it
  (lossless; the unquantized level of a run that switches formats, ``levels``).
* ``delta_fp32``: first visit ``h_bf16``, then ``d_fp32`` (checks the states
  and the closed loop; outputs must equal ``off``).
* ``delta_int8`` / ``delta_int4`` / ``delta_int3`` / ``delta_nvfp4``: first
  visit ``h_bf16`` (``h_int4`` / ``h_int8`` / ``h_nvfp4`` with ``first:
  "int4"`` / ``"int8"`` / ``"nvfp4"``, on every MoE layer); then ``d_int8`` on
  the ``early`` first and ``late`` last MoE layers and, with ``revisit`` naming
  a format wider than the mode's own (``"int8"``; for delta_int3 also
  ``"int4"``), that format on rows whose last visit to the FFN rank was
  ``rgap`` or more MoE layers before; else ``d_int8`` / ``d_int4`` /
  ``d_int3`` / ``d_nvfp4`` (the rules of the offline experiment's
  ``sim.FFNSim``).
* ``x_int4`` / ``x_int8`` / ``x_nvfp4``: no state: every row is ``x =
  Norm(h')`` in int4 / int8 / NVFP4 (``d_int4`` / ``d_int8`` / ``d_nvfp4`` of
  ``x - 0``) and the FFN rank uses the dequantized ``x`` as is (plain
  quantization, the baselines; int8 stands in for the 8-bit dispatch of other
  systems).

``int8_layers`` (a list of MoE layer positions, 0 = the first MoE layer; the
offline experiment's ``dp=`` with ``pfmt=int8``) puts every row of those layers
in int8 instead of an ``early`` / ``late`` rule: first visits ``h_int8`` and
later visits ``d_int8`` (x modes ``d_int8``). Every row of a layer then still
has one size, so such modes keep the one-row-size path per layer.
``nvfp4_pass`` (``"two_pass"`` / ``"one_pass"``) and ``hardware_e4m3`` choose
how the Attention side encodes NVFP4 rows (``delta_dispatch_triton.py``; same
bytes either way; ``hardware_e4m3`` needs Ada or later).

Combine compression (``connector_extra_config = {"combine": {"mode": ...,
"ef": ...}}``, needs delta dispatch for the rows' tokens): each FFN rank
returns its partial sum of a row quantized like the formats above
(``int8``, ``int4`` or ``nvfp4``; every row of a layer the same size). With
``int4`` / ``nvfp4``, ``early`` / ``late`` put the first ``early`` and the last
``late`` MoE layers in ``int8`` (the offline experiment's ``cearly`` /
``clate``: the layers whose combine error costs the most), or ``int8_layers``
the listed ones (the offline ``cp=``); ``nvfp4_pass`` / ``hardware_e4m3`` as
for dispatch, on the FFN side. With ``ef`` (error
feedback) it adds to the partial the residual it cut from that (Attention rank, token)
at its previous visit in this forward and keeps the new residual:

    v = partial + e,   send Q(v),   e = v - deq(Q(v))

Both sides add ``deq(Q(v))``, what the Attention side received, to the FFN
rank's state, so the states stay identical. Every forward starts with ``e``
at zero.

The fused Triton kernels (``delta_dispatch_triton.py``) run on CUDA tensors and
the torch reference below elsewhere (unit tests). Requirements (checked by the
callers): bf16 model, Attention TP 1, ``--enforce-eager``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from afd_plugin.config import connector_extra_config_from_source

MODES = (
    "off",
    "full_bf16",
    "bf16_state",
    "delta_fp32",
    "delta_int4",
    "delta_int3",
    "x_int4",
    "x_int8",
    "delta_int8",
    "delta_nvfp4",
    "x_nvfp4",
)
EXTRA_CONFIG_KEY = "delta_dispatch"
COMBINE_KEY = "combine"
COMBINE_MODES = ("off", "int8", "int4", "nvfp4")
H_BF16, D_FP32, D_INT8, D_INT4, H_INT4, D_INT3, H_INT8, H_NVFP4, D_NVFP4 = range(9)
CODE_FORMATS = (
    "h_bf16",
    "d_fp32",
    "d_int8",
    "d_int4",
    "h_int4",
    "d_int3",
    "h_int8",
    "h_nvfp4",
    "d_nvfp4",
)
CODE_BITS = {
    D_INT8: 8,
    D_INT4: 4,
    H_INT4: 4,
    D_INT3: 3,
    H_INT8: 8,
    H_NVFP4: 4,
    D_NVFP4: 4,
}
NVFP4_CODES = (H_NVFP4, D_NVFP4)
# The first-visit formats: h' itself (the state becomes what was sent).
H_CODES = (H_BF16, H_INT4, H_INT8, H_NVFP4)
# The format of a quantized delta mode's later visits, and the formats
# ``first`` and ``revisit`` name.
DELTA_CODES = {
    "delta_int8": D_INT8,
    "delta_int4": D_INT4,
    "delta_int3": D_INT3,
    "delta_nvfp4": D_NVFP4,
}
# The format of every row of a plain-quantization (stateless) mode.
X_CODES = {"x_int4": D_INT4, "x_int8": D_INT8, "x_nvfp4": D_NVFP4}
FIRST_FORMATS = {"bf16": H_BF16, "int4": H_INT4, "int8": H_INT8, "nvfp4": H_NVFP4}
REVISIT_FORMATS = {"int3": D_INT3, "int4": D_INT4, "int8": D_INT8}
CODE_SHIFT = 22
CODE_MASK = 0xF
RANK_SHIFT = 26
MAX_ATTENTION_RANKS = 1 << (31 - RANK_SHIFT)
TOKEN_MASK = (1 << CODE_SHIFT) - 1
QUANT_GROUP_SIZE = 128
# Bytes of the (lo, step) fp16 pair stored per group.
GROUP_SCALE_BYTES = 2 * torch.float16.itemsize
# Below this range a group is constant: every value is lo (step 0).
MIN_GROUP_RANGE = 1e-12
BITS_PER_BYTE = 8
# NVFP4: values in E2M1 (sign + 3 bits; magnitudes E2M1_VALUES, the largest
# E2M1_MAX), one E4M3 scale per block of NVFP4_BLOCK values (largest E4M3_MAX)
# and one fp32 scale per row, at least NVFP4_MIN_SCALE (a row of zeros).
NVFP4_BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_MAX = E2M1_VALUES[-1]
E2M1_SIGN_BIT = 0x8
E4M3_MAX = 448.0
NVFP4_MIN_SCALE = 1e-30
NVFP4_ROW_SCALE_BYTES = torch.float32.itemsize
# How the encode kernels get an NVFP4 row's |max| (``delta_dispatch_triton.py``):
# two passes (a row-maximum kernel, then the (row, group) kernel) or one pass
# (one program per row). The settings' ``nvfp4_pass``.
NVFP4_TWO_PASS = "two_pass"
NVFP4_ONE_PASS = "one_pass"
NVFP4_PASSES = (NVFP4_TWO_PASS, NVFP4_ONE_PASS)


def row_bytes(code: int, hidden: int) -> int:
    """Bytes of one row of format ``code``."""
    if code == H_BF16:
        return 2 * hidden
    if code == D_FP32:
        return 4 * hidden
    if hidden % QUANT_GROUP_SIZE:
        raise ValueError(f"hidden {hidden} is not a multiple of {QUANT_GROUP_SIZE}")
    if code in NVFP4_CODES:
        # The 4-bit codes, an E4M3 byte per block, the fp32 row scale.
        data = hidden * CODE_BITS[code] // BITS_PER_BYTE
        return data + hidden // NVFP4_BLOCK + NVFP4_ROW_SCALE_BYTES
    data = hidden * CODE_BITS[code] // BITS_PER_BYTE
    return data + hidden // QUANT_GROUP_SIZE * GROUP_SCALE_BYTES


def row_bytes_table(hidden: int, device: torch.device | str) -> torch.Tensor:
    """int64 [len(CODE_FORMATS)]: bytes of a row per format code."""
    return torch.tensor(
        [row_bytes(code, hidden) for code in range(len(CODE_FORMATS))],
        dtype=torch.int64,
        device=device,
    )


def _int8_layers(raw: Any, what: str) -> tuple[int, ...]:
    """``int8_layers``: distinct MoE layer positions (>= 0), sorted."""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{what} int8_layers must be a list of MoE layer positions")
    out = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(
                f"{what} int8_layers holds MoE layer positions >= 0, not {v!r}"
            )
        out.append(v)
    if len(set(out)) != len(out):
        raise ValueError(f"{what} int8_layers repeats a layer: {out}")
    return tuple(sorted(out))


def _nvfp4_options(raw: Mapping[str, Any], what: str) -> tuple[str, bool]:
    """``nvfp4_pass`` and ``hardware_e4m3`` of the dispatch / combine settings."""
    nvfp4_pass = str(raw.get("nvfp4_pass", NVFP4_TWO_PASS))
    if nvfp4_pass not in NVFP4_PASSES:
        raise ValueError(f"{what} nvfp4_pass {nvfp4_pass!r} not in {NVFP4_PASSES}")
    hardware = raw.get("hardware_e4m3", False)
    if not isinstance(hardware, bool):
        raise ValueError(f"{what} hardware_e4m3 must be true or false")
    return nvfp4_pass, hardware


def _check_int8_layers(int8_layers: Sequence[int], count: int, what: str) -> None:
    if int8_layers and max(int8_layers) >= count:
        raise ValueError(
            f"{what} int8_layers {list(int8_layers)} name positions past the "
            f"{count} MoE layers"
        )


def check_hardware_e4m3(*configs: Any) -> None:
    """With ``hardware_e4m3`` the kernels use the E4M3 conversion of Ada (sm_89)
    and later: refuse an older current CUDA device (no check without CUDA)."""
    if not any(getattr(c, "hardware_e4m3", False) for c in configs):
        return
    if torch.cuda.is_available() and torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError(
            "hardware_e4m3 needs a GPU of compute capability 8.9 or later, not "
            f"{torch.cuda.get_device_capability()}"
        )


@dataclass(frozen=True)
class DeltaDispatchConfig:
    mode: str = "off"
    early: int = 0
    late: int = 0
    # "": no revisit rule (the mode's own format).
    revisit: str = ""
    rgap: int = 2
    first: str = "bf16"
    # MoE layer positions whose rows are int8 (first visits h_int8, later ones
    # d_int8; x modes d_int8), in place of early / late.
    int8_layers: tuple[int, ...] = ()
    # How the Attention side encodes NVFP4 rows (same bytes either way).
    nvfp4_pass: str = NVFP4_TWO_PASS
    hardware_e4m3: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> DeltaDispatchConfig:
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise TypeError("delta_dispatch must be a mapping")
        unknown = set(raw) - {
            "mode",
            "early",
            "late",
            "revisit",
            "rgap",
            "first",
            "int8_layers",
            "nvfp4_pass",
            "hardware_e4m3",
        }
        if unknown:
            raise ValueError(f"unknown delta_dispatch keys: {sorted(unknown)}")
        mode = str(raw.get("mode", "off"))
        if mode not in MODES:
            raise ValueError(f"delta_dispatch mode {mode!r} not in {MODES}")
        early, late = int(raw.get("early", 0)), int(raw.get("late", 0))
        revisit, rgap = str(raw.get("revisit", "")), int(raw.get("rgap", 2))
        first = str(raw.get("first", "bf16"))
        int8_layers = _int8_layers(raw.get("int8_layers"), "delta_dispatch")
        nvfp4_pass, hardware_e4m3 = _nvfp4_options(raw, "delta_dispatch")
        if early < 0 or late < 0:
            raise ValueError("delta_dispatch early and late must be >= 0")
        if int8_layers:
            if mode not in DELTA_CODES and mode not in X_CODES:
                raise ValueError(
                    "delta_dispatch int8_layers apply to the quantized delta and "
                    f"x modes {tuple(DELTA_CODES) + tuple(X_CODES)} only"
                )
            if early or late or revisit:
                raise ValueError(
                    "delta_dispatch int8_layers replace early/late and do not "
                    "combine with revisit (as the offline experiment's dp=)"
                )
            # The rows of delta_int8 / x_int8 are int8 already.
            if DELTA_CODES.get(mode, X_CODES.get(mode)) == D_INT8:
                int8_layers = ()
        if revisit and revisit not in REVISIT_FORMATS:
            raise ValueError(
                f"delta_dispatch revisit {revisit!r} not in {tuple(REVISIT_FORMATS)}"
            )
        # Naming the mode's own format is no rule (int4 for the modes without
        # a quantized difference, as before); a rule names a wider format.
        own = DELTA_CODES.get(mode, D_INT4)
        if revisit and REVISIT_FORMATS[revisit] == own:
            revisit = ""
        # The early / late rows are d_int8: already the rows of delta_int8.
        if own == D_INT8:
            early = late = 0
        if revisit and CODE_BITS[REVISIT_FORMATS[revisit]] <= CODE_BITS[own]:
            raise ValueError(
                f"delta_dispatch revisit {revisit!r} is not wider than the rows "
                f"of {mode}"
            )
        if rgap < 2:
            raise ValueError("delta_dispatch rgap must be >= 2")
        if first not in FIRST_FORMATS:
            raise ValueError(
                f"delta_dispatch first {first!r} not in {tuple(FIRST_FORMATS)}"
            )
        rules = early or late or revisit or rgap != 2 or first != "bf16"
        if rules and mode not in DELTA_CODES:
            raise ValueError(
                "delta_dispatch early/late/revisit/rgap/first apply to the "
                f"quantized delta modes {tuple(DELTA_CODES)} only"
            )
        return cls(
            mode=mode,
            early=early,
            late=late,
            revisit=revisit,
            rgap=rgap,
            first=first,
            int8_layers=int8_layers,
            nvfp4_pass=nvfp4_pass,
            hardware_e4m3=hardware_e4m3,
        )

    @classmethod
    def from_extra_config(cls, extra: Mapping[str, Any] | None) -> DeltaDispatchConfig:
        """From the connector extra config mapping of the AFD config."""
        return cls.from_mapping(_first_level(extra).get(EXTRA_CONFIG_KEY))

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> DeltaDispatchConfig:
        """From ``additional_config["afd"]["connector_extra_config"]`` of
        ``vllm_config`` (the same source on every rank)."""
        additional_config = getattr(vllm_config, "additional_config", None)
        return cls.from_extra_config(
            connector_extra_config_from_source(additional_config)
        )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def stateful(self) -> bool:
        """Both sides keep the per-FFN-rank states (the delta modes)."""
        return self.mode in ("delta_fp32", "bf16_state") or self.mode in DELTA_CODES

    @property
    def sends_x(self) -> bool:
        """Rows are the MoE input x itself (no state, no FFN-side norm)."""
        return self.mode in X_CODES

    def row_codes(
        self, layer_pos: int, num_layers: int, last: torch.Tensor
    ) -> torch.Tensor:
        """Format code of every row at the ``layer_pos``-th of ``num_layers``
        MoE layers; ``last`` is the MoE layer position of the row's previous
        visit to its FFN rank in this forward (``< 0``: first visit)."""
        if self.mode in ("full_bf16", "bf16_state"):
            return torch.full_like(last, H_BF16)
        if self.int8_at(layer_pos):
            if self.mode in X_CODES:
                return torch.full_like(last, D_INT8)
            return torch.where(last < 0, H_INT8, torch.full_like(last, D_INT8))
        if self.mode in X_CODES:
            return torch.full_like(last, X_CODES[self.mode])
        if self.mode == "delta_fp32":
            rest = torch.full_like(last, D_FP32)
        elif layer_pos < self.early or layer_pos >= num_layers - self.late:
            rest = torch.full_like(last, D_INT8)
        elif self.revisit:
            rest = torch.where(
                layer_pos - last >= self.rgap,
                REVISIT_FORMATS[self.revisit],
                DELTA_CODES[self.mode],
            ).to(last.dtype)
        else:
            rest = torch.full_like(last, DELTA_CODES[self.mode])
        # First visits keep their format on the early / late layers too.
        return torch.where(last < 0, FIRST_FORMATS[self.first], rest).to(last.dtype)

    def int8_at(self, layer_pos: int) -> bool:
        """The rows of MoE layer position ``layer_pos`` are int8 (``int8_layers``)."""
        return layer_pos in self.int8_layers

    def _codes(self, int8_layers: bool = True) -> tuple[int, ...]:
        """The formats the rows of this mode can have (without
        ``int8_layers``: on the layers outside the list)."""
        fixed = {
            "full_bf16": (H_BF16,),
            "bf16_state": (H_BF16,),
            "delta_fp32": (H_BF16, D_FP32),
            **{mode: (code,) for mode, code in X_CODES.items()},
        }
        if self.mode in fixed:
            codes = set(fixed[self.mode])
        else:
            codes = {FIRST_FORMATS[self.first], DELTA_CODES[self.mode]}
            if self.early or self.late:
                codes.add(D_INT8)
            if self.revisit:
                codes.add(REVISIT_FORMATS[self.revisit])
        if int8_layers and self.int8_layers:
            codes |= {D_INT8} if self.mode in X_CODES else {H_INT8, D_INT8}
        return tuple(sorted(codes))

    @property
    def uses_nvfp4(self) -> bool:
        """Some rows of the mode are NVFP4 (their encode needs the row maximum)."""
        return any(c in NVFP4_CODES for c in self._codes())

    def layer_uses_nvfp4(self, layer_pos: int) -> bool:
        """Some rows of MoE layer position ``layer_pos`` can be NVFP4."""
        if self.int8_at(layer_pos):
            return False
        return any(c in NVFP4_CODES for c in self._codes(int8_layers=False))

    def check_layers(self, count: int) -> None:
        """``int8_layers`` within the model's ``count`` MoE layers."""
        _check_int8_layers(self.int8_layers, count, "delta_dispatch")

    def max_row_bytes(self, hidden: int) -> int:
        return max(row_bytes(c, hidden) for c in self._codes())

    def min_row_bytes(self, hidden: int) -> int:
        return min(row_bytes(c, hidden) for c in self._codes())

    def fixed_row_bytes(self, hidden: int) -> int:
        """The row size when every row of the mode has the same size, else 0.
        Then a row's byte offset is its index times the size, the bytes per
        FFN rank its row count times the size, and the format depends only on
        whether the row is a first visit (``first_rest_codes``): a mode with an
        early / late / revisit rule mixes sizes."""
        sizes = {row_bytes(c, hidden) for c in self._codes()}
        return sizes.pop() if len(sizes) == 1 else 0

    def layer_row_bytes(self, layer_pos: int, hidden: int) -> int:
        """``fixed_row_bytes`` of MoE layer position ``layer_pos``: with
        ``int8_layers`` the listed layers' rows (h_int8 and d_int8, the same
        size) and the other layers' rows each have one size."""
        if self.int8_at(layer_pos):
            return row_bytes(D_INT8, hidden)
        sizes = {row_bytes(c, hidden) for c in self._codes(int8_layers=False)}
        return sizes.pop() if len(sizes) == 1 else 0

    def first_rest_codes(self) -> tuple[int, int]:
        """(format of a first visit, format of a later visit) of a mode whose
        rows all have the same size (``fixed_row_bytes``)."""
        if self.mode in ("full_bf16", "bf16_state"):
            return H_BF16, H_BF16
        if self.mode in X_CODES:
            return X_CODES[self.mode], X_CODES[self.mode]
        rest = DELTA_CODES.get(self.mode)
        # early / late rows are d_int8: the same format only for delta_int8.
        if (
            rest is None
            or self.revisit
            or ((self.early or self.late) and rest != D_INT8)
        ):
            raise ValueError(f"{self} has rows of more than one size")
        return FIRST_FORMATS[self.first], rest

    def first_rest_codes_at(self, layer_pos: int) -> tuple[int, int]:
        """``first_rest_codes`` at MoE layer position ``layer_pos`` (one row
        size there, ``layer_row_bytes``)."""
        if self.int8_at(layer_pos):
            return (D_INT8, D_INT8) if self.mode in X_CODES else (H_INT8, D_INT8)
        return self.first_rest_codes()


# [theseus p2p_nixl adaptive] Formats a run switches between: the extra
# config's ``levels`` (most accurate first), each a ``delta_dispatch`` and a
# ``combine`` mapping with a ``name``; without ``levels`` the one level of the
# top-level ``delta_dispatch`` / ``combine``. ``switch``: how a rank picks the
# level of each dispatch (format_switch.FormatSwitch).
LEVELS_KEY = "levels"
SWITCH_KEY = "switch"


def _first_level(extra: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """``extra``, or its first level when it lists ``levels``: the settings
    of a single-format reader (``from_extra_config``)."""
    extra = extra or {}
    levels = extra.get(LEVELS_KEY)
    if isinstance(levels, Sequence) and levels and isinstance(levels[0], Mapping):
        return levels[0]
    return extra


# The row format of each combine compression mode, and the modes that can put
# the first ``early`` and last ``late`` MoE layers in int8.
COMBINE_CODES = {"int8": D_INT8, "int4": D_INT4, "nvfp4": D_NVFP4}
COMBINE_INT8_LAYER_MODES = ("int4", "nvfp4")


@dataclass(frozen=True)
class CombineConfig:
    """Combine compression: ``mode`` off / int8 / int4 / nvfp4, ``ef`` error
    feedback; with int4 / nvfp4, ``int8`` on the first ``early`` and last
    ``late`` MoE layers or on the ``int8_layers`` positions; ``nvfp4_pass`` /
    ``hardware_e4m3``: how the FFN side encodes NVFP4 rows."""

    mode: str = "off"
    ef: bool = True
    early: int = 0
    late: int = 0
    int8_layers: tuple[int, ...] = ()
    nvfp4_pass: str = NVFP4_TWO_PASS
    hardware_e4m3: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> CombineConfig:
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise TypeError("combine must be a mapping")
        unknown = set(raw) - {
            "mode",
            "ef",
            "early",
            "late",
            "int8_layers",
            "nvfp4_pass",
            "hardware_e4m3",
        }
        if unknown:
            raise ValueError(f"unknown combine keys: {sorted(unknown)}")
        mode = str(raw.get("mode", "off"))
        if mode not in COMBINE_MODES:
            raise ValueError(f"combine mode {mode!r} not in {COMBINE_MODES}")
        ef = raw.get("ef", True)
        if not isinstance(ef, bool):
            raise ValueError("combine ef must be true or false")
        early, late = int(raw.get("early", 0)), int(raw.get("late", 0))
        if early < 0 or late < 0:
            raise ValueError("combine early and late must be >= 0")
        if (early or late) and mode not in COMBINE_INT8_LAYER_MODES:
            raise ValueError(
                "combine early/late (int8 layers) apply to modes "
                f"{COMBINE_INT8_LAYER_MODES} only"
            )
        int8_layers = _int8_layers(raw.get("int8_layers"), "combine")
        if int8_layers and mode not in COMBINE_INT8_LAYER_MODES:
            raise ValueError(
                f"combine int8_layers apply to modes {COMBINE_INT8_LAYER_MODES} only"
            )
        if int8_layers and (early or late):
            raise ValueError("combine int8_layers replace early/late")
        nvfp4_pass, hardware_e4m3 = _nvfp4_options(raw, "combine")
        return cls(
            mode=mode,
            ef=ef,
            early=early,
            late=late,
            int8_layers=int8_layers,
            nvfp4_pass=nvfp4_pass,
            hardware_e4m3=hardware_e4m3,
        )

    @classmethod
    def from_extra_config(cls, extra: Mapping[str, Any] | None) -> CombineConfig:
        return cls.from_mapping(_first_level(extra).get(COMBINE_KEY))

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> CombineConfig:
        additional_config = getattr(vllm_config, "additional_config", None)
        return cls.from_extra_config(
            connector_extra_config_from_source(additional_config)
        )

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def code(self) -> int:
        """The row format of the compressed partial sums (outside the int8
        layers of ``early`` / ``late``)."""
        if not self.enabled:
            raise ValueError("combine compression is off: no row format")
        return COMBINE_CODES[self.mode]

    def code_at(self, layer_pos: int, num_layers: int) -> int:
        """The row format at the ``layer_pos``-th of ``num_layers`` MoE layers."""
        if (
            layer_pos < self.early
            or layer_pos >= num_layers - self.late
            or layer_pos in self.int8_layers
        ):
            return D_INT8
        return self.code

    def row_bytes_at(self, layer_pos: int, num_layers: int, hidden: int) -> int:
        return row_bytes(self.code_at(layer_pos, num_layers), hidden)

    def max_row_bytes(self, hidden: int) -> int:
        wide = self.early or self.late or self.int8_layers
        codes = {self.code} | ({D_INT8} if wide else set())
        return max(row_bytes(c, hidden) for c in codes)

    def check_layers(self, count: int) -> None:
        """``int8_layers`` within the model's ``count`` MoE layers."""
        _check_int8_layers(self.int8_layers, count, "combine")


# ------------------------------------------------------- torch reference
@dataclass(frozen=True)
class FormatLevel:
    """One format a run can send with: the dispatch and combine settings."""

    name: str
    dispatch: DeltaDispatchConfig
    combine: CombineConfig


def format_levels(extra: Mapping[str, Any] | None) -> list[FormatLevel]:
    """The levels of the extra config (see ``LEVELS_KEY``). Every level of a
    switching run keeps the states (a delta mode or ``bf16_state``), so any
    level can follow any other within a forward."""
    extra = extra or {}
    raw = extra.get(LEVELS_KEY)
    if raw is None:
        cfg = DeltaDispatchConfig.from_extra_config(extra)
        return [FormatLevel(cfg.mode, cfg, CombineConfig.from_extra_config(extra))]
    if EXTRA_CONFIG_KEY in extra or COMBINE_KEY in extra:
        raise ValueError(
            f"give the formats either in {LEVELS_KEY!r} or in "
            f"{EXTRA_CONFIG_KEY!r} / {COMBINE_KEY!r}, not both"
        )
    if not isinstance(raw, Sequence) or not raw:
        raise ValueError(f"{LEVELS_KEY} must be a non-empty list")
    levels = []
    for item in raw:
        unknown = set(item) - {"name", EXTRA_CONFIG_KEY, COMBINE_KEY}
        if unknown:
            raise ValueError(f"unknown {LEVELS_KEY} keys: {sorted(unknown)}")
        cfg = DeltaDispatchConfig.from_mapping(item.get(EXTRA_CONFIG_KEY))
        combine = CombineConfig.from_mapping(item.get(COMBINE_KEY))
        levels.append(FormatLevel(str(item.get("name", cfg.mode)), cfg, combine))
    names = [level.name for level in levels]
    if len(set(names)) != len(names):
        raise ValueError(f"{LEVELS_KEY} names repeat: {names}")
    if len(levels) > 1:
        bad = [lv.name for lv in levels if not lv.dispatch.stateful]
        if bad:
            raise ValueError(
                f"{LEVELS_KEY}: every level of a switching run keeps the states "
                f"(a delta mode or bf16_state), not {bad}"
            )
    return levels


def format_levels_from_vllm_config(vllm_config: Any) -> list[FormatLevel]:
    """``format_levels`` of ``vllm_config``'s settings (the same source on
    every rank)."""
    additional_config = getattr(vllm_config, "additional_config", None)
    return format_levels(connector_extra_config_from_source(additional_config))


def switch_settings_from_vllm_config(vllm_config: Any) -> dict[str, Any] | None:
    """The ``switch`` settings of ``vllm_config`` (None: none)."""
    additional_config = getattr(vllm_config, "additional_config", None)
    raw = connector_extra_config_from_source(additional_config).get(SWITCH_KEY)
    if raw is not None and not isinstance(raw, Mapping):
        raise ValueError(f"{SWITCH_KEY} must be a mapping")
    return None if raw is None else dict(raw)


def _quantize_groups(
    d: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """d fp32 [R, G, QUANT_GROUP_SIZE] -> (q uint8, lo fp16, step fp16)."""
    levels = (1 << bits) - 1
    lo = d.amin(-1, keepdim=True)
    hi = d.amax(-1, keepdim=True)
    step = ((hi - lo).clamp_min(MIN_GROUP_RANGE) / levels).half()
    lo = lo.half()
    stepf = step.float()
    q = torch.where(
        stepf > 0,
        torch.round((d - lo.float()) / stepf.clamp_min(MIN_GROUP_RANGE)),
        torch.zeros_like(d),
    )
    return q.clamp(0, levels).to(torch.uint8), lo, step


def _dequantize_groups(
    q: torch.Tensor, lo: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    return q.float() * step.float() + lo.float()


def _e2m1_codes(y: torch.Tensor) -> torch.Tensor:
    """y fp32 -> uint8 E2M1 codes: the sign in E2M1_SIGN_BIT, below it the
    index of the nearest of E2M1_VALUES to |y| (saturating at E2M1_MAX; a
    magnitude halfway between two values takes the even index)."""
    a = y.abs()
    index = torch.zeros(y.shape, dtype=torch.uint8, device=y.device)
    for i in range(len(E2M1_VALUES) - 1):
        mid = (E2M1_VALUES[i] + E2M1_VALUES[i + 1]) / 2
        index += ((a > mid) | ((a == mid) & (i % 2 == 1))).to(torch.uint8)
    return index | ((y < 0).to(torch.uint8) * E2M1_SIGN_BIT)


def _e2m1_values(codes: torch.Tensor) -> torch.Tensor:
    """uint8 E2M1 codes -> fp32 values."""
    table = torch.tensor(E2M1_VALUES, device=codes.device)
    mag = table[(codes & (E2M1_SIGN_BIT - 1)).long()]
    return torch.where((codes & E2M1_SIGN_BIT) != 0, -mag, mag)


def _nvfp4_rows(d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """d fp32 [R, hidden] -> (uint8 NVFP4 rows [R, row_bytes], deq fp32
    [R, hidden]); the arithmetic of the offline experiment's ``_q_nvfp4``."""
    rows, hidden = d.shape
    gs = (d.abs().amax(-1, keepdim=True) / (E4M3_MAX * E2M1_MAX)).clamp_min(
        NVFP4_MIN_SCALE
    )
    blocks = d.view(rows, hidden // NVFP4_BLOCK, NVFP4_BLOCK)
    bs = (blocks.abs().amax(-1, keepdim=True) / E2M1_MAX / gs.unsqueeze(-1)).to(
        torch.float8_e4m3fn
    )
    scale = bs.float() * gs.unsqueeze(-1)
    codes = torch.where(
        scale > 0,
        _e2m1_codes(blocks / scale.clamp_min(NVFP4_MIN_SCALE)),
        torch.zeros_like(blocks, dtype=torch.uint8),
    )
    deq = (_e2m1_values(codes) * scale).view(rows, hidden)
    codes = codes.view(rows, hidden)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    block_bytes = bs.view(rows, -1).view(torch.uint8)
    return torch.cat([packed, block_bytes, gs.view(torch.uint8)], dim=1), deq


def _nvfp4_dequantized(rows: torch.Tensor, hidden: int) -> torch.Tensor:
    """uint8 NVFP4 rows [R, row_bytes] -> deq fp32 [R, hidden]."""
    n = rows.shape[0]
    blocks = hidden // NVFP4_BLOCK
    data = hidden * CODE_BITS[D_NVFP4] // BITS_PER_BYTE
    packed = rows[:, :data]
    bs = rows[:, data : data + blocks].contiguous().view(torch.float8_e4m3fn)
    gs = rows[:, data + blocks :].contiguous().view(torch.float32)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1)
    scale = (bs.float() * gs).unsqueeze(-1)
    deq = _e2m1_values(codes.view(n, blocks, NVFP4_BLOCK)) * scale
    return deq.view(n, hidden)


def _quantized_rows(code: int, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """d fp32 [R, hidden] -> (uint8 rows [R, row_bytes], deq fp32 [R, hidden])."""
    if code in NVFP4_CODES:
        return _nvfp4_rows(d)
    bits = CODE_BITS[code]
    rows, hidden = d.shape
    groups = hidden // QUANT_GROUP_SIZE
    q, lo, step = _quantize_groups(d.view(rows, groups, QUANT_GROUP_SIZE), bits)
    deq = _dequantize_groups(q, lo, step).view(rows, hidden)
    q = q.view(rows, hidden)
    if bits == 4:
        q = q[:, 0::2] | (q[:, 1::2] << 4)
    elif bits == 3:
        # Every BITS_PER_BYTE values (value j at bit 3 j) fill 3 bytes, low first.
        shifts = bits * torch.arange(BITS_PER_BYTE, device=d.device)
        word = (q.view(rows, -1, BITS_PER_BYTE).long() << shifts).sum(-1, keepdim=True)
        shifts = BITS_PER_BYTE * torch.arange(bits, device=d.device)
        q = ((word >> shifts) & 0xFF).to(torch.uint8).view(rows, -1)
    scales = torch.cat([lo, step], dim=-1).view(rows, groups * 2)
    return torch.cat([q, scales.view(torch.uint8)], dim=1), deq


def _dequantized_rows(code: int, rows: torch.Tensor, hidden: int) -> torch.Tensor:
    """uint8 rows [R, row_bytes] of an int or NVFP4 format -> deq fp32 [R, hidden]."""
    if code in NVFP4_CODES:
        return _nvfp4_dequantized(rows, hidden)
    bits = CODE_BITS[code]
    n = rows.shape[0]
    groups = hidden // QUANT_GROUP_SIZE
    data = hidden * bits // BITS_PER_BYTE
    packed, scales = rows[:, :data], rows[:, data:].contiguous().view(torch.float16)
    if bits == 4:
        q = torch.stack([packed & 0xF, packed >> 4], dim=-1).view(n, hidden)
    elif bits == 3:
        shifts = BITS_PER_BYTE * torch.arange(bits, device=rows.device)
        word = (packed.reshape(n, -1, bits).long() << shifts).sum(-1, keepdim=True)
        shifts = bits * torch.arange(BITS_PER_BYTE, device=rows.device)
        q = ((word >> shifts) & ((1 << bits) - 1)).view(n, hidden)
    else:
        q = packed
    scales = scales.view(n, groups, 2)
    lo, step = scales[..., :1], scales[..., 1:]
    deq = _dequantize_groups(q.view(n, groups, QUANT_GROUP_SIZE), lo, step)
    return deq.view(n, hidden)


def _byte_positions(offsets: torch.Tensor, size: int) -> torch.Tensor:
    return offsets.unsqueeze(1) + torch.arange(size, device=offsets.device)


def encode_rows_reference(
    cfg: DeltaDispatchConfig,
    src: torch.Tensor,
    state: torch.Tensor | None,
    last: torch.Tensor | None,
    layer_pos: int,
    flat: torch.Tensor,
    codes: torch.Tensor,
    offsets: torch.Tensor,
    num_tokens: int,
    rank: int,
    out: torch.Tensor,
    meta: torch.Tensor,
) -> None:
    """Torch reference of the fused Attention kernel for ``len(flat)`` rows:
    row ``i`` is token ``flat[i] % num_tokens`` of ``src`` against state row
    ``flat[i]`` in format ``codes[i]``, written to ``out`` (uint8, flat) at
    ``offsets[i]``; the states (and ``last``) are updated in place. With
    ``codes`` None (a mode whose rows all have one size) the format is the
    first-visit one where ``last[flat] < 0``, else the later-visit one."""
    hidden = src.shape[1]
    tokens = flat % num_tokens
    if codes is None:
        first, rest = cfg.first_rest_codes_at(layer_pos)
        if cfg.stateful and last is not None:
            codes = torch.where(last[flat] < 0, first, rest).to(torch.int32)
        else:
            codes = torch.full_like(flat, rest, dtype=torch.int32)
    for code in range(len(CODE_FORMATS)):
        sel = (codes == code).nonzero().view(-1)
        if not sel.numel():
            continue
        rows_flat, h = flat[sel], src[tokens[sel]]
        if code == H_BF16:
            data = h.to(torch.bfloat16).contiguous().view(torch.uint8)
            if cfg.stateful:
                assert state is not None
                state[rows_flat] = h.to(torch.bfloat16).float()
        elif code in H_CODES:
            # h' itself: the state becomes what was sent.
            data, deq = _quantized_rows(code, h.float())
            if cfg.stateful:
                assert state is not None
                state[rows_flat] = deq
        else:
            base = (
                state[rows_flat]
                if cfg.stateful and state is not None
                else torch.zeros(len(sel), hidden, device=src.device)
            )
            d = h.float() - base
            if code == D_FP32:
                data, deq = d.contiguous().view(torch.uint8), d
            else:
                data, deq = _quantized_rows(code, d)
            if cfg.stateful and state is not None:
                state[rows_flat] = base + deq
        out[_byte_positions(offsets[sel], data.shape[1])] = data
    if cfg.stateful and last is not None:
        last[flat] = layer_pos
    meta.copy_(
        tokens.to(torch.int32)
        | (codes.to(torch.int32) << CODE_SHIFT)
        | (rank << RANK_SHIFT)
    )


def decode_rows_reference(
    cfg: DeltaDispatchConfig,
    data: torch.Tensor,
    meta: torch.Tensor,
    offsets: torch.Tensor | None,
    state_rows: torch.Tensor | None,
    state: torch.Tensor | None,
    h_out: torch.Tensor,
    rows_out: torch.Tensor | None = None,
    max_tokens: int = 0,
    row_size: int = 0,
) -> None:
    """Torch reference of the fused FFN kernel: rebuild every row's value from
    the packed bytes into ``h_out`` (``h'``, or ``x`` when ``cfg.sends_x``) and
    update the states (rows ``state_rows``) in place. With ``state_rows``
    None the state row of a row is read from its word (Attention rank *
    ``max_tokens`` + token) and written to ``rows_out``; with ``offsets``
    None every row is ``row_size`` bytes (offset index * ``row_size``)."""
    hidden = h_out.shape[1]
    if state_rows is None:
        state_rows = (meta >> RANK_SHIFT).long() * max_tokens + (
            meta & TOKEN_MASK
        ).long()
        if rows_out is not None:
            rows_out.copy_(state_rows)
    if offsets is None:
        offsets = torch.arange(meta.shape[0], device=meta.device) * row_size
    codes = (meta >> CODE_SHIFT) & CODE_MASK
    for code in range(len(CODE_FORMATS)):
        sel = (codes == code).nonzero().view(-1)
        if not sel.numel():
            continue
        size = row_bytes(code, hidden)
        rows = data[_byte_positions(offsets[sel], size)]
        if code in H_CODES:
            # h' itself: the new state.
            if code == H_BF16:
                value = rows.contiguous().view(torch.bfloat16).float()
            else:
                value = _dequantized_rows(code, rows, hidden)
            if cfg.stateful:
                assert state is not None
                state[state_rows[sel]] = value
        else:
            if code == D_FP32:
                deq = rows.contiguous().view(torch.float32)
            else:
                deq = _dequantized_rows(code, rows, hidden)
            if cfg.stateful:
                assert state is not None
                value = state[state_rows[sel]] + deq
                state[state_rows[sel]] = value
            else:
                value = deq
        h_out[sel] = value.to(h_out.dtype)


def encode_combine_reference(
    code: int,
    partial: torch.Tensor,
    rows: torch.Tensor,
    err: torch.Tensor | None,
    out: torch.Tensor,
    deq: torch.Tensor,
) -> None:
    """FFN side: quantize ``partial`` (``[n, hidden]``) plus, with error
    feedback, ``err`` at ``rows`` into ``out`` (uint8 flat, ``n`` rows of
    ``row_bytes(code)`` back to back); ``deq`` (fp32 ``[n, hidden]``) gets
    what the Attention side will rebuild and ``err`` the new residual."""
    n, hidden = partial.shape
    if not n:
        return
    v = partial.float()
    if err is not None:
        v = v + err[rows]
    packed, d = _quantized_rows(code, v)
    out[: packed.numel()].copy_(packed.view(-1))
    deq.copy_(d)
    if err is not None:
        err[rows] = v - d


def decode_combine_reference(code: int, data: torch.Tensor, out: torch.Tensor) -> None:
    """Attention side: ``out`` (fp32 ``[n, hidden]``) from the ``n`` packed rows
    of ``data`` (uint8 flat)."""
    n, hidden = out.shape
    if not n:
        return
    size = row_bytes(code, hidden)
    out.copy_(_dequantized_rows(code, data[: n * size].view(n, size), hidden))


def encode_combine(
    code: int,
    *args: Any,
    nvfp4_pass: str = NVFP4_TWO_PASS,
    hardware_e4m3: bool = False,
) -> None:
    """``encode_combine_reference``, fused on CUDA (``nvfp4_pass`` /
    ``hardware_e4m3``: the kernels' choice, the same bytes)."""
    if args[0].is_cuda:
        from afd_plugin import delta_dispatch_triton

        delta_dispatch_triton.encode_combine(
            code, *args, nvfp4_pass=nvfp4_pass, hardware_e4m3=hardware_e4m3
        )
    else:
        encode_combine_reference(code, *args)


def decode_combine(code: int, *args: Any, hardware_e4m3: bool = False) -> None:
    """``decode_combine_reference``, fused on CUDA."""
    if args[0].is_cuda:
        from afd_plugin import delta_dispatch_triton

        delta_dispatch_triton.decode_combine(code, *args, hardware_e4m3=hardware_e4m3)
    else:
        decode_combine_reference(code, *args)


def encode_rows(cfg: DeltaDispatchConfig, *args: Any) -> None:
    if args[0].is_cuda:
        # Lazy import: Triton is only needed (and installed) with CUDA.
        from afd_plugin import delta_dispatch_triton

        delta_dispatch_triton.encode_rows(
            cfg, *args, nvfp4_pass=cfg.nvfp4_pass, hardware_e4m3=cfg.hardware_e4m3
        )
        return
    encode_rows_reference(cfg, *args)


def gather_routing(
    perm: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    ids_out: torch.Tensor,
    weights_out: torch.Tensor,
) -> None:
    """``ids_out[r] = ids[perm[r]]`` and ``weights_out[r] = weights[perm[r]]``
    for every ``r < len(perm)``, bit for bit: the routing columns of a
    dispatch in its order. On CUDA one kernel for both (the outputs may be
    pinned host memory), else ``index_select``."""
    if perm.is_cuda:
        from afd_plugin import delta_dispatch_triton

        delta_dispatch_triton.gather_routing(perm, ids, weights, ids_out, weights_out)
        return
    rows = perm.shape[0]
    torch.index_select(ids, 0, perm, out=ids_out[:rows])
    torch.index_select(weights, 0, perm, out=weights_out[:rows])


def decode_rows(
    cfg: DeltaDispatchConfig, *args: Any, nvfp4: bool | None = None, **kwargs: Any
) -> None:
    """``decode_rows_reference``, fused on CUDA (``nvfp4``: whether rows of
    the launch can be NVFP4, default ``cfg.uses_nvfp4``)."""
    if args[0].is_cuda:
        from afd_plugin import delta_dispatch_triton

        delta_dispatch_triton.decode_rows(
            cfg, *args, nvfp4=nvfp4, hardware_e4m3=cfg.hardware_e4m3, **kwargs
        )
        return
    decode_rows_reference(cfg, *args, **kwargs)


# ------------------------------------------------------------------ states
class _LayerOrder:
    """MoE layer index -> position in the forward (0 = first MoE layer)."""

    def __init__(self, moe_layers: Sequence[int]) -> None:
        order = sorted(int(i) for i in moe_layers)
        if not order:
            raise ValueError("delta dispatch needs the MoE layer indices")
        self.pos = {idx: p for p, idx in enumerate(order)}
        self.count = len(order)

    def position(self, layer_idx: int) -> int:
        try:
            return self.pos[int(layer_idx)]
        except KeyError:
            raise RuntimeError(f"layer {layer_idx} is not a known MoE layer") from None


@dataclass
class PackedDispatch:
    """Attention side: one stage's dispatch of one MoE layer, between
    ``prepare`` (formats, sizes) and ``encode`` (the bytes)."""

    stage: int
    layer_pos: int
    num_tokens: int
    # Per padded dispatch entry: the state row (FFN rank * num_tokens +
    # token), the format code and the byte offset in the packed block.
    # A mode whose rows all have one size (``row_size``) leaves the codes to
    # the encode kernel (None) and its entries past the sent ones unmasked.
    flat: torch.Tensor
    codes: torch.Tensor | None
    offsets: torch.Tensor
    # Bytes per FFN rank, copied to host memory without waiting (readable
    # once the stream has passed ``prepare``); None with one row size (the
    # host knows them from the plan's row counts, ``ffn_bytes``).
    totals: torch.Tensor | None
    row_size: int = 0
    # [theseus p2p_nixl adaptive] Index of the level the rows are sent with.
    level: int = 0


class AttentionDeltaState:
    """Attention side (one rank): per stage, the copy of every FFN rank's
    states and the MoE layer position of each token's last visit to it."""

    def __init__(
        self,
        cfg: DeltaDispatchConfig,
        moe_layers: Sequence[int],
        routed_scale: float,
        num_ffn: int,
        max_tokens: int,
        hidden: int,
        combine: CombineConfig | None = None,
        levels: Sequence[FormatLevel] | None = None,
    ) -> None:
        if max_tokens > TOKEN_MASK + 1:
            raise ValueError(f"delta dispatch words hold tokens < {TOKEN_MASK + 1}")
        self.cfg, self.layers, self.scale = cfg, _LayerOrder(moe_layers), routed_scale
        self.num_ffn, self.max_tokens, self.hidden = num_ffn, max_tokens, hidden
        self.combine = combine or CombineConfig()
        # [theseus p2p_nixl adaptive] The formats a dispatch can use (level 0:
        # cfg / combine) and, per level, the row size of each MoE layer.
        self.levels = (
            list(levels) if levels else [FormatLevel(cfg.mode, cfg, self.combine)]
        )
        # stage -> fp32 [num_ffn * max_tokens, hidden]: rebuilt partial sums.
        self._back: dict[int, torch.Tensor] = {}
        # stage -> fp32 [num_ffn * max_tokens, hidden], int32 [num_ffn * max_tokens]
        self._state: dict[int, torch.Tensor] = {}
        self._last: dict[int, torch.Tensor] = {}
        self._totals: dict[int, torch.Tensor] = {}
        self._table: torch.Tensor | None = None
        for level in self.levels:
            level.dispatch.check_layers(self.layers.count)
            level.combine.check_layers(self.layers.count)
            check_hardware_e4m3(level.dispatch, level.combine)
        # Per level and MoE layer position, one row size for every row of the
        # layer (0: sizes differ): the offsets are index * size (``_offsets``,
        # made once per size) and the codes are chosen in the encode kernel.
        self._fixed_levels = [
            [lv.dispatch.layer_row_bytes(p, hidden) for p in range(self.layers.count)]
            for lv in self.levels
        ]
        self._fixed = self._fixed_levels[0]
        self._offsets: dict[int, torch.Tensor] = {}

    def _stage(
        self, stage: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        if stage not in self._last:
            rows = self.num_ffn * self.max_tokens
            if self.cfg.stateful:
                self._state[stage] = torch.zeros(
                    rows, self.hidden, dtype=torch.float32, device=device
                )
            self._last[stage] = torch.full(
                (rows,), -1, dtype=torch.int32, device=device
            )
            self._totals[stage] = torch.zeros(
                self.num_ffn,
                dtype=torch.int64,
                pin_memory=device.type == "cuda",
            )
            self._table = row_bytes_table(self.hidden, device)
        return self._state.get(stage), self._last[stage], self._totals[stage]

    def prepare(
        self,
        layer_idx: int,
        stage: int,
        order: torch.Tensor,
        num_tokens: int,
        level: int = 0,
    ) -> PackedDispatch:
        """Formats, byte offsets and per-FFN byte totals of the dispatch whose
        destination-major entries are ``order`` (``P2pAll2AllEngine.begin_plan``:
        FFN rank * num_tokens + token, padded with larger values). Device work
        only; the totals reach host memory once the stream gets here."""
        if num_tokens > self.max_tokens:
            raise RuntimeError(
                f"{num_tokens} tokens exceed the delta states of {self.max_tokens}"
            )
        pos = self.layers.position(layer_idx)
        _, last, totals = self._stage(stage, order.device)
        if pos == 0:
            # A new forward: every token starts with a first visit.
            last.fill_(-1)
        fixed = self._fixed_levels[level][pos]
        if fixed:
            # One row size: no per-row work here. The sent entries come first
            # in ``order`` and only those are encoded and read back.
            offsets = self._offsets.get(fixed)
            if offsets is None or offsets.device != order.device:
                offsets = (
                    torch.arange(
                        self.num_ffn * self.max_tokens,
                        dtype=torch.int64,
                        device=order.device,
                    )
                    * fixed
                )
                self._offsets[fixed] = offsets
            return PackedDispatch(
                stage,
                pos,
                num_tokens,
                order,
                None,
                offsets[: order.shape[0]],
                None,
                fixed,
                level,
            )
        valid = order < self.num_ffn * num_tokens
        flat = torch.where(valid, order, 0)
        cfg = self.levels[level].dispatch
        codes = cfg.row_codes(pos, self.layers.count, last[flat])
        assert self._table is not None
        nbytes = self._table[codes.long()] * valid
        offsets = torch.cumsum(nbytes, 0) - nbytes
        per_ffn = torch.zeros(self.num_ffn, dtype=torch.int64, device=order.device)
        per_ffn.index_add_(0, flat // max(num_tokens, 1), nbytes)
        totals.copy_(per_ffn, non_blocking=True)
        return PackedDispatch(
            stage, pos, num_tokens, flat, codes, offsets, totals, 0, level
        )

    def encode(
        self,
        packed: PackedDispatch,
        src: torch.Tensor,
        num_send: int,
        out: torch.Tensor,
        meta: torch.Tensor,
        rank: int,
    ) -> None:
        """Write the first ``num_send`` rows (``src``: ``h'``, or ``x`` when
        ``cfg.sends_x``) into ``out`` (uint8, flat) and their words into
        ``meta`` (int32; ``rank`` is this Attention rank), updating this
        side's states."""
        if not 0 <= rank < MAX_ATTENTION_RANKS:
            raise ValueError(
                f"delta dispatch words hold Attention ranks < {MAX_ATTENTION_RANKS}"
            )
        if not num_send:
            return
        state, last, _ = self._stage(packed.stage, src.device)
        encode_rows(
            self.levels[packed.level].dispatch,
            src,
            state,
            last,
            packed.layer_pos,
            packed.flat[:num_send],
            None if packed.codes is None else packed.codes[:num_send],
            packed.offsets[:num_send],
            packed.num_tokens,
            rank,
            out,
            meta[:num_send],
        )

    def level_bytes(self, layer_idx: int, num_rows: int) -> list[int]:
        """[theseus p2p_nixl adaptive] Bytes of ``num_rows`` dispatch rows of
        MoE layer ``layer_idx`` at each level (a level whose rows differ in
        size counts its largest row)."""
        pos = self.layers.position(layer_idx)
        return [
            num_rows * (fixed[pos] or lv.dispatch.max_row_bytes(self.hidden))
            for lv, fixed in zip(self.levels, self._fixed_levels, strict=True)
        ]

    def ffn_bytes(
        self, packed: PackedDispatch, send_counts: Sequence[int]
    ) -> list[int]:
        """Bytes of this dispatch per FFN rank (``send_counts``: its rows per
        FFN rank from the plan)."""
        if packed.totals is None:
            return [int(c) * packed.row_size for c in send_counts]
        return [int(b) for b in packed.totals.tolist()]

    def combine_row_bytes(self, layer_pos: int, level: int = 0) -> int:
        """Bytes of a compressed combine row at MoE layer position ``layer_pos``
        (0 when the level returns plain rows)."""
        combine = self.levels[level].combine
        if not combine.enabled:
            return 0
        return combine.row_bytes_at(layer_pos, self.layers.count, self.hidden)

    def combine_format(
        self, layer_pos: int, level: int = 0
    ) -> tuple[int, int | None, bool]:
        """(row bytes, row format code, ``hardware_e4m3``) of the partial sums
        returned at MoE layer position ``layer_pos`` with ``level``; (0, None,
        False) when they come back plain."""
        combine = self.levels[level].combine
        if not combine.enabled:
            return 0, None, False
        code = combine.code_at(layer_pos, self.layers.count)
        return row_bytes(code, self.hidden), code, combine.hardware_e4m3

    def combine_formats(self) -> list[tuple[int, int | None, bool]]:
        """Every ``combine_format`` of the levels and MoE layer positions."""
        formats = {
            self.combine_format(pos, level)
            for level in range(len(self.levels))
            for pos in range(self.layers.count)
        }
        return sorted(formats, key=lambda f: (f[0], -1 if f[1] is None else f[1], f[2]))

    def state_rows(self, stage: int) -> torch.Tensor | None:
        """The states ``after_combine`` adds the stage's partial sums to (None
        without states)."""
        return self._state.get(stage) if self.cfg.stateful else None

    def decode_combine(
        self,
        stage: int,
        data: torch.Tensor,
        num_rows: int,
        layer_pos: int,
        level: int = 0,
    ) -> torch.Tensor:
        """The returned partial sums (fp32 ``[num_rows, hidden]``, dispatch
        order) of MoE layer position ``layer_pos`` rebuilt from the compressed
        rows in ``data`` (uint8 flat)."""
        back = self._back.get(stage)
        if back is None:
            back = torch.empty(
                self.num_ffn * self.max_tokens,
                self.hidden,
                dtype=torch.float32,
                device=data.device,
            )
            self._back[stage] = back
        combine = self.levels[level].combine
        code = combine.code_at(layer_pos, self.layers.count)
        decode_combine(code, data, back[:num_rows], hardware_e4m3=combine.hardware_e4m3)
        return back[:num_rows]

    def after_combine(
        self, packed: PackedDispatch, num_send: int, partials: torch.Tensor
    ) -> None:
        """Add each FFN rank's returned partial sums (``[num_send, hidden]``,
        dispatch order, before summing) to that rank's states."""
        if self.cfg.stateful and num_send:
            state = self._state[packed.stage]
            state.index_add_(
                0, packed.flat[:num_send], partials[:num_send].float(), alpha=self.scale
            )


class FFNDeltaState:
    """FFN side (one rank): per stage, the states of the tokens of every
    Attention rank (row Attention rank * max_tokens + token)."""

    def __init__(
        self,
        cfg: DeltaDispatchConfig,
        moe_layers: Sequence[int],
        routed_scale: float,
        hidden: int,
        num_attn: int,
        max_tokens: int,
        combine: CombineConfig | None = None,
        levels: Sequence[FormatLevel] | None = None,
    ) -> None:
        self.cfg, self.layers, self.scale = cfg, _LayerOrder(moe_layers), routed_scale
        self.hidden, self.num_attn, self.max_tokens = int(hidden), num_attn, max_tokens
        self.combine = combine or CombineConfig()
        # [theseus p2p_nixl adaptive] The formats the rows can come in (see
        # AttentionDeltaState) and, per stage, the level of the rows being
        # processed: the combine of a layer goes back in its dispatch's level.
        self.levels = (
            list(levels) if levels else [FormatLevel(cfg.mode, cfg, self.combine)]
        )
        if len({lv.dispatch.sends_x for lv in self.levels}) > 1:
            raise ValueError(f"{LEVELS_KEY}: every level sends h' or every level x")
        self._level: dict[int, int] = {}
        # Combine compression, per stage: the residuals of error feedback
        # (fp32 [num_attn * max_tokens, hidden], by state row), the compressed
        # rows of the last layer (uint8 flat) and their count, and the values
        # the Attention side rebuilds from them.
        self._err: dict[int, torch.Tensor] = {}
        self._cbytes: dict[int, torch.Tensor] = {}
        self._crows: dict[int, int] = {}
        self._deq: dict[int, torch.Tensor] = {}
        # stage -> MoE layer position of the rows being processed.
        self._pos: dict[int, int] = {}
        self._state: dict[int, torch.Tensor] = {}
        self._rows: dict[int, torch.Tensor] = {}
        # stage -> words of the received rows (handed over by the connector)
        # and [theseus p2p_nixl adaptive] the level they were sent with.
        self._meta: dict[int, torch.Tensor] = {}
        self._recv_level: dict[int, int] = {}
        # stage -> h' in the model dtype, and the buffer handed to the experts.
        self._h: dict[int, torch.Tensor] = {}
        self._x: dict[int, torch.Tensor] = {}
        self._table: torch.Tensor | None = None
        for level in self.levels:
            level.dispatch.check_layers(self.layers.count)
            level.combine.check_layers(self.layers.count)
            check_hardware_e4m3(level.dispatch, level.combine)
        # Per level and MoE layer position, one row size for every row of the
        # layer (0: sizes differ): the decode kernel finds each row at index *
        # size. It always reads each row's state row from its word and writes
        # it here (int32, per stage).
        self._fixed_levels = [
            [
                lv.dispatch.layer_row_bytes(p, self.hidden)
                for p in range(self.layers.count)
            ]
            for lv in self.levels
        ]
        self._fixed = self._fixed_levels[0]
        self._combine_capacity = max(
            (
                lv.combine.max_row_bytes(self.hidden)
                for lv in self.levels
                if lv.combine.enabled
            ),
            default=0,
        )
        self._row_ids: dict[int, torch.Tensor] = {}

    def _buffer(
        self,
        store: dict[int, torch.Tensor],
        stage: int,
        rows: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        buf = store.get(stage)
        if buf is None or buf.shape[0] < rows or buf.dtype != dtype:
            # Zeros at first: the launch rows past the received ones stay finite.
            buf = torch.zeros((rows, self.hidden), dtype=dtype, device=device)
            store[stage] = buf
        return buf

    def receive(self, stage: int, meta: torch.Tensor, level: int | None = None) -> None:
        """The words (int32, one per received row) of the stage's next rows
        and the level they were sent with (default: ``decode``'s)."""
        self._meta[stage] = meta
        if level is not None:
            self._recv_level[stage] = level

    def decode(
        self,
        layer_idx: int,
        stage: int,
        data: torch.Tensor,
        norm_into: Callable[[torch.Tensor, torch.Tensor], object],
        out_rows: int,
        dtype: torch.dtype,
        level: int | None = None,
    ) -> torch.Tensor:
        """Rebuild the received rows (``data`` uint8 flat bytes, the words from
        ``receive``) and return the experts' input with ``out_rows`` >= rows
        (the experts kernel's row count; rows past the received ones hold
        finite values of earlier layers, masked by the launch's expert ids
        like the plain path's fixed-size buffers). ``norm_into(out, h)``
        writes ``Norm(h)`` into ``out``. ``level``: the level the rows were
        sent with (from the sender's notification; default: the one given to
        ``receive``, else 0)."""
        stored = self._recv_level.pop(stage, 0)
        level = stored if level is None else level
        pos = self.layers.position(layer_idx)
        self._pos[stage] = pos
        self._level[stage] = level
        cfg = self.levels[level].dispatch
        if pos == 0 and stage in self._err:
            # A new forward: no residual is carried over from the last one.
            self._err[stage].zero_()
        # The previous layer's compressed rows are stale from here on.
        self._crows.pop(stage, None)
        meta = self._meta.pop(stage, None)
        if meta is None:
            raise RuntimeError(
                f"stage {stage}: no received rows before layer {layer_idx}"
            )
        n = int(meta.shape[0])
        device = data.device
        x = self._buffer(self._x, stage, out_rows, device, dtype)
        if not n:
            self._rows[stage] = meta.new_empty(0, dtype=torch.int64)
            return x[:out_rows]
        offsets = None
        fixed = self._fixed_levels[level][pos]
        if not fixed:
            if self._table is None:
                self._table = row_bytes_table(self.hidden, device)
            nbytes = self._table[((meta >> CODE_SHIFT) & CODE_MASK).long()]
            offsets = torch.cumsum(nbytes, 0) - nbytes
        ids = self._row_ids.get(stage)
        if ids is None or ids.device != device:
            ids = torch.empty(
                self.num_attn * self.max_tokens, dtype=torch.int32, device=device
            )
            self._row_ids[stage] = ids
        rows = ids[:n]
        self._rows[stage] = rows
        kw = {
            "rows_out": rows,
            "max_tokens": self.max_tokens,
            "row_size": fixed,
            "nvfp4": cfg.layer_uses_nvfp4(pos),
        }
        state = None
        if cfg.stateful:
            state = self._state.get(stage)
            if state is None:
                state = torch.zeros(
                    self.num_attn * self.max_tokens,
                    self.hidden,
                    dtype=torch.float32,
                    device=device,
                )
                self._state[stage] = state
        if cfg.sends_x:
            decode_rows(cfg, data, meta, offsets, None, state, x[:n], **kw)
            return x[:out_rows]
        h = self._buffer(self._h, stage, n, device, dtype)[:n]
        decode_rows(cfg, data, meta, offsets, None, state, h, **kw)
        norm_into(x[:n], h)
        return x[:out_rows]

    def after_experts(self, stage: int, output: torch.Tensor) -> None:
        """Take the partial sums returned for this layer (its first rows):
        compress them (combine compression of the rows' level) and add what
        the Attention side will get to the states. A level without combine
        compression leaves the error feedback residuals for the next
        compressed layer."""
        rows = self._rows[stage]
        n = int(rows.shape[0])
        returned = output[:n]
        level = self.levels[self._level.get(stage, 0)]
        combine = level.combine
        if combine.enabled:
            device = output.device
            capacity = self.num_attn * self.max_tokens
            data = self._cbytes.get(stage)
            if data is None:
                data = torch.empty(
                    capacity * self._combine_capacity,
                    dtype=torch.uint8,
                    device=device,
                )
                self._cbytes[stage] = data
            err = None
            if combine.ef:
                err = self._err.get(stage)
                if err is None:
                    err = torch.zeros(
                        capacity, self.hidden, dtype=torch.float32, device=device
                    )
                    self._err[stage] = err
            deq = self._buffer(self._deq, stage, capacity, device, torch.float32)[:n]
            code = combine.code_at(self._pos[stage], self.layers.count)
            encode_combine(
                code,
                returned,
                rows,
                err,
                data,
                deq,
                nvfp4_pass=combine.nvfp4_pass,
                hardware_e4m3=combine.hardware_e4m3,
            )
            self._crows[stage] = n
            returned = deq
        if level.dispatch.stateful and n:
            self._state[stage].index_add_(0, rows, returned.float(), alpha=self.scale)

    def combine_row_bytes(self, stage: int) -> int:
        """Bytes of a compressed combine row of the stage's last layer (0 when
        its level returns plain rows)."""
        combine = self.levels[self._level.get(stage, 0)].combine
        if not combine.enabled:
            return 0
        return combine.row_bytes_at(self._pos[stage], self.layers.count, self.hidden)

    def level_of(self, stage: int) -> int:
        """[theseus p2p_nixl adaptive] Level of the stage's last layer."""
        return self._level.get(stage, 0)

    def combine_bytes(self, stage: int, num_rows: int) -> torch.Tensor:
        """The compressed partial sums of the stage's last layer (uint8 flat,
        ``num_rows`` rows back to back) for the connector to send."""
        if self._crows.get(stage) != num_rows:
            raise RuntimeError(
                f"stage {stage}: {self._crows.get(stage)} compressed rows, the "
                f"connector sends {num_rows}"
            )
        return self._cbytes[stage][: num_rows * self.combine_row_bytes(stage)]


__all__ = [
    "COMBINE_KEY",
    "COMBINE_MODES",
    "CODE_FORMATS",
    "CODE_MASK",
    "CODE_SHIFT",
    "D_FP32",
    "D_INT3",
    "D_INT4",
    "D_INT8",
    "D_NVFP4",
    "EXTRA_CONFIG_KEY",
    "H_BF16",
    "H_CODES",
    "H_INT4",
    "H_INT8",
    "H_NVFP4",
    "MODES",
    "NVFP4_CODES",
    "NVFP4_ONE_PASS",
    "NVFP4_PASSES",
    "NVFP4_TWO_PASS",
    "QUANT_GROUP_SIZE",
    "RANK_SHIFT",
    "AttentionDeltaState",
    "CombineConfig",
    "DeltaDispatchConfig",
    "FFNDeltaState",
    "PackedDispatch",
    "check_hardware_e4m3",
    "decode_combine_reference",
    "decode_rows_reference",
    "encode_combine_reference",
    "encode_rows_reference",
    "gather_routing",
    "row_bytes",
]

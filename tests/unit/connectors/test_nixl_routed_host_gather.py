# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""NIXL routed connector, AFD_NIXL_HOST_GATHER: shares joined in a host block
give the bytes the one-by-one copies give, for any number of peers and any
share sizes; few or large shares and a block still in use keep the direct
copies."""

from __future__ import annotations

import random

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("nixl")

import torch  # noqa: E402

from afd_plugin.connectors.gpu import nixl_routed  # noqa: E402
from afd_plugin.connectors.gpu.nixl_routed import (  # noqa: E402
    NixlRoutedAFDConnector,
    _HostStaging,
)

ROWS = 64  # rows of one peer's share
SENTINEL = 0x5A


def _connector() -> NixlRoutedAFDConnector:
    return object.__new__(NixlRoutedAFDConnector)


def _shares(peers: int, width: int | None, dtype: torch.dtype) -> list[torch.Tensor]:
    """One region cut in ``peers`` shares: rows of ``width`` entries, or
    (``width`` None) flat bytes."""
    gen = torch.Generator().manual_seed(peers * 131 + (width or 0))
    region = torch.randint(1, 100, (peers * ROWS, width or 8), generator=gen).to(dtype)
    shares = [region[p * ROWS :][:ROWS] for p in range(peers)]
    return [s.view(-1) for s in shares] if width is None else shares


def _block(staging: _HostStaging) -> torch.Tensor:
    return staging.block.view(-1).view(torch.uint8)


@pytest.mark.parametrize("peers", [1, 2, 3, 8, 16])
@pytest.mark.parametrize(
    ("width", "dtype"),
    [(6, torch.int32), (6, torch.float32), (1, torch.int32), (None, torch.uint8)],
)
def test_joined_shares_equal_the_direct_copies(peers, width, dtype):
    connector = _connector()
    shares = _shares(peers, width, dtype)
    staging = NixlRoutedAFDConnector._host_staging(shares[0], peers, pin=False)
    assert (staging is None) == (peers <= nixl_routed._HOST_GATHER_JOIN_COPIES)
    rng = random.Random(peers * 7 + (width or 0))
    for trial in range(40):
        limit = shares[0].shape[0]
        sizes = [rng.choice([0, 0, 1, rng.randint(0, limit)]) for _ in range(peers)]
        if trial == 0:
            sizes = [0] * peers
        want = [s[:n] for s, n in zip(shares, sizes, strict=True) if n]
        total = sum(sizes)
        outs = []
        for use in (None, staging):
            out = torch.full(
                (peers * limit, *shares[0].shape[1:]), SENTINEL, dtype=dtype
            )
            connector._gather_shares(shares, sizes, out, use)
            if total:
                assert torch.equal(out[:total], torch.cat(want))
            assert bool((out[total:] == SENTINEL).all())
            outs.append(out)
        assert torch.equal(outs[0], outs[1])


def test_small_shares_take_the_host_block_and_large_ones_do_not(monkeypatch):
    connector = _connector()
    peers = 8
    shares = _shares(peers, 6, torch.int32)  # 24 bytes a row
    staging = NixlRoutedAFDConnector._host_staging(shares[0], peers, pin=False)
    assert staging is not None and staging.unit == 24
    # Never more entries than the shares can hold.
    assert staging.block.shape[0] == peers * ROWS
    out = torch.empty((peers * ROWS, 6), dtype=torch.int32)

    _block(staging).fill_(SENTINEL)
    connector._gather_shares(shares, [5] * peers, out, staging)
    joined = torch.cat([s[:5] for s in shares])
    assert torch.equal(staging.block[: 5 * peers], joined)

    # A join stands for three copy calls: of eight shares five calls are
    # saved, and 24-byte rows of five each (960 bytes) are over a limit of
    # 100 bytes per call saved, so the block stays as it is and the result is
    # the same.
    monkeypatch.setattr(nixl_routed, "_HOST_GATHER_BYTES_PER_COPY", 100)
    _block(staging).fill_(SENTINEL)
    connector._gather_shares(shares, [5] * peers, out, staging)
    assert bool((_block(staging) == SENTINEL).all())
    assert torch.equal(out[: 5 * peers], joined)
    # One row each: 192 bytes for five calls saved, under the limit.
    connector._gather_shares(shares, [1] * peers, out, staging)
    assert torch.equal(staging.block[:peers], torch.cat([s[:1] for s in shares]))
    # Three live shares or fewer are never joined, however small.
    monkeypatch.setattr(nixl_routed, "_HOST_GATHER_BYTES_PER_COPY", 64 * 1024)
    _block(staging).fill_(SENTINEL)
    connector._gather_shares(shares, [1, 1, 1] + [0] * (peers - 3), out, staging)
    assert bool((_block(staging) == SENTINEL).all())
    assert torch.equal(out[:3], torch.cat([s[:1] for s in shares[:3]]))
    connector._gather_shares(shares, [1, 1, 1, 1] + [0] * (peers - 4), out, staging)
    assert torch.equal(staging.block[:4], torch.cat([s[:1] for s in shares[:4]]))


def test_one_live_share_is_copied_directly():
    connector = _connector()
    shares = _shares(4, 6, torch.int32)
    staging = NixlRoutedAFDConnector._host_staging(shares[0], 4, pin=False)
    assert staging is not None
    _block(staging).fill_(SENTINEL)
    out = torch.empty((4 * ROWS, 6), dtype=torch.int32)
    connector._gather_shares(shares, [0, 0, 9, 0], out, staging)
    assert torch.equal(out[:9], shares[2][:9])
    assert bool((_block(staging) == SENTINEL).all())


def test_a_block_whose_copy_has_not_run_is_left_alone():
    class Pending:
        def query(self) -> bool:
            return False

    connector = _connector()
    shares = _shares(4, 6, torch.int32)
    staging = NixlRoutedAFDConnector._host_staging(shares[0], 4, pin=False)
    assert staging is not None and staging.free()
    staging.copied = Pending()  # type: ignore[assignment]
    assert not staging.free()
    _block(staging).fill_(SENTINEL)
    out = torch.empty((4 * ROWS, 6), dtype=torch.int32)
    connector._gather_shares(shares, [3, 4, 5, 6], out, staging)
    assert bool((_block(staging) == SENTINEL).all())
    want = torch.cat([s[:n] for s, n in zip(shares, [3, 4, 5, 6], strict=True)])
    assert torch.equal(out[:18], want)


def test_host_block_size():
    wide = torch.empty((ROWS, 4096), dtype=torch.uint8)
    staging = NixlRoutedAFDConnector._host_staging(wide, 8, pin=False)
    # 64 KiB per call saved, five calls beyond the join's three: 80 rows of
    # 4096 bytes.
    assert staging is not None and staging.block.shape == (80, 4096)
    for peers in (1, 2, 3):
        assert NixlRoutedAFDConnector._host_staging(wide, peers, pin=False) is None
    flat = torch.empty(ROWS * 1156, dtype=torch.uint8)
    staging = NixlRoutedAFDConnector._host_staging(flat, 4, pin=False)
    assert staging is not None and staging.unit == 1
    assert staging.block.shape == (65536,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("peers", [4, 8, 16])
def test_joined_shares_on_cuda(peers):
    """Pinned shares and block, the copies on a CUDA stream: the same bytes
    as the direct copies over repeated use of one block, whose copy event
    frees it again."""
    connector = _connector()
    device = torch.device("cuda")
    kinds = [
        (6, torch.int32),
        (6, torch.float32),
        (1, torch.int32),
        (None, torch.uint8),
    ]
    for width, dtype in kinds:
        shares = [s.pin_memory() for s in _shares(peers, width, dtype)]
        staging = NixlRoutedAFDConnector._host_staging(shares[0], peers, pin=True)
        assert staging is not None and staging.block.is_pinned()
        rng = random.Random(peers + (width or 0))
        limit = shares[0].shape[0]
        for _ in range(50):
            sizes = [rng.randint(0, min(limit, 40)) for _ in range(peers)]
            total = sum(sizes)
            out = torch.zeros(
                (peers * limit, *shares[0].shape[1:]), dtype=dtype, device=device
            )
            connector._gather_shares(shares, sizes, out, staging)
            parts = [s[:n] for s, n in zip(shares, sizes, strict=True) if n]
            if parts:
                assert torch.equal(out[:total].cpu(), torch.cat(parts))
        # The copies out of the block were recorded: it was used.
        assert staging.copied is not None
        torch.cuda.synchronize()
        assert staging.free()

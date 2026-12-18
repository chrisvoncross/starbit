"""Refit between successive cuts, a frozen center, and the clock index on the whole cached reach.

Cache only, nothing installed. ``_digits`` is ``clock.channels`` over an array and is checked
against it on every value of the smaller sets and on a sample of the clocks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.clock import PRICE, SERIES, WIDTH, channels
from orion.models.cosmo.hound.scale import _unique
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _legal

HERE_OUT = Path(__file__).resolve().parent / "schritt28.txt"
LOOK = 5
LAST = 199
LIMIT = 32 * 64**2
STEP = 0.015625
BELOW = STEP * (1 - 1e-6)
PAIRS = ((190, 195), (195, 199))
REFIT = ("depth_ts_ns", "depth_bid")
CLOCK_CUTS = (5, 195, 199)
PRICE_CUTS = (30, 195, 199)


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join

    lines = ["step 28 refit and overflow"]
    lines.append("")
    lines.append("refit: values seen by both cuts, how many get another float32 4-tuple")
    lines.append("series\tfirst\tsecond\tcenter1\tW1\tcenter2\tW2\tshared\tdiffer\tfine_only\tindex_differs")
    lines.append("frozen: first center and W on every value of the second cut")
    frozen_lines = ["series\tfirst\tsecond\tband\tlegal\tmerges32\tindex\tmax_chan\tsecond_fit_gap_fine\tsecond_fit_index\tverdict"]
    for first, second in PAIRS:
        blocks = {end: (_join(end - LOOK, end, REFIT), _join(0, end - LOOK, REFIT)) for end in (first, second)}
        for key in REFIT:
            fit1, past1 = blocks[first][0][key], blocks[first][1][key]
            fit2, past2 = blocks[second][0][key], blocks[second][1][key]
            c1, w1 = _place(key, fit1)
            c2, w2 = _place(key, fit2)
            shared = _unique(np.concatenate([past1, fit1]))
            a = _digits(shared, c1, w1).astype(np.float32)
            b = _digits(shared, c2, w2).astype(np.float32)
            differ = np.any(a != b, axis=1)
            fine_only = differ & np.all(a[:, 1:] == b[:, 1:], axis=1)
            lines.append(
                f"{key}\t{first}\t{second}\t{c1:.17g}\t{w1:.6g}\t{c2:.17g}\t{w2:.6g}\t{shared.size}\t{int(differ.sum())}\t"
                f"{int(fine_only.sum())}\t{int((differ & ~fine_only).sum())}"
            )
            frozen_lines.append(_frozen(key, first, second, c1, w1, fit2, past2))
    lines.extend(frozen_lines)
    lines.append("")
    whole = _join(0, LAST, SERIES + PRICE)
    lines.append(f"overflow: whole cached reach, minutes 0..{LAST - 1}, limit {LIMIT}")
    lines.append("series\tcenter_cut\tband\tindex\tmax_abs_index\tmax_chan\tspan_hours\tunder_limit")
    over = 0
    for key in SERIES + PRICE:
        cuts = CLOCK_CUTS if key in SERIES else PRICE_CUTS
        band = _unique(whole[key]) if key in whole else np.empty(0)
        for end in cuts:
            fit = _join(end - LOOK, end, (key,)).get(key, np.empty(0))
            placed = _place(key, fit)
            if band.size == 0 or placed is None:
                lines.append(f"{key}\t{end}\t{band.size}\tno center on this cut\t\t\t\t")
                continue
            center, width = placed
            index = _index(band, center, width)
            chan = _digits(band, center, width)
            peak = int(np.max(np.abs(index)))
            hold = peak < LIMIT
            over += int(not hold)
            span = (band.max() - band.min()) / 3.6e12 if key in SERIES else float("nan")
            lines.append(
                f"{key}\t{end}\t{band.size}\t{int(index.min())}..{int(index.max())}\t{peak}\t{float(np.max(np.abs(chan))):.4g}\t"
                f"{span:.4g}\t{int(hold)}"
            )
    lines.append(f"overflow rows: {over}")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _place(key: str, fit: np.ndarray) -> tuple[float, float] | None:
    basis = _unique(fit)
    if basis.size < 2:
        return None
    center = float(np.median(basis))
    if key in SERIES:
        return center, float(WIDTH)
    gaps = np.diff(basis)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return None
    return center, 256.0 * float(gaps.min())


def _index(raw: np.ndarray, center: float, width: float) -> np.ndarray:
    offset = raw - center
    index = np.floor_divide(offset + width / 2, width).astype(np.int64)
    folded = offset - index * width
    index = index + (folded >= width / 2).astype(np.int64) - (folded < -width / 2).astype(np.int64)
    return index


def _digits(raw: np.ndarray, center: float, width: float) -> np.ndarray:
    offset = raw - center
    index = np.floor_divide(offset + width / 2, width).astype(np.int64)
    folded = offset - index * width
    high = folded >= width / 2
    index[high] += 1
    folded[high] -= width
    low = folded < -width / 2
    index[low] -= 1
    folded[low] += width
    q = index.copy()
    mids = []
    for _ in range(2):
        mids.append((np.mod(q, 64) - 32) / 16.0)
        q = np.floor_divide(q, 64)
    out = np.stack([folded / (width / 4), mids[0], mids[1], q / 16.0], axis=1)
    pick = raw if raw.size <= 30_000 else raw[np.linspace(0, raw.size - 1, 30_000).astype(np.int64)]
    want = np.array([channels(float(x), center, width) for x in pick])
    got = out if raw.size <= 30_000 else out[np.linspace(0, raw.size - 1, 30_000).astype(np.int64)]
    assert np.array_equal(want, got), "vector digits differ from clock.channels"
    return out


def _back(chan: np.ndarray, center: float, width: float) -> np.ndarray:
    mid0 = np.rint(chan[:, 1].astype(np.float64) * 16).astype(np.int64) + 32
    mid1 = np.rint(chan[:, 2].astype(np.float64) * 16).astype(np.int64) + 32
    top = np.rint(chan[:, 3].astype(np.float64) * 16).astype(np.int64)
    index = top * 64**2 + mid1 * 64 + mid0
    return center + index.astype(np.float64) * width + chan[:, 0].astype(np.float64) * (width / 4)


def _frozen(key: str, first: int, second: int, center: float, width: float, fit2: np.ndarray, past2: np.ndarray) -> str:
    band = _unique(np.concatenate([past2, fit2]))
    chan = _digits(band, center, width)
    stored = chan.astype(np.float32)
    back = _back(stored, center, width)
    legal = int(_legal(band, back).sum())
    merges = int(np.sum(np.all(np.diff(stored, axis=0) == 0, axis=1)))
    index = _index(band, center, width)
    peak = int(np.max(np.abs(index)))
    max_chan = float(np.max(np.abs(stored)))
    fit_u = _unique(fit2)
    gaps = np.diff(fit_u)
    gaps = gaps[gaps > 0]
    gap = float(gaps.min()) if key not in SERIES else 1_000_000.0
    gap_fine = gap / (width / 4)
    fit_index = _index(fit_u, center, width)
    ok = legal == band.size and merges == 0 and peak < LIMIT and max_chan <= 2.0 and gap_fine >= BELOW
    return (
        f"{key}\t{first}\t{second}\t{band.size}\t{legal}/{band.size}\t{merges}\t{int(index.min())}..{int(index.max())}\t"
        f"{max_chan:.4g}\t{gap_fine:.6g}\t{int(fit_index.min())}..{int(fit_index.max())}\t{'pass' if ok else 'fail'}"
    )


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

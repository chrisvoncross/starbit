"""Base-64 digits for the series that are still one number. Cache only, nothing installed.

W is 256 times the smallest positive gap of the distinct fit values, the layout is
``clock.channels``. Four cuts carry the bar, every cut end 5..199 is the scan.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from orion.models.cosmo.hound.clock import channels
from orion.models.cosmo.hound.scale import _unique
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _legal

HERE_OUT = Path(__file__).resolve().parent / "schritt26.txt"
GRADED = ("ticker_hold_vol", "deal_size", "funding", "ticker_funding_rate", "ticker_high_24")
MEASURED = ("deal_o",)
CUTS = (30, 100, 195, 199)
LAST = 199
LOOK = 5
LIMIT = 32 * 64**2
STEP = 0.015625
BELOW = STEP * (1 - 1e-6)


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join

    keys = GRADED + MEASURED
    minutes = [_join(m, m + 1, keys) for m in range(LAST)]
    lines = ["step 26 digits for one-number series, W = 256 * min fit gap"]
    lines.append("series\tcut\tfit_n\tband_n\tgap\tW\tcenter\tindex\tmax_chan\tmerges32\tlegal\terr_max\terr_per_gap\tband_gap_fine\tverdict")
    verdict: dict[str, bool] = {key: True for key in keys}
    small_steps: dict[str, float] = {}
    for end in CUTS:
        fit = _join(end - LOOK, end, keys)
        past = _join(0, end - LOOK, keys)
        for key in keys:
            same = _cut(minutes, key, end)
            assert np.array_equal(same[0], fit.get(key, np.empty(0))), (key, end)
            row = _row(fit.get(key, np.empty(0)), past.get(key, np.empty(0)))
            lines.append(_line(key, end, row))
            verdict[key] &= row["ok"]
            if row.get("band_gap_fine", 1.0) < BELOW:
                small_steps[key] = min(small_steps.get(key, 1.0), row["band_gap_fine"])
    lines.append("")
    lines.append("scan every cut end 5..199: cuts, flips (fit without gap), overflow, merges, not legal, band_gap_fine < 0.015625")
    for key in keys:
        line, smallest = _scan(minutes, key)
        lines.append(line)
        if smallest < BELOW:
            small_steps[key + " scan"] = smallest
    lines.append("")
    lines.append("key gap on a fine grid at the smallest band step, net seed 0, bias ones, token depth (step 20 setup)")
    for key, step in sorted(small_steps.items()):
        lines.append(f"{key}\tstep {step:.6g}\tmin rel {_grid_rel(step):.4g}")
    lines.append(f"reference step {STEP}\tdense min rel {_grid_rel(STEP):.4g}\tstep-20 lattice min rel {_grid_rel(STEP, lattice=True):.4g}")
    lines.append("")
    for key in GRADED:
        lines.append(f"{key}\t{'pass' if verdict[key] else 'fail'}")
    for key in MEASURED:
        lines.append(f"{key}\tmeasured only, would be {'pass' if verdict[key] else 'fail'}")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _cut(minutes, key: str, end: int) -> tuple[np.ndarray, np.ndarray]:
    def cat(lo: int, hi: int) -> np.ndarray:
        parts = [minutes[m][key] for m in range(max(lo, 0), hi) if key in minutes[m]]
        return np.concatenate(parts) if parts else np.empty(0)

    return cat(end - LOOK, end), cat(0, end - LOOK)


def _row(fit: np.ndarray, past: np.ndarray) -> dict:
    whole = np.concatenate([past, fit]) if past.size else fit
    fit_u = _unique(fit)
    band = _unique(whole)
    gaps = np.diff(fit_u)
    gaps = gaps[gaps > 0]
    row = {"fit_n": fit_u.size, "band_n": band.size}
    if gaps.size == 0:
        row.update(ok=False, flip=True)
        return row
    gap = float(gaps.min())
    width = 256.0 * gap
    center = float(np.median(fit_u))
    raw = np.array([channels(float(x), center, width) for x in band], dtype=np.float64)
    stored = raw.astype(np.float32)
    index = _index(stored)
    back = center + index.astype(np.float64) * width + stored[:, 0].astype(np.float64) * (width / 4)
    err = np.abs(back - band)
    legal = int(_legal(band, back).sum())
    merges = int(np.sum(np.all(np.diff(stored, axis=0) == 0, axis=1))) if band.size > 1 else 0
    band_gaps = np.diff(band)
    band_gaps = band_gaps[band_gaps > 0]
    band_gap = float(band_gaps.min()) if band_gaps.size else gap
    true_index = _index(raw)
    max_chan = float(np.max(np.abs(stored)))
    peak_index = int(np.max(np.abs(true_index)))
    ok = legal == band.size and merges == 0 and peak_index < LIMIT and max_chan <= 2.0
    row.update(
        ok=ok,
        flip=False,
        gap=gap,
        width=width,
        center=center,
        index=(int(true_index.min()), int(true_index.max())),
        peak_index=peak_index,
        max_chan=max_chan,
        merges=merges,
        legal=legal,
        err_max=float(err.max()),
        err_per_gap=float(err.max() / band_gap),
        band_gap_fine=band_gap / (width / 4),
    )
    return row


def _index(chan: np.ndarray) -> np.ndarray:
    mid0 = np.rint(chan[:, 1].astype(np.float64) * 16).astype(np.int64) + 32
    mid1 = np.rint(chan[:, 2].astype(np.float64) * 16).astype(np.int64) + 32
    top = np.rint(chan[:, 3].astype(np.float64) * 16).astype(np.int64)
    return top * 64**2 + mid1 * 64 + mid0


def _line(key: str, end: int, row: dict) -> str:
    if row["flip"]:
        return f"{key}\t{end}\t{row['fit_n']}\t{row['band_n']}\tno positive fit gap, one number (flip)\t\t\t\t\t\t\t\t\t\tfail"
    return (
        f"{key}\t{end}\t{row['fit_n']}\t{row['band_n']}\t{row['gap']:.6g}\t{row['width']:.6g}\t{row['center']:.10g}\t"
        f"{row['index'][0]}..{row['index'][1]}\t{row['max_chan']:.4g}\t{row['merges']}\t{row['legal']}/{row['band_n']}\t"
        f"{row['err_max']:.3g}\t{row['err_per_gap']:.3g}\t{row['band_gap_fine']:.6g}\t{'pass' if row['ok'] else 'fail'}"
    )


def _scan(minutes, key: str) -> str:
    cuts = flips = over = merged = illegal = small = 0
    worst_index = 0
    smallest = 1.0
    first_flip = None
    for end in range(LOOK, LAST + 1):
        fit, past = _cut(minutes, key, end)
        if fit.size == 0 and past.size == 0:
            continue
        cuts += 1
        row = _row(fit, past)
        if row["flip"]:
            flips += 1
            first_flip = end if first_flip is None else first_flip
            continue
        over += int(row["peak_index"] >= LIMIT)
        merged += int(row["merges"] > 0)
        illegal += int(row["legal"] < row["band_n"])
        small += int(row["band_gap_fine"] < BELOW)
        worst_index = max(worst_index, row["peak_index"])
        smallest = min(smallest, row["band_gap_fine"])
    return (
        f"{key}\tcuts {cuts}\tflips {flips} (first end {first_flip})\toverflow {over}\tmerges {merged}\tnot legal {illegal}\t"
        f"small step {small}\tmax |index| {worst_index}\tsmallest band step in fine {smallest:.6g}",
        smallest,
    )


def _grid_rel(step: float, lattice: bool = False) -> float:
    from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _net, _token
    from orion.models.cosmo.scripts.scale.runs.digits.schritt20 import _min_rel

    net, _wide = _net()
    layer = net.decoder.layers[0]
    weight = net.look.weight.detach()
    ones = torch.ones(net.width)
    if lattice:
        grid = np.arange(-2.0, 2.0, step, dtype=np.float64)
        grid = grid[grid + step < 2.0]
    else:
        grid = np.linspace(-2.0, 2.0 - step, 4097, endpoint=False)
    return _min_rel(net, layer, weight, ones, _token("depth"), grid, step)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

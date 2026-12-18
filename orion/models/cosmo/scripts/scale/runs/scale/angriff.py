"""Attack on the installed scale. Two cases the step 6 score does not reach.

1. ``look.patches`` fits on the last 5 minutes and maps every older print on
   the tape with that fit. Step 6 only maps the next minute. Here every older
   minute on the tape is mapped with the fit and checked for collisions.
2. Step 6 skips a series that is flat in the fit before the holdout check.
   Here a flat fit whose holdout minute moves is checked too.

Collision: two raw values more than 1e-8 apart land on the same 8-decimal
gaze value. Same test as ``scale._legal`` and ``schritt6._distinct``.
Cache only, minute bins. Neither scale.py nor look.py changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.scale import parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff.txt"
CACHE = Path("/tmp/starbit-skala-2")
LOOK = 5
STRIDE = 5


def main() -> None:
    bins = _load()
    lines = [f"cache {CACHE} minutes {len(bins)}"]
    lines.extend(_older(bins))
    lines.extend(_flat_hold(bins))
    lines.extend(_piles(bins))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _load() -> list[dict[str, np.ndarray]]:
    paths = sorted(CACHE.glob("m[0-9][0-9][0-9][0-9].npz"))
    bins = []
    for path in paths:
        with np.load(path) as data:
            bins.append({key: np.asarray(data[key], dtype=np.float64) for key in data.files})
    return bins


def _join(bins, lo: int, hi: int) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for minute in range(max(lo, 0), hi):
        for key, values in bins[minute].items():
            parts.setdefault(key, []).append(values)
    return {key: np.concatenate(values) for key, values in parts.items()}


def _gaze(raw: np.ndarray, params) -> np.ndarray:
    kind, center, scale, divisor = params
    if scale == 0.0 or divisor == 0.0:
        return np.arcsinh(raw)
    if kind == "affine":
        return ((raw - center) / scale) / divisor
    if kind == "div":
        return (raw / scale) / divisor
    if kind == "asinh_z":
        return np.arcsinh((raw - center) / scale) / divisor
    if kind == "asinh2":
        return np.arcsinh(np.arcsinh((raw - center) / scale)) / divisor
    if kind == "log1p":
        return np.sign(raw) * np.log1p(np.abs(raw))
    return np.arcsinh(raw) / divisor


def _collide(raw: np.ndarray, gaze: np.ndarray):
    """Distinct raw count, colliding raw count, and the widest colliding raw pair."""
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = gaze[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    raws = raws[keep]
    gots = np.round(gots[keep], 8)
    if len(raws) <= 1:
        return len(raws), 0, None
    _uniq, inverse, counts = np.unique(gots, return_inverse=True, return_counts=True)
    bad = counts[inverse] > 1
    if not bad.any():
        return len(raws), 0, None
    widest = None
    for group in np.flatnonzero(counts > 1):
        members = raws[inverse == group]
        gap = float(members.max() - members.min())
        if widest is None or gap > widest[0]:
            widest = (gap, float(members.min()), float(members.max()), float(_uniq[group]))
    return len(raws), int(bad.sum()), widest


def _older(bins) -> list[str]:
    out = ["", "case 1: older prints mapped with the 5-minute fit"]
    windows = 0
    hit_windows = 0
    rows: dict[str, list] = {}
    for end in range(LOOK + STRIDE, len(bins) + 1, STRIDE):
        windows += 1
        fit = _join(bins, end - LOOK, end)
        old = _join(bins, 0, end - LOOK)
        hit = False
        for key, recent in fit.items():
            past = old.get(key)
            if past is None or past.size == 0:
                continue
            params = parameters(recent)
            raw = np.concatenate([past, recent])
            distinct, lost, widest = _collide(raw, _gaze(raw, params))
            if lost:
                hit = True
                rows.setdefault(key, []).append((end, distinct, lost, widest, params))
        hit_windows += hit
    out.append(f"windows {windows} with_collision {hit_windows}")
    for key in sorted(rows, key=lambda name: -max(row[2] for row in rows[name])):
        got = rows[key]
        end, distinct, lost, widest, params = max(got, key=lambda row: row[2])
        kind, center, scale, divisor = params
        out.append(
            f"{key}: windows {len(got)}; worst t={end} lost {lost}/{distinct} distinct; "
            f"widest pair {widest[1]!r}..{widest[2]!r} gap {widest[0]:.6g} -> {widest[3]!r}; "
            f"fit {kind} center {center:.10g} scale {scale:.6g} divisor {divisor:.6g}"
        )
    return out


def _flat_hold(bins) -> list[str]:
    out = ["", "case 2: flat in the fit, moving in the holdout minute"]
    held = 0
    kept = 0
    notes = []
    for end in range(STRIDE, len(bins) + 1, STRIDE):
        fit = _join(bins, end - LOOK, end - 1)
        hold = _join(bins, end - 1, end)
        for key, raw in fit.items():
            params = parameters(raw)
            if params[0] not in ("asinh", "log1p") or params[1:] != (0.0, 1.0, 1.0):
                continue
            if raw.size and np.ptp(raw) > 1e-8:
                continue
            raw_hold = hold.get(key)
            if raw_hold is None:
                continue
            both = np.concatenate([raw, raw_hold])
            distinct, lost, widest = _collide(both, _gaze(both, params))
            if distinct < 2:
                continue
            held += 1
            if lost:
                notes.append(
                    f"t={end} {key} lost {lost}/{distinct} widest {widest[1]!r}..{widest[2]!r} "
                    f"gap {widest[0]:.6g} -> {widest[3]!r}"
                )
            else:
                kept += 1
    out.append(f"flat fits with a moving holdout {held} kept {kept}")
    out.extend(notes[:20])
    return out


def _piles(bins) -> list[str]:
    """MAD over prints against MAD over distinct values, for every moving MAD fit."""
    out = ["", "case 3: repeated prints own the MAD (print MAD / distinct-value MAD < 0.01)"]
    fits = 0
    rows = []
    for end in range(LOOK, len(bins) + 1, STRIDE):
        fit = _join(bins, end - LOOK, end)
        for key, raw in fit.items():
            params = parameters(raw)
            if params[0] not in ("affine", "asinh_z", "asinh2", "div"):
                continue
            mad = float(np.median(np.abs(raw - np.median(raw))))
            if mad == 0.0:
                continue
            uniq = np.unique(raw)
            if uniq.size < 3:
                continue
            fits += 1
            mad_u = float(np.median(np.abs(uniq - np.median(uniq))))
            ratio = mad / mad_u if mad_u else 1.0
            if ratio < 0.01:
                vals, counts = np.unique(raw, return_counts=True)
                top = int(np.sort(counts)[-2:].sum())
                rows.append((ratio, end, key, raw.size, uniq.size, top, mad, mad_u, params[0]))
    out.append(f"moving MAD fits {fits} owned by repeats {len(rows)}")
    for ratio, end, key, n, n_u, top, mad, mad_u, kind in sorted(rows)[:20]:
        out.append(
            f"t={end} {key} {kind} prints {n} distinct {n_u} top two values hold {top} "
            f"mad {mad:.6g} distinct mad {mad_u:.6g} ratio {ratio:.3g}"
        )
    return out


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

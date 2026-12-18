"""Span scale versus the float32 bound. Cache from step 6.

The installed picker does not use this. Eight forms divided by MAD.
This run asks whether a linear scale with the fit peak fixed can separate
what those forms only separate by becoming huge.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.scale import (
    MOVING,
    _better,
    _body,
    _brittle,
    _fitted,
    _kind,
    _legal,
    _peak,
    _project,
    _unique,
    apply,
    parameters,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt10.txt"
CACHE = Path("/tmp/starbit-skala-2")
LOOK = 5
STRIDE = 5
BOUND = float(2**23)


def main() -> None:
    _selfcheck()
    n = _minutes()
    lines = [f"cache minutes {n} span scale against the float32 bound"]
    lines.extend(_bounds())
    lines.extend(_score(n))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _minutes() -> int:
    names = sorted(CACHE.glob("m*.npz"))
    if not names:
        raise SystemExit(f"no cache in {CACHE}")
    return len(names)


def _read(minute: int) -> dict[str, np.ndarray]:
    path = CACHE / f"m{minute:04d}.npz"
    if path.stat().st_size == 0:
        return {}
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def _join(lo: int, hi: int) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for minute in range(max(lo, 0), hi):
        for key, values in _read(minute).items():
            parts.setdefault(key, []).append(values)
    return {key: values[0] if len(values) == 1 else np.concatenate(values) for key, values in parts.items()}


def _apart(got: np.ndarray) -> bool:
    if len(got) <= 1:
        return True
    _rounded, round_counts = np.unique(np.round(got, 8), return_counts=True)
    if not np.all(round_counts == 1):
        return False
    _stored, stored_counts = np.unique(got.astype(np.float32), return_counts=True)
    return bool(np.all(stored_counts == 1))


def _keep(raw: np.ndarray, gaze: np.ndarray) -> np.ndarray:
    order = np.argsort(raw, kind="mergesort")
    keep = np.concatenate([[True], np.diff(raw[order]) > 1e-8])
    return gaze[order][keep]


def _strain(raw: np.ndarray, center: float) -> float:
    """Largest |x-center| / gap. Above 2^23 no affine scale separates in float32."""

    values = _unique(raw)
    if values.size < 2:
        return 0.0
    gaps = np.diff(values)
    gaps = np.maximum(gaps, 1e-30)
    edge = np.maximum(np.abs(values[:-1] - center), np.abs(values[1:] - center))
    return float(np.max(edge / gaps))


def _span(raw: np.ndarray) -> tuple[str, float, float, float] | None:
    basis = _unique(raw)
    if basis.size < 2:
        return None
    center = float(np.median(basis))
    half = float(np.max(np.abs(basis - center)))
    if half == 0.0:
        return None
    return "affine", center, half / 2.0, 1.0


def _pick(raw: np.ndarray, unit: str, past: np.ndarray | None):
    block = raw if past is None or np.asarray(past).size == 0 else np.concatenate([np.asarray(past, dtype=np.float64), raw])
    whole = _unique(block)
    best = None
    for order, form in enumerate(MOVING):
        if _brittle(raw, form, unit):
            continue
        got = _fitted(raw, form, unit)
        if got is None or not _legal(raw, got[0], got[5]):
            continue
        if not _apart(_keep(raw, got[0])):
            continue
        if not _apart(_keep(whole, _project(whole, got[1], got[2], got[3], got[4]))):
            continue
        row = {"form": form, "peak": _peak(got[0]), "body": _body(raw, got[0]), "order": order, "params": got[1:5]}
        if best is None or _better(row, best):
            best = row
    spanned = _span(raw)
    if spanned is not None:
        gaze = _project(raw, *spanned)
        if _apart(_keep(raw, gaze)) and _apart(_keep(whole, _project(whole, *spanned))):
            row = {"form": "span", "peak": _peak(gaze), "body": _body(raw, gaze), "order": len(MOVING), "params": spanned}
            if best is None or _better(row, best):
                best = row
    if best is None:
        return "none", 0.0, None
    return best["form"], best["peak"], best["params"]


def _bounds() -> list[str]:
    notes = ["bound |x-center| / gap  versus  2^23"]
    checks = (
        ("deal_trade_id", 135, 139),
        ("deal_trade_id", 150, 154),
        ("deal_trade_id", 175, 179),
        ("depth_version", 194, 199),
        ("deal_ts_ns", 175, 180),
    )
    for key, lo, hi in checks:
        fit = _join(lo, hi)[key]
        past = _join(0, lo).get(key)
        block = fit if past is None else np.concatenate([past, fit])
        center = float(np.median(_unique(fit)))
        strain = _strain(block, center)
        form, peak, params = _pick(fit, _kind(fit), past)
        prefix_peak = None
        if params is not None:
            prefix_peak = _peak(_project(_unique(block), *params))
        notes.append(
            f"{key} [{lo},{hi}) strain {strain:.6g} over {strain > BOUND} "
            f"form {form} fit_peak {peak:.4g} prefix_peak {prefix_peak}"
        )
    return notes


def _score(n: int) -> list[str]:
    windows = 0
    collisions = 0
    legal_fail = 0
    peak_fail = 0
    held = 0
    kept = 0
    notes = []
    loudest_prefix = 0.0
    for end in range(STRIDE, n + 1, STRIDE):
        if end < LOOK:
            continue
        fit = _join(end - LOOK, end - 1)
        past = _join(0, end - LOOK)
        hold = _join(end - 1, end)
        windows += 1
        mad_peaks = []
        for key, raw in fit.items():
            kind = _kind(raw)
            if kind == "flat":
                continue
            earlier = past.get(key)
            form, peak, params = _pick(raw, kind, earlier)
            if params is None:
                legal_fail += 1
                notes.append(f"t={end} {key} no form")
                continue
            block = raw if earlier is None else np.concatenate([earlier, raw])
            whole = _unique(block)
            projected = _project(whole, *params)
            if not _apart(_keep(whole, projected)):
                collisions += 1
                notes.append(f"t={end} {key} float32 collision {form}")
            loudest_prefix = max(loudest_prefix, _peak(projected))
            if kind == "mad":
                mad_peaks.append(peak)
            raw_hold = hold.get(key)
            if raw_hold is None or _unique(raw_hold).size <= 1:
                continue
            held += 1
            if _apart(_keep(raw_hold, _project(raw_hold, *params))):
                kept += 1
            else:
                notes.append(f"t={end} {key} holdout float32 collision {form}")
        if mad_peaks and min(mad_peaks) / max(mad_peaks) < 0.1:
            peak_fail += 1
            notes.append(f"t={end} peak {min(mad_peaks) / max(mad_peaks):.4g} loud {max(mad_peaks):.4g}")
        print(f"t={end} collisions {collisions} held {kept}/{held} peak_fail {peak_fail}", flush=True)
    rate = kept / held if held else 0.0
    passed = collisions == 0 and legal_fail == 0 and peak_fail == 0 and rate >= 0.99
    return [
        f"windows {windows} collisions {collisions} legal_fail {legal_fail} peak_fail {peak_fail}",
        f"holdout {kept}/{held} rate {rate:.4g} loudest_prefix {loudest_prefix:.4g}",
        "pass" if passed else "fail",
        *notes[:40],
    ]


def _selfcheck() -> None:
    if apply(10.0, parameters(np.array([10.0]))) == apply(20.0, parameters(np.array([20.0]))):
        raise SystemExit("selfcheck: 10 and 20 collapsed")
    raw = np.arange(0, 1001, dtype=np.float64)
    params = _span(raw)
    gaze = _project(raw, *params)
    if not _apart(gaze) or _peak(gaze) > 2.01:
        raise SystemExit("selfcheck: span missed a short run of integers")
    far = np.array([0.0, float(2**24), float(2**24 + 1)], dtype=np.float64)
    if _strain(far, 0.0) <= BOUND:
        raise SystemExit("selfcheck: bound missed a pair float32 cannot separate")
    print("selfcheck ok", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

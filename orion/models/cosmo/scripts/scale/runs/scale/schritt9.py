"""Float32 separation as an extra legal cut. Cache from step 6.

The installed picker does not use this cut. The run showed it breaks the peak bar.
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
OUT = HERE / "schritt9.txt"
CACHE = Path("/tmp/starbit-skala-2")
LOOK = 5
STRIDE = 5


def main() -> None:
    _selfcheck()
    n = _minutes()
    lines = [f"cache minutes {n} float32 must keep distinct values apart"]
    lines.extend(_known())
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
    for minute in range(lo, hi):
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


def _pick(raw: np.ndarray, unit: str, past: np.ndarray | None = None):
    """Step-9 picker. The installed rule does not use this cut."""

    whole = None
    if past is not None and np.asarray(past).size:
        whole = _unique(np.concatenate([np.asarray(past, dtype=np.float64), raw]))
    best = None
    for order, form in enumerate(MOVING):
        if _brittle(raw, form, unit):
            continue
        got = _fitted(raw, form, unit)
        if got is None or not _legal(raw, got[0], got[5]):
            continue
        order_f = np.argsort(raw, kind="mergesort")
        keep_f = np.concatenate([[True], np.diff(raw[order_f]) > 1e-8])
        if not _apart(got[0][order_f][keep_f]):
            continue
        if whole is not None:
            projected = _project(whole, got[1], got[2], got[3], got[4])
            order_w = np.argsort(whole, kind="mergesort")
            keep = np.concatenate([[True], np.diff(whole[order_w]) > 1e-8])
            if not _apart(projected[order_w][keep]):
                continue
        row = {"form": form, "peak": _peak(got[0]), "body": _body(raw, got[0]), "order": order}
        if best is None or _better(row, best):
            best = row
    if best is None:
        return "none", 0.0, 0.0
    return best["form"], best["peak"], best["body"]


def _stored_pair(whole: np.ndarray) -> np.ndarray | None:
    band = whole[(whole >= 1.79682155760e18) & (whole < 1.79682155761e18)]
    if band.size < 2:
        return None
    ordered = np.sort(band)
    gaps = np.diff(ordered)
    index = int(np.argmin(gaps))
    return ordered[index : index + 2]


def _known() -> list[str]:
    notes = []
    fit = _join(175, 180)
    past = _join(0, 175)
    for key in ("deal_ts_ns", "deal_cts_ns"):
        raw = fit[key]
        earlier = past.get(key)
        kind = _kind(raw)
        form, peak, _body = _pick(raw, kind, earlier)
        got = None if form == "none" else _fitted(raw, form, kind)
        if got is None:
            notes.append(f"attack5 {key} no form")
            continue
        whole = _unique(np.concatenate([earlier, raw]))
        pair = _stored_pair(whole)
        if pair is None:
            notes.append(f"attack5 {key} pair missing {form}")
            continue
        gaze = _project(pair, got[1], got[2], got[3], got[4])
        same = bool(np.float32(gaze[0]) == np.float32(gaze[1]))
        notes.append(
            f"attack5 {key} {form} peak {peak:.4g} scale {got[3]:.6g} "
            f"gaze {float(gaze[0]):.12g} {float(gaze[1]):.12g} float32 {'same' if same else 'apart'}"
        )
    raw = _join(194, 199)["depth_version"]
    earlier = _join(0, 194).get("depth_version")
    kind = _kind(raw)
    form, peak, _body = _pick(raw, kind, earlier)
    got = None if form == "none" else _fitted(raw, form, kind)
    if got is None:
        notes.append("depth_version t=199 no form")
    else:
        whole = _unique(np.concatenate([earlier, raw]) if earlier is not None else raw)
        gaze = _project(whole, got[1], got[2], got[3], got[4])
        order = np.argsort(whole, kind="mergesort")
        kept = np.concatenate([[True], np.diff(whole[order]) > 1e-8])
        apart = _apart(gaze[order][kept])
        notes.append(
            f"depth_version t=199 {form} peak {peak:.4g} distinct {int(kept.sum())} float32 {'apart' if apart else 'merged'}"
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
            form, peak, _body = _pick(raw, kind, earlier)
            got = None if form == "none" else _fitted(raw, form, kind)
            if got is None:
                legal_fail += 1
                notes.append(f"t={end} {key} no form")
                continue
            if kind == "mad":
                mad_peaks.append(peak)
            block = raw if earlier is None else np.concatenate([earlier, raw])
            whole = _unique(block)
            projected = _project(whole, got[1], got[2], got[3], got[4])
            order = np.argsort(whole, kind="mergesort")
            keep = np.concatenate([[True], np.diff(whole[order]) > 1e-8])
            if not _apart(projected[order][keep]):
                collisions += 1
                notes.append(f"t={end} {key} float32 collision {form} peak {peak:.4g}")
            raw_hold = hold.get(key)
            if raw_hold is None or _unique(raw_hold).size <= 1:
                continue
            hold_gaze = _project(raw_hold, got[1], got[2], got[3], got[4])
            held += 1
            order_h = np.argsort(raw_hold, kind="mergesort")
            keep_h = np.concatenate([[True], np.diff(raw_hold[order_h]) > 1e-8])
            if _apart(hold_gaze[order_h][keep_h]):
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
        f"holdout {kept}/{held} rate {rate:.4g}",
        "pass" if passed else "fail",
        *notes[:40],
    ]


def _selfcheck() -> None:
    lone_10 = parameters(np.array([10.0]))
    lone_20 = parameters(np.array([20.0]))
    if apply(10.0, lone_10) == apply(20.0, lone_20):
        raise SystemExit("selfcheck: 10 and 20 collapsed")
    print("selfcheck ok", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

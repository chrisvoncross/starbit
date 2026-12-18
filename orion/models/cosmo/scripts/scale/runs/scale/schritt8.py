"""Distinct-value scale, and no form that merges the tape already seen.

Cache from step 6. The gaze code already calls this rule.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.scale import _fitted, _kind, _pick, _project, _separated, _unique, apply, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt8.txt"
CACHE = Path("/tmp/starbit-skala-2")
PAIR = (1796821557603000000.0, 1796821557604000000.0)
LOOK = 5
STRIDE = 5


def main() -> None:
    _selfcheck()
    n = _minutes()
    lines = [f"cache minutes {n} distinct values, past must stay separated"]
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


def _score(n: int) -> list[str]:
    windows = 0
    collisions = 0
    pair_hits = 0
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
            if not _separated(whole, projected):
                collisions += 1
                notes.append(f"t={end} {key} collision {form}")
            if key in ("deal_ts_ns", "deal_cts_ns") and end == 180:
                gaze = _project(np.array(PAIR), got[1], got[2], got[3], got[4])
                if round(float(gaze[0]), 8) == round(float(gaze[1]), 8):
                    pair_hits += 1
                    notes.append(f"t={end} {key} pair merged {form} gap {abs(float(gaze[0] - gaze[1])):.4g}")
                else:
                    notes.append(
                        f"t={end} {key} pair apart {form} gap {abs(float(gaze[0] - gaze[1])):.4g} scale {got[3]:.6g}"
                    )
            raw_hold = hold.get(key)
            if raw_hold is None or raw_hold.size < 2:
                continue
            hold_gaze = _project(raw_hold, got[1], got[2], got[3], got[4])
            distinct = _separated(raw_hold, hold_gaze)
            if _unique(raw_hold).size <= 1:
                continue
            held += 1
            if distinct:
                kept += 1
            else:
                notes.append(f"t={end} {key} holdout collision")
        if mad_peaks and min(mad_peaks) / max(mad_peaks) < 0.1:
            peak_fail += 1
            notes.append(f"t={end} peak {min(mad_peaks) / max(mad_peaks):.4g}")
        print(f"t={end} collisions {collisions} held {kept}/{held}", flush=True)
    rate = kept / held if held else 0.0
    passed = collisions == 0 and pair_hits == 0 and legal_fail == 0 and peak_fail == 0 and rate >= 0.99
    return [
        f"windows {windows} collisions {collisions} pair {pair_hits} legal_fail {legal_fail} peak_fail {peak_fail}",
        f"holdout {kept}/{held} rate {rate:.4g}",
        "pass" if passed else "fail",
        *notes[:40],
    ]


def _selfcheck() -> None:
    lone_10 = apply(10.0, parameters(np.array([10.0])))
    lone_20 = apply(20.0, parameters(np.array([20.0])))
    if lone_10 == lone_20:
        raise SystemExit("selfcheck: 10 and 20 collapsed")
    sweep = np.concatenate([np.full(40, 0.0), np.full(40, 1e-3), np.array([-100.0, 100.0])])
    form, _peak, _body = _pick(sweep, "mad")
    got = _fitted(sweep, form, "mad")
    if got is None or got[3] < 1.0:
        raise SystemExit(f"selfcheck: sweep still owns the scale, form {form} scale {None if got is None else got[3]}")
    print("selfcheck ok", form, float(got[3]), flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

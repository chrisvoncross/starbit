"""When nothing separates, pick the form with the fewest float32 merges.

The installed rule still falls back to the raw stamp. This run does not.
"""

from __future__ import annotations

import importlib.util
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
    _peak,
    _pick,
    _project,
    _span,
    _unique,
    apply,
    parameters,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt11.txt"
RAW = ("affine", 0.0, 1.0, 1.0)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A8 = _load("angriff8")
S10 = _load("schritt10")


def main() -> None:
    _selfcheck()
    lines = ["least float32 merges when no form separates"]
    clock_notes, raw_hits, not_min = _clocks()
    window_notes, clean_bad, peak_fail, held, kept = _windows()
    lines.extend(clock_notes)
    lines.extend(window_notes)
    rate = kept / held if held else 0.0
    passed = raw_hits == 0 and not_min == 0 and clean_bad == 0 and peak_fail == 0 and rate >= 0.99
    lines.append("pass" if passed else "fail")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _merged(whole: np.ndarray, params) -> int:
    gaze = _project(whole, *params).astype(np.float32)
    return int(np.sum(np.diff(gaze) == 0))


def _params(raw: np.ndarray, unit: str, form: str):
    if form == "span":
        return _span(raw)
    got = _fitted(raw, form, unit)
    if got is None:
        return None
    return got[1], got[2], got[3], got[4]


def _choose(raw: np.ndarray, unit: str, past: np.ndarray | None):
    """Installed winner when it separates. Otherwise the fewest merges."""

    form, peak, _body_gap = _pick(raw, unit, past)
    if form != "none":
        params = _params(raw, unit, form)
        return form, peak, params, False
    block = raw if past is None or np.asarray(past).size == 0 else np.concatenate([past, raw])
    whole = _unique(block)
    best = None
    for order, name in enumerate((*MOVING, "span")):
        if name != "span" and _brittle(raw, name, unit):
            continue
        params = _params(raw, unit, name)
        if params is None:
            continue
        gaze = _project(raw, *params)
        row = {
            "form": name,
            "merged": _merged(whole, params),
            "peak": _peak(gaze),
            "body": _body(raw, gaze),
            "order": order,
            "params": params,
        }
        if best is None or row["merged"] < best["merged"] or (row["merged"] == best["merged"] and _better(row, best)):
            best = row
    if best is None:
        return "none", 0.0, None, True
    return best["form"], best["peak"], best["params"], True


def _clocks() -> list[str]:
    notes = ["depth clocks, 5-minute cuts"]
    raw_hits = 0
    not_min = 0
    for end in range(150, 200):
        fit = A8._join(end - 5, end, {"depth_ts_ns", "depth_cts_ns"})
        past = A8._join(0, end - 5, {"depth_ts_ns", "depth_cts_ns"})
        for key in ("depth_ts_ns", "depth_cts_ns"):
            raw = fit[key]
            earlier = past[key]
            form, peak, params, fell = _choose(raw, _kind(raw), earlier)
            whole = _unique(np.concatenate([earlier, raw]))
            got = None if params is None else _merged(whole, params)
            if params == RAW:
                raw_hits += 1
                notes.append(f"t={end} {key} raw")
            if fell:
                counts = []
                for name in (*MOVING, "span"):
                    trial = _params(raw, _kind(raw), name)
                    if trial is not None:
                        counts.append(_merged(whole, trial))
                if got is None or got != min(counts):
                    not_min += 1
                    notes.append(f"t={end} {key} not min {form} {got}")
                elif end in (182, 195, 197):
                    notes.append(f"t={end} {key} {form} peak {peak:.4g} merged {got}/{whole.size}")
        if end % 10 == 0:
            print(f"clock t={end} raw {raw_hits}", flush=True)
    notes.insert(1, f"raw_hits {raw_hits} not_min {not_min}")
    return notes, raw_hits, not_min


def _windows() -> list[str]:
    n = S10._minutes()
    windows = 0
    fallback = 0
    clean_bad = 0
    legal_fail = 0
    peak_fail = 0
    held = 0
    kept = 0
    notes = []
    for end in range(5, n + 1, 5):
        fit = A8._join(end - 5, end - 1)
        past = A8._join(0, end - 5)
        hold = A8._join(end - 1, end)
        windows += 1
        mad_peaks = []
        for key, raw in fit.items():
            kind = _kind(raw)
            if kind == "flat":
                continue
            earlier = past.get(key)
            form, peak, params, fell = _choose(raw, kind, earlier)
            if params is None:
                legal_fail += 1
                notes.append(f"t={end} {key} no form")
                continue
            if fell:
                fallback += 1
                notes.append(f"t={end} {key} fallback {form} peak {peak:.4g}")
            block = raw if earlier is None else np.concatenate([earlier, raw])
            whole = _unique(block)
            if _merged(whole, params) and not fell:
                clean_bad += 1
                notes.append(f"t={end} {key} clean form merged")
            if kind == "mad":
                mad_peaks.append(peak)
            raw_hold = hold.get(key)
            if not fell and raw_hold is not None and _unique(raw_hold).size > 1:
                held += 1
                if _merged(_unique(raw_hold), params) == 0:
                    kept += 1
                else:
                    notes.append(f"t={end} {key} holdout merged {form}")
        if mad_peaks and min(mad_peaks) / max(mad_peaks) < 0.1:
            peak_fail += 1
            notes.append(f"t={end} peak {min(mad_peaks) / max(mad_peaks):.4g}")
        print(f"t={end} fallback {fallback} clean_bad {clean_bad} held {kept}/{held}", flush=True)
    return [
        f"windows {windows} fallback {fallback} clean_bad {clean_bad} legal_fail {legal_fail} peak_fail {peak_fail}",
        f"holdout {kept}/{held}",
        *notes[:30],
    ], clean_bad, peak_fail, held, kept


def _selfcheck() -> None:
    if apply(10.0, parameters(np.array([10.0]))) == apply(20.0, parameters(np.array([20.0]))):
        raise SystemExit("selfcheck: 10 and 20 collapsed")
    print("selfcheck ok", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

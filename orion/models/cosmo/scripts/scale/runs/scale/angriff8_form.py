"""Second run of the step 8 attack: is there a form that survives float32?

For the three worst float32 merges in ``angriff8.txt``, every form is fit on
the lookback and scored on the whole tape up to the line: legal on the fit,
merges at round 8, merges at float32, peak on the fit. The peak range of the
chosen MAD forms in the surrounding minute cut is the yardstick for 0.1.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.scale import MOVING, _brittle, _fitted, _kind, _legal, _pick, _project, _unique, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff8_form.txt"


def _attack():
    spec = importlib.util.spec_from_file_location("angriff8", HERE / "angriff8.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forms(label: str, recent: np.ndarray, past: np.ndarray | None) -> list[str]:
    unit = _kind(recent)
    whole = _unique(recent if past is None else np.concatenate([past, recent]))
    chosen = parameters(recent, past)
    out = [f"{label}: recent {recent.size} distinct {_unique(recent).size} tape distinct {whole.size} unit {unit} chosen {chosen[0]} scale {chosen[2]:.6g}"]
    for form in MOVING:
        got = _fitted(recent, form, unit)
        if got is None:
            out.append(f"  {form:14s} no fit")
            continue
        params = (got[1], got[2], got[3], got[4])
        gaze = _project(whole, *params)
        n8 = int(np.sum(np.diff(np.round(gaze, 8)) == 0))
        n32 = int(np.sum(np.diff(gaze.astype(np.float32)) == 0))
        out.append(
            f"  {form:14s} brittle {_brittle(recent, form, unit)!s:5s} legal_fit {_legal(recent, got[0], got[5])!s:5s} "
            f"peak_fit {np.max(np.abs(got[0])):.4g} peak_tape {np.max(np.abs(gaze)):.4g} merged_round8 {n8} merged_float32 {n32}"
        )
    return out


def _peaks(attack, end: int) -> str:
    recent = attack._join(end - 5, end)
    past = attack._join(0, end - 5)
    peaks = []
    for key, raw in recent.items():
        if _kind(raw) != "mad":
            continue
        form, peak, _body = _pick(raw, "mad", past.get(key))
        if form != "none":
            peaks.append((peak, key))
    low, high = min(peaks), max(peaks)
    return f"  minute cut ending {end}: chosen MAD peaks {low[1]} {low[0]:.4g} .. {high[1]} {high[0]:.4g}, a peak up to {10 * low[0]:.4g} keeps 0.1"


def _at_line(tasks, key: str, line: int):
    for _group, name, stamps, values in tasks:
        if name != key:
            continue
        order = np.argsort(stamps, kind="mergesort")
        stamps, values = stamps[order], values[order]
        hi = int(np.searchsorted(stamps, line, side="right"))
        lo = int(np.searchsorted(stamps, line - 300_000, side="left"))
        return values[lo:hi], values[:lo]
    raise KeyError(key)


def main() -> None:
    attack = _attack()
    n = attack._minutes()
    out = []
    depth = attack._join(194, 199, {"depth_version"})["depth_version"]
    depth_past = attack._join(0, 194, {"depth_version"})["depth_version"]
    out.extend(_forms("depth_version minutes 194..198", depth, depth_past))
    out.append(_peaks(attack, 199))

    tasks = attack._streams(n)
    for key, line, end in (("deal_ts_ns", 1796831881816, 198), ("deal_trade_id", 1796830756817, 179)):
        recent, past = _at_line(tasks, key, line)
        out.append("")
        out.extend(_forms(f"{key} line {line}", recent, past))
        out.append(_peaks(attack, end))

    out.append("")
    out.append("repeat-owned fits on the step 6 cut (fit [end-5, end-1))")
    for key, end in (("deal_ts_ns", 180), ("deal_ts_ns", 115), ("ticker_hold_vol", 170)):
        raw = attack._join(end - 5, end - 1, {key})[key]
        past = attack._join(0, end - 5, {key})[key]
        values, counts = np.unique(raw, return_counts=True)
        print_mad = float(np.median(np.abs(raw - np.median(raw))))
        params = parameters(raw, past)
        out.append(
            f"  t={end} {key}: prints {raw.size} distinct {values.size} largest pile {int(counts.max())} "
            f"print MAD {print_mad:.6g} unit {_kind(raw)} kind {params[0]} scale {params[2]:.6g}"
        )
    text = "\n".join(out) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

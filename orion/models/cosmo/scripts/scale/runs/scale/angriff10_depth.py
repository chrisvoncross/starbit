"""Second run of the step 10 attack: the depth clock fallback.

Minute cuts ending 150..199 for the two depth clocks: what ``parameters``
returns and how many distinct stamps merge in float32 on the tape. At the cut
ending 195, every form plus span is scored, and the same cut goes through
``look._fit`` with each print stamped at the start of its minute.
"""

from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound import look
from orion.models.cosmo.hound.scale import MOVING, _fitted, _kind, _project, _separated, _span, _unique, apply, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff10_depth.txt"
KEYS = ("depth_ts_ns", "depth_cts_ns")
BEGIN = 1796820060168
MINUTE = 60_000


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A8 = _load("angriff8")
A10 = _load("angriff10")


def _merged32(whole: np.ndarray, params) -> int:
    return int(np.sum(np.diff(_project(whole, *params).astype(np.float32)) == 0))


def _cut(end: int) -> list[str]:
    fit = A8._join(end - 5, end, set(KEYS))
    past = A8._join(0, end - 5, set(KEYS))
    rows = []
    for key in KEYS:
        params = parameters(fit[key], past[key])
        whole = _unique(np.concatenate([past[key], fit[key]]))
        center = float(np.median(_unique(fit[key])))
        rows.append(
            f"  t={end} {key} {A10._label(fit[key], params)} merged32 {_merged32(whole, params)}/{whole.size} "
            f"strain {A10._strain(whole, center):.4g}"
        )
    return rows


def _forms(end: int, key: str) -> list[str]:
    fit = A8._join(end - 5, end, {key})[key]
    past = A8._join(0, end - 5, {key})[key]
    whole = _unique(np.concatenate([past, fit]))
    unit = _kind(fit)
    out = [f"every form at t={end} {key}, unit {unit}, tape distinct {whole.size}"]
    for form in MOVING:
        got = _fitted(fit, form, unit)
        if got is None:
            out.append(f"  {form:14s} no fit")
            continue
        params = (got[1], got[2], got[3], got[4])
        out.append(
            f"  {form:14s} fit_separated {_separated(fit, got[0])!s:5s} fit_peak {np.max(np.abs(got[0])):.4g} "
            f"tape_peak {np.max(np.abs(_project(whole, *params))):.4g} merged32 {_merged32(whole, params)}"
        )
    spanned = _span(fit)
    out.append(
        f"  {'span':14s} fit_separated {_separated(fit, _project(fit, *spanned))!s:5s} fit_peak 2 "
        f"tape_peak {np.max(np.abs(_project(whole, *spanned))):.4g} merged32 {_merged32(whole, spanned)}"
    )
    chosen = parameters(fit, past)
    out.append(f"  returned       {chosen} merged32 {_merged32(whole, chosen)}")
    return out


def _through_fit(end: int, key: str) -> list[str]:
    events = []
    for minute in range(end):
        data = A8._read(minute)
        if key in data:
            stamp = BEGIN + minute * MINUTE
            events.extend((stamp, key, float(raw), key) for raw in data[key])
    line = BEGIN + end * MINUTE - 1
    params = look._fit(events, line)[key]
    raw = np.array([event[2] for event in events])
    gaze = np.array([apply(value, params) for value in _unique(raw)], dtype=np.float32)
    return [
        f"look._fit line {line} {key}: prints {len(events)} params {params} "
        f"emitted float32 distinct {np.unique(gaze).size} of {_unique(raw).size} raw distinct, "
        f"first stamp {raw.min()!r} -> {float(np.float32(apply(raw.min(), params)))!r}"
    ]


def main() -> None:
    with ProcessPoolExecutor(max_workers=50) as pool:
        cuts = [row for rows in pool.map(_cut, range(150, 200)) for row in rows]
    out = ["minute cuts ending 150..199"]
    falls = [row for row in cuts if "none_" in row]
    out.append(f"fallback to the raw window in {len(falls)} of {len(cuts)} fits")
    out.extend(cuts)
    out.append("")
    out.extend(_forms(195, "depth_ts_ns"))
    out.append("")
    out.extend(_through_fit(195, "depth_ts_ns"))
    text = "\n".join(out) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

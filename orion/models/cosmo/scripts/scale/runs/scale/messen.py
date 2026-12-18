"""Four scales, one series at a time and all of them together. The gaze code stays as it is."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.look import _events
from orion.models.cosmo.tape import Tape
from orion.orchestration.along import _Sides, _messages
from orion.orchestration.run import SYMBOL, _env, run

ROOT = Path("/workspace/starbit")
# The restored tables. The old learning start is 1796499300138, so this slice is outside it.
BEGIN = 1796821262717
END = 1796821562717
FORMS = ("raw", "z", "asinh_z", "asinh")


def main() -> None:
    _env(ROOT / ".env")
    tape = Tape()
    names = _Sides()
    rows = 0
    for name, batch in run((BEGIN, END), SYMBOL):
        rows += batch.num_rows
        for message in names.take(_messages(name, batch, SYMBOL)):
            tape.append(message)
        del batch
    events = _events(tape, END)
    groups: dict[str, list[float]] = {}
    for _stamp, _token, raw, key in events:
        groups.setdefault(key, []).append(raw)
    print(f"rows {rows} series {len(groups)} events {len(events)}", flush=True)
    if not groups:
        print("no series")
        return
    report = []
    for key in sorted(groups):
        raw = np.asarray(groups[key], dtype=np.float64)
        report.append((key, raw, _forms(raw)))
    _print(report)
    _together(report)


def _forms(raw: np.ndarray) -> dict[str, np.ndarray]:
    mean = float(raw.mean())
    spread = float(raw.std())
    if spread == 0.0:
        z = np.zeros_like(raw)
    else:
        z = (raw - mean) / spread
    return {"raw": raw, "z": z, "asinh_z": np.arcsinh(z), "asinh": np.arcsinh(raw)}


def _score(raw: np.ndarray, scaled: np.ndarray) -> dict[str, float]:
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = scaled[order]
    distinct = np.concatenate([[True], np.diff(raws) > 1e-8])
    raw_u = raws[distinct]
    got_u = gots[distinct]
    # One scaled bin holding two raw values is a collision.
    bins = np.round(got_u, 8)
    _uniq, counts = np.unique(bins, return_counts=True)
    lost = int(np.sum(counts[counts > 1]))
    gap = float(np.min(np.abs(np.diff(got_u)))) if len(got_u) > 1 else 0.0
    return {
        "std": float(scaled.std()),
        "lost": lost,
        "gap": gap,
        "back": _back(raw, scaled),
    }


def _back(raw: np.ndarray, scaled: np.ndarray) -> float:
    """Largest error putting the number back. Zero means the form still holds the point."""
    if np.allclose(scaled, raw):
        return 0.0
    if np.allclose(scaled, np.arcsinh(raw)):
        return float(np.max(np.abs(np.sinh(scaled) - raw)))
    spread = float(raw.std())
    mean = float(raw.mean())
    if spread == 0.0:
        return float(np.max(np.abs(raw - raw.mean())))
    if np.allclose(scaled, (raw - mean) / spread):
        return float(np.max(np.abs(scaled * spread + mean - raw)))
    return float(np.max(np.abs(np.sinh(scaled) * spread + mean - raw)))


def _print(report: list[tuple[str, np.ndarray, dict[str, np.ndarray]]]) -> None:
    print(f"{'series':28} {'n':7} {'form':8} {'std':10} {'lost':6} {'gap':12} {'back':10}")
    for key, raw, mapped in report:
        moving = float(raw.std()) > 0.0
        for name in FORMS:
            mark = _score(raw, mapped[name])
            if name == "raw" or name == "z" or (moving and name == "asinh_z") or (not moving and name == "asinh"):
                print(
                    f"{key:28} {len(raw):7d} {name:8} {mark['std']:10.4g} {mark['lost']:6d} {mark['gap']:12.4g} {mark['back']:10.4g}"
                )


def _together(report: list[tuple[str, np.ndarray, dict[str, np.ndarray]]]) -> None:
    moving = [(key, raw, mapped) for key, raw, mapped in report if float(raw.std()) > 0.0]
    flat = [(key, raw, mapped) for key, raw, mapped in report if float(raw.std()) == 0.0]
    print("together")
    for name in FORMS:
        loud = [float(mapped[name].std()) for _key, _raw, mapped in moving]
        if not loud:
            print(name, "no moving series")
            continue
        quiet = min(loud)
        peak = max(loud)
        crushed = []
        for key, raw, mapped in moving:
            mark = _score(raw, mapped[name])
            if mark["lost"] or mark["std"] < 0.05 or mark["back"] > 1e-4:
                crushed.append(key)
        print(
            f"{name:8} moving {len(moving):4d} quiet/loud {quiet / peak if peak else 0:8.4g} "
            f"fails {len(crushed):4d} flat {len(flat):4d}"
        )
    if len(flat) >= 2:
        levels = np.asarray([float(raw.mean()) for _key, raw, _mapped in flat], dtype=np.float64)
        print(f"flat levels distinct {len(np.unique(np.round(levels, 8)))} of {len(flat)}")
        print(f"flat asinh distinct {len(np.unique(np.round(np.arcsinh(levels), 8)))} of {len(flat)}")
        print(f"flat z distinct {len(np.unique(np.zeros(len(flat))))} of {len(flat)}")


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

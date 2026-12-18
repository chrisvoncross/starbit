"""MAD where it exists, std where more than half the prints are equal.

Step 2 failed a neighbor-gap bar. That bar scores how tightly distinct values
are packed. It is not the loudness. This script does not use it.

A moving series with a positive MAD uses the mad loudness from regel.py.
A moving series whose MAD is 0 uses the std loudness, so the rare print keeps
a scale. Flat series stay asinh, else log1p, else raw.

Pass on both slices: every moving series has a legal form, mad gazes have MAD 1,
std gazes have std 1, the mad-series peak ratio is at least 0.1, and no series
changes loudness between the slices. The gaze code is not changed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt3.txt"
ROOT = Path("/workspace/starbit")


def _regel():
    spec = importlib.util.spec_from_file_location("skala_regel", HERE / "regel.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    regel = _regel()
    regel._selfcheck()
    regel._env(ROOT / ".env")
    lines = [
        "rule mad if MAD>0 else std if std>0 else flat asinh",
        "pass: legal pick, unit spread 1, mad peak ratio >= 0.1, loudness stable",
    ]
    loud: dict[str, dict[str, str]] = {}
    passed = []
    for name, begin, end in regel.SLICES:
        groups, rows, events = regel._load(begin, end)
        lines.append(f"slice {name} rows {rows} series {len(groups)} events {events}")
        picks, detail, summary, ok = _slice(regel, groups)
        loud[name] = picks
        passed.append(ok)
        lines.append(summary)
        lines.extend(detail)
    stable = _stable(loud)
    lines.append(stable)
    overall = "pass" if all(passed) and stable.startswith("loudness flips 0") else "fail"
    lines.append(f"overall {overall}")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _slice(regel, groups: dict[str, list[float]]) -> tuple[dict[str, str], list[str], str, bool]:
    picks: dict[str, str] = {}
    detail = []
    mad_peaks = []
    spreads_ok = True
    missing = []
    for key in sorted(groups):
        raw = np.asarray(groups[key], dtype=np.float64)
        if raw.size == 0 or not np.all(np.isfinite(raw)):
            picks[key] = "empty"
            detail.append(f"{key} empty")
            continue
        kind = _kind(raw)
        if kind == "flat":
            form, peak = regel._pick_flat(raw)
            picks[key] = f"flat:{form}"
            detail.append(f"{key} flat n {len(raw)} level {float(raw[0]):.6g} pick {form} peak {peak:.4g}")
            continue
        unit = "mad" if kind == "mad" else "std"
        form, peak, body = regel._pick_moving(raw, unit)
        picks[key] = f"{unit}:{form}"
        gaze = None if form == "none" else regel._gaze(raw, form, unit)
        spread = _spread(regel, gaze, unit) if gaze is not None else 0.0
        if form == "none" or gaze is None or not 0.99 <= spread <= 1.01:
            spreads_ok = False
            missing.append(key)
            why = _why(regel, raw, unit)
            detail.append(f"{key} {unit} n {len(raw)} FAIL pick {form} spread {spread:.4g} {why}")
            continue
        if unit == "mad":
            mad_peaks.append(peak)
        detail.append(
            f"{key} {unit} n {len(raw)} pick {form} peak {peak:.4g} body {body:.4g} spread {spread:.4g}"
        )
    if mad_peaks:
        ratio = min(mad_peaks) / max(mad_peaks)
    else:
        ratio = 0.0
        spreads_ok = False
    passed = spreads_ok and ratio >= regel.BAR and not missing
    summary = (
        f"mad peaks {len(mad_peaks)} ratio {ratio:.4g} missing {len(missing)} "
        f"{'pass' if passed else 'fail'}"
    )
    return picks, detail, summary, passed


def _kind(raw: np.ndarray) -> str:
    center = float(np.median(raw))
    if float(np.median(np.abs(raw - center))) > 0.0:
        return "mad"
    spread = float(raw.std())
    # Float dust on a flat price. A real rate move of 1e-7 stays above this.
    if spread == 0.0 or spread <= max(1e-8 * abs(center), 1e-12):
        return "flat"
    return "std"


def _spread(regel, gaze: np.ndarray, unit: str) -> float:
    if unit == "mad":
        return regel._mad(gaze)
    return float(gaze.std())


def _why(regel, raw: np.ndarray, unit: str) -> str:
    notes = []
    for form in regel.MOVING:
        base = regel._base(raw, form)
        if base is None:
            notes.append(f"{form}:no-base")
            continue
        if regel._brittle(raw, form, unit):
            notes.append(f"{form}:brittle")
            continue
        got = regel._fitted(raw, form, unit)
        if got is None or not regel._legal(raw, got[0], got[5]):
            notes.append(f"{form}:illegal")
            continue
        notes.append(f"{form}:ok")
    return " ".join(notes)


def _stable(loud: dict[str, dict[str, str]]) -> str:
    first = loud["first"]
    last = loud["last"]
    keys = sorted(set(first) | set(last))
    flipped = []
    for key in keys:
        left = first.get(key, "missing").split(":", 1)[0]
        right = last.get(key, "missing").split(":", 1)[0]
        if left != right:
            flipped.append(f"{key} {left}->{right}")
    form_flips = [
        f"{key} {first.get(key)}->{last.get(key)}"
        for key in keys
        if first.get(key) != last.get(key) and key not in {item.split()[0] for item in flipped}
    ]
    head = f"loudness flips {len(flipped)} form flips {len(form_flips)}"
    parts = []
    if flipped:
        parts.append("loudness " + "; ".join(flipped))
    if form_flips:
        parts.append("forms " + "; ".join(form_flips))
    if not parts:
        return head
    return head + " " + " ".join(parts)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

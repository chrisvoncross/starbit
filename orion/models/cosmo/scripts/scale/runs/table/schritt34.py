"""Step 34: does the gap shrink, and does center 0 fit in five channels?

Wide rows use the smallest gap of every value already printed. Book rows use the
smallest gap of the last five minutes. The other gap is reported beside it.
Nothing is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.clock import PRICE, WIDE
from orion.models.cosmo.hound.scale import _unique
from orion.models.cosmo.scripts.scale.runs.table.schritt29 import BEGIN, END, LOOK, _s3, _small
from orion.models.cosmo.scripts.scale.runs.table.schritt30 import _depth
from orion.orchestration.run import _env

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt34.txt"
HOUR = 3_600_000
LIMIT = 32 * 64**3
FINE = 0.015625


def main() -> None:
    _env(Path("/workspace/starbit/.env"))
    s3 = _s3()
    lines = [
        "step 34 gap and center 0",
        f"begin {BEGIN} end {END} hours {(END - BEGIN) / 3_600_000:.3f}",
        f"five-channel limit {LIMIT}",
    ]
    series = _small(s3, lines)
    lines.extend(_rows(series, WIDE, "wide"))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wide rows scored", flush=True)
    depth, extra = _depth(s3)
    lines.extend(extra)
    lines.extend(_rows(depth, PRICE, "book"))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _ends() -> list[int]:
    found = []
    hour = 1
    while True:
        end = BEGIN + hour * HOUR
        if end > END:
            break
        found.append(end)
        hour += 1
    return found


def _rows(series, keys: tuple[str, ...], kind: str) -> list[str]:
    lines = [f"{kind}, twelve cuts, center 0"]
    ends = _ends()
    for key in keys:
        recv, values = series.get(key, (np.empty(0), np.empty(0)))
        lines.append(_one(key, recv, values, ends, fit=(kind == "book")))
        other = _one(key, recv, values, ends, fit=(kind != "book"))
        lines.append("beside " + other)
    return lines


def _one(key: str, recv: np.ndarray, values: np.ndarray, ends: list[int], fit: bool) -> str:
    rule = "fit" if fit else "all-seen"
    if values.size == 0:
        return f"{key} rule {rule} empty"
    first = None
    previous = None
    smallest = None
    shrinks = 0
    scored = flat = 0
    far = 0
    for end in ends:
        row = _gap(recv, values, end, fit)
        if row is None:
            flat += 1
            continue
        gap, lo, hi = row
        scored += 1
        if first is None:
            first = gap
        if previous is not None and gap < previous * (1 - 1e-9):
            shrinks += 1
        previous = gap
        smallest = gap if smallest is None else min(smallest, gap)
        width = 256.0 * gap
        far = max(far, abs(_index(lo, width)), abs(_index(hi, width)))
    if first is None or smallest is None:
        return f"{key} rule {rule} cuts {len(ends)} scored 0 flat {flat} rows {values.size}"
    step = smallest / first * FINE
    under = int(step < FINE * (1 - 1e-9))
    mids, limit = _mids_for(far)
    return (
        f"{key} rule {rule} cuts {len(ends)} scored {scored} flat {flat} shrinks {shrinks} "
        f"first_gap {first:.6g} min_gap {smallest:.6g} fine_step {step:.6g} under {under} "
        f"index_max {far} limit {LIMIT} fits {int(far < LIMIT)} mids {mids} "
        f"mids_limit {limit} rows {values.size}"
    )


def _gap(recv: np.ndarray, values: np.ndarray, end: int, fit: bool):
    if fit:
        mask = (recv >= end - LOOK) & (recv < end)
    else:
        mask = recv < end
    seen = values[mask]
    if seen.size < 2:
        return None
    basis = _unique(seen)
    if basis.size < 2:
        return None
    gaps = np.diff(basis)
    positive = gaps[gaps > 0]
    if positive.size == 0:
        return None
    return float(positive.min()), float(basis[0]), float(basis[-1])


def _index(raw: float, width: float) -> int:
    offset = float(raw)
    index = int(np.floor((offset + width / 2.0) / width))
    folded = offset - index * width
    if folded >= width / 2.0:
        index += 1
    elif folded < -width / 2.0:
        index -= 1
    return index


def _mids_for(far: int) -> tuple[int, int]:
    mids = 0
    limit = 32
    while far >= limit and mids < 12:
        mids += 1
        limit *= 64
    return mids, limit


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

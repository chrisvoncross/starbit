"""Step 32: the five measured rows join the wide rule. One-number series get twelve cuts.

Same farm, same reader. The moving center is not touched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.clock import PRICE, WIDE
from orion.models.cosmo.hound.scale import _unique, apply, parameters
from orion.models.cosmo.scripts.scale.runs.table.schritt30 import (
    CLOCKS,
    _check,
    _clocks,
    _depth,
    _four,
    _prices,
)
from orion.models.cosmo.scripts.scale.runs.table.schritt29 import BEGIN, END, LOOK, _s3, _small
from orion.orchestration.run import _env

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt32.txt"
HOUR = 3_600_000


def main() -> None:
    _check()
    _env(Path("/workspace/starbit/.env"))
    s3 = _s3()
    lines = [
        "step 32 symbol 187 wide five plus twelve one-number cuts",
        f"begin {BEGIN} end {END} hours {(END - BEGIN) / 3_600_000:.3f}",
    ]
    series = _small(s3, lines)
    lines.extend(_clocks(series, CLOCKS[:6]))
    lines.extend(_four(series, WIDE, "wide rows, width from every value up to the cut, five channels"))
    lines.extend(_one_numbers(series))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("small tables scored", flush=True)
    depth, extra = _depth(s3)
    lines.extend(extra)
    lines.extend(_clocks(depth, ("depth_ts_ns", "depth_cts_ns")))
    lines.extend(_prices(depth))
    lines.extend(_one_numbers(depth))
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


def _one_numbers(series) -> list[str]:
    lines = ["one number, twelve cuts, step-21 bar, empty lookback uses earlier rows"]
    skip = set(CLOCKS) | set(PRICE) | set(WIDE)
    ends = _ends()
    for key, (recv, values) in sorted(series.items()):
        if key in skip:
            continue
        scored = flat = broke = fallback = absent = 0
        for end in ends:
            row = _one_cut(recv, values, end)
            if row is None:
                absent += 1
                continue
            ok, is_flat, used_past = row
            scored += 1
            flat += int(is_flat)
            broke += int(not ok)
            fallback += int(used_past)
        if scored == 0:
            lines.append(f"{key} empty cuts {len(ends)}")
            continue
        lines.append(
            f"{key} cuts {len(ends)} scored {scored} flat {flat} broke {broke} "
            f"fallback {fallback} absent {absent} ok {int(broke == 0)}"
        )
    return lines


def _one_cut(recv: np.ndarray, values: np.ndarray, end: int):
    seen_m = recv < end
    if not np.any(seen_m):
        return None
    seen_recv = recv[seen_m]
    seen = values[seen_m]
    fit = seen[seen_recv >= end - LOOK]
    past = seen[seen_recv < end - LOOK]
    used_past = False
    if fit.size == 0:
        if past.size == 0:
            return None
        fit = past
        past = seen[:0]
        used_past = True
    params = parameters(fit, past if past.size else None)
    whole = _unique(seen)
    mapped = np.array([apply(float(x), params) for x in whole])
    merges = int(np.sum(np.diff(np.sort(mapped).astype(np.float32)) == 0)) if mapped.size > 1 else 0
    fit_u = _unique(fit)
    fit_mapped = np.array([apply(float(x), params) for x in fit_u])
    peak_fit = float(np.max(np.abs(fit_mapped))) if fit_mapped.size else 0.0
    peak_all = float(np.max(np.abs(mapped))) if mapped.size else 0.0
    is_flat = fit_u.size <= 1
    if is_flat:
        ok = not (mapped.size and np.all(np.abs(mapped - 1.0) < 1e-6))
    else:
        ok = merges == 0 and 0.5 <= peak_fit <= 4.0 and peak_all <= 10.0 * max(peak_fit, 1e-6)
    return ok, is_flat, used_past


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

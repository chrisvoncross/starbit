"""Step 35: one-number series on the step-23 key bar. Twelve cuts, nothing installed.

Every adjacent distinct float32 gaze, not a middle window. The threshold stays 1e-3.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.clock import PRICE, WIDE
from orion.models.cosmo.hound.scale import _unique, apply, parameters
from orion.models.cosmo.scripts.scale.runs.digits.schritt23 import _gaps
from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _net, _token
from orion.models.cosmo.scripts.scale.runs.table.schritt29 import BEGIN, END, LOOK, _s3, _small
from orion.models.cosmo.scripts.scale.runs.table.schritt30 import CLOCKS, _depth
from orion.orchestration.run import _env

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt35.txt"
HOUR = 3_600_000
APART = 1e-3
SKIP = set(CLOCKS) | set(PRICE) | set(WIDE)


def main() -> None:
    _env(Path("/workspace/starbit/.env"))
    net, _wide = _net()
    if float(net.look.bias.detach().abs().min()) < 1.0:
        raise SystemExit("look bias is not ones")
    s3 = _s3()
    lines = [
        "step 35 one-number key gap, every adjacent float32 gaze",
        f"begin {BEGIN} end {END} hours {(END - BEGIN) / 3_600_000:.3f}",
        f"bar {APART}",
    ]
    series = _small(s3, lines)
    lines.extend(_score(series, net, "small"))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("small tables scored", flush=True)
    depth, extra = _depth(s3)
    lines.extend(extra)
    lines.extend(_score(depth, net, "depth"))
    failed = [line for line in lines if line.startswith("fail ")]
    lines.append("pass" if not failed else f"fail series {len(failed)}")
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


def _score(series, net, kind: str) -> list[str]:
    lines = [f"{kind} one-number"]
    ends = _ends()
    for key in sorted(series):
        if key in SKIP:
            continue
        recv, values = series[key]
        lines.append(_one(key, recv, values, ends, net))
    return lines


def _one(key: str, recv: np.ndarray, values: np.ndarray, ends: list[int], net) -> str:
    if values.size == 0:
        return f"{key} empty"
    token = _token(key)
    steps = under = 0
    worst = None
    form = ""
    for end in ends:
        row = _cut(recv, values, end, net, token)
        if row is None:
            continue
        steps += 1
        form = row["form"]
        if row["min"] < APART:
            under += 1
        if worst is None or row["min"] < worst["min"]:
            worst = row
    if steps == 0:
        return f"{key} cuts {len(ends)} steps 0 rows {values.size}"
    ok = int(under == 0)
    head = "ok" if ok else "fail"
    return (
        f"{head} {key} cuts {len(ends)} steps {steps} under {under} "
        f"worst {worst['min']:.4g} median {worst['median']:.4g} n {worst['n']} "
        f"form {form} rows {values.size}"
    )


def _cut(recv: np.ndarray, values: np.ndarray, end: int, net, token: int):
    seen_m = recv < end
    if not np.any(seen_m):
        return None
    seen_recv = recv[seen_m]
    seen = values[seen_m]
    fit = seen[seen_recv >= end - LOOK]
    past = seen[seen_recv < end - LOOK]
    if fit.size == 0:
        if past.size == 0:
            return None
        fit = past
        past = seen[:0]
    params = parameters(fit, past if past.size else None)
    whole = _unique(seen)
    mapped = np.array([apply(float(raw), params) for raw in whole], dtype=np.float64)
    gaze = np.sort(np.unique(mapped.astype(np.float32)))
    if gaze.size < 2:
        return None
    rel = _gaps(net, token, gaze)
    return {
        "min": float(np.min(rel)),
        "median": float(np.median(rel)),
        "n": int(gaze.size),
        "form": str(params[0]),
    }


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

"""Reproduction of the deal clock collision through the installed gaze path.

Events are rebuilt from the minute cache with the stamp at the start of each
minute. The line sits at the last millisecond of minute 179, so
``look._fit`` takes minutes 175..179 as the lookback, the same split the cache
gives. Every value then goes through ``scale.apply``, as ``look.patches`` does.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound import look
from orion.models.cosmo.hound.scale import _fitted, _kind, _legal, _pick, apply

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff_deal.txt"
CACHE = Path("/tmp/starbit-skala-2")
BEGIN = 1796820060168
MINUTE = 60_000
END_MINUTE = 180
KEYS = ("deal_ts_ns", "deal_cts_ns")


def main() -> None:
    line = BEGIN + END_MINUTE * MINUTE - 1
    events = []
    for minute in range(END_MINUTE):
        path = CACHE / f"m{minute:04d}.npz"
        if path.stat().st_size == 0:
            continue
        with np.load(path) as data:
            for key in KEYS:
                if key in data.files:
                    stamp = BEGIN + minute * MINUTE
                    events.extend((stamp, key, float(raw), key) for raw in data[key])
    fitted = look._fit(events, line)
    out = [f"line {line} lookback_ms {look.LOOKBACK_MS} start {line - look.LOOKBACK_MS}"]
    for key in KEYS:
        rows = [(stamp, raw) for stamp, _token, raw, name in events if name == key]
        raw = np.array([row[1] for row in rows])
        stamps = np.array([row[0] for row in rows])
        gaze = np.array([apply(value, fitted[key]) for value in raw])
        recent = raw[stamps >= line - look.LOOKBACK_MS]
        out.extend(_report(key, raw, gaze, recent, fitted[key]))
    text = "\n".join(out) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _report(key, raw, gaze, recent, params) -> list[str]:
    kind, center, scale, divisor = params
    out = ["", f"{key}: fit {kind} center {center!r} scale {scale!r} divisor {divisor!r}"]
    ms = recent / 1e6
    med = float(np.median(ms))
    near = int(np.sum(np.abs(ms - med) <= 1.0))
    uniq_ms = np.unique(np.round(ms))
    out.append(
        f"lookback prints {recent.size} distinct {np.unique(recent).size} "
        f"span_s {(ms.max() - ms.min()) / 1e3:.1f} within 1 ms of median {near} "
        f"({near / recent.size:.3f}) distinct_ms {uniq_ms.size}"
    )
    burst_ms, burst_n = np.unique(np.round(ms), return_counts=True)
    top = np.argsort(-burst_n)[:5]
    out.append("busiest ms: " + ", ".join(f"{int(burst_ms[i])}:{int(burst_n[i])}" for i in top))
    form, peak, _body = _pick(recent, _kind(recent))
    out.append(f"picked {form} peak {peak:.4g}")
    for other in ("asinh_median", "asinh_mean", "mean"):
        got = _fitted(recent, other, "mad")
        if got is not None:
            out.append(
                f"  alt {other}: legal_on_fit {_legal(recent, got[0], got[5])} peak {np.max(np.abs(got[0])):.4g}"
            )

    order = np.argsort(raw, kind="mergesort")
    raws, gots = raw[order], gaze[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    raws, gots = raws[keep], np.round(gots[keep], 8)
    same = np.flatnonzero(np.diff(gots) == 0)
    out.append(f"gaze over the tape: distinct raw {raws.size}, adjacent pairs on one 8-decimal value {same.size}")
    for index in same[:5]:
        left, right = raws[index], raws[index + 1]
        out.append(
            f"  {left!r} and {right!r} (gap {right - left:.0f} ns, {(center - left) / 6e10:.1f} min before center) "
            f"-> {gots[index]!r} and {gots[index + 1]!r}"
        )

    step = 1e9
    for at in (center - 60e9, center - 100e9, float(np.min(recent))):
        lo = apply(at, params)
        hi = apply(at + step, params)
        out.append(f"  1 s step at {(at - center) / 1e9:+.0f} s from center -> gaze gap {hi - lo:.3e}")
    inner = np.array([apply(v, params) for v in (center, center + 1e6)])
    out.append(f"  1 ms step at the center -> gaze gap {inner[1] - inner[0]:.3e}")
    return out


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

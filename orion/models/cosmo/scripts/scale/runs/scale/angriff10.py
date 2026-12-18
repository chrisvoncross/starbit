"""Attack on the step 10 scale, on the tape the gaze maps. Cache only.

Scored is what ``parameters`` returns, including the flat path and the
fallback when no form separates. Deal, ticker, index, fair, funding: a line at
every print stamp and at every stamp + 300001 ms, stamp from the series' own
``*_ts_ns``. Depth: 5-minute minute cuts. Step 6 windows: holdout, peak ratio,
and the installed picker against the copy in ``schritt10.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.scale import _kind, _pick, _project, _span, _unique, apply, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff10.txt"
LOOK_MS = 300_000
BOUND = float(2**23)


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


A8 = _load("angriff8")


def _label(recent: np.ndarray, params) -> str:
    kind = _kind(recent)
    if kind == "flat":
        return "flat"
    if params == _span(recent):
        return "span"
    if params[1:] == (0.0, 1.0, 1.0) and params[0] in ("asinh", "log1p", "affine"):
        return "none_" + params[0]
    return f"{kind}_{params[0]}"


def _strain(values: np.ndarray, center: float) -> float:
    if values.size < 2:
        return 0.0
    gaps = np.maximum(np.diff(values), 1e-30)
    edge = np.maximum(np.abs(values[:-1] - center), np.abs(values[1:] - center))
    return float(np.max(edge / gaps))


def _scan_key(task) -> dict:
    _group, key, stamps, values = task
    order = np.argsort(stamps, kind="mergesort")
    stamps, values = stamps[order], values[order]
    lines = np.unique(np.concatenate([stamps, stamps + LOOK_MS + 1]))
    lines = lines[lines <= stamps[-1]]
    out = {"key": key, "lines": 0, "paths": {}, "hit8": 0, "hit32": 0, "worst": None, "over": 0,
           "span_body": None, "loud": (0.0, None, None), "flat_past_moving": 0}
    last = None
    for line in lines:
        hi = int(np.searchsorted(stamps, line, side="right"))
        lo = int(np.searchsorted(stamps, line - LOOK_MS, side="left"))
        if lo >= hi or (lo, hi) == last:
            continue
        last = (lo, hi)
        recent = values[lo:hi]
        past = values[:lo] if lo else None
        params = parameters(recent, past)
        label = _label(recent, params)
        whole = _unique(values[:hi])
        gaze = _project(whole, *params)
        n8 = int(np.sum(np.diff(np.round(gaze, 8)) == 0))
        same32 = np.flatnonzero(np.diff(gaze.astype(np.float32)) == 0)
        n32 = int(same32.size)
        out["lines"] += 1
        out["paths"][label] = out["paths"].get(label, 0) + 1
        if label == "flat" and past is not None and _unique(past).size > 1:
            out["flat_past_moving"] += 1
        uniq_recent = _unique(recent)
        if uniq_recent.size > 1 and _strain(whole, float(np.median(uniq_recent))) > BOUND:
            out["over"] += 1
        peak = float(np.max(np.abs(gaze)))
        if peak > out["loud"][0]:
            out["loud"] = (peak, int(line), label)
        if label == "span":
            body = _project(uniq_recent, *params)
            mad = float(np.median(np.abs(body - np.median(body))))
            if out["span_body"] is None or mad < out["span_body"][0]:
                out["span_body"] = (mad, int(line), uniq_recent.size)
        if n8:
            out["hit8"] += 1
        if n32:
            out["hit32"] += 1
        if n8 or n32:
            score = max(n8, n32)
            if out["worst"] is None or score > out["worst"][0]:
                index = int(same32[0]) if n32 else int(np.flatnonzero(np.diff(np.round(gaze, 8)) == 0)[0])
                out["worst"] = (score, int(line), label, params, n8, n32, whole.size,
                                float(whole[index]), float(whole[index + 1]),
                                float(gaze[index]), float(gaze.astype(np.float32)[index]))
    return out


def _step6(end: int) -> dict:
    s10 = _load("schritt10")
    fit = A8._join(end - 5, end - 1)
    past = A8._join(0, end - 5)
    hold = A8._join(end - 1, end)
    row = {"end": end, "held": 0, "kept": 0, "peaks": [], "disagree": [], "flat_skipped": 0, "notes": []}
    for key, raw in fit.items():
        earlier = past.get(key)
        kind = _kind(raw)
        params = parameters(raw, earlier)
        if kind == "flat":
            row["flat_skipped"] += 1
        else:
            form, peak, _body = _pick(raw, kind, earlier)
            other, _peak, _params = s10._pick(raw, kind, earlier)
            if form != other:
                row["disagree"].append(f"t={end} {key} installed {form} copy {other}")
            if kind == "mad" and form != "none":
                row["peaks"].append((peak, key))
        raw_hold = hold.get(key)
        if raw_hold is None:
            continue
        uniq = _unique(raw_hold)
        if uniq.size < 2:
            continue
        gaze = _project(uniq, *params)
        ok = not (np.any(np.diff(np.round(gaze, 8)) == 0) or np.any(np.diff(gaze.astype(np.float32)) == 0))
        row["held"] += 1
        row["kept"] += ok
        if not ok:
            row["notes"].append(f"t={end} {key} holdout merge {_label(raw, params)}")
    return row


def _depth(end: int) -> list[dict]:
    return A8._depth_window(end)


def _streams(n: int) -> list:
    return [(group, key, stamps, values) for group, key, stamps, values in A8._streams(n)]


def _known() -> list[str]:
    out = ["known series through parameters()/apply(), minute cuts"]
    for key, lo, hi in (("deal_trade_id", 175, 179), ("deal_trade_id", 175, 180), ("depth_version", 194, 199), ("deal_ts_ns", 175, 180)):
        fit = A8._join(lo, hi, {key})[key]
        past = A8._join(0, lo, {key})[key]
        params = parameters(fit, past)
        whole = _unique(np.concatenate([past, fit]))
        gaze = np.array([apply(v, params) for v in whole])
        fit_gaze = _project(_unique(fit), *params)
        n32 = int(np.sum(np.diff(gaze.astype(np.float32)) == 0))
        out.append(
            f"  {key} [{lo},{hi}): label {_label(fit, params)} center {params[1]:.10g} scale {params[2]:.6g} "
            f"fit_peak {np.max(np.abs(fit_gaze)):.4g} tape_peak {np.max(np.abs(gaze)):.4g} tape_distinct {whole.size} merged_float32 {n32}"
        )
    return out


def main() -> None:
    n = A8._minutes()
    lines = [f"cache {A8.CACHE} minutes {n}"]
    lines.extend(_known())
    lines.extend(A8._pair(n))
    print("\n".join(lines), flush=True)

    with ProcessPoolExecutor(max_workers=64) as pool:
        step6 = list(pool.map(_step6, range(5, n + 1, 5)))
        ends = list(range(10, n + 1, 5)) + ([n] if n % 5 else [])
        depth = [row for rows in pool.map(_depth, ends) for row in rows]
        scans = list(pool.map(_scan_key, _streams(n)))

    held = sum(r["held"] for r in step6)
    kept = sum(r["kept"] for r in step6)
    ratios = [(min(r["peaks"])[0] / max(r["peaks"])[0], r["end"], min(r["peaks"]), max(r["peaks"])) for r in step6 if r["peaks"]]
    worst = min(ratios)
    lines.append("")
    lines.append(
        f"step6 windows {len(step6)} holdout {kept}/{held} peak_fail {sum(1 for r in ratios if r[0] < 0.1)} "
        f"worst ratio {worst[0]:.4g} at t={worst[1]} ({worst[2][1]} {worst[2][0]:.4g} / {worst[3][1]} {worst[3][0]:.4g}) "
        f"flat fits skipped by schritt10 {sum(r['flat_skipped'] for r in step6)}"
    )
    disagree = [d for r in step6 for d in r["disagree"]]
    lines.append(f"installed picker vs schritt10 copy: {len(disagree)} disagreements")
    lines.extend("  " + d for d in disagree[:10])
    lines.extend("  " + note for r in step6 for note in r["notes"][:3])

    lines.append("")
    bad = [r for r in depth if r["n8"] or r["n32"]]
    lines.append(f"depth 5-minute cuts {len(ends)}, fits {len(depth)}, merging fits {len(bad)}")
    for r in sorted(bad, key=lambda r: -max(r["n8"], r["n32"]))[:5]:
        lines.append(f"  t={r['end']} {r['key']} {r['path']} {r['params'][0]} merged8 {r['n8']} merged32 {r['n32']}/{r['distinct']} e.g. {r['ex32'] or r['ex8']}")

    lines.append("")
    lines.append("every lookback, deal ticker index fair funding (stamp = own ts in ms)")
    for r in sorted(scans, key=lambda r: (-r["hit32"] - r["hit8"], r["key"])):
        body = "" if r["span_body"] is None else f" span_body_mad_min {r['span_body'][0]:.3g} at {r['span_body'][1]}"
        lines.append(
            f"  {r['key']}: lookbacks {r['lines']} paths {r['paths']} over_2^23 {r['over']} "
            f"hit8 {r['hit8']} hit32 {r['hit32']} flat_with_moving_past {r['flat_past_moving']} "
            f"loudest {r['loud'][0]:.4g} ({r['loud'][2]}){body}"
        )
        if r["worst"]:
            score, line, label, params, n8, n32, size, left, right, g64, g32 = r["worst"]
            lines.append(
                f"    worst line {line} {label} params {params[0]} {params[1]!r} {params[2]!r} {params[3]!r} "
                f"merged8 {n8} merged32 {n32}/{size} e.g. {left!r} {right!r} gaze {g64!r} float32 {g32!r}"
            )
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

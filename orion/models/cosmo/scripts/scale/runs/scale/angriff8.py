"""Attack on the step 8 scale, on the tape the gaze maps. Cache only.

Four places a distinct raw value can still merge:
1. ``net.see`` stores the gaze as float32. The legal cut is 8 decimals in float64.
2. A series flat in the lookback gets ``asinh`` of the level without looking at ``past``.
3. The dust bound ``1e-8*|median|`` is 18 s on a ns clock.
4. When no form separates the tape, ``parameters`` falls back to ``_flat`` of the window.

Deal, ticker, index, fair, funding: a line at every print stamp and at every
stamp + 300001 ms, so every distinct lookback the gaze can see is fit once.
The stamp is the series' own ``*_ts_ns`` in ms, because the cache holds no
receive stamp. Depth: 5-minute minute cuts. Step 6 windows: holdout and peak
recomputed here.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound import look
from orion.models.cosmo.hound.scale import _fitted, _kind, _pick, _project, _unique, apply, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "angriff8.txt"
CACHE = Path("/tmp/starbit-skala-2")
BEGIN = 1796820060168
MINUTE = 60_000
LOOK_MS = look.LOOKBACK_MS
PAIR = (1796821557603000000.0, 1796821557604000000.0)
GROUPS = ("deal", "ticker", "index", "fair", "funding")


def _read(minute: int) -> dict[str, np.ndarray]:
    path = CACHE / f"m{minute:04d}.npz"
    if path.stat().st_size == 0:
        return {}
    with np.load(path) as data:
        return {key: np.asarray(data[key], dtype=np.float64) for key in data.files}


def _minutes() -> int:
    return len(sorted(CACHE.glob("m[0-9][0-9][0-9][0-9].npz")))


def _join(lo: int, hi: int, keys=None) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for minute in range(max(lo, 0), hi):
        for key, values in _read(minute).items():
            if keys is None or key in keys:
                parts.setdefault(key, []).append(values)
    return {key: np.concatenate(values) for key, values in parts.items()}


def _merges(whole: np.ndarray, params) -> tuple[int, int, int | None, int | None]:
    """Adjacent distinct values merged at round 8 and at float32, with the first index of each."""
    gaze = _project(whole, *params)
    same8 = np.flatnonzero(np.diff(np.round(gaze, 8)) == 0)
    same32 = np.flatnonzero(np.diff(gaze.astype(np.float32)) == 0)
    return (
        int(same8.size),
        int(same32.size),
        int(same8[0]) if same8.size else None,
        int(same32[0]) if same32.size else None,
    )


def _path(recent: np.ndarray, past: np.ndarray | None, params) -> str:
    kind = _kind(recent)
    if kind == "flat":
        moving = _unique(recent).size > 1
        return "flat_dust" if moving else ("flat_past" if past is not None and past.size else "flat")
    if params[0] in ("asinh", "log1p") and params[1:] == (0.0, 1.0, 1.0):
        return "none"
    if params[0] == "affine" and params[1:] == (0.0, 1.0, 1.0):
        return "none"
    return kind


def _scan_key(task) -> dict:
    group, key, stamps, values = task
    order = np.argsort(stamps, kind="mergesort")
    stamps = stamps[order]
    values = values[order]
    lines = np.unique(np.concatenate([stamps, stamps + LOOK_MS + 1]))
    lines = lines[lines <= stamps[-1]]
    out = {"key": key, "lines": 0, "hit8": 0, "hit32": 0, "pairs32": 0, "paths": {}, "worst8": None, "worst32": None, "loud": (0.0, None, None)}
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
        whole = _unique(values[:hi])
        n8, n32, at8, at32 = _merges(whole, params)
        path = _path(recent, past, params)
        out["lines"] += 1
        out["paths"][path] = out["paths"].get(path, 0) + 1
        peak = float(np.max(np.abs(_project(whole, *params))))
        if peak > out["loud"][0]:
            out["loud"] = (peak, int(line), (path, params[0]))
        if n8:
            out["hit8"] += 1
            if out["worst8"] is None or n8 > out["worst8"][0]:
                out["worst8"] = (n8, int(line), path, params, float(whole[at8]), float(whole[at8 + 1]), whole.size)
        if n32:
            out["hit32"] += 1
            out["pairs32"] = max(out["pairs32"], n32)
            if out["worst32"] is None or n32 > out["worst32"][0]:
                out["worst32"] = (n32, int(line), path, params, float(whole[at32]), float(whole[at32 + 1]), whole.size)
    return out


def _streams(n: int) -> list:
    stamps: dict[str, list[np.ndarray]] = {group: [] for group in GROUPS}
    values: dict[str, list[np.ndarray]] = {}
    for minute in range(n):
        data = _read(minute)
        for group in GROUPS:
            clock = data.get(f"{group}_ts_ns")
            if clock is None:
                continue
            stamps[group].append(np.floor(clock / 1e6).astype(np.int64))
            for key, column in data.items():
                if key == group or key.startswith(group + "_"):
                    values.setdefault(key, []).append(column)
    tasks = []
    for key, parts in values.items():
        group = next(g for g in GROUPS if key == g or key.startswith(g + "_"))
        tasks.append((group, key, np.concatenate(stamps[group]), np.concatenate(parts)))
    return tasks


def _depth_window(end: int) -> list[dict]:
    keys = None
    recent = _join(end - 5, end)
    past = _join(0, end - 5)
    rows = []
    for key, raw in recent.items():
        if not key.startswith("depth"):
            continue
        earlier = past.get(key)
        params = parameters(raw, earlier)
        whole = _unique(raw if earlier is None else np.concatenate([earlier, raw]))
        n8, n32, at8, at32 = _merges(whole, params)
        rows.append({
            "end": end, "key": key, "path": _path(raw, earlier, params), "params": params, "n8": n8, "n32": n32,
            "distinct": whole.size,
            "ex32": None if at32 is None else (float(whole[at32]), float(whole[at32 + 1])),
            "ex8": None if at8 is None else (float(whole[at8]), float(whole[at8 + 1])),
        })
    del keys
    return rows


def _step6_window(end: int) -> dict:
    fit = _join(end - 5, end - 1)
    past = _join(0, end - 5)
    hold = _join(end - 1, end)
    row = {"end": end, "held": 0, "kept8": 0, "kept32": 0, "peaks": [], "flat_moving_hold": 0, "notes": []}
    for key, raw in fit.items():
        earlier = past.get(key)
        params = parameters(raw, earlier)
        kind = _kind(raw)
        if kind == "mad":
            form, peak, _body = _pick(raw, kind, earlier)
            if form != "none":
                row["peaks"].append((peak, key))
        raw_hold = hold.get(key)
        if raw_hold is None:
            continue
        uniq = _unique(raw_hold)
        if uniq.size < 2:
            continue
        if kind == "flat":
            row["flat_moving_hold"] += 1
        gaze = _project(uniq, *params)
        row["held"] += 1
        ok8 = not np.any(np.diff(np.round(gaze, 8)) == 0)
        ok32 = not np.any(np.diff(gaze.astype(np.float32)) == 0)
        row["kept8"] += ok8
        row["kept32"] += ok32
        if not ok8:
            row["notes"].append(f"t={end} {key} holdout merge round8 {params[0]}")
        if not ok32:
            row["notes"].append(f"t={end} {key} holdout merge float32 {params[0]}")
    return row


def _pair(n: int) -> list[str]:
    out = ["pair through look._fit, line 1796830860167"]
    keys = ("deal_ts_ns", "deal_cts_ns")
    line = BEGIN + 180 * MINUTE - 1
    for cut in ("minute", "exchange_ms"):
        events = []
        for minute in range(180):
            data = _read(minute)
            if "deal_ts_ns" not in data:
                continue
            clock = data["deal_ts_ns"]
            for key in keys:
                for index, raw in enumerate(data[key]):
                    stamp = BEGIN + minute * MINUTE if cut == "minute" else int(clock[index] // 1e6)
                    events.append((stamp, key, float(raw), key))
        events = [event for event in events if event[0] <= line]
        fitted = look._fit(events, line)
        for key in keys:
            params = fitted[key]
            recent = [raw for stamp, _t, raw, name in events if name == key and stamp >= line - LOOK_MS]
            g = [apply(value, params) for value in PAIR]
            g32 = np.array(g, dtype=np.float32)
            out.append(
                f"  {cut} {key}: recent {len(recent)} distinct {_unique(np.array(recent)).size} kind {params[0]} "
                f"scale {params[2]:.6g} divisor {params[3]:.6g} gaze {g[0]!r} {g[1]!r} gap {g[1] - g[0]:.3e} "
                f"round8 {'same' if round(g[0], 8) == round(g[1], 8) else 'apart'} "
                f"float32 {float(g32[0])!r} {float(g32[1])!r} {'same' if g32[0] == g32[1] else 'apart'}"
            )
    return out


def main() -> None:
    n = _minutes()
    lines = [f"cache {CACHE} minutes {n}"]
    lines.extend(_pair(n))
    print("\n".join(lines), flush=True)

    with ProcessPoolExecutor(max_workers=64) as pool:
        step6 = list(pool.map(_step6_window, range(5, n + 1, 5)))
        depth_ends = list(range(10, n + 1, 5)) + ([n] if n % 5 else [])
        depth = [row for rows in pool.map(_depth_window, depth_ends) for row in rows]
        scans = list(pool.map(_scan_key, _streams(n)))

    held = sum(row["held"] for row in step6)
    kept8 = sum(row["kept8"] for row in step6)
    kept32 = sum(row["kept32"] for row in step6)
    peak_fail = []
    for row in step6:
        if row["peaks"]:
            low, high = min(row["peaks"]), max(row["peaks"])
            if low[0] / high[0] < 0.1:
                peak_fail.append(f"t={row['end']} {low[1]} {low[0]:.4g} / {high[1]} {high[0]:.4g}")
    worst_ratio = min(
        (min(row["peaks"])[0] / max(row["peaks"])[0], row["end"]) for row in step6 if row["peaks"]
    )
    lines.append("")
    lines.append(
        f"step6 windows {len(step6)} holdout round8 {kept8}/{held} float32 {kept32}/{held} "
        f"flat fit with moving holdout {sum(r['flat_moving_hold'] for r in step6)} "
        f"peak_fail {len(peak_fail)} worst peak ratio {worst_ratio[0]:.4g} at t={worst_ratio[1]}"
    )
    lines.extend(peak_fail[:10])
    lines.extend(note for row in step6 for note in row["notes"][:3])

    lines.append("")
    lines.append(f"depth 5-minute cuts {len(depth_ends)}, fits {len(depth)}")
    bad8 = [row for row in depth if row["n8"]]
    bad32 = [row for row in depth if row["n32"]]
    lines.append(f"  round8 merges in {len(bad8)} fits, float32 merges in {len(bad32)} fits")
    for row in sorted(bad8, key=lambda r: -r["n8"])[:5]:
        lines.append(f"  round8 t={row['end']} {row['key']} {row['path']} {row['params'][0]} merged {row['n8']}/{row['distinct']} e.g. {row['ex8']}")
    for row in sorted(bad32, key=lambda r: -r["n32"])[:8]:
        lines.append(
            f"  float32 t={row['end']} {row['key']} {row['path']} {row['params'][0]} scale {row['params'][2]:.6g} "
            f"merged {row['n32']}/{row['distinct']} e.g. {row['ex32']!r}"
        )

    lines.append("")
    lines.append("every lookback for deal, ticker, index, fair, funding (stamp = own ts in ms)")
    for row in sorted(scans, key=lambda r: (-r["hit8"], -r["pairs32"], r["key"])):
        text = f"  {row['key']}: lookbacks {row['lines']} paths {row['paths']} round8_hit {row['hit8']} float32_hit {row['hit32']} max_float32_merged {row['pairs32']} loudest {row['loud'][0]:.4g} {row['loud'][2]}"
        lines.append(text)
        for label in ("worst8", "worst32"):
            got = row[label]
            if got:
                count, line, path, params, left, right, size = got
                lines.append(
                    f"    {label} line {line} {path} {params[0]} center {params[1]:.10g} scale {params[2]:.6g} "
                    f"divisor {params[3]:.6g} merged {count}/{size} e.g. {left!r} {right!r}"
                )
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

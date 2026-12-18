"""The step-3 rule on the whole reach, at several lookbacks.

The last minute of each window is held out of the fit and scaled with the
fit. A moving holdout whose spread falls outside [0.1, 10] is a stale scale.
SAN's claim that one statistic for the whole instance is too coarse is the
reason the cumulative prefix is in the comparison. No future-slice network
is fit. The gaze code is not changed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.look import _events
from orion.models.cosmo.tape import Tape
from orion.orchestration.along import _Sides, _messages
from orion.orchestration.run import SYMBOL, run

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace/starbit")
OUT = HERE / "alles.txt"
CACHE = Path("/tmp/starbit-skala")
BEGIN = 1796820060168
END = 1796826602960
MINUTE = 60_000
LOOKBACKS = (5, 15, 30, 60, 0)
STRIDE = 5
BAND = (0.1, 10.0)


def _regel():
    spec = importlib.util.spec_from_file_location("skala_regel", HERE / "regel.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["skala_regel"] = module
    spec.loader.exec_module(module)
    return module


def _schritt3():
    spec = importlib.util.spec_from_file_location("skala_schritt3", HERE / "schritt3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    regel = _regel()
    step = _schritt3()
    regel._selfcheck()
    bins = _bins(regel)
    lines = [
        f"reach [{BEGIN}, {END}) minutes {len(bins)}",
        "rule step3, hold out the last minute, band [0.1, 10], shorter lookback wins a tie",
    ]
    scored = []
    for look in LOOKBACKS:
        row = _look(regel, step, bins, look)
        scored.append(row)
        lines.append(row["head"])
        lines.extend(row["fails"])
        lines.append(row["flips"])
    lines.append(_choose(scored))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _bins(regel) -> list[dict[str, np.ndarray]]:
    n = (END - BEGIN + MINUTE - 1) // MINUTE
    mark = CACHE / "manifest.json"
    if mark.is_file():
        saved = json.loads(mark.read_text(encoding="utf-8"))
        if saved.get("begin") == BEGIN and saved.get("end") == END and saved.get("minutes") == n:
            print(f"cache {n} minutes", flush=True)
            return [_read(i) for i in range(n)]
    regel._env(ROOT / ".env")
    tape = Tape()
    names = _Sides()
    rows = 0
    started = time.time()
    for _name, batch in run((BEGIN, END), SYMBOL):
        rows += batch.num_rows
        for message in names.take(_messages(_name, batch, SYMBOL)):
            tape.append(message)
        del batch
        if rows % 500_000 < 20_000:
            print(f"rows {rows} sec {time.time() - started:.0f}", flush=True)
    print(f"rows {rows} read sec {time.time() - started:.0f}", flush=True)
    events = _events(tape, END)
    del tape
    print(f"events {len(events)}", flush=True)
    groups: list[dict[str, list[float]]] = [{} for _ in range(n)]
    for stamp, _token, raw, key in events:
        minute = (int(stamp) - BEGIN) // MINUTE
        if minute < 0 or minute >= n:
            continue
        groups[minute].setdefault(key, []).append(float(raw))
    del events
    CACHE.mkdir(parents=True, exist_ok=True)
    bins = []
    for minute, series in enumerate(groups):
        arrays = {key: np.asarray(values, dtype=np.float64) for key, values in series.items()}
        _write(minute, arrays)
        bins.append(arrays)
    mark.write_text(json.dumps({"begin": BEGIN, "end": END, "minutes": n}), encoding="utf-8")
    print(f"cached {n} minutes sec {time.time() - started:.0f}", flush=True)
    return bins


def _write(minute: int, arrays: dict[str, np.ndarray]) -> None:
    path = CACHE / f"m{minute:04d}.npz"
    if arrays:
        np.savez(path, **arrays)
    else:
        path.write_bytes(b"")


def _read(minute: int) -> dict[str, np.ndarray]:
    path = CACHE / f"m{minute:04d}.npz"
    if path.stat().st_size == 0:
        return {}
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def _join(bins: list[dict[str, np.ndarray]], lo: int, hi: int) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for minute in range(lo, hi):
        for key, values in bins[minute].items():
            parts.setdefault(key, []).append(values)
    return {key: values[0] if len(values) == 1 else np.concatenate(values) for key, values in parts.items()}


def _look(regel, step, bins, look: int) -> dict:
    name = "all" if look == 0 else str(look)
    windows = 0
    passed = 0
    held = 0
    inside = 0
    flat_broke = 0
    fails = []
    loud: dict[str, list[str]] = {}
    forms: dict[str, list[str]] = {}
    other = 0
    mad_n = 0
    for end in range(STRIDE, len(bins) + 1, STRIDE):
        if look != 0 and end < look:
            continue
        fit_hi = end - 1
        fit_lo = 0 if look == 0 else end - look
        if fit_hi <= fit_lo:
            continue
        fit = _join(bins, fit_lo, fit_hi)
        hold = _join(bins, fit_hi, end)
        windows += 1
        picks, _detail, summary, ok = step._slice(regel, fit)
        if ok:
            passed += 1
        else:
            fails.append(f"{name} t={end} FAIL {summary}")
        for key, pick in picks.items():
            unit, _form = pick.split(":", 1)
            loud.setdefault(key, []).append(unit)
            forms.setdefault(key, []).append(pick)
            if unit == "mad" and not pick.endswith(":asinh_median"):
                other += 1
                mad_n += 1
            elif unit == "mad":
                mad_n += 1
            raw_hold = hold.get(key)
            if raw_hold is None or raw_hold.size < 2:
                continue
            if unit == "flat":
                if float(raw_hold.std()) > 0.0:
                    flat_broke += 1
                continue
            if unit not in ("mad", "std"):
                continue
            form = pick.split(":", 1)[1]
            raw_fit = fit.get(key)
            if raw_fit is None:
                continue
            got = regel._fitted(raw_fit, form, unit)
            if got is None:
                continue
            gaze = _on(raw_hold, got[1], got[2], got[3], got[4])
            if gaze is None or float(np.std(raw_hold)) == 0.0:
                continue
            spread = regel._mad(gaze) if unit == "mad" else float(gaze.std())
            held += 1
            if BAND[0] <= spread <= BAND[1]:
                inside += 1
            else:
                fails.append(f"{name} t={end} {key} holdout {spread:.4g}")
        print(f"look {name} t={end} {'pass' if ok else 'FAIL'} held {inside}/{held}", flush=True)
    rate = inside / held if held else 0.0
    head = (
        f"look {name} windows {windows} pass {passed} holdout {inside}/{held} rate {rate:.4g} "
        f"flat_then_moved {flat_broke} mad_not_median {other}/{mad_n}"
    )
    return {
        "name": name,
        "look": look,
        "windows": windows,
        "passed": passed,
        "rate": rate,
        "held": held,
        "head": head,
        "fails": fails[:40],
        "flips": _flips(name, loud, forms),
        "ok": windows > 0 and passed == windows,
    }


def _flips(name: str, loud: dict[str, list[str]], forms: dict[str, list[str]]) -> str:
    loud_n = 0
    form_n = 0
    for key, units in loud.items():
        if len({unit for unit in units if unit in ("mad", "std", "flat")}) > 1:
            loud_n += 1
        names = forms.get(key, [])
        if len(set(names)) > 1:
            form_n += 1
    return f"look {name} series {len(loud)} loudness_flip {loud_n} form_flip {form_n}"


def _on(raw: np.ndarray, kind: str, center: float, scale: float, divisor: float) -> np.ndarray | None:
    if scale == 0.0 or divisor == 0.0 or not np.isfinite(scale) or not np.isfinite(divisor):
        return None
    if kind == "affine":
        return (raw - center) / scale / divisor
    if kind == "div":
        return raw / scale / divisor
    if kind == "asinh_z":
        return np.arcsinh((raw - center) / scale) / divisor
    if kind == "asinh":
        return np.arcsinh(raw) / divisor
    return None


def _choose(scored: list[dict]) -> str:
    eligible = [row for row in scored if row["ok"]]
    if not eligible:
        return "chosen none"
    def length(row: dict) -> int:
        return row["look"] if row["look"] else 10**9

    best = max(eligible, key=lambda row: (row["rate"], -length(row)))
    return f"chosen lookback {best['name']} rate {best['rate']:.4g}"


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

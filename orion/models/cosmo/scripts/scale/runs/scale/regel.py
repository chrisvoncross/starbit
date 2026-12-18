"""Window scale rule. The gaze code is not changed.

The widest neighbor gap rewards the smallest divisor. Dividing a robust
result by its own std puts that divisor back. This script ranks the value
the model would see after one loudness, either MAD or std, and then keeps
the loudness whose worse joint ratio is higher.

A form is legal when the raw value comes back and distinct raw values stay
distinct. Absolute rebuild error may be 1e-4. Above magnitude 1, a relative
error of 1e-9 is also legal: asinh(1e12) misses by ~1e-3 absolute and ~1e-15
relative.

Brittle: the inner scale or the loudness divisor jumps by 10x or more after
the outer 0.1 percent of deviations is clipped.

Flat series are not forced onto 1. asinh, else log1p, else raw.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.look import _events
from orion.models.cosmo.tape import Tape
from orion.orchestration.along import _Sides, _messages
from orion.orchestration.run import SYMBOL, _env, run

ROOT = Path("/workspace/starbit")
OUT = Path(__file__).resolve().parent / "regel.txt"
SLICES = (
    ("first", 1796820060168, 1796820360168),
    ("last", 1796821262717, 1796821562717),
)
MOVING = ("median", "mean", "asinh_median", "asinh_mean", "min", "zero", "asinh_level")
UNITS = ("mad", "std")
BRITTLE = 10.0
# A 0.1% tail is at least one point only from n = 1000. Below that the cut is the maximum, and a short sample looks brittle because one point is the whole spread.
BAR = 0.1


def main() -> None:
    _selfcheck()
    _env(ROOT / ".env")
    lines = [
        "rule mad-or-std loudness, smallest peak, 5% peak tie, 1% body tie, simpler wins",
        "pass: both slices same unit and worse ratio >= 0.1",
    ]
    verdicts: dict[str, dict] = {}
    chosen: dict[str, dict[str, str]] = {}
    for name, begin, end in SLICES:
        groups, rows, events = _load(begin, end)
        lines.append(f"slice {name} rows {rows} series {len(groups)} events {events}")
        verdict = _judge(groups)
        verdicts[name] = verdict
        chosen[name] = _chosen(groups, verdict["unit"])
        lines.extend(_report(name, groups, verdict))
        for frac in (1 / 3, 2 / 3):
            prefix = {key: values[: max(2, int(len(values) * frac))] for key, values in groups.items()}
            early = _judge(prefix)
            lines.append(
                f"{name} prefix {frac:.2f} unit {early['unit']} worse {early['worse']:.4g}"
            )
    lines.append(_settle(verdicts))
    lines.append(_form_flips(chosen, verdicts))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _load(begin: int, end: int) -> tuple[dict[str, list[float]], int, int]:
    tape = Tape()
    names = _Sides()
    rows = 0
    for name, batch in run((begin, end), SYMBOL):
        rows += batch.num_rows
        for message in names.take(_messages(name, batch, SYMBOL)):
            tape.append(message)
        del batch
    events = _events(tape, end)
    groups: dict[str, list[float]] = {}
    for _stamp, _token, raw, key in events:
        groups.setdefault(key, []).append(raw)
    return groups, rows, len(events)


def _mad(values: np.ndarray) -> float:
    center = float(np.median(values))
    return float(np.median(np.abs(values - center)))


def _base(raw: np.ndarray, form: str) -> tuple[np.ndarray, str, float, float] | None:
    if form == "median":
        center = float(np.median(raw))
        scale = _mad(raw)
        kind = "affine"
        mapped = None if scale == 0.0 else (raw - center) / scale
    elif form == "mean":
        center = float(raw.mean())
        scale = float(raw.std())
        kind = "affine"
        mapped = None if scale == 0.0 else (raw - center) / scale
    elif form == "min":
        center = float(raw.min())
        scale = float(raw.max()) - center
        kind = "affine"
        mapped = None if scale == 0.0 else (raw - center) / scale
    elif form == "zero":
        center = 0.0
        scale = float(np.mean(np.abs(raw)))
        kind = "div"
        mapped = None if scale == 0.0 else raw / scale
    elif form == "asinh_median":
        center = float(np.median(raw))
        scale = _mad(raw)
        kind = "asinh_z"
        mapped = None if scale == 0.0 else np.arcsinh((raw - center) / scale)
    elif form == "asinh_mean":
        center = float(raw.mean())
        scale = float(raw.std())
        kind = "asinh_z"
        mapped = None if scale == 0.0 else np.arcsinh((raw - center) / scale)
    elif form == "asinh_level":
        center, scale, kind = 0.0, 1.0, "asinh"
        mapped = np.arcsinh(raw)
    else:
        raise ValueError(form)
    if mapped is None or not np.isfinite(scale) or not np.all(np.isfinite(mapped)):
        return None
    return mapped, kind, center, scale


def _divisor(mapped: np.ndarray, unit: str) -> float | None:
    scale = _mad(mapped) if unit == "mad" else float(mapped.std())
    if scale == 0.0 or not np.isfinite(scale):
        return None
    return scale


def _rebuild(gaze: np.ndarray, kind: str, center: float, scale: float, divisor: float) -> np.ndarray:
    inner = gaze * divisor
    if kind == "affine":
        return inner * scale + center
    if kind == "div":
        return inner * scale
    if kind == "asinh_z":
        return np.sinh(inner) * scale + center
    return np.sinh(inner)


def _legal(raw: np.ndarray, gaze: np.ndarray, back: np.ndarray) -> bool:
    err = float(np.max(np.abs(back - raw)))
    span = float(np.max(np.abs(raw)))
    if err > 1e-4 and not (span > 1.0 and err / span <= 1e-9):
        return False
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = gaze[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    got_u = gots[keep]
    if len(got_u) <= 1:
        return True
    _uniq, counts = np.unique(np.round(got_u, 8), return_counts=True)
    return bool(np.all(counts == 1))


def _body(raw: np.ndarray, gaze: np.ndarray) -> float:
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = gaze[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    got_u = gots[keep]
    if len(got_u) <= 1:
        return 0.0
    return float(np.median(np.abs(np.diff(got_u))))


def _peak(gaze: np.ndarray) -> float:
    return float(np.max(np.abs(gaze)))


def _brittle(raw: np.ndarray, form: str, unit: str) -> bool:
    if len(raw) < 1000:
        return False
    base = _base(raw, form)
    if base is None:
        return True
    _mapped, _kind, center, scale = base
    divisor = _divisor(base[0], unit)
    if divisor is None:
        return True
    if form == "asinh_level":
        center = float(np.median(raw))
    dev = np.abs(raw - center)
    cap = float(np.quantile(dev, 0.999))
    kept = raw[dev <= cap]
    if len(kept) < 2:
        return False
    clipped = _base(kept, form)
    if clipped is None:
        return True
    clipped_div = _divisor(clipped[0], unit)
    if clipped_div is None:
        return True
    scales = ((scale, clipped[3]), (divisor, clipped_div))
    for left, right in scales:
        if left == 0.0 or right == 0.0:
            return True
        if max(left, right) / min(left, right) >= BRITTLE:
            return True
    return False


def _gaze(raw: np.ndarray, form: str, unit: str) -> np.ndarray | None:
    got = _fitted(raw, form, unit)
    if got is None:
        return None
    gaze, _kind, _center, _scale, _divisor, back = got
    if not _legal(raw, gaze, back):
        return None
    return gaze


def _fitted(raw: np.ndarray, form: str, unit: str):
    base = _base(raw, form)
    if base is None:
        return None
    mapped, kind, center, scale = base
    divisor = _divisor(mapped, unit)
    if divisor is None:
        return None
    gaze = mapped / divisor
    back = _rebuild(gaze, kind, center, scale, divisor)
    if not np.all(np.isfinite(back)):
        return None
    return gaze, kind, center, scale, divisor, back


def _pick_moving(raw: np.ndarray, unit: str) -> tuple[str, float, float]:
    best = None
    for order, form in enumerate(MOVING):
        if _brittle(raw, form, unit):
            continue
        got = _fitted(raw, form, unit)
        if got is None:
            continue
        gaze = got[0]
        back = got[5]
        if not _legal(raw, gaze, back):
            continue
        row = {"form": form, "peak": _peak(gaze), "body": _body(raw, gaze), "order": order}
        if _better(row, best):
            best = row
    if best is None:
        return "none", 0.0, 0.0
    return best["form"], best["peak"], best["body"]


def _better(row: dict, best: dict | None) -> bool:
    if best is None:
        return True
    if row["peak"] < best["peak"] * 0.95:
        return True
    if best["peak"] < row["peak"] * 0.95:
        return False
    if row["body"] > best["body"] * 1.01:
        return True
    if best["body"] > row["body"] * 1.01:
        return False
    return row["order"] < best["order"]


def _pick_flat(raw: np.ndarray) -> tuple[str, float]:
    for form, kind, center, scale, mapped in (
        ("asinh", "asinh", 0.0, 1.0, np.arcsinh(raw)),
        ("log1p", "log1p", 0.0, 1.0, np.sign(raw) * np.log1p(np.abs(raw))),
        ("raw", "affine", 0.0, 1.0, raw.copy()),
    ):
        back = np.sign(mapped) * np.expm1(np.abs(mapped)) if kind == "log1p" else _rebuild(mapped, kind, center, scale, 1.0)
        if _legal(raw, mapped, back):
            return form, _peak(mapped)
    return "none", 0.0


def _judge(groups: dict[str, list[float]]) -> dict:
    units = {}
    for unit in UNITS:
        peaks = []
        bodies = []
        picks = []
        for key in sorted(groups):
            raw = np.asarray(groups[key], dtype=np.float64)
            if raw.size == 0 or not np.all(np.isfinite(raw)) or float(raw.std()) == 0.0:
                continue
            form, peak, body = _pick_moving(raw, unit)
            if form == "none" or peak == 0.0 or body == 0.0:
                continue
            peaks.append(peak)
            bodies.append(body)
            picks.append(form)
        if not peaks:
            units[unit] = {"worse": 0.0, "body": 0.0, "peak": 0.0, "n": 0, "picks": []}
            continue
        body_ratio = min(bodies) / max(bodies)
        peak_ratio = min(peaks) / max(peaks)
        units[unit] = {
            "worse": min(body_ratio, peak_ratio),
            "body": body_ratio,
            "peak": peak_ratio,
            "n": len(peaks),
            "picks": picks,
        }
    mad = units["mad"]["worse"]
    std = units["std"]["worse"]
    if mad >= std * 0.95:
        chosen = "mad"
    else:
        chosen = "std"
    units["unit"] = chosen
    units["worse"] = units[chosen]["worse"]
    return units


def _report(name: str, groups: dict[str, list[float]], verdict: dict) -> list[str]:
    lines = []
    for unit in UNITS:
        row = verdict[unit]
        tally: dict[str, int] = {}
        for form in row["picks"]:
            tally[form] = tally.get(form, 0) + 1
        counted = " ".join(f"{form} {tally[form]}" for form in sorted(tally))
        lines.append(
            f"{name} {unit} n {row['n']} body {row['body']:.4g} peak {row['peak']:.4g} "
            f"worse {row['worse']:.4g} {counted}"
        )
    lines.append(f"{name} chooses {verdict['unit']} worse {verdict['worse']:.4g}")
    unit = verdict["unit"]
    for key in sorted(groups):
        raw = np.asarray(groups[key], dtype=np.float64)
        if raw.size == 0 or not np.all(np.isfinite(raw)):
            lines.append(f"{name} {key} empty")
            continue
        if float(raw.std()) == 0.0:
            form, peak = _pick_flat(raw)
            lines.append(f"{name} {key} flat n {len(raw)} level {float(raw[0]):.6g} pick {form} peak {peak:.4g}")
            continue
        form, peak, body = _pick_moving(raw, unit)
        lines.append(
            f"{name} {key} n {len(raw)} std {float(raw.std()):.4g} pick {form} peak {peak:.4g} body {body:.4g}"
        )
    return lines


def _chosen(groups: dict[str, list[float]], unit: str) -> dict[str, str]:
    picks = {}
    for key in sorted(groups):
        raw = np.asarray(groups[key], dtype=np.float64)
        if raw.size == 0 or not np.all(np.isfinite(raw)):
            picks[key] = "empty"
        elif float(raw.std()) == 0.0:
            picks[key] = _pick_flat(raw)[0]
        else:
            picks[key] = _pick_moving(raw, unit)[0]
    return picks


def _form_flips(chosen: dict[str, dict[str, str]], verdicts: dict[str, dict]) -> str:
    if verdicts["first"]["unit"] != verdicts["last"]["unit"]:
        return "form flips skipped because the unit differs"
    first = chosen["first"]
    last = chosen["last"]
    keys = sorted(set(first) | set(last))
    flipped = [f"{key} {first.get(key)}->{last.get(key)}" for key in keys if first.get(key) != last.get(key)]
    same = len(keys) - len(flipped)
    head = f"forms settled {same} of {len(keys)}"
    if not flipped:
        return head
    return head + " flips " + "; ".join(flipped)


def _settle(verdicts: dict[str, dict]) -> str:
    first = verdicts["first"]["unit"]
    last = verdicts["last"]["unit"]
    worst = min(verdicts["first"]["worse"], verdicts["last"]["worse"])
    same = first == last
    passed = same and worst >= BAR
    return (
        f"settled unit {first if same else 'none'} worse {worst:.4g} "
        f"{'pass' if passed else 'fail'} first {first} last {last}"
    )


def _selfcheck() -> None:
    rng = np.random.default_rng(0)
    raw = np.concatenate([rng.normal(size=3000), np.array([80.0])])
    mad_asinh = _gaze(raw, "asinh_median", "mad")
    mad_med = _gaze(raw, "median", "mad")
    std_med = _gaze(raw, "median", "std")
    if mad_asinh is None or mad_med is None or std_med is None:
        raise SystemExit("selfcheck: spiked series has no gaze")
    if _peak(mad_asinh) >= _peak(mad_med) * 0.5:
        raise SystemExit("selfcheck: asinh did not cut the spike")
    if _body(raw, std_med) >= _body(raw, mad_med) * 0.5:
        raise SystemExit("selfcheck: std loudness did not shrink the body")
    flat = np.full(4, 1.79682e12)
    form, _peak_flat = _pick_flat(flat)
    if form != "asinh":
        raise SystemExit(f"selfcheck: flat timestamp picked {form}")
    tiny = np.full(3, 0.02)
    form, peak = _pick_flat(tiny)
    if form != "asinh" or abs(peak - float(np.arcsinh(0.02))) > 1e-9:
        raise SystemExit("selfcheck: flat level was erased")
    print("selfcheck ok", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

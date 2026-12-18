"""Per-series scale. Fit on the prints the caller passes. Nothing here drops a print.

Location and scale use each distinct value once. A repeated stamp does not
set them. ``past`` is everything already printed: a form that would merge two
of those values on 8 decimals or in float32 is not used. When the far point
of the fit keeps that separation at peak 2, that linear scale is a candidate.
A positive MAD of the prints picks the MAD unit. MAD zero with a real spread
picks the standard deviation. Float dust on a flat price stays the level.
Brittleness runs only from 1000 points. Measurement: ``scripts/scale/protocol.md``.
"""

from __future__ import annotations

import numpy as np

MOVING = ("median", "mean", "asinh_median", "asinh2_median", "asinh_mean", "min", "zero", "asinh_level")
BRITTLE = 10.0


def parameters(raw: np.ndarray, past: np.ndarray | None = None) -> tuple[str, float, float, float]:
    """Kind, center, inner scale, outer divisor. The raw value rebuilds from these.

    ``past`` is every earlier print of this series. A form that would merge two
    of those values on 8 decimals or in float32 is not used. The statistics
    themselves come only from the distinct values in ``raw``.
    """

    values = np.asarray(raw, dtype=np.float64)
    kind = _kind(values)
    if kind == "flat":
        return _flat(values)
    form, _peak_value, _body = _pick(values, kind, past)
    if form == "none":
        fallback = _least(values, kind, past)
        if fallback is not None:
            return fallback
        return _flat(values)
    if form == "span":
        return _span(values)
    got = _fitted(values, form, kind)
    if got is None:
        return _flat(values)
    _gaze, map_kind, center, scale, divisor, _back = got
    return map_kind, center, scale, divisor


def apply(raw: float, params: tuple[str, float, float, float]) -> float:
    kind, center, scale, divisor = params
    if scale == 0.0 or divisor == 0.0:
        return float(np.arcsinh(raw))
    if kind == "affine":
        return ((raw - center) / scale) / divisor
    if kind == "div":
        return (raw / scale) / divisor
    if kind == "asinh_z":
        return float(np.arcsinh((raw - center) / scale) / divisor)
    if kind == "asinh2":
        return float(np.arcsinh(np.arcsinh((raw - center) / scale)) / divisor)
    if kind == "log1p":
        return float(np.sign(raw) * np.log1p(abs(raw)))
    return float(np.arcsinh(raw) / divisor)


def _kind(raw: np.ndarray) -> str:
    if raw.size == 0 or not np.all(np.isfinite(raw)):
        return "flat"
    center = float(np.median(raw))
    if _mad(raw) > 0.0:
        return "mad"
    spread = float(raw.std())
    if spread == 0.0 or spread <= max(1e-8 * abs(center), 1e-12):
        return "flat"
    return "std"


def _flat(raw: np.ndarray) -> tuple[str, float, float, float]:
    if raw.size == 0:
        return "asinh", 0.0, 1.0, 1.0
    for kind, mapped, back in (
        ("asinh", np.arcsinh(raw), np.sinh(np.arcsinh(raw))),
        ("log1p", np.sign(raw) * np.log1p(np.abs(raw)), np.sign(raw) * np.expm1(np.log1p(np.abs(raw)))),
        ("affine", raw, raw),
    ):
        if _legal(raw, mapped, back if kind != "affine" else raw * 1.0):
            if kind == "log1p":
                return "log1p", 0.0, 1.0, 1.0
            if kind == "affine":
                return "affine", 0.0, 1.0, 1.0
            return "asinh", 0.0, 1.0, 1.0
    return "affine", 0.0, 1.0, 1.0


def _unique(raw: np.ndarray) -> np.ndarray:
    """One copy of each value. A sweep of the same stamp does not own the scale."""

    if raw.size == 0:
        return raw
    ordered = np.sort(raw)
    keep = np.concatenate([[True], np.diff(ordered) > 1e-8])
    return ordered[keep]


def _mad(values: np.ndarray) -> float:
    center = float(np.median(values))
    return float(np.median(np.abs(values - center)))


def _base(raw: np.ndarray, form: str):
    basis = _unique(raw)
    if form == "median":
        center, scale, kind = float(np.median(basis)), _mad(basis), "affine"
        mapped = None if scale == 0.0 else (raw - center) / scale
    elif form == "mean":
        center, scale, kind = float(basis.mean()), float(basis.std()), "affine"
        mapped = None if scale == 0.0 else (raw - center) / scale
    elif form == "min":
        center = float(basis.min())
        scale = float(basis.max()) - center
        kind = "affine"
        mapped = None if scale == 0.0 else (raw - center) / scale
    elif form == "zero":
        center, scale, kind = 0.0, float(np.mean(np.abs(basis))), "div"
        mapped = None if scale == 0.0 else raw / scale
    elif form == "asinh_median":
        center, scale, kind = float(np.median(basis)), _mad(basis), "asinh_z"
        mapped = None if scale == 0.0 else np.arcsinh((raw - center) / scale)
    elif form == "asinh2_median":
        center, scale, kind = float(np.median(basis)), _mad(basis), "asinh2"
        mapped = None if scale == 0.0 else np.arcsinh(np.arcsinh((raw - center) / scale))
    elif form == "asinh_mean":
        center, scale, kind = float(basis.mean()), float(basis.std()), "asinh_z"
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
    basis = _unique(mapped)
    scale = _mad(basis) if unit == "mad" else float(basis.std()) if basis.size else 0.0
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
    if kind == "asinh2":
        return np.sinh(np.sinh(inner)) * scale + center
    return np.sinh(inner)


def _legal(raw: np.ndarray, gaze: np.ndarray, back: np.ndarray) -> bool:
    if raw.size == 0 or not np.all(np.isfinite(back)):
        return False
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


def _brittle(raw: np.ndarray, form: str, unit: str) -> bool:
    if len(raw) < 1000:
        return False
    base = _base(raw, form)
    if base is None:
        return True
    _mapped, _kind_name, center, scale = base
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
    for left, right in ((scale, clipped[3]), (divisor, clipped_div)):
        if left == 0.0 or right == 0.0 or max(left, right) / min(left, right) >= BRITTLE:
            return True
    return False


def _pick(raw: np.ndarray, unit: str, past: np.ndarray | None = None) -> tuple[str, float, float]:
    whole = None
    if past is not None and np.asarray(past).size:
        whole = _unique(np.concatenate([np.asarray(past, dtype=np.float64), raw]))
    best = None
    for order, form in enumerate(MOVING):
        if _brittle(raw, form, unit):
            continue
        got = _fitted(raw, form, unit)
        if got is None or not _legal(raw, got[0], got[5]) or not _separated(raw, got[0]):
            continue
        if whole is not None and not _separated(whole, _project(whole, got[1], got[2], got[3], got[4])):
            continue
        row = {"form": form, "peak": _peak(got[0]), "body": _body(raw, got[0]), "order": order}
        if best is None or _better(row, best):
            best = row
    spanned = _span(raw)
    if spanned is not None:
        gaze = _project(raw, *spanned)
        back = gaze * spanned[2] + spanned[1]
        past_ok = whole is None or _separated(whole, _project(whole, *spanned))
        if _legal(raw, gaze, back) and _separated(raw, gaze) and past_ok:
            row = {"form": "span", "peak": _peak(gaze), "body": _body(raw, gaze), "order": len(MOVING)}
            if best is None or _better(row, best):
                best = row
    if best is None:
        return "none", 0.0, 0.0
    return best["form"], best["peak"], best["body"]


def _least(raw: np.ndarray, unit: str, past: np.ndarray | None) -> tuple[str, float, float, float] | None:
    """Fewest float32 merges on the tape already seen. Used when nothing separates."""

    block = raw if past is None or np.asarray(past).size == 0 else np.concatenate([np.asarray(past, dtype=np.float64), raw])
    whole = _unique(block)
    best = None
    for order, name in enumerate((*MOVING, "span")):
        if name != "span" and _brittle(raw, name, unit):
            continue
        if name == "span":
            params = _span(raw)
            if params is None:
                continue
            gaze = _project(raw, *params)
        else:
            got = _fitted(raw, name, unit)
            if got is None:
                continue
            params = got[1], got[2], got[3], got[4]
            gaze = got[0]
        merged = int(np.sum(np.diff(_project(whole, *params).astype(np.float32)) == 0))
        row = {"form": name, "merged": merged, "peak": _peak(gaze), "body": _body(raw, gaze), "order": order, "params": params}
        if best is None or row["merged"] < best["merged"] or (row["merged"] == best["merged"] and _better(row, best)):
            best = row
    if best is None:
        return None
    return best["params"]


def _span(raw: np.ndarray) -> tuple[str, float, float, float] | None:
    """Affine scale whose fit peak is 2. The far point of the fit sets it."""

    basis = _unique(raw)
    if basis.size < 2:
        return None
    center = float(np.median(basis))
    half = float(np.max(np.abs(basis - center)))
    if half == 0.0:
        return None
    return "affine", center, half / 2.0, 1.0


def _project(raw: np.ndarray, kind: str, center: float, scale: float, divisor: float) -> np.ndarray:
    if scale == 0.0 or divisor == 0.0:
        return np.arcsinh(raw)
    if kind == "affine":
        return ((raw - center) / scale) / divisor
    if kind == "div":
        return (raw / scale) / divisor
    if kind == "asinh_z":
        return np.arcsinh((raw - center) / scale) / divisor
    if kind == "asinh2":
        return np.arcsinh(np.arcsinh((raw - center) / scale)) / divisor
    if kind == "log1p":
        return np.sign(raw) * np.log1p(np.abs(raw))
    return np.arcsinh(raw) / divisor


def _separated(raw: np.ndarray, gaze: np.ndarray) -> bool:
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = gaze[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    got = gots[keep]
    if len(got) <= 1:
        return True
    _rounded, round_counts = np.unique(np.round(got, 8), return_counts=True)
    if not np.all(round_counts == 1):
        return False
    _stored, stored_counts = np.unique(got.astype(np.float32), return_counts=True)
    return bool(np.all(stored_counts == 1))


def _better(row: dict, best: dict) -> bool:
    if row["peak"] < best["peak"] * 0.95:
        return True
    if best["peak"] < row["peak"] * 0.95:
        return False
    if row["body"] > best["body"] * 1.01:
        return True
    if best["body"] > row["body"] * 1.01:
        return False
    return row["order"] < best["order"]

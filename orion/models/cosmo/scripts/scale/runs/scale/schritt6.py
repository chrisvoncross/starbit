"""The installed scale on the longer reach.

A holdout minute is lost only when two distinct raw values land on the same
8-decimal gaze value. A quieter minute is not a loss. A form flip is noise
when the two gazes differ by under 5% RMS. The gaze code is not changed here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.scale import _fitted, _kind, _legal, _pick, apply, parameters

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt6.txt"
BEGIN = 1796820060168
END = 1796831942282
LOOK = 5
STRIDE = 5


def main() -> None:
    _selfcheck()
    # Live depth bound stays 5974. On this reach the worst backward step is 13826.
    # The scale read keeps that row. It does not change the live bound.
    from orion.orchestration import run as orch

    orch.MEASURED_MS = {**orch.MEASURED_MS, "depth": 13826}
    alles = _alles()
    alles.BEGIN = BEGIN
    alles.END = END
    alles.CACHE = Path("/tmp/starbit-skala-2")
    regel = alles._regel()
    bins = alles._bins(regel)
    lines = [f"reach [{BEGIN}, {END}) minutes {len(bins)} installed scale.py"]
    lines.extend(_score(bins))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _alles():
    import importlib.util

    spec = importlib.util.spec_from_file_location("skala_alles", HERE / "alles.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _score(bins) -> list[str]:
    windows = 0
    legal_fail = 0
    peak_fail = 0
    held = 0
    kept = 0
    quiet = 0
    quiet_kept = 0
    flips = 0
    flip_noise = 0
    flat_abs: list[float] = []
    notes = []
    for end in range(STRIDE, len(bins) + 1, STRIDE):
        if end < LOOK:
            continue
        fit = _join(bins, end - LOOK, end - 1)
        hold = _join(bins, end - 1, end)
        windows += 1
        mad_peaks = []
        for key, raw in fit.items():
            kind = _kind(raw)
            if kind == "flat":
                if raw.size:
                    flat_abs.append(abs(float(np.arcsinh(raw[0]))))
                continue
            form, peak, _body = _pick(raw, kind)
            got = None if form == "none" else _fitted(raw, form, kind)
            if got is None or not _legal(raw, got[0], got[5]):
                legal_fail += 1
                notes.append(f"t={end} {key} illegal {form}")
                continue
            if kind == "mad":
                mad_peaks.append(peak)
            if kind == "mad" and form != "asinh_median":
                other = _fitted(raw, "asinh_median", "mad")
                if other is not None and _legal(raw, other[0], other[5]):
                    flips += 1
                    if _rms(got[0], other[0]) < 0.05:
                        flip_noise += 1
            raw_hold = hold.get(key)
            if raw_hold is None or raw_hold.size < 2:
                continue
            gaze = _apply_many(raw_hold, (got[1], got[2], got[3], got[4]))
            distinct = _distinct(raw_hold, gaze)
            if distinct is None:
                continue
            spread = float(np.median(np.abs(gaze - np.median(gaze))))
            held += 1
            if distinct:
                kept += 1
            else:
                notes.append(f"t={end} {key} collision")
            if spread < 0.1:
                quiet += 1
                if distinct:
                    quiet_kept += 1
        if mad_peaks and min(mad_peaks) / max(mad_peaks) < 0.1:
            peak_fail += 1
            notes.append(
                f"t={end} peak {min(mad_peaks) / max(mad_peaks):.4g} "
                f"quiet {min(mad_peaks):.4g} loud {max(mad_peaks):.4g}"
            )
        print(f"t={end} held {kept}/{held} quiet {quiet_kept}/{quiet} flips {flips}", flush=True)
    nonzero = [value for value in flat_abs if value > 0]
    span = (min(nonzero), max(nonzero)) if nonzero else (0.0, 0.0)
    noise = flip_noise / flips if flips else 0.0
    distinct_rate = kept / held if held else 0.0
    return [
        f"windows {windows} legal_fail {legal_fail} peak_fail {peak_fail}",
        f"holdout distinct {kept}/{held} rate {distinct_rate:.4g} quiet {quiet_kept}/{quiet}",
        f"form flips {flips} noise {flip_noise} noise_rate {noise:.4g}",
        f"flat asinh |f| nonzero {len(nonzero)} min {span[0]:.4g} max {span[1]:.4g} zeros {len(flat_abs) - len(nonzero)}",
        "pass"
        if legal_fail == 0 and peak_fail == 0 and distinct_rate >= 0.99
        else "fail",
        *notes[:40],
    ]


def _join(bins, lo: int, hi: int) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for minute in range(lo, hi):
        for key, values in bins[minute].items():
            parts.setdefault(key, []).append(values)
    return {key: values[0] if len(values) == 1 else np.concatenate(values) for key, values in parts.items()}


def _apply_many(raw: np.ndarray, params: tuple[str, float, float, float]) -> np.ndarray:
    kind, center, scale, divisor = params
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


def _distinct(raw: np.ndarray, gaze: np.ndarray) -> bool | None:
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = gaze[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    got_u = gots[keep]
    if len(got_u) <= 1:
        return None
    _uniq, counts = np.unique(np.round(got_u, 8), return_counts=True)
    return bool(np.all(counts == 1))


def _rms(left: np.ndarray, right: np.ndarray) -> float:
    gap = left - right
    denom = float(np.sqrt(np.mean(left * left))) + 1e-12
    return float(np.sqrt(np.mean(gap * gap)) / denom)


def _selfcheck() -> None:
    lone_10 = apply(10.0, parameters(np.array([10.0])))
    lone_20 = apply(20.0, parameters(np.array([20.0])))
    if lone_10 == lone_20:
        raise SystemExit("selfcheck: 10 and 20 collapsed")
    print("selfcheck ok", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

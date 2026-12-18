"""One row per series on the cut ending minute 195, using the installed gaze."""

from __future__ import annotations

import sys

import numpy as np
import torch

from orion.models.cosmo.hound.clock import SERIES, WIDTH, channels
from orion.models.cosmo.hound.scale import _unique, apply, parameters
from orion.models.cosmo.scripts.scale.runs.keys.schritt13 import _net, _token

HERE_OUT = __import__("pathlib").Path(__file__).resolve().parent / "schritt21.txt"
CLOCKS = set(SERIES)


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join

    fit = _join(190, 195)
    past = _join(0, 190)
    net, _wide = _net()
    lines = ["series\tkind\tfit_n\tband_n\tmerges32\tfit_peak\tprefix_peak\tbody_mad\tvalues\tkeys\tok"]
    failed = 0
    for key in sorted(fit):
        row, ok = _row(net, key, fit[key], past.get(key))
        lines.append(row)
        failed += int(not ok)
    lines.append(f"failed {failed}/{len(fit)}")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _row(net, key: str, fit: np.ndarray, past: np.ndarray | None) -> tuple[str, bool]:
    whole = fit if past is None or past.size == 0 else np.concatenate([past, fit])
    distinct = _unique(whole)
    if key in CLOCKS:
        center = float(np.median(_unique(fit)))
        gaze = np.stack([channels(float(x), center) for x in distinct]).astype(np.float32)
        merges = int(np.sum(np.all(np.diff(gaze, axis=0) == 0, axis=1)))
        peak_fit = _peak(_unique(fit), center)
        peak_all = float(np.max(np.abs(gaze)))
        body = _mad(gaze[:, 0])
        values, keys = _key_count(net, _token(key + "_fine"), gaze[:, 0])
        ok = merges == 0 and peak_all <= 2.0
        return (
            f"{key}\tclock\t{fit.size}\t{distinct.size}\t{merges}\t{peak_fit:.4g}\t{peak_all:.4g}\t{body:.4g}\t{values}\t{keys}\t{int(ok)}",
            ok,
        )
    params = parameters(fit, past if past is not None and past.size else None)
    mapped = np.array([apply(float(x), params) for x in distinct], dtype=np.float64)
    gaze = mapped.astype(np.float32)
    merges = int(np.sum(np.diff(gaze) == 0))
    fit_mapped = np.array([apply(float(x), params) for x in _unique(fit)], dtype=np.float64)
    peak_fit = float(np.max(np.abs(fit_mapped))) if fit_mapped.size else 0.0
    peak_all = float(np.max(np.abs(mapped))) if mapped.size else 0.0
    body = _mad(fit_mapped)
    values, keys = _key_count(net, _token(key), gaze)
    flat = _unique(fit).size <= 1
    if flat:
        ok = not (gaze.size > 0 and np.all(np.abs(gaze - 1.0) < 1e-6))
    else:
        ok = merges == 0 and 0.5 <= peak_fit <= 4.0 and peak_all <= 10.0 * max(peak_fit, 1e-6) and body >= 0.1
    kind = params[0] if not flat else "flat"
    return (
        f"{key}\t{kind}\t{fit.size}\t{distinct.size}\t{merges}\t{peak_fit:.4g}\t{peak_all:.4g}\t{body:.4g}\t{values}\t{keys}\t{int(ok)}",
        ok,
    )


def _peak(raw: np.ndarray, center: float) -> float:
    if raw.size == 0:
        return 0.0
    gaze = np.stack([channels(float(x), center) for x in raw])
    return float(np.max(np.abs(gaze)))


def _mad(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def _key_count(net, token: int, values: np.ndarray) -> tuple[int, int]:
    if values.size == 0:
        return 0, 0
    layer = net.decoder.layers[0]
    weight = net.look.weight.detach()
    ones = torch.ones(net.width)
    chunks = []
    with torch.no_grad():
        for lo in range(0, values.size, 50_000):
            part = torch.tensor(np.asarray(values[lo : lo + 50_000], dtype=np.float32)).view(1, -1, 1)
            ids = torch.full((1, part.shape[1]), token, dtype=torch.long)
            hidden = net.embed(ids) * torch.nn.functional.linear(part, weight, ones)
            chunks.append(layer.k(layer.norm1(hidden))[0].numpy())
    keys = np.concatenate(chunks).astype(np.float32)
    packed = np.ascontiguousarray(keys).view(np.dtype((np.void, keys.shape[1] * 4))).ravel()
    return int(values.size), int(np.unique(packed).size)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

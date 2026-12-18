"""How many base-64 digits a book price needs. The key gap is the step-20 grid, not recomputed."""

from __future__ import annotations

import sys

import numpy as np

from orion.models.cosmo.hound.scale import _unique
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _fold, _legal

BOOKS = ("depth_bid", "depth_ask", "depth_bid_size", "depth_ask_size", "depth_version")
LIMIT = 32 * 64**2
HERE_OUT = __import__("pathlib").Path(__file__).resolve().parent / "schritt24.txt"


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join

    fit = _join(190, 195)
    past = _join(0, 190)
    lines = ["series\tgap\tW\tfit_index\tband_index\tlevels_needed\tfour_hold\trebuild_max"]
    for key in BOOKS:
        block = past.get(key)
        whole = fit[key] if block is None or block.size == 0 else np.concatenate([block, fit[key]])
        fit_u = _unique(fit[key])
        band = _unique(whole)
        gaps = np.diff(fit_u)
        gap = float(gaps[gaps > 0].min())
        width = 256.0 * gap
        center = float(np.median(fit_u))
        fit_index, _folded = _fold(fit_u, center, width)
        band_index, _folded = _fold(band, center, width)
        need = _levels(band_index)
        hold = int(np.max(np.abs(band_index))) < LIMIT
        # Rebuild with the installed 2-mid layout only if two levels suffice.
        if need <= 2:
            back = np.array([_back(float(x), center, width) for x in band])
            err = float(np.max(np.abs(back - band)))
            legal = int(_legal(band, back).sum())
        else:
            err = float("nan")
            legal = 0
        lines.append(
            f"{key}\t{gap:.6g}\t{width:.6g}\t{int(fit_index.min())}..{int(fit_index.max())}\t"
            f"{int(band_index.min())}..{int(band_index.max())}\t{need}\t{int(hold)}\t{err:.4g} legal {legal}/{band.size}"
        )
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _levels(index: np.ndarray) -> int:
    q = index.copy()
    levels = 0
    while np.any(np.abs(q) >= 32):
        q = np.floor_divide(q, 64)
        levels += 1
        if levels > 8:
            return levels
    return levels


def _back(raw: float, center: float, width: float) -> float:
    """Invert channels() after scaling the width. channels() uses the clock width, so fold here."""
    offset = raw - center
    index = int((offset + width / 2) // width)
    folded = offset - index * width
    if folded >= width / 2:
        index += 1
        folded -= width
    elif folded < -width / 2:
        index -= 1
        folded += width
    # Match clock.channels digit split, then invert. Fine uses this width, not the clock width.
    fine = folded / (width / 4)
    q = index
    mids = []
    for _ in range(2):
        mids.append((q % 64 - 32) / 16.0)
        q = q // 64
    top = q / 16.0
    restored = int(round(top * 16)) * 64**2
    for k, mid in enumerate(mids):
        restored += (int(round(mid * 16)) + 32) * 64**k
    return center + restored * width + fine * (width / 4)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

"""Every legal form on the nine rows that failed step 21. Nothing is installed."""

from __future__ import annotations

import sys

import numpy as np

from orion.models.cosmo.hound.scale import MOVING, _body, _fitted, _kind, _project, _separated, _span, _unique

FAILED = (
    "deal_size",
    "depth_ask",
    "depth_ask_size",
    "depth_bid",
    "depth_bid_size",
    "depth_version",
    "funding",
    "ticker_funding_rate",
    "ticker_hold_vol",
)
HERE_OUT = __import__("pathlib").Path(__file__).resolve().parent / "schritt22.txt"


def main() -> None:
    from orion.models.cosmo.scripts.scale.runs.scale.angriff8 import _join

    fit = _join(190, 195)
    past = _join(0, 190)
    lines = ["series\tform\tfit_peak\tprefix_peak\tmad\tneighbor\tmerges32\tok"]
    held = 0
    for key in FAILED:
        block = past.get(key)
        whole = fit[key] if block is None or block.size == 0 else np.concatenate([block, fit[key]])
        distinct = _unique(whole)
        fit_u = _unique(fit[key])
        unit = _kind(fit[key])
        found = 0
        for name, params in _forms(fit[key], unit):
            gaze_u = _project(fit_u, *params)
            full = _project(distinct, *params)
            fit_ok = _separated(fit_u, gaze_u)
            past_ok = fit_ok and _separated(distinct, full)
            peak_fit = float(np.max(np.abs(gaze_u)))
            peak_all = float(np.max(np.abs(full)))
            mad = _mad(gaze_u)
            merges = int(np.sum(np.diff(np.sort(full).astype(np.float32)) == 0))
            ok = past_ok and merges == 0 and 0.5 <= peak_fit <= 4.0 and peak_all <= 10.0 * max(peak_fit, 1e-6) and mad >= 0.1
            found += int(ok)
            lines.append(
                f"{key}\t{name}\t{peak_fit:.4g}\t{peak_all:.4g}\t{mad:.4g}\t{_body(fit_u, gaze_u):.4g}\t{merges}\tfit {int(fit_ok)} past {int(past_ok)} {int(ok)}"
            )
        held += int(found > 0)
    lines.append(f"rows with a form {held}/{len(FAILED)}")
    text = "\n".join(lines) + "\n"
    HERE_OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _forms(raw: np.ndarray, unit: str):
    for name in MOVING:
        got = _fitted(raw, name, unit)
        if got is None:
            continue
        yield name, (got[1], got[2], got[3], got[4])
    spanned = _span(raw)
    if spanned is not None:
        yield "span", spanned


def _mad(values: np.ndarray) -> float:
    basis = _unique(values)
    if basis.size <= 1:
        return 0.0
    med = float(np.median(basis))
    return float(np.median(np.abs(basis - med)))


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

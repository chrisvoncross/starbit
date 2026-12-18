"""Per-series scale search on two slices. The gaze code is not changed.

Candidates are the instance-window forms compared for time-series models.
Stats use only prints inside the slice.

- raw
- revin: (x - mean) / std. Kim et al. 2022, the winner in arXiv 2512.02833 on other data.
- asinh_revin: asinh of that. arXiv 2602.06909, visible points only.
- mean_abs: x / mean(|x|). arXiv 2512.02833.
- minmax: (x - min) / (max - min). arXiv 2512.02833.
- max_abs: x / max(|x|). arXiv 2512.02833.
- median_mad: (x - median) / (1.4826 * MAD). Not in those papers. It asks whether one spike owns the scale.
- asinh_raw: asinh(x). Not the paper form. It is the level check for a series that does not move.

A form is legal on one series when distinct raw values stay distinct and the raw
value comes back from the scaled value plus the stored location and scale.

A series that moves takes the legal form with the widest gap between neighboring
raw values. A form whose scale jumps by 10x or more after the outer 0.1 percent
of deviations is clipped is brittle and loses to a legal form that is not.

A series that does not move cannot use a form that is zero for every level.
Those are revin, asinh_revin and minmax. mean_abs and max_abs turn every positive
level into 1. raw keeps the level and drowns a small level next to a large one.
asinh_raw keeps the level on one scale, so it wins when both are legal.

Two slices. A winner that flips is not settled.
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
OUT = Path(__file__).resolve().parent / "ergebnis.txt"
# Restored reach, outside the old learning start 1796499300138.
# Every opened stream covers [1796820060168, 1796821562717].
SLICES = (
    ("first", 1796820060168, 1796820360168),
    ("last", 1796821262717, 1796821562717),
)
PAPER = ("revin", "asinh_revin", "mean_abs", "minmax", "max_abs")
LEVEL = ("raw", "asinh_raw")
BRITTLE = 10.0


def main() -> None:
    _env(ROOT / ".env")
    lines: list[str] = []
    winners: dict[str, dict[str, str]] = {}
    for name, begin, end in SLICES:
        groups, rows, events = _load(begin, end)
        lines.append(f"slice {name} rows {rows} series {len(groups)} events {events}")
        chosen: dict[str, str] = {}
        for key in sorted(groups):
            raw = np.asarray(groups[key], dtype=np.float64)
            pick, detail = _pick(raw)
            chosen[key] = pick
            lines.append(f"{name} {key} n {len(raw)} std {float(raw.std()):.4g} pick {pick} {detail}")
        winners[name] = chosen
        lines.append(_joint(name, groups, chosen))
    lines.append(_flips(winners))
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


def _apply(raw: np.ndarray, form: str) -> tuple[np.ndarray, float] | None:
    """Scaled values and the rebuild error. None means the form has no scale here."""
    center, scale, kind = _params(raw, form)
    if scale == 0.0 or not np.isfinite(scale):
        return None
    scaled = _map(raw, form, center, scale)
    back = _rebuild(raw, scaled, form, center, scale, kind)
    if not np.isfinite(back):
        return None
    return scaled, back


def _params(raw: np.ndarray, form: str) -> tuple[float, float, str]:
    if form == "raw":
        return 0.0, 1.0, "raw"
    if form == "asinh_raw":
        return 0.0, 1.0, "asinh"
    if form in ("revin", "asinh_revin"):
        return float(raw.mean()), float(raw.std()), "z"
    if form == "mean_abs":
        return 0.0, float(np.mean(np.abs(raw))), "div"
    if form == "minmax":
        low = float(raw.min())
        return low, float(raw.max()) - low, "shift"
    if form == "max_abs":
        return 0.0, float(np.max(np.abs(raw))), "div"
    if form == "median_mad":
        center = float(np.median(raw))
        mad = float(np.median(np.abs(raw - center)))
        return center, 1.4826 * mad, "z"
    raise ValueError(form)


def _map(raw: np.ndarray, form: str, center: float, scale: float) -> np.ndarray:
    if form == "raw":
        return raw.copy()
    if form == "asinh_raw":
        return np.arcsinh(raw)
    if form == "asinh_revin":
        return np.arcsinh((raw - center) / scale)
    return (raw - center) / scale


def _rebuild(raw: np.ndarray, scaled: np.ndarray, form: str, center: float, scale: float, kind: str) -> float:
    if form == "asinh_raw" or kind == "asinh":
        back = np.sinh(scaled)
    elif form == "asinh_revin":
        back = np.sinh(scaled) * scale + center
    else:
        back = scaled * scale + center
    return float(np.max(np.abs(back - raw)))


def _legal(raw: np.ndarray, scaled: np.ndarray, back: float) -> bool:
    if back > 1e-4:
        return False
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = scaled[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    raw_u = raws[keep]
    got_u = gots[keep]
    if len(raw_u) <= 1:
        return True
    bins = np.round(got_u, 8)
    _uniq, counts = np.unique(bins, return_counts=True)
    return bool(np.all(counts == 1))


def _gap(raw: np.ndarray, scaled: np.ndarray) -> float:
    order = np.argsort(raw, kind="mergesort")
    raws = raw[order]
    gots = scaled[order]
    keep = np.concatenate([[True], np.diff(raws) > 1e-8])
    got_u = gots[keep]
    if len(got_u) <= 1:
        return 0.0
    return float(np.min(np.abs(np.diff(got_u))))


def _brittle(raw: np.ndarray, form: str) -> bool:
    if form in ("raw", "asinh_raw"):
        return False
    center, scale, _kind = _params(raw, form)
    if scale == 0.0:
        return True
    dev = np.abs(raw - center)
    cap = float(np.quantile(dev, 0.999))
    kept = raw[dev <= cap]
    if len(kept) < 2:
        return False
    _center, clipped, _kind = _params(kept, form)
    if clipped == 0.0 or not np.isfinite(clipped):
        return True
    return max(scale, clipped) / min(scale, clipped) >= BRITTLE


def _pick(raw: np.ndarray) -> tuple[str, str]:
    moving = float(raw.std()) > 0.0
    forms = list(PAPER) + ["median_mad"] if moving else list(LEVEL)
    best: tuple[float, int, str] | None = None
    notes = []
    for form in forms:
        got = _apply(raw, form)
        if got is None:
            notes.append(f"{form}:no-scale")
            continue
        scaled, back = got
        if not _legal(raw, scaled, back):
            notes.append(f"{form}:illegal")
            continue
        brittle = _brittle(raw, form) if moving else False
        gap = _gap(raw, scaled)
        prefer = (0 if brittle else 1) if moving else (1 if form == "asinh_raw" else 0)
        rank = (prefer, gap)
        note = f"{form}:gap {gap:.4g}" + (" brittle" if brittle else "")
        notes.append(note)
        if best is None or rank > (best[0], best[1]):
            best = (rank[0], rank[1], form)
    if best is None:
        return "none", " ".join(notes)
    return best[2], " ".join(notes)


def _joint(name: str, groups: dict[str, list[float]], chosen: dict[str, str]) -> str:
    loud = []
    for key, form in chosen.items():
        raw = np.asarray(groups[key], dtype=np.float64)
        if float(raw.std()) == 0.0:
            continue
        got = _apply(raw, form)
        if got is None:
            continue
        loud.append(float(got[0].std()))
    if not loud:
        return f"{name} joint no moving series"
    ratio = min(loud) / max(loud) if max(loud) else 0.0
    return f"{name} joint moving {len(loud)} quiet/loud {ratio:.4g} picks {_count(chosen)}"


def _count(chosen: dict[str, str]) -> str:
    tally: dict[str, int] = {}
    for form in chosen.values():
        tally[form] = tally.get(form, 0) + 1
    return " ".join(f"{form} {tally[form]}" for form in sorted(tally))


def _flips(winners: dict[str, dict[str, str]]) -> str:
    first = winners["first"]
    last = winners["last"]
    keys = sorted(set(first) | set(last))
    same = [key for key in keys if first.get(key) == last.get(key)]
    flipped = [f"{key} {first.get(key)}->{last.get(key)}" for key in keys if first.get(key) != last.get(key)]
    head = f"settled {len(same)} of {len(keys)}"
    if not flipped:
        return head
    return head + " flips " + "; ".join(flipped)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

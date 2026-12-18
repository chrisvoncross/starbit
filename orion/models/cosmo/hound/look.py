"""The loaded piece, up to the line. Every numeric print stays a point, nothing after the line."""

from __future__ import annotations

import numpy as np

from orion.models.cosmo.grammar import COLUMNS, column_token
from orion.models.cosmo.hound.encode import token_id
from orion.models.cosmo.hound.clock import PARTS, PRICE, SERIES, WIDE, WIDTH, channels, token
from orion.models.cosmo.hound.scale import _unique, apply, parameters

# Stats use the last 5 minutes, one copy of each value. Older prints stay in
# the gaze on that scale, and a form that would merge two of them is refused.
LOOKBACK_MS = 300_000

_CORE = ("depth", "deal", "ticker", "fair", "index", "funding")
_ORDER = {name: index for index, name in enumerate(_CORE + ("size",) + tuple(COLUMNS))}


def patches(tape, line: int, grain_ms: int | None = None) -> tuple[list[int], list[float], list[bool], list[int]]:
    """Tokens the sentence may read. A print sees itself and every earlier print.

    ``grain_ms`` keeps only the last print of each series in each block. The live
    gaze leaves it unset, so every print stays.
    """
    events = _events(tape, line)
    if grain_ms is not None and events:
        events = _last_in_block(events, grain_ms)
    ids: list[int] = []
    values: list[float] = []
    missing: list[bool] = []
    buckets: list[int] = []
    fitted, centers = _fit(events, line)
    for stamp, name, raw, key in events:
        buckets.append(stamp)
        missing.append(False)
        if key in centers:
            parts = channels(raw, centers[key][0], centers[key][1])
            ids.append(token_id(token(key, PARTS[0])))
            values.append(parts[0])
            for part, value in zip(PARTS[1:], parts[1:]):
                ids.append(token_id(token(key, part)))
                buckets.append(stamp)
                values.append(value)
                missing.append(False)
            continue
        ids.append(token_id(name))
        values.append(apply(raw, fitted[key]))
    return ids, values, missing, buckets


def _fit(events: list[tuple[int, str, float, str]], line: int):
    """One scale per series, from the lookback. A series quiet in that window uses every earlier print.

    A clock stamp is not scaled that way. Its center is the median of the distinct values in the same window.
    """

    recent: dict[str, list[float]] = {}
    older: dict[str, list[float]] = {}
    start = line - LOOKBACK_MS
    for stamp, _token, raw, key in events:
        if int(stamp) >= start:
            recent.setdefault(key, []).append(raw)
        else:
            older.setdefault(key, []).append(raw)
    fitted = {
        key: parameters(np.asarray(raws, dtype=np.float64), np.asarray(older[key], dtype=np.float64) if key in older else None)
        for key, raws in recent.items()
    }
    centers = {}
    for key, raws in recent.items():
        past = np.asarray(older[key], dtype=np.float64) if key in older else None
        placed = _place(key, np.asarray(raws, dtype=np.float64), past)
        if placed is not None:
            centers[key] = placed
    for key, raws in older.items():
        if key not in fitted:
            arr = np.asarray(raws, dtype=np.float64)
            fitted[key] = parameters(arr)
            placed = _place(key, arr)
            if placed is not None:
                centers[key] = placed
    return fitted, centers


def _place(key: str, raw: np.ndarray, past: np.ndarray | None = None) -> tuple[float, float] | None:
    """Center and width for a series that is one print per channel.

    A clock width is fixed. A book width is 256 fit gaps. A wide series uses 256 times the
    smallest gap already printed, because the last five minutes are not the whole range.
    """
    if key not in SERIES and key not in PRICE and key not in WIDE:
        return None
    basis = _unique(raw)
    seen = basis
    if key in WIDE and past is not None and past.size:
        seen = _unique(np.concatenate([past, raw]))
    if seen.size < 2:
        return None
    center = float(np.median(basis if basis.size >= 2 else seen))
    if key in SERIES:
        return center, WIDTH
    gaps = np.diff(seen)
    gap = float(gaps[gaps > 0].min()) if np.any(gaps > 0) else 0.0
    if gap == 0.0:
        return None
    return center, 256.0 * gap


def _events(tape, line: int) -> list[tuple[int, str, float, str]]:
    found: list[tuple[int, str, float, str]] = []
    _depth(found, tape, line)
    for name in _CORE:
        if name == "depth":
            continue
        _take(found, tape.column("value", name), name, name, line)
        if name == "deal":
            _take(found, tape.column("size", name), "deal_size", "deal_size", line)
    for (stream, field), times in tape._col_at.items():
        if len(times) == 0:
            continue
        token = column_token(stream, field)
        _take(found, tape.column(field, stream), token, token, line)
    _rest(found, tape, line)
    found.sort(key=lambda item: (item[0], _ORDER.get(item[3], len(_ORDER))))
    return found


def _depth(found: list[tuple[int, str, float, str]], tape, line: int) -> None:
    recv = tape._recv["depth"]
    if not recv:
        return
    values = tape._value["depth"]
    sizes = tape._size["depth"]
    sides = tape._side
    sized = len(sizes) == len(recv)
    for index, stamp in enumerate(recv):
        stamp = int(stamp)
        if stamp > line:
            continue
        side = "bid" if sides[index] == "bid" else "ask"
        token = f"depth_{side}"
        found.append((stamp, token, float(values[index]), token))
        if sized:
            qty = f"{token}_size"
            found.append((stamp, qty, float(sizes[index]), qty))


def _rest(found: list[tuple[int, str, float, str]], tape, line: int) -> None:
    """Numeric lists the reader kept beside the columns. A word has no scale."""
    for stream, rows in tape._rest.items():
        for stamp, pairs in rows:
            stamp = int(stamp)
            if stamp > line:
                continue
            for field, cell in pairs:
                _cells(found, stamp, column_token(stream, field), cell, ())


def _cells(found: list[tuple[int, str, float, str]], stamp: int, token: str, cell, index: tuple[int, ...]) -> None:
    if isinstance(cell, bool):
        key = token if not index else f"{token}_{'_'.join(str(slot) for slot in index)}"
        found.append((stamp, token, 1.0 if cell else 0.0, key))
        return
    if isinstance(cell, (tuple, list)):
        for slot, item in enumerate(cell):
            _cells(found, stamp, token, item, index + (slot,))
        return
    if isinstance(cell, (int, float)):
        key = token if not index else f"{token}_{'_'.join(str(slot) for slot in index)}"
        found.append((stamp, token, float(cell), key))


def _take(found: list[tuple[int, str, float, str]], series, token: str, key: str, line: int) -> None:
    times, values = series
    for stamp, raw in zip(times, values):
        stamp = int(stamp)
        if stamp <= line:
            found.append((stamp, token, float(raw), key))


def _last_in_block(events: list[tuple[int, str, float, str]], grain_ms: int) -> list[tuple[int, str, float, str]]:
    origin = events[0][0]
    last: dict[tuple[int, str], tuple[int, str, float, str]] = {}
    for event in events:
        block = (event[0] - origin) // grain_ms
        last[(block, event[3])] = event
    return [last[key] for key in sorted(last)]

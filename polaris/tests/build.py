"""A tape and a map written by hand. No lake, no bucket, no ``starlabs`` import.

``extrema`` follows the rule of the map: a bucket is ``recv_ms // width``, its
close is its last print, a step is this close minus the previous one, a zero
step stays in the run, and a run is confirmed by the first step of the other
sign. The extreme is the first print that reaches the high or the low of the
run. ``closed_ms`` is the close of the confirming bucket, kept here so a test
can hold ``known_ms`` against it. It is not written to the map.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

START = 1_796_375_724_039
SCALE = 1


def walk(seed: int, prints: int, *, start_ms: int = START, tick: int = 507_664) -> tuple[np.ndarray, np.ndarray]:
    """A random walk in whole ticks with uneven gaps, some of them long, and a slow swing under it."""

    rng = np.random.default_rng(seed)
    gaps = rng.choice([0, 3, 20, 60, 110, 240, 700, 1900], size=prints, p=[0.05, 0.15, 0.2, 0.2, 0.2, 0.12, 0.06, 0.02])
    recv = start_ms + np.cumsum(gaps)
    moves = rng.choice([-3, -2, -1, 0, 1, 2, 3], size=prints, p=[0.03, 0.09, 0.2, 0.36, 0.2, 0.09, 0.03])
    swing = np.where(np.sin(np.arange(prints) / 180.0) > 0, 1, -1)
    moves = np.where((moves == 0) & (rng.random(prints) < 0.1), swing, moves)
    return recv.astype(np.int64), (tick + np.cumsum(moves)).astype(np.int64)


def buckets(recv: np.ndarray, width: int) -> list[tuple[int, int, int]]:
    """``(bucket, first print, end print)``. End is exclusive. Empty time is not a bucket."""

    keys = recv // width
    edges = np.concatenate(([0], np.flatnonzero(np.diff(keys) != 0) + 1, [recv.size]))
    return [(int(keys[a]), int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def extrema(recv: np.ndarray, ticks: np.ndarray, width: int) -> list[dict]:
    """The confirmed runs of one fold, in run order."""

    cells = buckets(recv, width)
    found: list[dict] = []
    direction = 0
    run_start = 0
    for index in range(1, len(cells)):
        delta = int(ticks[cells[index][2] - 1]) - int(ticks[cells[index - 1][2] - 1])
        if delta == 0:
            continue
        sign = 1 if delta > 0 else -1
        if direction == 0:
            direction, run_start = sign, index - 1
            continue
        if sign == direction:
            continue
        first, last = cells[run_start][1], cells[index - 1][2]
        piece = ticks[first:last]
        at = first + int(np.argmax(piece) if direction == 1 else np.argmin(piece))
        found.append(
            {
                "fold_ms": width,
                "extreme_ms": int(recv[at]),
                "tick": int(ticks[at]),
                "side": "high" if direction == 1 else "low",
                "run_start_ms": int(recv[first]),
                "run_end_ms": int(recv[last - 1]),
                "closed_ms": (cells[index][0] + 1) * width,
            }
        )
        direction, run_start = sign, index - 1
    return found


def price(tick: int, scale: int = SCALE) -> str:
    """A tick as the map writes a price: decimal text with twelve places."""

    return str(Decimal(int(tick)).scaleb(-scale).quantize(Decimal("1.000000000000")))


def write_map(home: Path, recv: np.ndarray, ticks: np.ndarray, widths, scale: int = SCALE) -> Path:
    """Write ``deals.parquet`` and ``extrema.parquet`` the way the map on disk holds them."""

    home.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"recv_ms": pa.array(recv, pa.int64()), "price": pa.array([price(t, scale) for t in ticks], pa.string())}),
        home / "deals.parquet",
    )
    rows = [row for width in widths for row in extrema(recv, ticks, width)]
    pq.write_table(
        pa.table(
            {
                "fold_ms": pa.array([row["fold_ms"] for row in rows], pa.int32()),
                "extreme_ms": pa.array([row["extreme_ms"] for row in rows], pa.int64()),
                "price": pa.array([price(row["tick"], scale) for row in rows], pa.string()),
                "side": pa.array([row["side"] for row in rows], pa.string()),
                "run_start_ms": pa.array([row["run_start_ms"] for row in rows], pa.int64()),
                "run_end_ms": pa.array([row["run_end_ms"] for row in rows], pa.int64()),
            }
        ),
        home / "extrema.parquet",
    )
    return home


def order_text(**fields) -> str:
    """An order file from its fields."""

    lines = []
    for key, value in fields.items():
        lines.append(f'{key} = "{value}"' if isinstance(value, str) else f"{key} = {list(value) if isinstance(value, (tuple, list)) else value}")
    return "\n".join(lines) + "\n"

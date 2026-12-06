"""One BLAS thread per process, set before numpy loads, and one small map shared by the tests."""

from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from polaris import family, prefix, span  # noqa: E402
from polaris.tests import build  # noqa: E402

TARGETS = (250, 2000)
CHANNELS = (250, 500, 1000, 2000)
GRID_MS = 50
DECIDE_MS = 500


class World:
    """A hand-written map: tape, extrema, engine and every row on a 500 ms clock."""

    def __init__(self, home, seed: int = 1, prints: int = 6000):
        self.recv, self.ticks = build.walk(seed, prints)
        self.home = build.write_map(home, self.recv, self.ticks, sorted(set(TARGETS) | set(CHANNELS)))
        self.band = prefix.read(self.home / "deals.parquet")
        self.extrema = span.load(self.home / "extrema.parquet")
        self.folds = [span.turns(self.band, self.extrema, fold) for fold in TARGETS]
        self.tool = family.engine(self.band, TARGETS, CHANNELS, GRID_MS, 3)
        clock = prefix.clock(int(self.recv[0]), int(self.recv[-1]), DECIDE_MS)
        parts, base = [], 0
        for fold in self.folds:
            parts.append(span.rows(fold, clock, base))
            base += fold.known_ms.size
        self.rows = span.join(parts)

    def cut(self, at: int) -> prefix.Prefix:
        seen = self.rows.seen
        return prefix.cut(
            self.band,
            GRID_MS,
            CHANNELS,
            fold_ms=int(seen.fold_ms[at]),
            side="high" if seen.direction[at] < 0 else "low",
            left_ms=int(seen.left_ms[at]),
            left_tick=int(seen.left_tick[at]),
            decision_ms=int(seen.decision_ms[at]),
        )


@pytest.fixture(scope="session")
def world(tmp_path_factory) -> World:
    return World(tmp_path_factory.mktemp("map") / "hand")


def same(a, b) -> bool:
    """Equal numbers, with missing equal to missing."""

    return bool(np.array_equal(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), equal_nan=True))

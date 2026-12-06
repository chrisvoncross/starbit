"""One order, one search, one read.

The pass reads the map and the prints of the order, puts every discover row
on the clock, computes the family for those rows, runs depth one, and writes
``discover.txt``. Only then does it build the read rows, drop the ones inside
the embargo, compute the one column of the winner on the rest, count the
frozen rule once, and write ``read.txt``. Without a winner the read range is
not read.

The discover frame is held neither in memory nor whole on disk. Its columns
are taken in groups: the within and level columns, then each pair statistic,
cut further until one group fits the scratch directory. A group is computed
in parts of rows, written column by column, searched one block of columns at
a time, and deleted before the next group is computed. A column has the same
number in whatever group it is computed, so the groups do not change the
search. A pass that stopped can be started again on the same scratch
directory and computes only what is missing.

A read range is spent once. An order whose read range touches one that a
read log already names does not run.

``facts`` reports what an order costs: rows, grid steps, bytes, and seconds
on a sample of rows. It reads no label.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import pickle
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from polaris import family, log, prefix, select, span
from polaris import read as reader
from polaris.order.file import Order, load

ROOT = Path(__file__).resolve().parents[1] / "docs"
MAPS = ROOT / "maps"
RUNS = ROOT / "runs" / "span"
PART_ROWS = 2048
BLOCK_COLUMNS = 64
SCRATCH_SHARE = 0.5
PLAN = "plan.npy"
STAMP = "%Y%m%dT%H%M%SZ"

_SHARED: dict = {}


class RunError(ValueError):
    """The read range is spent, the map does not hold the order, or the scratch directory cannot hold a column."""


@dataclass(frozen=True)
class Outcome:
    """What a pass left behind."""

    order: Order
    directory: Path
    found: select.Selection
    reading: reader.Reading | None


@dataclass(frozen=True)
class Stage:
    """The map of an order, ready to be put on a clock."""

    order: Order
    band: prefix.Tape
    folds: tuple[span.Turns, ...]
    tool: family.Engine

    def rows(self, bounds: tuple[int, int]) -> span.Rows:
        """Every row of every target fold in ``bounds``, fold after fold, each in clock order."""

        clock = prefix.clock(bounds[0], bounds[1], self.order.decide_ms)
        parts, base = [], 0
        for fold in self.folds:
            parts.append(span.rows(fold, clock, base))
            base += fold.known_ms.size
        return span.join(parts)


def run(
    path: str | Path,
    *,
    maps: str | Path = MAPS,
    runs: str | Path = RUNS,
    scratch: str | Path | None = None,
    scratch_bytes: int | None = None,
    workers: int | None = None,
    stamp: str | None = None,
    say: Callable[[str], None] | None = None,
) -> Outcome:
    """Run the order at ``path`` once and write its two logs under ``runs/<utc>/``.

    ``scratch_bytes`` is the most the pass may hold in the scratch directory at
    once. Left open, it is half of what the directory reports as free.
    """

    say = say or _quiet
    order = load(path)
    spent(order, runs)
    workers = cpus() if workers is None else max(1, int(workers))
    stage = open_stage(order, maps)
    found_rows = stage.rows(order.discover)
    if not len(found_rows):
        raise RunError("the discover range has no row on this map")
    directory = Path(runs) / (stamp or datetime.now(timezone.utc).strftime(STAMP))
    if (directory / log.DISCOVER).exists() or (directory / log.READ).exists():
        raise RunError(f"{directory} already holds a log")
    say(f"order {order.digest[:16]}: {len(found_rows)} discover rows, {order.columns} columns, {workers} workers")

    home, kept = _scratch(scratch, order)
    finished = False
    try:
        groups = _plan(home, stage.tool, len(found_rows), scratch_bytes)
        say(f"scratch {home}: {len(groups)} column groups, the largest {max(group.size for group in groups)} columns")
        positive = span.positive(found_rows, order.lead_ms, order.horizon_ms)
        found = _discover(stage.tool, found_rows, positive, groups, home, order, workers, say)
        log.write(
            directory / log.DISCOVER,
            log.discover(
                order,
                found,
                rows=len(found_rows),
                positive_rows=int(positive.sum()),
                turns=int(select.groups(found_rows.turn).size),
                positive_turns=int(np.unique(found_rows.turn[positive]).size),
            ),
        )
        say(f"wrote {directory / log.DISCOVER}")
        reading = _read(stage, found_rows, found, workers, say)
        text = log.unread(order, found.ran) if reading is None else log.read(order, reading, found.ran)
        log.write(directory / log.READ, text)
        say(f"wrote {directory / log.READ}")
        finished = True
    finally:
        if finished or not kept:
            shutil.rmtree(home, ignore_errors=True)
    return Outcome(order, directory, found, reading)


def _read(stage: Stage, found_rows: span.Rows, found: select.Selection, workers: int, say) -> reader.Reading | None:
    """Count the winner once on the read rows that begin after the embargo. No winner, no read."""

    order = stage.order
    if found.winner is None:
        say("no winner, the read range stays unread")
        return None
    read_rows = stage.rows(order.read)
    lo = prefix.reach(
        stage.band, order.grid_ms, max(stage.tool.grid.widths), read_rows.seen.left_ms, read_rows.run_start_ms
    )
    left = read_rows.take(reader.keep(lo, reader.edge(found_rows.hi), order.embargo_ms))
    say(f"read: {len(left)} of {len(read_rows)} rows begin after the embargo")
    values = _column(stage.tool, found.winner.column, left.seen, workers)
    return reader.count(
        found.winner, values, span.positive(left, order.lead_ms, order.horizon_ms), left.turn, order.min_hits
    )


def facts(
    path: str | Path,
    *,
    maps: str | Path = MAPS,
    sample: int = 0,
    seed: int = 0,
) -> dict:
    """What the order costs, without a label: rows, turns, grid steps, bytes, and seconds on a sample."""

    order = load(path)
    stage = open_stage(order, maps)
    found_rows = stage.rows(order.discover)
    read_rows = stage.rows(order.read)
    steps = family.steps(stage.tool, found_rows.seen)
    out = {
        "discover_rows": len(found_rows),
        "discover_turns": int(select.groups(found_rows.turn).size),
        "read_rows": len(read_rows),
        "columns": order.columns,
        "candidates": order.candidates,
        "frame_bytes": len(found_rows) * order.columns * 8,
        "largest_unit_bytes": len(found_rows) * max(unit.size for unit in family.units(stage.tool)) * 8,
        "grid_steps": int(steps.sum()),
        "steps_median": float(np.median(steps)) if steps.size else 0.0,
        "steps_max": int(steps.max()) if steps.size else 0,
        "rows_under_min_points": int((steps < order.min_points).sum()),
        "grid_rows": int(stage.tool.grid.values.shape[0]),
    }
    if len(found_rows) and len(read_rows):
        lo = prefix.reach(
            stage.band, order.grid_ms, max(stage.tool.grid.widths), read_rows.seen.left_ms, read_rows.run_start_ms
        )
        keep = reader.keep(lo, reader.edge(found_rows.hi), order.embargo_ms)
        out["read_rows_after_embargo"] = int(keep.sum())
        out["read_turns_after_embargo"] = int(np.unique(read_rows.turn[keep]).size)
    if sample and len(found_rows):
        picked = np.sort(np.random.default_rng(seed).choice(len(found_rows), min(sample, len(found_rows)), replace=False))
        begin = time.perf_counter()
        family.frame(stage.tool, found_rows.seen.take(picked))
        seconds = time.perf_counter() - begin
        out["sample_rows"] = int(picked.size)
        out["sample_steps"] = int(steps[picked].sum())
        out["sample_seconds"] = seconds
        out["frame_cpu_seconds_by_rows"] = seconds / picked.size * len(found_rows)
        out["frame_cpu_seconds_by_steps"] = seconds / max(1, int(steps[picked].sum())) * int(steps.sum())
    return out


def open_stage(order: Order, maps: str | Path) -> Stage:
    """Read the map of the order and build its channel grid."""

    home = Path(maps) / order.map
    for name in ("deals.parquet", "extrema.parquet"):
        if not (home / name).is_file():
            raise RunError(f"the map {home} has no {name}")
    band = prefix.read(home / "deals.parquet")
    extrema = span.load(home / "extrema.parquet")
    folds = tuple(span.turns(band, extrema, fold) for fold in order.target_folds)
    tool = family.engine(band, order.target_folds, order.channel_folds, order.grid_ms, order.min_points, order.read[1])
    return Stage(order, band, folds, tool)


def spent(order: Order, runs: str | Path) -> None:
    """Refuse an order whose read range a read log already names."""

    for name, a, b, where in log.taken(runs):
        if name == order.map and a < order.read[1] and order.read[0] < b:
            raise RunError(
                f"the read range {list(order.read)} on map {order.map} touches [{a}, {b}), "
                f"which {where} has read. A range is read once."
            )


def cpus() -> int:
    """Processes this machine lets the pass run: the scheduler's set, cut to the cgroup quota."""

    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, count)


def _quiet(_line: str) -> None:
    return None


def _scratch(scratch: str | Path | None, order: Order) -> tuple[Path, bool]:
    """Where the parts go. A named directory is kept on failure so the pass can resume."""

    if scratch is None:
        return Path(tempfile.mkdtemp(prefix="polaris-span-")), False
    home = Path(scratch) / f"frame-{order.digest[:16]}"
    home.mkdir(parents=True, exist_ok=True)
    return home, True


def _plan(home: Path, tool: family.Engine, rows: int, scratch_bytes: int | None) -> list[np.ndarray]:
    """The column groups of the pass, each small enough to lie in the scratch directory.

    The plan is written down, so a pass that starts again on the directory takes the same groups.
    """

    total = len(tool.names)
    if (home / PLAN).is_file():
        number = np.load(home / PLAN)
        groups = [np.flatnonzero(number == index) for index in range(int(number.max()) + 1)] if number.size else []
        if number.shape != (total,) or not groups or any(group.size == 0 for group in groups):
            raise RunError(f"{home} holds the plan of another pass. Clear it or name another scratch directory.")
        return groups
    have = sum(entry.stat().st_size for entry in home.glob("part-*.npy"))
    budget = int((shutil.disk_usage(home).free + have) * SCRATCH_SHARE) if scratch_bytes is None else int(scratch_bytes)
    most = budget // (rows * 8)
    if most < 1:
        raise RunError(
            f"one column of the discover frame is {rows * 8} bytes and the scratch directory {home} may hold {budget}. "
            "Name a larger scratch directory."
        )
    groups = []
    for unit in family.units(tool):
        groups.extend(np.array_split(unit, math.ceil(unit.size / most)))
    number = np.empty(total, dtype=np.int64)
    for index, group in enumerate(groups):
        number[group] = index
    _keep(home / PLAN, lambda handle: np.save(handle, number))
    return groups


def _keep(path: Path, save) -> None:
    """Write a scratch file whole, or not at all."""

    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    with open(part, "wb") as handle:
        save(handle)
    os.replace(part, path)


def _discover(tool: family.Engine, found_rows: span.Rows, positive, groups, home: Path, order: Order, workers: int, say):
    """Depth one, one column group after the other. One winner over all of them."""

    begins = select.groups(found_rows.turn)
    found: dict[int, select.Column] = {}
    for number, pick in enumerate(groups):
        done = home / f"found-{number:03d}.pickle"
        if done.is_file():
            with open(done, "rb") as handle:
                columns = pickle.load(handle)
        else:
            parts = _frame(tool, found_rows.seen, home, workers, say, number, pick)
            names = [tool.names[index] for index in pick.tolist()]
            columns = _search(names, parts, positive, begins, order, workers, say, number)
            _keep(done, lambda handle: pickle.dump(columns, handle))
            for path in parts:
                path.unlink()
        if [entry.name for entry in columns] != [tool.names[index] for index in pick.tolist()]:
            raise RunError(f"{home} holds the columns of another pass. Clear it or name another scratch directory.")
        found.update(zip(pick.tolist(), columns))
    return select.choose([found[index] for index in range(len(tool.names))], len(order.quantiles))


def _map(function, tasks: Sequence, workers: int):
    """Run tasks in forked processes that share the stage. One worker runs in place."""

    if workers <= 1 or len(tasks) <= 1:
        for task in tasks:
            yield function(task)
        return
    with multiprocessing.get_context("fork").Pool(min(workers, len(tasks))) as pool:
        yield from pool.imap_unordered(function, tasks, chunksize=1)


def _frame(tool: family.Engine, seen: span.Seen, home: Path, workers: int, say, number: int, pick: np.ndarray) -> list[Path]:
    """Compute one column group for all rows in parts of ``PART_ROWS`` and return the part files in row order."""

    edges = list(range(0, len(seen), PART_ROWS)) + [len(seen)]
    paths = [home / f"part-{number:03d}-{index:05d}.npy" for index in range(len(edges) - 1)]
    tasks = []
    for index, path in enumerate(paths):
        shape = (pick.size, edges[index + 1] - edges[index])
        if not (path.exists() and _shape(path) == shape):
            tasks.append((index, edges[index], edges[index + 1], str(path)))
    _SHARED.update(tool=tool, seen=seen, pick=pick)
    begin = time.perf_counter()
    try:
        for done, _index in enumerate(_map(_part, tasks, workers), start=1):
            if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
                say(f"group {number} frame: {done}/{len(tasks)} parts, {time.perf_counter() - begin:.0f} s")
    finally:
        _SHARED.clear()
    return paths


def _part(task) -> int:
    index, a, b, path = task
    values = family.frame(_SHARED["tool"], _SHARED["seen"].take(slice(a, b)), _SHARED["pick"])
    _keep(Path(path), lambda handle: np.save(handle, np.ascontiguousarray(values.T)))
    return index


def _shape(path: Path) -> tuple[int, ...] | None:
    try:
        return np.load(path, mmap_mode="r").shape
    except (OSError, ValueError):
        return None


def _search(names, parts: list[Path], positive, begins, order: Order, workers: int, say, number: int) -> list[select.Column]:
    """Depth one on one column group, one block of columns at a time. The columns come back in group order."""

    edges = list(range(0, len(names), BLOCK_COLUMNS)) + [len(names)]
    tasks = [(index, edges[index], edges[index + 1]) for index in range(len(edges) - 1)]
    _SHARED.update(names=names, parts=parts, positive=positive, begins=begins, order=order)
    found: dict[int, list[select.Column]] = {}
    begin = time.perf_counter()
    try:
        for done, (index, columns) in enumerate(_map(_scan, tasks, workers), start=1):
            found[index] = columns
            if done % max(1, len(tasks) // 5) == 0 or done == len(tasks):
                say(f"group {number} search: {done}/{len(tasks)} blocks, {time.perf_counter() - begin:.0f} s")
    finally:
        _SHARED.clear()
    return [entry for index in sorted(found) for entry in found[index]]


def _scan(task) -> tuple[int, list[select.Column]]:
    index, a, b = task
    order = _SHARED["order"]
    values = np.concatenate([np.load(path, mmap_mode="r")[a:b] for path in _SHARED["parts"]], axis=1)
    names = _SHARED["names"][a:b]
    return index, [
        select.column(name, series, _SHARED["positive"], _SHARED["begins"], order.quantiles, order.min_hits)
        for name, series in zip(names, values)
    ]


def _column(tool: family.Engine, name: str, seen: span.Seen, workers: int) -> np.ndarray:
    """The winner's column on the read rows."""

    if name.startswith("within:") or not len(seen):
        return family.column(tool, name, seen)
    size = max(1, math.ceil(len(seen) / (workers * 8)))
    tasks = [(a, min(a + size, len(seen))) for a in range(0, len(seen), size)]
    _SHARED.update(tool=tool, seen=seen, name=name)
    out = np.empty(len(seen))
    try:
        for a, b, values in _map(_piece, tasks, workers):
            out[a:b] = values
    finally:
        _SHARED.clear()
    return out


def _piece(task):
    a, b = task
    return a, b, family.column(_SHARED["tool"], _SHARED["name"], _SHARED["seen"].take(slice(a, b)))


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m polaris.order ORDER [--check [--sample N]] [--maps DIR] [--runs DIR] [--scratch DIR] [--scratch-bytes N] [--workers N]``."""

    import argparse

    parser = argparse.ArgumentParser(prog="python -m polaris.order", description="Run one order once.")
    parser.add_argument("order", help="the order file")
    parser.add_argument("--check", action="store_true", help="report what the order costs and read no label")
    parser.add_argument("--sample", type=int, default=0, help="with --check: time the family on this many discover rows")
    parser.add_argument("--maps", default=str(MAPS))
    parser.add_argument("--runs", default=str(RUNS))
    parser.add_argument("--scratch", default=None, help="directory for the discover frame, kept if the pass stops")
    parser.add_argument(
        "--scratch-bytes", type=int, default=None, help="the most to hold there at once, default half of what is free"
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    if args.check:
        for key, value in facts(args.order, maps=args.maps, sample=args.sample).items():
            print(f"{key}: {value}")
        return 0
    outcome = run(
        args.order,
        maps=args.maps,
        runs=args.runs,
        scratch=args.scratch,
        scratch_bytes=args.scratch_bytes,
        workers=args.workers,
        say=lambda line: print(line, file=sys.stderr, flush=True),
    )
    print(outcome.directory / log.DISCOVER)
    print(outcome.directory / log.READ)
    return 0

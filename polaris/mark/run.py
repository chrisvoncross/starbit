"""One pass on a short piece of the running path.

Decisions sit on a clock. A channel at a decision is the price change over its
own width, ending at the decision, from prints at or before it. The fine value
is the last print-to-print change. A pair column is the running Pearson of two
channels, or whether their latest signs oppose. A level is the last value
against the median and MAD of the values before it.

The reversal is not a cut. It is the check afterwards: the next reversal on
the raw prints is at least ``lead_ms`` after the decision, and its counter-move
held at least ``hold_ms``. A shorter lead is a miss. No fold width places an
extreme.

Discover is the early part of the slice. A discover row whose next reversal
falls in the read part is dropped, so the label does not look across the cut.
The read scores the one discover winner once.
"""

from __future__ import annotations

import argparse
import tomllib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from polaris.family.columns import MAD_SCALE
from polaris.mark.reversal import reversals
from polaris.mark.spectrum import NAMES, load
from polaris.prefix.grid import Tape, carried, read

ROOT = Path(__file__).resolve().parents[1] / "docs"
MAPS = ROOT / "maps"
RUNS = ROOT / "runs" / "mark"
STAMP = "%Y%m%dT%H%M%SZ"
MIN_POINTS = 7


@dataclass(frozen=True)
class Rule:
    name: str
    side: str
    quantile: float
    threshold: float

    def fires(self, values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        if self.side == ">":
            return finite & (values > self.threshold)
        return finite & (values <= self.threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("order")
    parser.add_argument("--maps", default=str(MAPS))
    parser.add_argument("--runs", default=str(RUNS))
    args = parser.parse_args()
    path = Path(args.order)
    order = tomllib.loads(path.read_text())
    directory = Path(args.runs) / datetime.now(timezone.utc).strftime(STAMP)
    directory.mkdir(parents=True, exist_ok=False)
    say = print
    if "start_ms" in order:
        _spectrum(directory, order, say)
    else:
        say(f"slice {order['slice_ms']} ms, decide {order['decide_ms']} ms, hold {order['hold_ms']} ms")
        band = _slice(Path(args.maps) / order["map"] / "deals.parquet", int(order["slice_ms"]))
        say(f"prints {band.recv.size} from {band.recv[0]} to {band.recv[-1]}")
        found = reversals(band.recv, band.ticks, int(order["hold_ms"]))
        say(f"reversals {found[0].size}")
        _write(directory, order, band, found, say)
    say(f"wrote {directory}")


def _spectrum(directory: Path, order: dict, say) -> None:
    say(f"window {int(order['start_ms'])} + {int(order['slice_ms'])} ms, hold {int(order['hold_ms'])} ms, decisions are prints")
    recv, price, values, counts = load(order, directory)
    say("rows " + " ".join(f"{name}={count}" for name, count in counts.items()))
    rev_ms, _tick, rev_side = reversals(recv, price, int(order["hold_ms"]))
    say(f"prints {recv.size} reversals {rev_ms.size} {_gaps(rev_ms)}")
    if rev_ms.size == 0:
        (directory / "discover.txt").write_text(f"prints={recv.size} reversals=0\nwinner: none, the hold confirmed no reversal\n")
        (directory / "read.txt").write_text("rule=none result=no reversals=0\n")
        return
    lead_ms = int(order["lead_ms"])
    lead, turn, positive = _approach(recv, rev_ms, lead_ms)
    split = int(recv[0] + (recv[-1] - recv[0]) * float(order["discover_share"]))
    embargo = int(order["embargo_ms"])
    discover = (recv < split) & ((turn < 0) | (rev_ms[np.maximum(turn, 0)] < split))
    read = recv >= split + embargo
    say(f"discover rows {int(discover.sum())} positive {int((discover & positive).sum())} read rows {int(read.sum())}")
    if "fit_quantile" in order:
        _score_tail(directory, order, say, recv, values, rev_ms, lead, turn, positive, counts)
        return
    if order.get("room"):
        _score_room(directory, order, say, recv, price, values, rev_ms, rev_side, lead, turn, positive, counts)
        return
    if "frozen_rule" in order:
        _score_frozen(directory, order, say, recv, values, rev_ms, lead, turn, positive, counts)
        return
    if str(order.get("rank", "")) == "step":
        _score_step(directory, order, say, recv, price, rev_ms, lead, turn, positive, counts)
        return
    quantiles = [float(item) for item in order["quantiles"]]
    min_hits = int(order["min_hits"])
    best: tuple[Rule, dict] | None = None
    raw_best: tuple[Rule, dict] | None = None
    widest: tuple[Rule, dict] | None = None
    held: dict[str, np.ndarray] = {}
    top: list[tuple[float, int, str, Rule, dict]] = []
    ran = 0

    def offer(rule: Rule, column: np.ndarray) -> None:
        nonlocal best, raw_best, widest, ran
        ran += 1
        counted = _count(rule.fires(column), positive, turn, lead, discover, min_hits)
        if counted["fires"] <= 0:
            return
        wide_key = (-counted["hit_turns"], -counted["raw"], rule.name)
        if widest is None or wide_key < (-widest[1]["hit_turns"], -widest[1]["raw"], widest[0].name):
            widest = (rule, counted)
        if counted["hit_turns"] >= 10:
            raw_key = (-counted["raw"], -counted["hit_turns"], rule.name)
            if raw_best is None or raw_key < (-raw_best[1]["raw"], -raw_best[1]["hit_turns"], raw_best[0].name):
                raw_best = (rule, counted)
        if counted["precision"] <= 0:
            return
        key = (-counted["precision"], -counted["hit_turns"], rule.name)
        if best is None or key < (-best[1]["precision"], -best[1]["hit_turns"], best[0].name):
            best = (rule, counted)
            held["column"] = column
        top.append((counted["precision"], counted["hit_turns"], rule.name, rule, counted))

    rank = str(order.get("rank", "both"))
    if rank == "confluence":
        say("confluence")
        level = _level_leg(values, _leg_start(recv, rev_ms, int(order["hold_ms"])), say)
        against, left, right = _against(values)
        _confluence(level, against, left, right, discover, quantiles, offer)
    else:
        if rank != "against":
            say("level")
            level = _level_leg(values, _leg_start(recv, rev_ms, int(order["hold_ms"])), say)
            for index, name in enumerate(NAMES):
                _thresholds(level[:, index], discover, quantiles, f"level:{name}:robust_z", offer)
        if rank != "level":
            say("against")
            against, left, right = _against(values)
            for slot, (a, b) in enumerate(zip(left, right)):
                offer(Rule(f"pair:{NAMES[a]}:{NAMES[b]}:against", ">", 0.0, 0.0), against[:, slot])
    top.sort(key=lambda item: (-item[0], -item[1], item[2]))
    base = _count(np.ones(recv.size, dtype=bool), positive, turn, lead, discover, 1)
    lines = [
        f"start_ms={int(order['start_ms'])} slice_ms={int(order['slice_ms'])} hold_ms={int(order['hold_ms'])} lead_ms={lead_ms}",
        "rows " + " ".join(f"{name}={count}" for name, count in counts.items()),
        f"prints={recv.size} reversals={rev_ms.size} {_gaps(rev_ms)}",
        f"discover_rows={int(discover.sum())} positive_rows={int((discover & positive).sum())} "
        f"base_rate={base['precision']:.6f} base_lead_p50={base['lead_p50']} candidates={ran}",
        "rule fires hits turns hit_turns precision fire_rate lead_p50",
    ]
    if widest is None:
        lines.append("widest: none, no rule fired")
    else:
        lines.append(
            f"widest: {widest[0].name} threshold={widest[0].threshold!r} {_line(widest[1])} "
            f"raw_precision={widest[1]['raw']:.6f}"
        )
    if raw_best is None:
        lines.append("raw: none, no rule hit 10 turns")
    else:
        lines.append(
            f"raw: {raw_best[0].name} threshold={raw_best[0].threshold!r} {_line(raw_best[1])} "
            f"raw_precision={raw_best[1]['raw']:.6f}"
        )
    if best is None:
        lines.append(f"winner: none, no rule reached min_hits={min_hits}")
    else:
        lines.append(f"winner: {best[0].name} threshold={best[0].threshold!r} {_line(best[1])}")
    for _precision, _hits, _name, rule, counted in top[:20]:
        lines.append(f"{rule.name} {rule.side}q{rule.quantile!r} {rule.threshold!r} {_line(counted)}")
    (directory / "discover.txt").write_text("\n".join(lines) + "\n")
    if best is None:
        (directory / "read.txt").write_text(f"rule=none candidates={ran} min_hits={min_hits} result=no reversals={rev_ms.size}\n")
        return
    counted = _count(best[0].fires(held["column"]), positive, turn, lead, read, min_hits)
    read_base = _count(np.ones(recv.size, dtype=bool), positive, turn, lead, read, 1)
    (directory / "read.txt").write_text(
        f"rule={best[0].name} side={best[0].side} threshold={best[0].threshold!r} {_line(counted)} "
        f"base_rate={read_base['precision']:.6f} base_lead_p50={read_base['lead_p50']} "
        f"candidates={ran} min_hits={min_hits} result={'yes' if counted['reached'] else 'no'} "
        f"rows={int(read.sum())} reversals={rev_ms.size}\n"
    )


def _slice(path: Path, slice_ms: int) -> Tape:
    band = read(path)
    end = int(band.recv[0]) + int(slice_ms)
    keep = band.recv < end
    return Tape(band.recv[keep].copy(), band.ticks[keep].copy(), band.scale)


def _write(directory: Path, order: dict, band, found, say) -> None:
    decide_ms = int(order["decide_ms"])
    lead_ms = int(order["lead_ms"])
    widths = (decide_ms, *sorted(int(fold) for fold in order["channel_folds"]))
    names = ("fine", *(str(width) for width in widths[1:]))
    first = int(band.recv[0])
    last = int(band.recv[-1])
    times = np.arange(-(-first // decide_ms) * decide_ms, last + 1, decide_ms, dtype=np.int64)
    times = times[(times >= first) & (times <= last)]
    say(f"decisions {times.size}")
    rev_ms, _tick, _side = found
    if rev_ms.size == 0:
        (directory / "discover.txt").write_text(
            f"prints={band.recv.size} decisions={times.size} reversals=0 hold_ms={int(order['hold_ms'])}\n"
            "winner: none, the hold confirmed no reversal\n"
        )
        (directory / "read.txt").write_text("rule=none result=no reversals=0\n")
        return
    values = _channels(band, times, widths)
    signs = np.sign(values)
    signs[~np.isfinite(values)] = np.nan
    say("level")
    level = _level(values, say)
    lead, turn = _lead(times, rev_ms, lead_ms)
    split = int(times[0] + (times[-1] - times[0]) * float(order["discover_share"]))
    embargo = int(order["embargo_ms"])
    discover = (times < split) & ((turn < 0) | (rev_ms[np.maximum(turn, 0)] < split))
    read = times >= split + embargo
    positive = lead >= lead_ms
    say(
        f"discover rows {int(discover.sum())} positive {int((discover & positive).sum())} "
        f"read rows {int(read.sum())}"
    )
    quantiles = [float(q) for q in order["quantiles"]]
    min_hits = int(order["min_hits"])
    best: tuple[Rule, dict] | None = None
    top: list[tuple[float, int, str, Rule, dict]] = []
    ran = 0

    def offer(rule: Rule, column: np.ndarray) -> None:
        nonlocal best, ran
        ran += 1
        counted = _count(rule.fires(column), positive, turn, lead, discover, min_hits)
        if counted["precision"] <= 0:
            return
        rank = (-counted["precision"], -counted["hit_turns"], rule.name)
        if best is None or rank < (-best[1]["precision"], -best[1]["hit_turns"], best[0].name):
            best = (rule, counted)
        top.append((counted["precision"], counted["hit_turns"], rule.name, rule, counted))

    for index, name in enumerate(names):
        _thresholds(level[:, index], discover, quantiles, f"level:{name}:robust_z", offer)
    say("pairs")
    pearson, against = _pairs(values, signs, say)
    left, right = np.triu_indices(len(names), 1)
    for slot, (a, b) in enumerate(zip(left, right)):
        pair = f"pair:{names[a]}:{names[b]}"
        _thresholds(pearson[:, slot], discover, quantiles, f"{pair}:pearson", offer)
        offer(Rule(f"{pair}:against", ">", 0.0, 0.0), against[:, slot])
        if slot and slot % 500 == 0:
            say(f"pairs {slot}/{left.size}")
    top.sort(key=lambda item: (-item[0], -item[1], item[2]))
    kept = top[:20]
    base = _count(np.ones(times.size, dtype=bool), positive, turn, lead, discover, 1)
    lines = [
        f"slice_ms={int(order['slice_ms'])} decide_ms={decide_ms} hold_ms={int(order['hold_ms'])} lead_ms={lead_ms}",
        f"prints={band.recv.size} decisions={times.size} reversals={rev_ms.size} {_gaps(rev_ms)}",
        f"discover_rows={int(discover.sum())} positive_rows={int((discover & positive).sum())} "
        f"base_rate={base['precision']:.6f} base_lead_p50={base['lead_p50']} candidates={ran}",
        "rule fires hits turns hit_turns precision fire_rate lead_p50",
    ]
    if best is None:
        lines.append(f"winner: none, no rule reached min_hits={min_hits}")
    else:
        lines.append(f"winner: {best[0].name} threshold={best[0].threshold!r} {_line(best[1])}")
    for _precision, _hits, _name, rule, counted in kept:
        lines.append(f"{rule.name} {rule.side}q{rule.quantile!r} {rule.threshold!r} {_line(counted)}")
    (directory / "discover.txt").write_text("\n".join(lines) + "\n")
    if best is None:
        (directory / "read.txt").write_text(
            f"rule=none candidates={ran} min_hits={min_hits} result=no reversals={rev_ms.size}\n"
        )
        return
    counted = _count(best[0].fires(_column(best[0].name, names, level, pearson, against, left, right)), positive, turn, lead, read, min_hits)
    read_base = _count(np.ones(times.size, dtype=bool), positive, turn, lead, read, 1)
    (directory / "read.txt").write_text(
        f"rule={best[0].name} threshold={best[0].threshold!r} {_line(counted)} "
        f"base_rate={read_base['precision']:.6f} base_lead_p50={read_base['lead_p50']} "
        f"candidates={ran} min_hits={min_hits} result={'yes' if counted['reached'] else 'no'} "
        f"rows={int(read.sum())} reversals={rev_ms.size}\n"
    )


def _channels(band, times: np.ndarray, widths: tuple[int, ...]) -> np.ndarray:
    now = carried(band, times)
    fine_now = band.ticks[np.maximum(band.last(times), 0)]
    fine_prev = np.empty(times.size, dtype=np.float64)
    index = band.last(times)
    previous = index - 1
    fine_prev[previous < 0] = np.nan
    fine_prev[previous >= 0] = band.ticks[previous[previous >= 0]]
    values = np.empty((times.size, len(widths)), dtype=np.float64)
    values[:, 0] = fine_now - fine_prev
    for column, width in enumerate(widths[1:], start=1):
        values[:, column] = now - carried(band, times - width)
    return values


def _leg_start(recv: np.ndarray, rev_ms: np.ndarray, hold_ms: int) -> np.ndarray:
    """First print of the leg. The leg starts at the last reversal already confirmed at this print."""

    confirmed = rev_ms + int(hold_ms)
    place = np.searchsorted(confirmed, recv, side="right") - 1
    start_ms = np.full(recv.size, int(recv[0]), dtype=np.int64)
    has = place >= 0
    start_ms[has] = rev_ms[place[has]]
    return np.searchsorted(recv, start_ms, side="left")


def _level_leg(values: np.ndarray, start: np.ndarray, say) -> np.ndarray:
    """The last value against the median and MAD of the earlier values on this leg only."""

    out = np.full(values.shape, np.nan)
    for column in range(values.shape[1]):
        series = values[:, column]
        for index in range(series.size):
            if not np.isfinite(series[index]):
                continue
            before = series[int(start[index]) : index]
            before = before[np.isfinite(before)]
            if before.size < MIN_POINTS:
                continue
            median = float(np.median(before))
            mad = float(np.median(np.abs(before - median)))
            if mad == 0:
                continue
            out[index, column] = (series[index] - median) / (MAD_SCALE * mad)
        if column % 15 == 0:
            say(f"level {column}/{values.shape[1]}")
    return out


def _against(values: np.ndarray):
    """Whether the latest signs of two series oppose. No correlation over the path."""

    signs = np.sign(values)
    signs[~np.isfinite(values)] = np.nan
    left, right = np.triu_indices(values.shape[1], 1)
    first = signs[:, left]
    second = signs[:, right]
    known = np.isfinite(first) & np.isfinite(second) & (first != 0) & (second != 0)
    out = np.full(first.shape, np.nan)
    out[known] = (first[known] * second[known] < 0).astype(np.float64)
    return out, left, right


def _level(values: np.ndarray, say) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    for column in range(values.shape[1]):
        series = values[:, column]
        finite = np.isfinite(series)
        for index in range(series.size):
            if not finite[index]:
                continue
            before = series[:index]
            before = before[np.isfinite(before)]
            if before.size < MIN_POINTS:
                continue
            median = float(np.median(before))
            mad = float(np.median(np.abs(before - median)))
            if mad == 0:
                continue
            out[index, column] = (series[index] - median) / (MAD_SCALE * mad)
        if column % 15 == 0:
            say(f"level {column}/{values.shape[1]}")
    return out


def _pairs(values: np.ndarray, signs: np.ndarray, say):
    count = values.shape[1]
    left, right = np.triu_indices(count, 1)
    slots = left.size
    n_xy = np.zeros(slots)
    sx = np.zeros(slots)
    sy = np.zeros(slots)
    sxx = np.zeros(slots)
    syy = np.zeros(slots)
    sxy = np.zeros(slots)
    pearson = np.full((values.shape[0], slots), np.nan)
    against = np.full((values.shape[0], slots), np.nan)
    for index in range(values.shape[0]):
        row = values[index]
        mark = signs[index]
        finite = np.isfinite(row)
        both = finite[left] & finite[right]
        x = row[left]
        y = row[right]
        n_xy[both] += 1
        sx[both] += x[both]
        sy[both] += y[both]
        sxx[both] += x[both] * x[both]
        syy[both] += y[both] * y[both]
        sxy[both] += x[both] * y[both]
        ready = both & (n_xy >= MIN_POINTS)
        if ready.any():
            nf = n_xy[ready]
            varx = sxx[ready] - sx[ready] * sx[ready] / nf
            vary = syy[ready] - sy[ready] * sy[ready] / nf
            usable = (varx > 0) & (vary > 0)
            corr = np.full(int(ready.sum()), np.nan)
            corr[usable] = (sxy[ready][usable] - sx[ready][usable] * sy[ready][usable] / nf[usable]) / np.sqrt(
                varx[usable] * vary[usable]
            )
            pearson[index, ready] = corr
        sign_a = mark[left]
        sign_b = mark[right]
        known = np.isfinite(sign_a) & np.isfinite(sign_b) & (sign_a != 0) & (sign_b != 0)
        against[index, known] = (sign_a[known] * sign_b[known] < 0).astype(np.float64)
        if index and index % 1000 == 0:
            say(f"pair state {index}/{values.shape[0]}")
    return pearson, against


def _approach(times: np.ndarray, rev_ms: np.ndarray, lead_ms: int):
    """The end of the path into the next extreme.

    A print counts when it is closer to the coming extreme than to the previous
    one, and still at least ``lead_ms`` before it. The last ``lead_ms`` are too
    late. A gap shorter than ``2 * lead_ms`` has no such print.
    """

    lead, turn = _lead(times, rev_ms, lead_ms)
    positive = np.zeros(times.size, dtype=bool)
    if rev_ms.size == 0:
        return lead, turn, positive
    previous = np.empty(rev_ms.size, dtype=np.int64)
    previous[0] = int(times[0])
    if rev_ms.size > 1:
        previous[1:] = rev_ms[:-1]
    half = (rev_ms - previous) // 2
    has = turn >= 0
    positive[has] = (lead[has] >= lead_ms) & (lead[has] <= half[turn[has]])
    return lead, turn, positive


def _lead(times: np.ndarray, rev_ms: np.ndarray, lead_ms: int):
    if rev_ms.size == 0:
        return np.full(times.size, -1, dtype=np.int64), np.full(times.size, -1, dtype=np.int64)
    place = np.searchsorted(rev_ms, times, side="right")
    has = place < rev_ms.size
    turn = np.where(has, place, -1)
    lead = np.full(times.size, -1, dtype=np.int64)
    lead[has] = rev_ms[place[has]] - times[has]
    return lead, turn


def _score_tail(directory, order, say, recv, values, rev_ms, lead, turn, positive, counts) -> None:
    """One series, one tail. The cut is a percentile of the feature on the prefix. The rest is the read."""

    series = str(order["fit_series"])
    quantile = float(order["fit_quantile"])
    side = str(order["fit_side"])
    fit_ms = int(order["fit_ms"])
    min_hits = int(order["min_hits"])
    start = _leg_start(recv, rev_ms, int(order["hold_ms"]))
    level = _one_level(values[:, NAMES.index(series)], start)
    fit = recv < int(recv[0]) + fit_ms
    sample = level[fit & np.isfinite(level)]
    if sample.size < MIN_POINTS:
        (directory / "discover.txt").write_text(f"fit: none, finite={sample.size}\n")
        (directory / "read.txt").write_text("rule=none result=no\n")
        return
    cut = float(np.quantile(sample, quantile))
    say(f"tail {series} {side} q{quantile} cut={cut} fit_finite={sample.size}")
    if side == ">":
        fire = np.isfinite(level) & (level > cut)
    else:
        fire = np.isfinite(level) & (level <= cut)
    read = recv >= int(recv[0]) + fit_ms + int(order["embargo_ms"])
    counted = _count(fire, positive, turn, lead, read, min_hits)
    base = _count(np.ones(recv.size, dtype=bool), positive, turn, lead, read, 1)
    (directory / "discover.txt").write_text(
        "\n".join(
            [
                f"start_ms={int(order['start_ms'])} slice_ms={int(order['slice_ms'])} hold_ms={int(order['hold_ms'])} lead_ms={int(order['lead_ms'])}",
                "rows " + " ".join(f"{name}={count}" for name, count in counts.items()),
                f"prints={recv.size} reversals={rev_ms.size} {_gaps(rev_ms)}",
                "tail: one series, the cut is a percentile of the feature on the prefix, the label is not used for the cut",
                f"rule=level:{series}:robust_z{side}q{quantile} threshold={cut!r} fit_rows={int(fit.sum())} fit_finite={sample.size}",
            ]
        )
        + "\n"
    )
    (directory / "read.txt").write_text(
        f"rule=level:{series}:robust_z{side}q{quantile} side={side} threshold={cut!r} {_line(counted)} "
        f"raw_precision={counted['raw']:.6f} "
        f"base_rate={base['precision']:.6f} base_lead_p50={base['lead_p50']} "
        f"candidates=1 min_hits={min_hits} result={'yes' if counted['reached'] else 'no'} "
        f"rows={int(read.sum())} reversals={rev_ms.size}\n"
    )


def _score_room(directory, order, say, recv, price, values, rev_ms, rev_side, lead, turn, positive, counts) -> None:
    """Frozen rule. No new cut. Distance from the fire to the next extreme, and the adverse move before it."""

    series = str(order["fit_series"])
    rule_side = str(order["frozen_side"])
    cut = float(order["frozen_threshold"])
    say(f"room {series} {rule_side} {cut}")
    start = _leg_start(recv, rev_ms, int(order["hold_ms"]))
    level = _one_level(values[:, NAMES.index(series)], start)
    if rule_side == ">":
        fire = np.isfinite(level) & (level > cut)
    else:
        fire = np.isfinite(level) & (level <= cut)
    rev_px = _reversal_price(recv, price, rev_ms)
    rows = [
        f"start_ms={int(order['start_ms'])} slice_ms={int(order['slice_ms'])} hold_ms={int(order['hold_ms'])} lead_ms={int(order['lead_ms'])}",
        "rows " + " ".join(f"{name}={count}" for name, count in counts.items()),
        f"prints={recv.size} span_ms={int(recv[-1] - recv[0])} reversals={rev_ms.size} {_gaps(rev_ms)}",
        "room: the threshold is the one from the earlier tail, the label does not move it",
        f"rule=level:{series}:robust_z{rule_side}{cut!r}",
        "to_extreme_bp is the price distance from the print to the next extreme, in that extreme's direction",
        "adverse_bp is the worst move against that direction between the print and the extreme",
        "behind_bp is that same adverse move between the previous extreme and the print",
    ]
    (directory / "discover.txt").write_text("\n".join(rows) + "\n")
    lines = [
        _room_line("fires", fire, recv, price, rev_ms, rev_px, rev_side, turn, positive),
        _room_line("approach", fire & positive, recv, price, rev_ms, rev_px, rev_side, turn, positive),
        _room_line("approach_all", positive, recv, price, rev_ms, rev_px, rev_side, turn, positive),
    ]
    (directory / "read.txt").write_text("\n".join(lines) + "\n")


def _reversal_price(recv, price, rev_ms):
    place = np.searchsorted(recv, rev_ms, side="left")
    place = np.clip(place, 0, recv.size - 1)
    return price[place]


def _room_line(name, mask, recv, price, rev_ms, rev_px, rev_side, turn, positive) -> str:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool) & (turn >= 0))
    if idx.size == 0:
        return f"{name} n=0"
    coming = turn[idx]
    toward = np.asarray(rev_side, dtype=np.float64)[coming]
    ext = rev_px[coming]
    px = price[idx]
    to_bp = (ext - px) / px * toward * 1e4
    adverse = np.empty(idx.size)
    behind = np.empty(idx.size)
    for slot, print_i in enumerate(idx):
        end = int(np.searchsorted(recv, rev_ms[coming[slot]], side="left"))
        span = price[print_i : end + 1]
        adverse[slot] = _adverse(px[slot], span, toward[slot])
        begin = 0 if coming[slot] == 0 else int(np.searchsorted(recv, rev_ms[coming[slot] - 1], side="left"))
        back = price[begin : print_i + 1]
        behind[slot] = _adverse(px[slot], back, toward[slot])
    hit = positive[idx]
    return (
        f"{name} n={idx.size} approach={int(hit.sum())} "
        f"to_extreme_bp_p50={_q(to_bp):.3f} to_extreme_bp_p10={_q(to_bp, 0.1):.3f} to_extreme_bp_p90={_q(to_bp, 0.9):.3f} "
        f"adverse_bp_p50={_q(adverse):.3f} behind_bp_p50={_q(behind):.3f} "
        f"to_ge_0.67bp={float(np.mean(to_bp >= 0.667)):.3f}"
    )


def _adverse(px, span, toward) -> float:
    if span.size == 0 or not px:
        return 0.0
    against = (px - span) / px * toward * 1e4
    return float(np.nanmax(against)) if against.size else 0.0


def _q(values, q=0.5) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    return float(np.quantile(finite, q))


def _score_step(directory, order, say, recv, price, rev_ms, lead, turn, positive, counts) -> None:
    """The last price step is shorter than the median step of the same leg. One rule, no search."""

    min_steps = int(order["min_steps"])
    min_hits = int(order["min_hits"])
    say(f"step shrink, min_steps={min_steps}")
    start = _leg_start(recv, rev_ms, int(order["hold_ms"]))
    fire = _step_shrink(price, start, min_steps)
    whole = np.ones(recv.size, dtype=bool)
    counted = _count(fire, positive, turn, lead, whole, min_hits)
    base = _count(whole, positive, turn, lead, whole, 1)
    (directory / "discover.txt").write_text(
        "\n".join(
            [
                f"start_ms={int(order['start_ms'])} slice_ms={int(order['slice_ms'])} hold_ms={int(order['hold_ms'])} lead_ms={int(order['lead_ms'])}",
                "rows " + " ".join(f"{series}={count}" for series, count in counts.items()),
                f"prints={recv.size} reversals={rev_ms.size} {_gaps(rev_ms)}",
                "step: no search, the rule was written before this window",
                f"rule=deal_step<median_of_leg min_steps={min_steps}",
            ]
        )
        + "\n"
    )
    (directory / "read.txt").write_text(
        f"rule=deal_step<median_of_leg min_steps={min_steps} {_line(counted)} "
        f"raw_precision={counted['raw']:.6f} "
        f"base_rate={base['precision']:.6f} base_lead_p50={base['lead_p50']} "
        f"candidates=1 min_hits={min_hits} result={'yes' if counted['reached'] else 'no'} "
        f"rows={recv.size} reversals={rev_ms.size}\n"
    )


def _step_shrink(price: np.ndarray, start: np.ndarray, min_steps: int) -> np.ndarray:
    """Absolute print-to-print step, only when both prints sit on this leg, against the median of earlier ones."""

    step = np.full(price.size, np.nan)
    if price.size > 1:
        step[1:] = np.abs(np.diff(price.astype(np.float64)))
        same = np.zeros(price.size, dtype=bool)
        same[1:] = (np.arange(1, price.size) - 1) >= start[1:]
        step[~same] = np.nan
    fire = np.zeros(price.size, dtype=bool)
    for index in range(price.size):
        if not np.isfinite(step[index]):
            continue
        before = step[int(start[index]) : index]
        before = before[np.isfinite(before)]
        if before.size < min_steps:
            continue
        fire[index] = step[index] < float(np.median(before))
    return fire


def _score_frozen(directory, order, say, recv, values, rev_ms, lead, turn, positive, counts) -> None:
    """One rule, already named, on the whole slice. Nothing here is chosen."""

    name = str(order["frozen_rule"])
    side = str(order["frozen_side"])
    cut = float(order["frozen_threshold"])
    min_hits = int(order["min_hits"])
    say(f"frozen {name} {side} {cut}")
    start = _leg_start(recv, rev_ms, int(order["hold_ms"]))
    if name.startswith("level:"):
        member = name.split(":")[1]
        level = _one_level(values[:, NAMES.index(member)], start)
        if side == ">":
            fire = np.isfinite(level) & (level > cut)
        else:
            fire = np.isfinite(level) & (level <= cut)
    else:
        left_name, right_name, member = _parse_frozen(name)
        level = _one_level(values[:, NAMES.index(member)], start)
        oppose = _one_against(values[:, NAMES.index(left_name)], values[:, NAMES.index(right_name)])
        known = np.isfinite(oppose) & (oppose > 0) & np.isfinite(level)
        if side == ">":
            fire = known & (level > cut)
        else:
            fire = known & (level <= cut)
    whole = np.ones(recv.size, dtype=bool)
    counted = _count(fire, positive, turn, lead, whole, min_hits)
    base = _count(whole, positive, turn, lead, whole, 1)
    (directory / "discover.txt").write_text(
        "\n".join(
            [
                f"start_ms={int(order['start_ms'])} slice_ms={int(order['slice_ms'])} hold_ms={int(order['hold_ms'])} lead_ms={int(order['lead_ms'])}",
                "rows " + " ".join(f"{series}={count}" for series, count in counts.items()),
                f"prints={recv.size} reversals={rev_ms.size} {_gaps(rev_ms)}",
                "frozen: no search, the rule and the threshold are the ones from the earlier discover",
                f"rule={name} side={side} threshold={cut!r}",
            ]
        )
        + "\n"
    )
    (directory / "read.txt").write_text(
        f"rule={name} side={side} threshold={cut!r} {_line(counted)} "
        f"raw_precision={counted['raw']:.6f} "
        f"base_rate={base['precision']:.6f} base_lead_p50={base['lead_p50']} "
        f"candidates=1 min_hits={min_hits} result={'yes' if counted['reached'] else 'no'} "
        f"rows={recv.size} reversals={rev_ms.size}\n"
    )


def _parse_frozen(name: str) -> tuple[str, str, str]:
    head, tail = name.split(":against+level:")
    left_name, right_name = head.removeprefix("pair:").split(":")
    member = tail.split(":robust_z")[0]
    return left_name, right_name, member


def _one_level(series: np.ndarray, start: np.ndarray) -> np.ndarray:
    out = np.full(series.size, np.nan)
    for index in range(series.size):
        if not np.isfinite(series[index]):
            continue
        before = series[int(start[index]) : index]
        before = before[np.isfinite(before)]
        if before.size < MIN_POINTS:
            continue
        median = float(np.median(before))
        mad = float(np.median(np.abs(before - median)))
        if mad == 0:
            continue
        out[index] = (series[index] - median) / (MAD_SCALE * mad)
    return out


def _one_against(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    first = np.sign(left)
    second = np.sign(right)
    first[~np.isfinite(left)] = np.nan
    second[~np.isfinite(right)] = np.nan
    known = np.isfinite(first) & np.isfinite(second) & (first != 0) & (second != 0)
    out = np.full(left.size, np.nan)
    out[known] = (first[known] * second[known] < 0).astype(np.float64)
    return out


def _confluence(level, against, left, right, discover, quantiles, offer) -> None:
    """A fire needs both: the two latest signs oppose, and one of the two series is in its tail."""

    for slot, (a, b) in enumerate(zip(left, right)):
        oppose = against[:, slot]
        for member in (int(a), int(b)):
            _and_tail(
                level[:, member],
                oppose,
                discover,
                quantiles,
                f"pair:{NAMES[int(a)]}:{NAMES[int(b)]}:against+level:{NAMES[member]}:robust_z",
                offer,
            )


def _and_tail(column, oppose, discover, quantiles, name, offer) -> None:
    finite = column[discover & np.isfinite(column)]
    if finite.size < MIN_POINTS or np.unique(finite).size < 2:
        return
    cuts = np.quantile(finite, quantiles)
    known = np.isfinite(oppose) & (oppose > 0) & np.isfinite(column)
    for quantile, cut in zip(quantiles, cuts):
        if quantile >= 0.5:
            hit = known & (column > cut)
            offer(Rule(f"{name}>q{float(quantile)}", ">", float(quantile), float(cut)), np.where(hit, 1.0, np.nan))
        if quantile <= 0.5:
            hit = known & (column <= cut)
            offer(Rule(f"{name}<=q{float(quantile)}", "<=", float(quantile), float(cut)), np.where(hit, 1.0, np.nan))


def _thresholds(column, discover, quantiles, name, offer) -> None:
    finite = column[discover & np.isfinite(column)]
    if finite.size < MIN_POINTS or np.unique(finite).size < 2:
        return
    cuts = np.quantile(finite, quantiles)
    for quantile, cut in zip(quantiles, cuts):
        # A cut that keeps almost every finite value only marks that the value exists.
        if quantile >= 0.5:
            offer(Rule(name, ">", float(quantile), float(cut)), column)
        if quantile <= 0.5:
            offer(Rule(name, "<=", float(quantile), float(cut)), column)


def _count(fire, positive, turn, lead, mask, min_hits: int) -> dict:
    fire = np.asarray(fire, dtype=bool) & mask
    hit = fire & positive & mask
    turns = int(np.unique(turn[fire & (turn >= 0)]).size)
    hit_turns = int(np.unique(turn[hit]).size) if hit.any() else 0
    fires = int(fire.sum())
    hits = int(hit.sum())
    rows = int(mask.sum())
    reached = hit_turns >= min_hits and fires > 0
    fired_lead = lead[fire & (lead >= 0)]
    return {
        "fires": fires,
        "hits": hits,
        "turns": turns,
        "hit_turns": hit_turns,
        "precision": (hits / fires) if reached else 0.0,
        "raw": (hits / fires) if fires else 0.0,
        "fire_rate": (fires / rows) if rows else 0.0,
        "lead_p50": int(np.median(fired_lead)) if fired_lead.size else -1,
        "reached": reached,
    }


def _line(counted: dict) -> str:
    return (
        f"fires={counted['fires']} hits={counted['hits']} turns={counted['turns']} "
        f"hit_turns={counted['hit_turns']} precision={counted['precision']:.6f} "
        f"fire_rate={counted['fire_rate']:.6f} lead_p50={counted['lead_p50']}"
    )


def _gaps(rev_ms: np.ndarray) -> str:
    if rev_ms.size < 2:
        return "gap_p50=none"
    gaps = np.diff(rev_ms)
    return f"gap_p10={int(np.quantile(gaps, 0.1))} gap_p50={int(np.quantile(gaps, 0.5))} gap_p90={int(np.quantile(gaps, 0.9))}"


def _column(name, names, level, pearson, against, left, right):
    if name.startswith("level:"):
        channel = name.split(":")[1]
        return level[:, names.index(channel)]
    pair, kind = name.rsplit(":", 1)
    _pair, a, b = pair.split(":")
    slot = int(np.flatnonzero((left == names.index(a)) & (right == names.index(b)))[0])
    return pearson[:, slot] if kind == "pearson" else against[:, slot]

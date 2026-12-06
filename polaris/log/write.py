"""The discover log and the read log. Two files, kept apart.

``discover.txt`` sees the discover range only. One line per column of the
family: whether it was constant, empty or too thin to run, and its best rule
with fires, hits, turns, hit turns, misses and precision. Above them the
winner and the number of candidates that ran. It names no column that was not
in the family and holds nothing of a read row.

``read.txt`` is one line: the frozen rule, fires, hits, turns, hit turns,
precision, base rate and the number of candidates the rule won against. It
holds no second-best rule and proposes no column.

Fires and hits are rows. Turns and hit turns are right extremes. Precision is
in turns. The row counts are there to be read, not to rank.
"""

from __future__ import annotations

import os
from pathlib import Path

from typing import TYPE_CHECKING

from polaris.read.count import Reading
from polaris.select.rule import Selection

if TYPE_CHECKING:
    from polaris.order.file import Order

DISCOVER = "discover.txt"
READ = "read.txt"
UNREAD = "unread"
HEAD = "column state finite rule threshold fires hits turns hit_turns misses precision"


class LogError(ValueError):
    """A read log on disk is not the one line this module writes."""


def discover(order: "Order", found: Selection, *, rows: int, positive_rows: int, turns: int, positive_turns: int) -> str:
    """The text of ``discover.txt``."""

    lines = [
        f"discover log, family {order.family}",
        f"order: {order.source} sha256={order.digest}",
        f"map: {order.map}",
        f"discover: [{order.discover[0]}, {order.discover[1]}) on the decision clock "
        f"decide_ms={order.decide_ms} grid_ms={order.grid_ms} lead_ms={order.lead_ms} horizon_ms={order.horizon_ms}",
        f"target_folds: {len(order.target_folds)} channel_folds: {len(order.channel_folds)} "
        f"columns: {order.columns} candidates: {order.candidates}",
        f"min_hits: {order.min_hits} min_points: {order.min_points} "
        f"quantiles: {' '.join(repr(q) for q in order.quantiles)}",
        f"rows: {rows} positive_rows: {positive_rows} turns: {turns} positive_turns: {positive_turns}",
        f"candidates_run: {found.ran} of {order.candidates}",
    ]
    if found.winner is None:
        lines.append(f"winner: none, no rule reached min_hits={order.min_hits}")
    else:
        lines.append(f"winner: {found.winner.name} threshold={found.winner.threshold!r} {_counts(found.score)}")
    lines.append(HEAD)
    for entry in found.columns:
        if entry.rule is None:
            lines.append(f"{entry.name} {entry.state} {entry.finite} - - - - - - - -")
            continue
        score = entry.score
        lines.append(
            f"{entry.name} {entry.state} {entry.finite} {entry.rule.side}q{entry.rule.quantile!r} "
            f"{entry.rule.threshold!r} {score.fires} {score.hits} {score.turns} {score.hit_turns} "
            f"{score.misses} {score.precision:.6f}"
        )
    return "\n".join(lines) + "\n"


def read(order: "Order", reading: Reading, ran: int) -> str:
    """The one line of ``read.txt`` for a rule that was read."""

    score = reading.score
    return (
        f"rule={reading.rule.name} threshold={reading.rule.threshold!r} fires={score.fires} hits={score.hits} "
        f"turns={score.turns} hit_turns={score.hit_turns} precision={score.ratio:.6f} "
        f"base_rate={reading.base_rate:.6f} candidates={ran} min_hits={order.min_hits} "
        f"result={'yes' if reading.result else 'no'} rows={reading.rows} valued={reading.valued} "
        f"map={order.map} read={order.read[0]}:{order.read[1]} order={order.digest[:16]}\n"
    )


def unread(order: "Order", ran: int) -> str:
    """The one line of ``read.txt`` when there was no winner. The read range stays unread."""

    return (
        f"rule=none candidates={ran} min_hits={order.min_hits} result=no "
        f"map={order.map} read={UNREAD} order={order.digest[:16]}\n"
    )


def write(path: str | Path, text: str) -> Path:
    """Write a log whole, or not at all."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(part, path)
    return path


def parse(line: str) -> dict[str, str]:
    """The fields of a read line."""

    pairs = [token.partition("=") for token in line.split()]
    if not pairs or any(not sep for _key, sep, _value in pairs):
        raise LogError(f"not a read line: {line!r}")
    return {key: value for key, _sep, value in pairs}


def taken(runs: str | Path) -> list[tuple[str, int, int, str]]:
    """Read ranges already spent, as ``(map, a, b, log)``. A range is read once."""

    out = []
    root = Path(runs)
    if not root.is_dir():
        return out
    for path in sorted(root.glob(f"*/{READ}")):
        text = path.read_text(encoding="utf-8")
        if text.count("\n") != 1:
            raise LogError(f"{path} is not one line")
        fields = parse(text)
        if "map" not in fields or "read" not in fields:
            raise LogError(f"{path} names no map or no read range")
        if fields["read"] == UNREAD:
            continue
        a, _sep, b = fields["read"].partition(":")
        out.append((fields["map"], int(a), int(b), str(path)))
    return out


def _counts(score) -> str:
    return (
        f"fires={score.fires} hits={score.hits} turns={score.turns} hit_turns={score.hit_turns} "
        f"misses={score.misses} precision={score.precision:.6f}"
    )

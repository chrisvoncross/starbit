"""An order: what a pass fixes before its first number exists.

The file is TOML. It names the map, the family, the target folds and the
channel folds as lists, ``grid_ms``, ``decide_ms``, ``lead_ms``, ``horizon_ms``,
``min_hits``, ``min_points``, the quantiles, the discover range, the read
range, ``embargo_ms``, the column count and the candidate count. If one is
missing, or one is there that is not known, the order does not run.

The counts follow from the lists. The order states them anyway, so that the
size of the search is written down before any score. An order whose stated
counts differ from its lists does not run. All folds of a map is a legal
order. A shorter list is a smaller order.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from polaris.family.columns import FAMILY, FamilyError, candidates, count, folds, points
from polaris.group.score import GroupError, hits, ranges
from polaris.prefix.grid import PrefixError, whole
from polaris.read.count import ReadError, embargo
from polaris.select.rule import SelectError, levels
from polaris.span.rows import SpanError, window
from polaris.early.gate import EarlyError

FIELDS = (
    "family",
    "map",
    "target_folds",
    "channel_folds",
    "grid_ms",
    "decide_ms",
    "lead_ms",
    "horizon_ms",
    "min_hits",
    "min_points",
    "quantiles",
    "discover",
    "read",
    "embargo_ms",
    "columns",
    "candidates",
)


class OrderError(ValueError):
    """The order leaves something open, states a count its lists do not give, or names a family this code does not have."""


@dataclass(frozen=True)
class Order:
    """A checked order. ``digest`` is the SHA-256 of the file as written."""

    family: str
    map: str
    target_folds: tuple[int, ...]
    channel_folds: tuple[int, ...]
    grid_ms: int
    decide_ms: int
    lead_ms: int
    horizon_ms: int
    min_hits: int
    min_points: int
    quantiles: tuple[float, ...]
    discover: tuple[int, int]
    read: tuple[int, int]
    embargo_ms: int
    columns: int
    candidates: int
    digest: str = ""
    source: str = ""


def load(path: str | Path) -> Order:
    """Read and check an order file."""

    raw = Path(path).read_bytes()
    try:
        body = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise OrderError(f"{path} is not TOML: {exc}") from exc
    return check(body, digest=hashlib.sha256(raw).hexdigest(), source=str(path))


def check(body: Mapping, *, digest: str = "", source: str = "") -> Order:
    """An order from its fields, or the reason it does not run."""

    missing = [name for name in FIELDS if name not in body]
    if missing:
        raise OrderError(f"the order leaves open: {', '.join(missing)}")
    unknown = sorted(set(body) - set(FIELDS))
    if unknown:
        raise OrderError(f"the order names fields this pass does not know: {', '.join(unknown)}")
    if body["family"] != FAMILY:
        raise OrderError(f"the only family this code computes is {FAMILY!r}, got {body['family']!r}")
    if not isinstance(body["map"], str) or not body["map"] or "/" in body["map"]:
        raise OrderError(f"map must name one directory under the maps, got {body['map']!r}")
    try:
        targets = folds(_list(body, "target_folds"), "target_folds")
        series = folds(_list(body, "channel_folds"), "channel_folds")
        grid_ms = whole(body["grid_ms"], "grid_ms")
        decide_ms = whole(body["decide_ms"], "decide_ms")
        lead_ms, horizon_ms = window(body["lead_ms"], body["horizon_ms"])
        min_hits = hits(body["min_hits"])
        min_points = points(body["min_points"])
        quantiles = levels(_list(body, "quantiles"))
        discover, read = ranges(body["discover"], body["read"])
        embargo_ms = embargo(body["embargo_ms"])
    except (FamilyError, PrefixError, SpanError, EarlyError, GroupError, SelectError, ReadError) as exc:
        raise OrderError(str(exc)) from exc
    if decide_ms % grid_ms:
        raise OrderError(f"decide_ms={decide_ms} must be a multiple of grid_ms={grid_ms}")
    columns = count(len(targets), len(series))
    rules = candidates(columns, len(quantiles))
    if _count(body, "columns") != columns:
        raise OrderError(f"the order states {body['columns']} columns, its lists give {columns}")
    if _count(body, "candidates") != rules:
        raise OrderError(f"the order states {body['candidates']} candidates, its lists and quantiles give {rules}")
    return Order(
        family=FAMILY,
        map=body["map"],
        target_folds=targets,
        channel_folds=series,
        grid_ms=grid_ms,
        decide_ms=decide_ms,
        lead_ms=lead_ms,
        horizon_ms=horizon_ms,
        min_hits=min_hits,
        min_points=min_points,
        quantiles=quantiles,
        discover=discover,
        read=read,
        embargo_ms=embargo_ms,
        columns=columns,
        candidates=rules,
        digest=digest,
        source=source,
    )


def _list(body: Mapping, name: str) -> list:
    value = body[name]
    if not isinstance(value, (list, tuple)):
        raise OrderError(f"{name} must be a list, got {value!r}")
    return list(value)


def _count(body: Mapping, name: str) -> int:
    value = body[name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise OrderError(f"{name} must be a whole number, got {value!r}")
    return value

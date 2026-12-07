"""Steps 1 to 3: the pin, the close of the window, the scan.

This is the only import of Helios. It does not open ``warehouse/`` itself.
No PyIceberg, no S3. It does not shorten the window and does not change a
value. A stream that does not cover the window ends the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence

import pyarrow as pa

from orion.ingress.helios.pin import pin
from orion.ingress.helios.scan import scan

PLAN = "plan.json"
RANK = ("depth", "deal", "ticker", "fair_price", "index_price", "funding", "contract")
STEADY = ("depth", "deal", "ticker", "fair_price", "index_price", "funding")
NEVER_STILL = ("depth", "deal")


class SourceError(ValueError):
    """A stream is not one of the log, or it does not cover the window."""


def plan(streams: Sequence[str], window: tuple[int, int], out: str | Path) -> dict:
    """Pin the named streams for the window. ``plan.json`` lies in the folder of the log."""

    names = [str(name) for name in streams]
    strangers = [name for name in names if name not in RANK]
    if not names or strangers or len(set(names)) != len(names):
        raise SourceError(f"streams must be named once each out of {RANK}, got {names}")
    return pin(names, window, Path(out) / PLAN)


def close(body: dict, slack_ms: int) -> dict[str, bool]:
    """Say per stream whether its reach was checked. End the run where a steady stream falls short.

    A stream covers ``[a, b)`` if its reach starts at or before ``a`` and ends
    at or after ``b + slack_ms``. ``depth`` and ``deal`` also need a planned
    file: the reach is a minimum and a maximum, and a hole between them has
    the same bounds as a quiet minute. ``contract`` is thin. Its last stamp
    does not say whether it reaches ``b``, so its reach is not checked.
    """

    if isinstance(slack_ms, bool) or not isinstance(slack_ms, int) or slack_ms < 0:
        raise SourceError(f"slack_ms must be a whole number of milliseconds, zero or more, got {slack_ms!r}")
    a, b = body["window"]
    checked = {}
    for name, entry in body["tables"].items():
        checked[name] = name in STEADY
        if not checked[name]:
            continue
        reach = entry["reach"]
        if reach is None or reach[0] > a or reach[1] < b + slack_ms:
            raise SourceError(f"{name} reaches {reach}, the window needs [{a}, {b + slack_ms}]")
        if name in NEVER_STILL and not entry["files"]:
            raise SourceError(f"{name} has no planned file in [{a}, {b})")
    return checked


def rows(body: dict, stream: str, out: str | Path, columns: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
    """Columns of the stream, in the order of the plan, values as in the file.

    No column list means every column of the plan.
    """

    names = list(columns) if columns is not None else [field["name"] for field in body["tables"][stream]["schema"]]
    return scan(Path(out) / PLAN, stream, names)

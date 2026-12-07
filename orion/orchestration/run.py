"""Walk the window in receive order. The scratch stays on the container disk."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pyarrow as pa

from orion.asof import source
from orion.asof.order import OrderError, disorder, reorder

MEASURED_MS = {"depth": 5_974, "deal": 0}

WINDOW = (1796499300138, 1796538462031)
SYMBOL = 187
STREAMS = ("depth", "deal")
SLACK_MS = 0
SCRATCH = Path("/tmp/starbit-stream")


def run(
    window: tuple[int, int],
    symbol: int,
    scratch: Path = SCRATCH,
    streams: tuple[str, ...] = STREAMS,
    slack_ms: int = SLACK_MS,
) -> Iterator[tuple[str, pa.RecordBatch]]:
    """Plan the window onto the container disk and release one symbol as the bound allows.

    Other symbols are not kept. A stream without a measured bound does not start.
    """

    if symbol < 0:
        raise OrderError(f"symbol is zero or more, got {symbol}")
    unknown = [name for name in streams if name not in MEASURED_MS]
    if unknown:
        raise OrderError(f"no measured disorder bound for {unknown}")
    scratch.mkdir(parents=True, exist_ok=True)
    body = source.plan(streams, window, scratch)
    source.close(body, slack_ms)
    try:
        for name in streams:
            print(f"orchestration stream={name} lateness_ms={MEASURED_MS[name]}", flush=True)
            for batch in reorder(source.rows(body, name, scratch), MEASURED_MS[name], scratch / name, symbol=symbol):
                yield name, batch
    finally:
        plan = scratch / "plan.json"
        plan.unlink(missing_ok=True)


def measure(
    window: tuple[int, int] = WINDOW,
    symbol: int = SYMBOL,
    scratch: Path = SCRATCH,
    streams: tuple[str, ...] = STREAMS,
    slack_ms: int = SLACK_MS,
) -> dict[str, int]:
    """The smallest bound that keeps every row: the largest backward step in this read order."""

    scratch.mkdir(parents=True, exist_ok=True)
    body = source.plan(streams, window, scratch)
    source.close(body, slack_ms)
    found = {}
    try:
        for name in streams:
            print(f"orchestration measure={name}", flush=True)
            found[name] = disorder(source.rows(body, name, scratch, ("symbol_id", "recv_ms")), symbol)
            print(f"orchestration measure={name} worst_ms={found[name]}", flush=True)
    finally:
        plan = scratch / "plan.json"
        plan.unlink(missing_ok=True)
    return found


def main() -> None:
    _env(Path("/workspace/starbit/.env"))
    for name, batch in run(WINDOW, SYMBOL):
        print(f"orchestration {name} rows={batch.num_rows}", flush=True)


def _env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        row = line.strip()
        if not row or row.startswith("#") or "=" not in row:
            continue
        key, value = row.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


if __name__ == "__main__":
    main()

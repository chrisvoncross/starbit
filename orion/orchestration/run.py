"""Walk the farm chunks for one symbol. The months stay in the bucket."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from orion.ingress.helios.catalog import RANK, WAREHOUSE
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.path import FARM, HOLD_MS, LEAF, walk

# ticker, fair, index, and funding: largest backward step on the 3-minute prefix
# starting at 1796499300138. A later jump raises instead of releasing early.
MEASURED_MS = {
    "depth": 5_974,
    "deal": 0,
    "ticker": 0,
    "fair_price": 0,
    "index_price": 0,
    "funding": 0,
    "contract": 0,
    "kline": 0,
    "depth_top": 0,
    "depth_step": 0,
}

SYMBOL = 187
STREAMS = RANK
SLACK_MS = 0


class OrderError(ValueError):
    """A stream has no measured bound, or a receive stamp went back past it."""


def read(
    window: tuple[int, int] | None = None,
    symbol: int = SYMBOL,
    streams: tuple[str, ...] = STREAMS,
    root: str = WAREHOUSE,
    limit: int | None = None,
) -> Iterator[tuple[str, list[Message]]]:
    """Chunks through the measured disorder bounds. One reader for train and proof."""

    if symbol < 0:
        raise OrderError(f"symbol is zero or more, got {symbol}")
    unknown = [name for name in streams if name not in MEASURED_MS]
    if unknown:
        raise OrderError(f"no measured disorder bound for {unknown}")
    wanted = {LEAF[name] for name in streams}
    seen = {name: None for name in streams}
    for chunk_id, rows in walk(symbol, root, HOLD_MS, window, limit):
        kept = []
        for message in rows:
            farm = FARM[message.stream]
            if message.stream not in wanted:
                continue
            last = seen[farm]
            if last is not None and message.recv_ms < last - MEASURED_MS[farm]:
                raise OrderError(f"{farm} recv_ms {message.recv_ms} arrived after {last}")
            if last is None or message.recv_ms > last:
                seen[farm] = message.recv_ms
            kept.append(message)
        yield chunk_id, kept


def run(
    window: tuple[int, int] | None = None,
    symbol: int = SYMBOL,
    streams: tuple[str, ...] = STREAMS,
    root: str = WAREHOUSE,
    limit: int | None = None,
) -> Iterator[Message]:
    """Walk mixed messages. A stream without a bound does not start."""

    for _chunk, rows in read(window, symbol, streams, root, limit):
        yield from rows


def main() -> None:
    _env(Path("/workspace/starbit/.env"))
    rows = 0
    for message in run(None, SYMBOL, limit=8):
        rows += 1
        if rows == 1 or rows % 1000 == 0:
            print(f"orchestration {message.stream} recv_ms={message.recv_ms} rows={rows}", flush=True)
    print(f"orchestration done rows={rows}", flush=True)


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

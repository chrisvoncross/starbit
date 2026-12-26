"""Der Leser. Er geht die Chunks. `walk` gibt ein Symbol. `walk_many` mischt die Champions nach `recv_ms`.

``value`` ist der Preis. ``size`` ist die Menge. ``deal`` liest den Preis, ``size(deal)`` die Menge.
Jede weitere Zahl der Zeile bleibt eine Spalte. Eine Null bleibt draußen.
"""

from __future__ import annotations

import heapq
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from orion.models.cosmo.config import BOOKS, FARM_WORKERS, MEASURED_MS, STITCH_MS, WAREHOUSE, bind, farm_ready

bind()

import pyarrow.compute as pc
import pyarrow.parquet as pq

from orion.ingress.helios.catalog import RANK, chunks, snapshot_paths
from orion.ingress.helios.chunk import read as read_chunk
from orion.models.cosmo.run.ckpt import KEEP

_POOL: ThreadPoolExecutor | None = None


def farm_pool() -> ThreadPoolExecutor:
    """The one reader pool. Chunks, heads and single-symbol prefetch share it."""
    global _POOL
    bind()
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=FARM_WORKERS)
    return _POOL


@dataclass(frozen=True)
class Message:
    symbol: int
    stream: str
    recv_ms: int
    value: float | None = None
    side: str = ""
    size: float | None = 0.0
    columns: tuple[tuple[str, object], ...] = ()

LEAF = {
    "depth": "depth",
    "deal": "deal",
    "ticker": "ticker",
    "fair_price": "fair",
    "index_price": "index",
    "funding": "funding",
    "contract": "contract",
    "kline": "kline",
    "depth_top": "depth_top",
    "depth_step": "depth_step",
}
FARM = {leaf: name for name, leaf in LEAF.items()}
_PRICE = {
    "depth": ("price",),
    "deal": ("price",),
    "ticker": ("last_price", "last", "price"),
    "fair": ("price", "fair"),
    "index": ("price", "index"),
    "funding": ("rate", "funding_rate", "funding"),
    "kline": ("c",),
    "depth_top": ("price",),
    "depth_step": ("price",),
    "contract": (),
}
_SIZE = ("qty", "size", "quantity")
_SKIP = ("symbol_id", "recv_ms", "side")


def read(folder: Path, symbol: int) -> list[Message]:
    """One symbol from a built folder of stream files, in receive order."""

    tables = {}
    rank = list(RANK)
    manifest = Path(folder) / "manifest.json"
    if manifest.is_file():
        body = json.loads(manifest.read_text(encoding="utf-8"))
        rank = list(body.get("rank") or RANK)
    for name in rank:
        file = Path(folder) / f"{name}.parquet"
        if file.exists():
            tables[name] = _symbol(file, symbol)
    return _named(_messages(tables, symbol, rank))


def walk(
    symbol: int,
    root: str = WAREHOUSE,
    hold_ms: int = STITCH_MS,
    window: tuple[int, int] | None = None,
    limit: int | None = None,
    catalog: list[dict] | None = None,
    pool: ThreadPoolExecutor | None = None,
):
    """Chunks in catalog order. A short hold stitches the rare overlap."""

    farm_ready()
    pending: list[tuple[int, int, int, Message]] = []
    emitted = None
    offset = 0
    rank = {name: index for index, name in enumerate(RANK)}
    names = _Carry()
    catalog = _cut(farm_catalog(root) if catalog is None else catalog, window, hold_ms)
    if limit is not None:
        catalog = catalog[:limit]
    ahead = farm_pool() if pool is None else pool
    nxt = None
    for place, chunk in enumerate(catalog):
        if place == 0:
            tables = read_chunk(chunk, symbol, ahead)
        else:
            tables = nxt.result()
        nxt = ahead.submit(read_chunk, catalog[place + 1], symbol, ahead) if place + 1 < len(catalog) else None
        high = None
        for name, table in tables.items():
            if table is None or table.num_rows == 0:
                continue
            leaf = LEAF[name]
            stamps = table.column("recv_ms").to_pylist()
            for index, stamp in enumerate(stamps):
                recv = int(stamp)
                if window is not None and (recv < window[0] or recv >= window[1]):
                    continue
                pending.append((recv, rank[name], offset + index, _message(table, index, symbol, leaf, recv)))
                high = recv if high is None else max(high, recv)
            offset += table.num_rows
        pending.sort(key=lambda item: (item[0], item[1], item[2]))
        if high is None:
            continue
        edge = high - hold_ms
        ready = [item for item in pending if item[0] <= edge]
        pending = [item for item in pending if item[0] > edge]
        for item in ready:
            _bound(item[3], emitted)
            emitted = item[0] if emitted is None else max(emitted, item[0])
        if ready:
            yield chunk["id"], names.take([item[3] for item in ready])
    if pending:
        pending.sort(key=lambda item: (item[0], item[1], item[2]))
        for item in pending:
            _bound(item[3], emitted)
            emitted = item[0] if emitted is None else max(emitted, item[0])
        yield "end", names.take([item[3] for item in pending], final=True)


def messages(
    symbol: int,
    root: str = WAREHOUSE,
    hold_ms: int = STITCH_MS,
    window: tuple[int, int] | None = None,
    limit: int | None = None,
    catalog: list[dict] | None = None,
    pool: ThreadPoolExecutor | None = None,
):
    """The same walk, one message at a time."""

    farm_ready()
    for _chunk, rows in walk(symbol, root, hold_ms, window, limit, catalog, pool):
        yield from rows


def walk_many(
    windows: dict[int, tuple[int, int]],
    root: str = WAREHOUSE,
    hold_ms: int = STITCH_MS,
    limit: int | None = None,
):
    """Every champion message, merged by receive time. One tape stays one symbol."""

    farm_ready()
    catalog = farm_catalog(root)
    pool = farm_pool()
    streams = {
        symbol: messages(symbol, root, hold_ms, window, limit, catalog, pool)
        for symbol, window in windows.items()
    }
    heap: list[tuple[int, int, int, Message, object]] = []
    seq = 0
    heads = [None] * len(streams)
    workers = []

    def fill(index, stream):
        heads[index] = next(stream, None)

    for index, stream in enumerate(streams.values()):
        worker = threading.Thread(target=fill, args=(index, stream))
        worker.start()
        workers.append(worker)
    for worker in workers:
        worker.join()
    for symbol, stream, message in zip(streams, streams.values(), heads):
        if message is None:
            continue
        heapq.heappush(heap, (message.recv_ms, symbol, seq, message, stream))
        seq += 1
    while heap:
        _recv, symbol, _seq, message, stream = heapq.heappop(heap)
        yield symbol, message
        nxt = next(stream, None)
        if nxt is None:
            continue
        heapq.heappush(heap, (nxt.recv_ms, symbol, seq, nxt, stream))
        seq += 1


def farm_catalog(root: str = WAREHOUSE) -> list[dict]:
    """The sealed catalog. Disk keeps the last read. A new snapshot list reads again."""

    farm_ready()
    path = KEEP / "catalog.json"
    stamp = list(snapshot_paths(root))
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("stamp") == stamp:
            return saved["chunks"]
    held = chunks(root)
    KEEP.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stamp": stamp, "chunks": held}), encoding="utf-8")
    return held


def _bound(message: Message, emitted: int | None) -> None:
    """A stream may go back only as far as ``MEASURED_MS``."""
    if emitted is None:
        return
    farm = FARM[message.stream]
    if message.recv_ms < emitted - MEASURED_MS[farm]:
        raise ValueError(f"{farm} goes back to {message.recv_ms} after {emitted}")


def _cut(catalog: list[dict], window: tuple[int, int] | None, hold_ms: int) -> list[dict]:
    if window is None:
        return catalog
    start, end = window
    kept = []
    for chunk in catalog:
        if chunk["through_recv_ms"] < start - hold_ms:
            continue
        kept.append(chunk)
        if chunk["through_recv_ms"] >= end + hold_ms:
            break
    return kept


def _messages(tables: dict, symbol: int, rank: list[str]) -> list[Message]:
    order = {name: index for index, name in enumerate(rank)}
    rows: list[tuple[int, int, int, Message]] = []
    for name, table in tables.items():
        if table is None or table.num_rows == 0:
            continue
        leaf = LEAF[name]
        stamps = table.column("recv_ms").to_pylist()
        for index, stamp in enumerate(stamps):
            rows.append((int(stamp), order.get(name, len(order)), index, _message(table, index, symbol, leaf, int(stamp))))
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in rows]


def _symbol(file: Path, symbol: int):
    parquet = pq.ParquetFile(file)
    names = parquet.schema_arrow.names
    if "symbol_id" not in names:
        raise ValueError("a log row names a symbol")
    sid = names.index("symbol_id")
    groups = []
    for index in range(parquet.metadata.num_row_groups):
        stats = parquet.metadata.row_group(index).column(sid).statistics
        if stats is None or (stats.min <= symbol <= stats.max):
            groups.append(index)
    if not groups:
        return None
    table = parquet.read_row_groups(groups)
    kept = table.filter(pc.equal(table.column("symbol_id"), symbol))
    if kept.num_rows == 0:
        return None
    return kept


def _named(rows: list[Message]) -> list[Message]:
    """Integer depth codes become bid and ask at the first uncrossed book. Words stay."""
    return _Carry().take(rows, final=True)


class _Carry:
    """Name integer depth codes once, then keep that map across hold yields."""

    def __init__(self) -> None:
        self.names: dict[str, dict[str, str]] = {}
        self.resting: dict[str, dict[tuple[str, float], float]] = {stream: {} for stream in BOOKS}
        self.buf: list[Message] = []

    def take(self, rows: list[Message], final: bool = False) -> list[Message]:
        self.buf.extend(rows)
        for row in rows:
            if row.stream not in BOOKS or row.side in ("", "bid", "ask") or row.stream in self.names:
                continue
            self._note(row)
            found = self._uncrossed(row.stream)
            if found is not None:
                self.names[row.stream] = found
        pending = {
            row.stream
            for row in self.buf
            if row.stream in BOOKS and row.side not in ("", "bid", "ask") and row.stream not in self.names
        }
        if pending and not final:
            return []
        if pending:
            raise ValueError("a depth message names a side")
        named = [self._apply(row) if row.stream in self.names and row.side not in ("", "bid", "ask") else row for row in self.buf]
        self.buf = []
        return named

    def _note(self, message: Message) -> None:
        if message.value is None:
            return
        key = (message.side, float(message.value))
        size = 0.0 if message.size is None else float(message.size)
        if size == 0:
            self.resting[message.stream].pop(key, None)
        else:
            self.resting[message.stream][key] = size

    def _uncrossed(self, stream: str) -> dict[str, str] | None:
        levels: dict[str, list[float]] = {}
        for (side, price), size in self.resting[stream].items():
            if size > 0:
                levels.setdefault(side, []).append(price)
        if len(levels) < 2:
            return None
        left, right = list(levels)
        if max(levels[left]) < min(levels[right]):
            return {left: "bid", right: "ask"}
        if max(levels[right]) < min(levels[left]):
            return {right: "bid", left: "ask"}
        return None

    def _apply(self, message: Message) -> Message:
        return Message(
            message.symbol,
            message.stream,
            message.recv_ms,
            message.value,
            self.names[message.stream][message.side],
            message.size,
            message.columns,
        )


def _message(table, index: int, symbol: int, leaf: str, stamp: int) -> Message:
    value = _number(table, index, _PRICE[leaf])
    if value is None and leaf != "contract":
        raise ValueError("a stream has no number")
    side = ""
    size = None
    if leaf in BOOKS:
        if "side" not in table.column_names:
            raise ValueError("a depth message names a side")
        side = str(table.column("side")[index].as_py())
        got = _number(table, index, _SIZE)
        if got is None or float(got) < 0:
            raise ValueError("a size is zero or more")
        size = float(got)
    elif leaf == "deal":
        got = _number(table, index, _SIZE)
        size = 0.0 if got is None else float(got)
    columns = _columns(table, index, leaf)
    return Message(symbol, leaf, stamp, None if value is None else float(value), side, size, columns)


def _columns(table, index: int, leaf: str) -> tuple[tuple[str, object], ...]:
    skip = set(_SKIP)
    skip.update(_PRICE[leaf])
    if leaf in BOOKS or leaf == "deal":
        skip.update(_SIZE)
    found = []
    for name in table.column_names:
        if name in skip:
            continue
        raw = table.column(name)[index].as_py()
        if raw is None or isinstance(raw, (str, bytes, list, tuple, dict)):
            continue
        if isinstance(raw, bool):
            found.append((name, int(raw)))
            continue
        if isinstance(raw, (int, float, Decimal)):
            found.append((name, raw))
    return tuple(found)


def _number(table, index: int, names: tuple[str, ...]):
    for name in names:
        if name in table.column_names:
            raw = table.column(name)[index].as_py()
            if raw is None:
                return None
            return raw
    return None

"""The one receive order: ``symbol_id``, then ``recv_ms``, stable by plan order.

A bound releases a row once the scan has moved past it by more than the bound.
Without a bound the same order leaves at the end. ``ts``, ``cts`` and the
version are not keys. No row is dropped and none is folded.
"""

from __future__ import annotations

import heapq
import shutil
import tempfile
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

KEYS = ("symbol_id", "recv_ms")
CONTAINER = Path("/tmp")


class OrderError(ValueError):
    """The stream has no key column, a key is missing, or a row arrived after the bound."""


def disorder(batches: Iterator[pa.RecordBatch], symbol: int | None = None) -> int:
    """The largest step backward of ``recv_ms`` in scan order. Zero means the scan never went backward."""

    max_seen: int | None = None
    worst = 0
    seen = 0
    for batch in batches:
        if batch.num_rows == 0:
            continue
        _columns(batch)
        symbols = batch.column("symbol_id").to_pylist()
        stamps = batch.column("recv_ms").to_pylist()
        for got, stamp in zip(symbols, stamps):
            if symbol is not None and int(got) != symbol:
                continue
            recv = int(stamp)
            seen += 1
            if max_seen is not None and recv < max_seen:
                gap = max_seen - recv
                if gap > worst:
                    worst = gap
            if max_seen is None or recv > max_seen:
                max_seen = recv
            if seen % 5_000_000 == 0:
                print(f"disorder rows={seen} worst_ms={worst}", flush=True)
    print(f"disorder rows={seen} worst_ms={worst}", flush=True)
    return worst


def order(stream: pa.Table) -> pa.Table:
    """The same rows in receive order. They leave together at the end."""

    _columns(stream)
    if stream.num_rows == 0:
        return stream
    scratch = Path(tempfile.mkdtemp(prefix="asof-order-", dir=CONTAINER))
    try:
        batches = list(reorder(iter(stream.to_batches()), None, scratch))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if not batches:
        return stream.slice(0, 0)
    return pa.Table.from_batches(batches)


def reorder(
    batches: Iterator[pa.RecordBatch],
    lateness_ms: int | None,
    scratch: Path,
    spill_at: int = 2_000_000,
    symbol: int | None = None,
) -> Iterator[pa.RecordBatch]:
    """The same order as ``order``. A bound lets a row leave before the scan ends.

    A symbol keeps that symbol only. A row that has left is not kept. The spill
    bound counts the rows still held.
    """

    _container(scratch)
    if lateness_ms is not None and lateness_ms < 0:
        raise OrderError(f"lateness is zero or more milliseconds, got {lateness_ms}")
    scratch.mkdir(parents=True, exist_ok=True)
    memory = _Memory()
    runs: list[_Run] = []
    max_seen: int | None = None
    seq = 0
    spilled = 0
    try:
        for batch in batches:
            if batch.num_rows == 0:
                continue
            _columns(batch)
            kept = _selected(batch, symbol)
            del batch
            if kept.num_rows == 0:
                continue
            batch_index = memory.add_batch(kept)
            symbols = kept.column("symbol_id").to_pylist()
            stamps = kept.column("recv_ms").to_pylist()
            for index, (got, stamp) in enumerate(zip(symbols, stamps)):
                recv = int(stamp)
                if lateness_ms is not None and max_seen is not None and recv < max_seen - lateness_ms:
                    raise OrderError(f"recv_ms {recv} arrived after the bound, the scan has reached {max_seen}")
                if max_seen is None or recv > max_seen:
                    max_seen = recv
                memory.note(seq, batch_index, index)
                heapq.heappush(memory.heap, (int(got), recv, seq))
                seq += 1
                if lateness_ms is not None and max_seen is not None:
                    yield from _release(memory, runs, max_seen - lateness_ms)
            if len(memory.heap) >= spill_at:
                runs.append(_spill(memory, scratch / f"run-{spilled:04d}.parquet"))
                spilled += 1
        yield from _release(memory, runs, None)
    finally:
        for run in runs:
            run.close()
        for path in scratch.glob("run-*.parquet"):
            path.unlink(missing_ok=True)


def _selected(batch: pa.RecordBatch, symbol: int | None) -> pa.RecordBatch:
    if symbol is None:
        return batch
    column = batch.column("symbol_id")
    return batch.filter(pc.equal(column, pa.scalar(symbol, type=column.type)))


def _container(path: Path) -> None:
    resolved = path.resolve()
    root = CONTAINER.resolve()
    if resolved != root and root not in resolved.parents:
        raise OrderError(f"scratch {path} is not on the container disk")


def _columns(values: pa.Table | pa.RecordBatch) -> None:
    for name in KEYS:
        if name not in values.schema.names:
            raise OrderError(f"the stream has no column {name}")
        if values[name].null_count:
            raise OrderError(f"{name} is missing in {values[name].null_count} rows")


def _release(memory: _Memory, runs: list[_Run], edge: int | None) -> Iterator[pa.RecordBatch]:
    ready: list[pa.RecordBatch] = []
    rows = 0
    while True:
        choice = _next(memory, runs)
        if choice is None:
            break
        kind, _symbol, recv, _seq = choice
        if edge is not None and recv >= edge:
            break
        if kind == "memory":
            seqs = []
            while memory.heap:
                symbol, stamp, seq = memory.heap[0]
                if edge is not None and stamp >= edge:
                    break
                head = _earliest(runs)
                if head is not None and head < (symbol, stamp, seq):
                    break
                heapq.heappop(memory.heap)
                seqs.append(seq)
            batch = memory.take(seqs)
        else:
            batch = runs[kind].pop_row()
        ready.append(batch)
        rows += batch.num_rows
        if rows >= 65_536:
            yield _join(ready)
            ready, rows = [], 0
    if ready:
        yield _join(ready)


def _next(memory: _Memory, runs: list[_Run]):
    best = None
    if memory.heap:
        best = ("memory", *memory.heap[0])
    for index, run in enumerate(runs):
        head = run.head()
        if head is None:
            continue
        candidate = (index, *head)
        if best is None or candidate[1:] < best[1:]:
            best = candidate
    return best


def _earliest(runs: list[_Run]) -> tuple[int, int, int] | None:
    found = None
    for run in runs:
        head = run.head()
        if head is not None and (found is None or head < found):
            found = head
    return found


def _spill(memory: _Memory, path: Path) -> _Run:
    seqs = [seq for _symbol, _recv, seq in sorted(memory.heap)]
    batch = memory.take(seqs)
    arrays = [batch.column(name) for name in batch.schema.names]
    table = pa.Table.from_arrays([*arrays, pa.array(seqs, type=pa.int64())], names=[*batch.schema.names, "_seq"])
    pq.write_table(table, path)
    memory.clear(max(seqs) + 1 if seqs else memory.base)
    return _Run(path)


def _join(rows: list[pa.RecordBatch]) -> pa.RecordBatch:
    if len(rows) == 1:
        return rows[0]
    table = pa.concat_tables([pa.Table.from_batches([row]) for row in rows])
    arrays = [column.combine_chunks() for column in table.columns]
    return pa.RecordBatch.from_arrays(arrays, names=table.schema.names)


class _Memory:
    def __init__(self) -> None:
        self.batches: list[pa.RecordBatch | None] = []
        self.live: list[int] = []
        self.where: dict[int, tuple[int, int]] = {}
        self.heap: list[tuple[int, int, int]] = []
        self.base = 0

    def add_batch(self, batch: pa.RecordBatch) -> int:
        self.batches.append(batch)
        self.live.append(0)
        return len(self.batches) - 1

    def note(self, seq: int, batch_index: int, row_index: int) -> None:
        self.where[seq] = (batch_index, row_index)
        self.live[batch_index] += 1

    def take(self, seqs: list[int]) -> pa.RecordBatch:
        pieces: list[pa.RecordBatch] = []
        current: int | None = None
        rows: list[int] = []

        def flush() -> None:
            if current is None:
                return
            piece = self.batches[current].take(pa.array(rows, type=pa.int64()))
            pieces.append(piece)
            self.live[current] -= len(rows)
            if self.live[current] == 0:
                self.batches[current] = None
            rows.clear()

        for seq in seqs:
            batch_index, row_index = self.where.pop(seq)
            if current != batch_index:
                flush()
                current = batch_index
            rows.append(row_index)
        flush()
        if len(pieces) == 1:
            return pieces[0]
        return _join(pieces)

    def clear(self, base: int) -> None:
        self.batches.clear()
        self.live.clear()
        self.where.clear()
        self.heap.clear()
        self.base = base


class _Run:
    def __init__(self, path: Path) -> None:
        self.file = pq.ParquetFile(path)
        self._batches = self.file.iter_batches(batch_size=65_536)
        self.batch: pa.RecordBatch | None = None
        self.at = 0
        self._pull()

    def head(self) -> tuple[int, int, int] | None:
        if self.batch is None:
            return None
        return (
            int(self.batch.column("symbol_id")[self.at].as_py()),
            int(self.batch.column("recv_ms")[self.at].as_py()),
            int(self.batch.column("_seq")[self.at].as_py()),
        )

    def pop_row(self) -> pa.RecordBatch:
        names = [name for name in self.batch.schema.names if name != "_seq"]
        row = self.batch.slice(self.at, 1).select(names)
        self.at += 1
        if self.at >= self.batch.num_rows:
            self._pull()
        return row

    def close(self) -> None:
        self.file.close()

    def _pull(self) -> None:
        self.batch = next(self._batches, None)
        self.at = 0

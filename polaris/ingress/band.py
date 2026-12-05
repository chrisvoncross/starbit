"""A piece of one Helios table.

``pin`` names the files. ``scan`` reads them. This module orders the piece
and nothing else. One piece is ``[a, b)`` on ``recv_ms``. The next piece
starts at ``b``. A row on ``b`` belongs to the next piece.

Scan order is not time. ``deal`` runs backwards by seconds inside a file,
``depth`` by milliseconds. The sort is ``symbol_id``, then ``recv_ms``, and
it is stable, so two rows with the same key keep the plan order.

The sort keeps at most ``memory_bytes``. What does not fit is written to a
temporary directory and removed when the piece is closed. The rows come
back as batches. A caller that concatenates them holds the piece.

No candle is folded. No fee is applied. A late row is not dropped. Maker
and taker are not visible here. The reach is the minimum and the maximum
``recv_ms`` of the snapshot files that overlap the window. A hole and a
quiet stretch have the same reach.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator, Sequence

import duckdb
import pyarrow as pa

from polaris.ingress.pin import WAREHOUSE, pin
from polaris.ingress.scan import scan

KEYS = ("symbol_id", "recv_ms")
SEQ = "polaris_seq"
MEMORY_BYTES = 256 * 1024 * 1024
BATCH_ROWS = 65_536


class BandError(ValueError):
    """The window is empty, a key is missing, or the plan names a type this reader does not map."""


@dataclass
class Piece:
    """One table inside ``[start, end)``. ``batches`` yields the ordered rows. ``close`` drops the plan and any spill."""

    table: str
    start: int
    end: int
    reach: tuple[int, int] | None
    _directory: TemporaryDirectory
    _plan: Path
    _columns: Sequence[str] | None
    _memory_bytes: int
    _closed: bool = False

    def batches(self) -> Iterator[pa.RecordBatch]:
        """Ordered batches. Finishes or ``close`` deletes the temporary files of this piece."""

        if self._closed:
            raise BandError("the piece is closed")
        try:
            yield from _stream(self._plan, self.table, self._columns, self._memory_bytes)
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._directory.cleanup()


def read(
    table: str,
    window: tuple[int, int],
    columns: Sequence[str] | None = None,
    *,
    memory_bytes: int = MEMORY_BYTES,
    root: str = WAREHOUSE,
) -> Piece:
    """Open ``table`` over ``[a, b)``. The caller reads ``batches`` and the piece releases itself."""

    _memory(memory_bytes)
    start, end = _window(window)
    directory = TemporaryDirectory()
    path = Path(directory.name) / "plan.json"
    try:
        body = pin((table,), (start, end), path, root=root)
    except Exception:
        directory.cleanup()
        raise
    reach = body["tables"][table]["reach"]
    return Piece(
        table,
        start,
        end,
        None if reach is None else (int(reach[0]), int(reach[1])),
        directory,
        path,
        columns,
        memory_bytes,
    )


def pieces(
    table: str,
    window: tuple[int, int],
    piece_ms: int,
    columns: Sequence[str] | None = None,
    *,
    memory_bytes: int = MEMORY_BYTES,
    root: str = WAREHOUSE,
) -> Iterator[Piece]:
    """Abutting pieces of ``window``. The previous piece is closed before the next one opens."""

    piece = None
    try:
        for start, end in cuts(window, piece_ms):
            if piece is not None:
                piece.close()
                piece = None
            piece = read(table, (start, end), columns, memory_bytes=memory_bytes, root=root)
            yield piece
    finally:
        if piece is not None:
            piece.close()


def cuts(window: tuple[int, int], piece_ms: int) -> tuple[tuple[int, int], ...]:
    """Abutting ``[start, end)`` covering ``window``. The cut is on ``recv_ms``, not a candle."""

    start, end = _window(window)
    if isinstance(piece_ms, bool) or not isinstance(piece_ms, int) or piece_ms < 1:
        raise BandError(f"piece_ms must be a whole number of milliseconds, one or more, got {piece_ms!r}")
    out = []
    at = start
    while at < end:
        nxt = min(end, at + piece_ms)
        out.append((at, nxt))
        at = nxt
    return tuple(out)


def load(
    plan: str | Path,
    table: str,
    columns: Sequence[str] | None = None,
    *,
    memory_bytes: int = MEMORY_BYTES,
) -> pa.Table:
    """The planned rows of ``table``, ordered and collected. A test uses this. A long run uses ``batches``."""

    _memory(memory_bytes)
    schema, wanted, read_columns = _columns(plan, table, columns)
    batches = list(_stream_columns(plan, table, read_columns, wanted, memory_bytes))
    if not batches:
        by_name = {field["name"]: field for field in schema}
        return pa.table({name: pa.array([], type=_arrow(by_name[name]["type"])) for name in wanted})
    return pa.Table.from_batches(batches).select(wanted)


def _window(window: tuple[int, int]) -> tuple[int, int]:
    start, end = (int(edge) for edge in window)
    if start >= end:
        raise BandError(f"the window must be [a, b) with a < b, got [{start}, {end})")
    return start, end


def _stream(plan: str | Path, table: str, columns: Sequence[str] | None, memory_bytes: int) -> Iterator[pa.RecordBatch]:
    _schema, wanted, read_columns = _columns(plan, table, columns)
    yield from _stream_columns(plan, table, read_columns, wanted, memory_bytes)


def _stream_columns(
    plan: str | Path,
    table: str,
    read_columns: Sequence[str],
    wanted: Sequence[str],
    memory_bytes: int,
) -> Iterator[pa.RecordBatch]:
    incoming = scan(plan, table, read_columns)
    yield from _ordered(incoming, wanted, memory_bytes)


def _ordered(incoming: Iterator[pa.RecordBatch], wanted: Sequence[str], memory_bytes: int) -> Iterator[pa.RecordBatch]:
    """Sort by symbol, then recv, then arrival. Spill past ``memory_bytes`` and delete the spill."""

    directory = TemporaryDirectory()
    connection = duckdb.connect()
    seq = 0
    created = False
    try:
        connection.execute("SET preserve_insertion_order = false")
        connection.execute(f"SET memory_limit = '{memory_bytes}B'")
        connection.execute(f"SET temp_directory = '{directory.name}'")
        for batch in incoming:
            if SEQ in batch.schema.names:
                raise BandError(f"a column is already named {SEQ}")
            for key in KEYS:
                if key not in batch.schema.names:
                    raise BandError(f"the stream has no column {key}")
                if batch.column(key).null_count:
                    raise BandError(f"{key} is missing in {batch.column(key).null_count} rows")
            if batch.num_rows == 0:
                continue
            stamped = batch.append_column(SEQ, pa.array(range(seq, seq + batch.num_rows), type=pa.uint64()))
            seq += batch.num_rows
            connection.register("incoming", stamped)
            if created:
                connection.execute("INSERT INTO piece SELECT * FROM incoming")
            else:
                connection.execute("CREATE TABLE piece AS SELECT * FROM incoming")
                created = True
            connection.unregister("incoming")
        if not created:
            return
        names = ", ".join(f'"{name}"' for name in wanted)
        query = f'SELECT {names} FROM piece ORDER BY "symbol_id", "recv_ms", "{SEQ}"'
        reader = connection.sql(query).to_arrow_reader(batch_size=BATCH_ROWS)
        yield from reader
    except duckdb.OutOfMemoryException as exc:
        raise BandError(
            f"the sort did not fit in {memory_bytes} bytes even after spilling. Raise memory_bytes."
        ) from exc
    finally:
        connection.close()
        directory.cleanup()


def _columns(plan: str | Path, table: str, columns: Sequence[str] | None):
    body = json.loads(Path(plan).read_text(encoding="utf-8"))
    fields = body["tables"][table]["schema"]
    names = [field["name"] for field in fields]
    wanted = list(names if columns is None else columns)
    if not wanted or len(set(wanted)) != len(wanted) or any(name not in names for name in wanted):
        raise BandError(f"{table}: columns must be named once each and stand in the plan, got {wanted}")
    read_columns = list(wanted)
    for key in KEYS:
        if key not in read_columns:
            read_columns.append(key)
    return fields, wanted, read_columns


def _memory(memory_bytes: int) -> None:
    if isinstance(memory_bytes, bool) or not isinstance(memory_bytes, int) or memory_bytes < 32 * 1024 * 1024:
        raise BandError(
            f"memory_bytes must be at least 32 MiB. Below that the sort cannot spill, got {memory_bytes!r}"
        )


def _arrow(text: str) -> pa.DataType:
    if text == "int":
        return pa.int32()
    if text == "long":
        return pa.int64()
    if text == "date":
        return pa.date32()
    if text.startswith("decimal(") and text.endswith(")"):
        precision, scale = text[len("decimal(") : -1].split(",")
        return pa.decimal128(int(precision), int(scale.strip()))
    raise BandError(f"the plan names a type this reader does not map: {text}")

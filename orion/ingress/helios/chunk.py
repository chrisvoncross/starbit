"""One sealed chunk. Only the files named by that snapshot are opened.

Row by row as in the file. A price stays decimal. A missing named file ends
the run. The reader does not sort and does not write a local copy.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from orion.ingress.helios.catalog import RANK, _fs

WORKERS = 8


class ChunkError(ValueError):
    """A named file is gone, or a row has no symbol or receive stamp."""


def read(chunk: dict, symbol: int | None = None, pool: ThreadPoolExecutor | None = None) -> dict[str, pa.Table]:
    """Tables of one chunk. ``symbol`` keeps that symbol only. ``pool`` is the one reader pool."""

    jobs = [(name, chunk["tables"][name]) for name in RANK if chunk.get("tables", {}).get(name)]
    if not jobs:
        return {}
    if len(jobs) == 1:
        name, path = jobs[0]
        return {name: _table(name, path, symbol)}
    held = {}
    if pool is None:
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as own:
            for name, table in own.map(lambda item: (item[0], _table(item[0], item[1], symbol)), jobs):
                held[name] = table
        return held
    for name, path in jobs:
        held[name] = _table(name, path, symbol)
    return held


def rows(chunk: dict, symbol: int | None = None) -> Iterator[tuple[str, pa.RecordBatch]]:
    """Batches of one chunk, table by table in rank order."""

    for name, table in read(chunk, symbol).items():
        for batch in table.to_batches():
            if batch.num_rows:
                yield name, batch


def _table(name: str, location: str, symbol: int | None) -> pa.Table:
    fs, path = _fs(location)
    try:
        parquet = pq.ParquetFile(fs.open_input_file(path))
    except FileNotFoundError:
        raise ChunkError(f"{name}: a named file is gone: {location}") from None
    names = parquet.schema_arrow.names
    if "symbol_id" not in names or "recv_ms" not in names:
        raise ChunkError(f"{name}: {location} has no symbol_id or recv_ms")
    sid = names.index("symbol_id")
    groups = None
    if symbol is not None:
        groups = []
        for index in range(parquet.metadata.num_row_groups):
            stats = parquet.metadata.row_group(index).column(sid).statistics
            if stats is None or (stats.min <= symbol <= stats.max):
                groups.append(index)
        if not groups:
            return pa.Table.from_batches([], schema=parquet.schema_arrow)
    pieces = []
    for batch in parquet.iter_batches(row_groups=groups):
        if batch.column("recv_ms").null_count or batch.column("symbol_id").null_count:
            raise ChunkError(f"{name}: {location} has a null key")
        if symbol is not None:
            batch = batch.filter(pc.equal(batch.column("symbol_id"), pa.scalar(symbol, type=batch.column("symbol_id").type)))
        if batch.num_rows:
            pieces.append(batch)
    if not pieces:
        return pa.Table.from_batches([], schema=parquet.schema_arrow)
    return pa.Table.from_batches(pieces)

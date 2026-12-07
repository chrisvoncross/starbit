"""Step 5 and ``build``: the log and its manifest.

One Parquet file per stream with the columns of the exchange. None is added,
none is dropped. No book, no touch, no last state, no scale. Nothing is
written to the bucket. The receive order is written once. The same window
is not sorted again. A different window in that folder is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from orion.asof import source
from orion.asof.order import KEYS, order

MANIFEST = "manifest.json"
GROUP = 65_536


class BuildError(ValueError):
    """The folder already holds a log, or the written rows are not the scanned ones."""


def build(window: tuple[int, int], out: str | Path, streams: Sequence[str], slack_ms: int) -> dict:
    """Close ``[a, b)`` on ``recv_ms`` over the streams, order each, write the log to ``out``.

    Returns the manifest. The rank of the streams stands only there. It is
    not a column. A folder that already holds this window is returned as it
    stands. Nothing is scanned and nothing is sorted.
    """

    folder = Path(out)
    held = _held(folder, window, streams, slack_ms)
    if held is not None:
        return held
    folder.mkdir(parents=True, exist_ok=True)

    body = source.plan(streams, window, folder)
    checked = source.close(body, slack_ms)
    log = {}
    for name, entry in body["tables"].items():
        scanned, batches, mark = 0, [], 0
        for batch in source.rows(body, name, folder):
            scanned += batch.num_rows
            batches.append(batch)
            if scanned - mark >= 10_000_000:
                print(f"asof {name} scanned={scanned}", flush=True)
                mark = scanned
        if batches:
            print(f"asof {name} sorting rows={scanned}", flush=True)
        file = _write(folder / f"{name}.parquet", order(pa.Table.from_batches(batches)), scanned) if batches else None
        print(f"asof {name} rows={scanned}", flush=True)
        log[name] = {
            "file": file,
            "rows": scanned,
            "reach": entry["reach"],
            "reach_checked": checked[name],
            "planned_files": len(entry["files"]),
        }

    manifest = {
        "window": body["window"],
        "slack_ms": slack_ms,
        "streams": list(body["tables"]),
        "rank": list(source.RANK),
        "plan": body["hash"],
        "files": _files(body),
        "log": log,
    }
    partial = folder / (MANIFEST + ".partial")
    partial.write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(partial, folder / MANIFEST)
    return manifest


def read(folders: Sequence[str | Path]) -> Iterator[tuple[str, pa.RecordBatch]]:
    """One stream, then the next. Across abutting windows each symbol is one run.

    Each window is ``[a, b)``. The next starts at ``b``. This does not sort.
    A symbol's rows already stand by ``recv_ms`` inside a window, and every
    stamp of the next window is later, so the runs concatenate.
    """

    paths = [Path(folder) for folder in folders]
    manifests = [_load(path) for path in paths]
    _abut(manifests)
    for name in manifests[0]["streams"]:
        tables = []
        for manifest, folder in zip(manifests, paths):
            file = manifest["log"][name]["file"]
            if file is None:
                continue
            tables.append(pq.read_table(folder / file))
        merged = _merge(tables)
        if merged is not None and merged.num_rows:
            for batch in merged.to_batches():
                yield name, batch


def _held(folder: Path, window: tuple[int, int], streams: Sequence[str], slack_ms: int) -> dict | None:
    path = folder / MANIFEST
    if not path.exists():
        return None
    manifest = _load(folder)
    same = (
        manifest.get("window") == [int(window[0]), int(window[1])]
        and manifest.get("streams") == [str(name) for name in streams]
        and manifest.get("slack_ms") == slack_ms
    )
    if same:
        return manifest
    raise BuildError(f"{folder} already holds a log")


def _load(folder: Path) -> dict:
    path = folder / MANIFEST
    if not path.is_file():
        raise BuildError(f"{folder} holds no log")
    return json.loads(path.read_text(encoding="utf-8"))


def _merge(tables: list[pa.Table]) -> pa.Table | None:
    """Concatenate each symbol across windows. The windows are already ordered."""

    readers = [_Run(table) for table in tables if table.num_rows]
    if not readers:
        return None
    pieces = []
    while True:
        heads = [reader for reader in readers if reader.left < reader.n]
        if not heads:
            break
        symbol = min(reader.symbols[reader.left] for reader in heads)
        for reader in heads:
            start = reader.left
            while reader.left < reader.n and reader.symbols[reader.left] == symbol:
                reader.left += 1
            if reader.left > start:
                pieces.append(reader.table.slice(start, reader.left - start))
    return pa.concat_tables(pieces)


class _Run:
    def __init__(self, table: pa.Table):
        self.table = table
        self.symbols = table.column("symbol_id").to_pylist()
        self.n = table.num_rows
        self.left = 0


def _abut(manifests: list[dict]) -> None:
    if not manifests:
        raise BuildError("a chain needs a log")
    streams = manifests[0].get("streams")
    for left, right in zip(manifests, manifests[1:]):
        if left.get("window", [None, None])[1] != right.get("window", [None])[0]:
            raise BuildError(f"windows {left.get('window')} and {right.get('window')} do not abut")
        if right.get("streams") != streams:
            raise BuildError("a chain is one stream list")


def _write(path: Path, ordered: pa.Table, scanned: int) -> str:
    """Write one stream. The footer names the sorting. The writer does not check it."""

    names = ordered.schema.names
    sorting = [pq.SortingColumn(names.index(key)) for key in KEYS]
    partial = path.with_name(path.name + ".partial")
    with pq.ParquetWriter(partial, ordered.schema, compression="zstd", sorting_columns=sorting) as writer:
        writer.write_table(ordered, row_group_size=GROUP)
    written = pq.ParquetFile(partial).metadata.num_rows
    if written != scanned:
        partial.unlink()
        raise BuildError(f"{path.name} holds {written} rows, the scan gave {scanned}")
    os.replace(partial, path)
    return path.name


def _files(body: dict) -> str:
    """SHA-256 over path, size and row count of every planned file."""

    listed = sorted([file["path"], file["size"], file["rows"]] for entry in body["tables"].values() for file in entry["files"])
    return hashlib.sha256(json.dumps(listed, separators=(",", ":")).encode()).hexdigest()

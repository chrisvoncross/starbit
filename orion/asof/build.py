"""Step 5 and ``build``: the log and its manifest.

One Parquet file per stream with the columns of the exchange. None is added,
none is dropped. No book, no touch, no last state, no scale. Nothing is
written to the bucket. A folder that holds a manifest is not written again.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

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
    not a column.
    """

    folder = Path(out)
    if (folder / MANIFEST).exists():
        raise BuildError(f"{folder} already holds a log")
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

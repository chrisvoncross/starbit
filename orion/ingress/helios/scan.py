"""Steps 6 and 7 of the read path: the planned files, row group by row group.

It knows no Iceberg. It reads ``plan.json`` and opens only the files named
there, in the order of the plan. It does not sort and does not change a
value. A price stays ``decimal(38,12)``. A planned file that is gone ends the
run. It is not skipped. Keys are read from the environment for this call and
are not kept.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterator, Sequence

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

CLOCK = "recv_ms"
FIELD_ID = b"PARQUET:field_id"


class ScanError(ValueError):
    """The plan is not readable, or a planned file is gone or not the planned one."""


def scan(plan: str | Path, table: str, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
    """Arrow batches of ``table`` inside the window of the plan, in plan order.

    File by file, row group by row group, row by row as in the file. The
    stream is therefore not ordered by ``recv_ms``.
    """

    body = _load(plan)
    if table not in body["tables"]:
        raise ScanError(f"the plan does not name {table}")
    entry = body["tables"][table]
    a, b = body["window"]
    ids = {field["name"]: int(field["id"]) for field in entry["schema"]}
    wanted = [str(name) for name in columns]
    unknown = [name for name in wanted if name not in ids]
    if not wanted or unknown or len(set(wanted)) != len(wanted):
        raise ScanError(f"{table}: columns must be named once each and stand in the plan, got {wanted}")
    read = wanted if CLOCK in wanted else [*wanted, CLOCK]

    for file in entry["files"]:
        fs, path = _filesystem(file["path"])
        try:
            parquet = pq.ParquetFile(fs.open_input_file(path))
        except FileNotFoundError:
            raise ScanError(f"{table}: a planned file is gone: {file['path']}") from None
        _check(table, file, parquet, ids)
        kept = _inside(parquet.metadata, a, b)
        if not kept:
            continue
        for batch in parquet.iter_batches(row_groups=kept, columns=read):
            clock = batch.column(CLOCK)
            inside = batch.filter(pc.and_(pc.greater_equal(clock, a), pc.less(clock, b)))
            if inside.num_rows:
                yield inside.select(wanted)


def _load(plan: str | Path) -> dict:
    body = json.loads(Path(plan).read_text(encoding="utf-8"))
    rest = {key: value for key, value in body.items() if key != "hash"}
    found = hashlib.sha256(json.dumps(rest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if body.get("hash") != found:
        raise ScanError(f"{plan}: the hash does not fit the plan")
    return body


def _filesystem(location: str) -> tuple[pafs.FileSystem, str]:
    if location.startswith("s3://"):
        env = os.environ
        endpoint = env.get("AWS_ENDPOINT_URL") or env.get("R2_ENDPOINT")
        fs = pafs.S3FileSystem(
            endpoint_override=endpoint,
            access_key=env.get("AWS_ACCESS_KEY_ID") or env.get("R2_ACCESS_KEY_ID"),
            secret_key=env.get("AWS_SECRET_ACCESS_KEY") or env.get("R2_SECRET_ACCESS_KEY"),
            region=env.get("AWS_DEFAULT_REGION") or ("auto" if endpoint else None),
        )
        return fs, location[len("s3://") :]
    if location.startswith("file://"):
        return pafs.LocalFileSystem(), location[len("file://") :]
    if "://" in location:
        raise ScanError(f"the scan reads s3:// and file://, got {location}")
    return pafs.LocalFileSystem(), location


def _check(table: str, file: dict, parquet: pq.ParquetFile, ids: dict[str, int]) -> None:
    """The file must carry the field IDs of the plan and the planned row count."""

    found = {}
    for field in parquet.schema_arrow:
        raw = (field.metadata or {}).get(FIELD_ID)
        found[field.name] = None if raw is None else int(raw)
    if found != ids:
        raise ScanError(f"{table}: the field IDs of {file['path']} are not those of the plan")
    if parquet.metadata.num_rows != file["rows"]:
        raise ScanError(f"{table}: {file['path']} holds {parquet.metadata.num_rows} rows, the plan says {file['rows']}")


def _inside(footer: pq.FileMetaData, a: int, b: int) -> list[int]:
    """Row groups whose footer statistics on the clock touch ``[a, b)``. No statistics keeps the group."""

    kept = []
    for index in range(footer.num_row_groups):
        group = footer.row_group(index)
        stats = None
        for column in range(group.num_columns):
            if group.column(column).path_in_schema == CLOCK:
                stats = group.column(column).statistics
                break
        if stats is not None and stats.has_min_max and (stats.max < a or stats.min >= b):
            continue
        kept.append(index)
    return kept

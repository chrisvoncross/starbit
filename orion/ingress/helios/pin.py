"""Steps 1 to 5 of the read path: the hint, the checks, the plan, ``plan.json``.

This is the only place with PyIceberg. It reads no data row. It writes nothing
to the bucket and does not list ``data/``. The hint is not resolved again
after the plan. Keys are read from the environment for this call. They are
not kept, not logged and not in the plan.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

from pyiceberg.conversions import from_bytes
from pyiceberg.io import load_file_io
from pyiceberg.manifest import DataFileContent, ManifestContent
from pyiceberg.table import StaticTable
from pyiceberg.transforms import IdentityTransform

WAREHOUSE = "s3://helios/warehouse"
HINT = "version-hint.text"
CLOCK = "recv_ms"
DAY = "event_day"
TRIES = 3


class PinError(ValueError):
    """The lake is not in the shape the scan can read, or a planned file is gone."""


def pin(tables: Sequence[str], window: tuple[int, int], out: str | Path, *, root: str = WAREHOUSE) -> dict:
    """Plan ``[a, b)`` on ``recv_ms`` for each table and write ``plan.json`` at ``out``.

    A table without a file in the window is a result: zero files and the
    reach. Whether that covers the window is the caller's call.
    """

    a, b = _window(window)
    names = [str(name) for name in tables]
    if not names or len(set(names)) != len(names):
        raise PinError(f"tables must be named once each, got {names}")
    access = _access()
    body = {"window": [a, b], "tables": {name: _table(name, a, b, root.rstrip("/"), access) for name in names}}
    body["hash"] = digest(body)
    _write(Path(out), body)
    return body


def digest(body: dict) -> str:
    """SHA-256 over everything in the plan but the hash itself."""

    rest = {key: value for key, value in body.items() if key != "hash"}
    return hashlib.sha256(json.dumps(rest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _window(window) -> tuple[int, int]:
    a, b = (int(edge) for edge in window)
    if a >= b:
        raise PinError(f"the window must be [a, b) with a < b, got [{a}, {b})")
    return a, b


def _access() -> dict[str, str]:
    env = os.environ
    pairs = {
        "s3.endpoint": env.get("AWS_ENDPOINT_URL") or env.get("R2_ENDPOINT"),
        "s3.access-key-id": env.get("AWS_ACCESS_KEY_ID") or env.get("R2_ACCESS_KEY_ID"),
        "s3.secret-access-key": env.get("AWS_SECRET_ACCESS_KEY") or env.get("R2_SECRET_ACCESS_KEY"),
    }
    pairs["s3.region"] = env.get("AWS_DEFAULT_REGION") or ("auto" if pairs["s3.endpoint"] else None)
    return {key: value for key, value in pairs.items() if value}


def _table(name: str, a: int, b: int, root: str, access: dict[str, str]) -> dict:
    table = _open(name, root, access)
    snap = table.current_snapshot()
    if snap is None:
        raise PinError(f"{name}: the metadata names no snapshot")
    meta = table.metadata
    if meta.format_version != 2:
        raise PinError(f"{name}: format version {meta.format_version}, the scan reads 2")
    if len(meta.schemas) != 1:
        raise PinError(f"{name}: {len(meta.schemas)} schemas, the scan reads one")
    schema = table.schema()
    parts = table.spec().fields
    by_day = len(parts) == 1 and isinstance(parts[0].transform, IdentityTransform)
    if not by_day or schema.find_field(parts[0].source_id).name != DAY:
        raise PinError(f"{name}: the partition is not identity({DAY})")
    clock = schema.find_field(CLOCK)

    reach = _reach(name, table, snap, clock)
    tasks = table.scan(row_filter=f"{CLOCK} >= {a} and {CLOCK} < {b}", snapshot_id=snap.snapshot_id).plan_files()
    files = []
    for task in tasks:
        if task.delete_files:
            raise PinError(f"{name}: a planned file carries deletes: {task.file.file_path}")
        lower, upper = _bounds(name, task.file, clock)
        files.append(
            {
                "path": task.file.file_path,
                "size": _head(name, table, task.file),
                "rows": int(task.file.record_count),
                CLOCK: [lower, upper],
            }
        )
    files.sort(key=lambda file: (file[CLOCK][0], file["path"]))
    return {
        "metadata": table.metadata_location,
        "snapshot_id": int(snap.snapshot_id),
        "sequence_number": snap.sequence_number,
        "sealed_ms": int(snap.timestamp_ms),
        "schema": [
            {"id": field.field_id, "name": field.name, "type": str(field.field_type), "required": field.required}
            for field in schema.fields
        ],
        "reach": reach,
        "files": files,
    }


def _open(name: str, root: str, access: dict[str, str]) -> StaticTable:
    """Read the hint and open the ``metadata.json`` it names. The writer clears old ones."""

    folder = f"{root}/{name}/metadata"
    io = load_file_io(access, f"{folder}/{HINT}")
    for _ in range(TRIES):
        try:
            with io.new_input(f"{folder}/{HINT}").open() as stream:
                hint = stream.read().decode().strip()
        except FileNotFoundError:
            raise PinError(f"{name}: no {HINT} under {folder}") from None
        if not hint.endswith(".metadata.json") or "/" in hint:
            raise PinError(f"{name}: the hint does not name a metadata.json: {hint!r}")
        try:
            return StaticTable.from_metadata(f"{folder}/{hint}", access)
        except FileNotFoundError:
            continue
    raise PinError(f"{name}: the hint named a metadata.json that is gone, {TRIES} times")


def _reach(name: str, table: StaticTable, snap, clock) -> list[int] | None:
    """Smallest lower and largest upper bound of the clock over every file of the snapshot."""

    low, high = None, None
    for manifest in snap.manifests(table.io):
        if manifest.content != ManifestContent.DATA:
            raise PinError(f"{name}: the snapshot names delete files")
        for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=True):
            if entry.data_file.content != DataFileContent.DATA:
                raise PinError(f"{name}: the snapshot names delete files")
            lower, upper = _bounds(name, entry.data_file, clock)
            low = lower if low is None else min(low, lower)
            high = upper if high is None else max(high, upper)
    return None if low is None else [low, high]


def _bounds(name: str, file, clock) -> tuple[int, int]:
    lower = (file.lower_bounds or {}).get(clock.field_id)
    upper = (file.upper_bounds or {}).get(clock.field_id)
    if lower is None or upper is None:
        raise PinError(f"{name}: a file has no bounds on {CLOCK}: {file.file_path}")
    return int(from_bytes(clock.field_type, lower)), int(from_bytes(clock.field_type, upper))


def _head(name: str, table: StaticTable, file) -> int:
    try:
        size = len(table.io.new_input(file.file_path))
    except FileNotFoundError:
        raise PinError(f"{name}: a planned file is gone: {file.file_path}") from None
    if size != file.file_size_in_bytes:
        raise PinError(f"{name}: {file.file_path} is {size} bytes, the manifest says {file.file_size_in_bytes}")
    return int(size)


def _write(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
    os.replace(partial, path)

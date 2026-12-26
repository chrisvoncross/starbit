"""The farm catalog. Snapshots stand in seal order. Each names the files of one chunk.

This lists ``snapshots/``. It does not list a table folder.
It reads no data row. Keys come from the environment for this call.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.fs as pafs

WAREHOUSE = "s3://hekios/warehouse"
SNAPSHOTS = "snapshots"
WORKERS = 32
_FS: dict[str, pafs.FileSystem] = {}
_CACHE: dict[str, tuple[tuple[str, ...], list[dict]]] = {}
_BODY: dict[str, dict] = {}
RANK = (
    "depth",
    "deal",
    "ticker",
    "fair_price",
    "index_price",
    "funding",
    "contract",
    "kline",
    "depth_top",
    "depth_step",
)


class CatalogError(ValueError):
    """The catalog is missing, or a snapshot does not name its seal and files."""


def snapshot_paths(root: str = WAREHOUSE) -> tuple[str, ...]:
    """The snapshot files, oldest name first. No snapshot body is read."""

    fs, base = _fs(root)
    folder = f"{base}/{SNAPSHOTS}"
    try:
        info = fs.get_file_info(pafs.FileSelector(folder, recursive=False))
    except FileNotFoundError:
        raise CatalogError(f"no {SNAPSHOTS} under {root}") from None
    paths = tuple(sorted(item.path for item in info if item.path.endswith(".json")))
    if not paths:
        raise CatalogError(f"no snapshot under {folder}")
    return paths


def chunks(root: str = WAREHOUSE) -> list[dict]:
    """Every sealed chunk, oldest seal first. Known snapshot bodies stay; new paths are read."""

    fs, base = _fs(root)
    folder = f"{base}/{SNAPSHOTS}"
    try:
        info = fs.get_file_info(pafs.FileSelector(folder, recursive=False))
    except FileNotFoundError:
        raise CatalogError(f"no {SNAPSHOTS} under {root}") from None
    paths = tuple(sorted(item.path for item in info if item.path.endswith(".json")))
    if not paths:
        raise CatalogError(f"no snapshot under {folder}")
    held = _CACHE.get(root)
    if held is not None and held[0] == paths:
        return held[1]

    def load(path: str) -> dict:
        held_body = _BODY.get(path)
        if held_body is not None:
            return held_body
        with fs.open_input_file(path) as stream:
            body = json.loads(stream.read())
        if "id" not in body or "through_recv_ms" not in body or "tables" not in body:
            raise CatalogError(f"{path}: a snapshot names id, through_recv_ms and tables")
        tables = {}
        for name, named in (body.get("tables") or {}).items():
            if name not in RANK:
                raise CatalogError(f"{path}: unknown table {name}")
            tables[name] = _file(root, str(named))
        found_body = {
            "id": str(body["id"]),
            "through_recv_ms": int(body["through_recv_ms"]),
            "tables": tables,
        }
        _BODY[path] = found_body
        return found_body

    missing = [path for path in paths if path not in _BODY]
    if missing:
        _map(load, missing)
    found = [load(path) for path in paths]
    found.sort(key=lambda chunk: (chunk["through_recv_ms"], chunk["id"]))
    _CACHE[root] = (paths, found)
    return found


def _file(root: str, named: str) -> str:
    if named.startswith(("s3://", "file://")):
        return named
    if named.startswith("warehouse/"):
        named = named[len("warehouse/") :]
    return f"{root.rstrip('/')}/{named}"


def _map(call, items: list):
    workers = min(WORKERS, len(items))
    if workers == 1:
        return [call(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(call, items))


def _fs(location: str) -> tuple[pafs.FileSystem, str]:
    if location.startswith("s3://"):
        fs = _FS.get("s3")
        if fs is None:
            env = os.environ
            endpoint = env.get("AWS_ENDPOINT_URL") or env.get("R2_ENDPOINT")
            fs = pafs.S3FileSystem(
                endpoint_override=endpoint,
                access_key=env.get("AWS_ACCESS_KEY_ID") or env.get("R2_ACCESS_KEY_ID"),
                secret_key=env.get("AWS_SECRET_ACCESS_KEY") or env.get("R2_SECRET_ACCESS_KEY"),
                region=env.get("AWS_DEFAULT_REGION") or ("auto" if endpoint else None),
            )
            _FS["s3"] = fs
        return fs, location[len("s3://") :]
    if location.startswith("file://"):
        return pafs.LocalFileSystem(), location[len("file://") :]
    if "://" in location:
        raise CatalogError(f"the catalog reads s3:// and file://, got {location}")
    path = Path(location)
    return pafs.LocalFileSystem(), str(path)

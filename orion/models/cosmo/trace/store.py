"""Die Ablage. Hängt Blöcke an und liest sie in ihrer Reihenfolge. Überschreibt nichts."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from orion.models.cosmo.trace.block import Block, SpanNote


def append(folder: Path, blocks: list[Block], used: dict | None = None) -> Path:
    """Append one pass. ``used`` records the values this pass ran with. It crowns none of them."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"pass-{len(list(folder.glob('pass-*.parquet'))):04d}.parquet"
    if target.exists():
        raise ValueError("a pass is not overwritten")
    table = _table(blocks)
    if used is not None:
        table = table.replace_schema_metadata({b"used": json.dumps(used).encode()})
    pq.write_table(table, target)
    return target


def parameters(folder: Path) -> list[dict]:
    """The values recorded on each pass, in order."""
    found = []
    for file in sorted(folder.glob("pass-*.parquet")):
        meta = pq.read_schema(file).metadata or {}
        raw = meta.get(b"used")
        found.append(json.loads(raw) if raw else {})
    return found


def load(folder: Path) -> list[Block]:
    found: list[Block] = []
    for file in sorted(folder.glob("pass-*.parquet")):
        table = pq.read_table(file)
        for raw in table.column("block").to_pylist():
            found.append(_block(json.loads(raw)))
    return found


def _table(blocks: list[Block]) -> pa.Table:
    body = [json.dumps(_dump(block), separators=(",", ":")) for block in blocks]
    return pa.table({"block": pa.array(body, pa.string())})


def _dump(block: Block) -> dict:
    return {
        "lage": block.lage,
        "origin": block.origin,
        "island": block.island,
        "parents": block.parents,
        "sentence": block.sentence,
        "spans": [(note.lage, note.score, note.residual) for note in block.spans],
        "verdict": block.verdict,
        "ask": block.ask,
        "killed": block.killed,
        "legal": block.legal,
        "killed_logit": block.killed_logit,
        "gap": block.gap,
    }


def _block(body: dict) -> Block:
    return Block(
        tuple(tuple(item) for item in body["lage"]),
        body["origin"],
        body["island"],
        tuple(body["parents"]),
        tuple(body["sentence"]),
        tuple(SpanNote(tuple(tuple(pair) for pair in lage), score, residual) for lage, score, residual in body["spans"]),
        body["verdict"],
        bool(body["ask"]),
        body["killed"],
        body["legal"],
        body["killed_logit"],
        body["gap"],
    )

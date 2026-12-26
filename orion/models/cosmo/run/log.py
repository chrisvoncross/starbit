"""Ein Log. Eine Zeile je Ereignis. Training, Beweis und Live schreiben hier."""

from __future__ import annotations

import json
from pathlib import Path

from orion.models.cosmo.run.ckpt import KEEP

LOG = KEEP / "events.jsonl"


def write(kind: str, **fields) -> dict:
    """Write one event to stdout and to the JSONL file."""
    row = {"kind": kind, **{key: _plain(value) for key, value in fields.items()}}
    print(_human(row), flush=True)
    KEEP.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def _plain(value):
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _human(row: dict) -> str:
    kind = row["kind"]
    if kind == "turn":
        pair = ""
        if row.get("entry") is not None:
            pair = f" entry {row['entry']} stop {row['stop']}"
        reading = row.get("reading") or "-"
        kept = row.get("kept_now") or "-"
        return (
            f"turn {row['where']} symbol {row['symbol']} t {row['stamp']} "
            f"chose {row['chose']} reading {reading} kept {kept} "
            f"act {row['action']}{pair} side {row.get('side')} hit {row.get('hit')} rest {row.get('rest')} "
            f"high {row.get('high')} sell {row.get('model_sell')} heading {row.get('heading')} "
            f"drift {row.get('drift')} window {row.get('window_n')}/{row.get('window_ms')} "
            f"memory {row.get('memory_norm')}"
        )
    if kind == "name":
        return (
            f"epoch {row['epoch']} step {row['step']} loss {row['loss']:.4f} "
            f"chose sit {row['sit']} ask {row['ask']} name {row['name']} "
            f"named {row['named']} side {row['side']}/{row['named']} hit {row['hit']}/{row['turns']} kept {row['kept']}"
        )
    if kind == "val":
        return (
            f"epoch {row['epoch']} val {row['loss']:.4f} "
            f"named {row['named']} side {row['side']}/{row['named']} hit {row['hit']}/{row['turns']}"
        )
    parts = " ".join(f"{key} {value}" for key, value in row.items() if key != "kind")
    return f"{kind} {parts}".strip()

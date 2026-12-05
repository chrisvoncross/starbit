"""Der Leser. Er öffnet das Log und gibt Nachrichten aus. Er ruft weder Helios noch asof.

``value`` ist der Preis. ``size`` ist die Menge. ``deal`` liest den Preis, ``size(deal)`` die Menge.
Welche der beiden Zahlen der Fluss ist, ist nicht entschieden.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from orion.models.cosmo.interpret import Message

_LEAF = {
    "depth": "depth",
    "deal": "deal",
    "ticker": "ticker",
    "fair_price": "fair",
    "index_price": "index",
    "funding": "funding",
}
_PRICE = ("price", "last", "fair", "index", "rate", "funding_rate", "mark_price")
_SIZE = ("qty", "size", "quantity")


def read(folder: Path, symbol: int) -> list[Message]:
    """One symbol, in the manifest's rank. Contract is not a leaf."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rank = {name: index for index, name in enumerate(manifest["rank"])}
    rows: list[tuple[int, int, int, Message]] = []
    for name, leaf in _LEAF.items():
        file = folder / f"{name}.parquet"
        if not file.exists():
            continue
        table = pq.read_table(file)
        symbols = table.column("symbol_id").to_pylist()
        stamps = table.column("recv_ms").to_pylist()
        for index, (got, stamp) in enumerate(zip(symbols, stamps)):
            if int(got) != symbol:
                continue
            rows.append((int(stamp), rank.get(name, len(rank)), index, _message(table, index, symbol, leaf, int(stamp))))
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in rows]


def _message(table, index: int, symbol: int, leaf: str, stamp: int) -> Message:
    value = _number(table, index, _PRICE)
    if value is None:
        raise ValueError("a stream has no number")
    side = ""
    size = 0.0
    if leaf == "depth":
        if "side" not in table.column_names:
            raise ValueError("a depth message names a side")
        side = str(table.column("side")[index].as_py())
        got = _number(table, index, _SIZE)
        if got is None or got < 0:
            raise ValueError("a size is zero or more")
        size = got
    elif _number(table, index, _SIZE) is not None:
        size = _number(table, index, _SIZE) or 0.0
    return Message(symbol, leaf, stamp, value, side, size)


def _number(table, index: int, names: tuple[str, ...]) -> float | None:
    for name in names:
        if name in table.column_names:
            raw = table.column(name)[index].as_py()
            if raw is None:
                return None
            return float(raw)
    return None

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
    """One symbol, in the manifest's rank. Contract is not a leaf.

    A folder of logs is read in window order. One symbol's rows already stand
    by ``recv_ms`` in each window, and the next window starts where the last
    ended, so they concatenate.
    """
    folders = _logs(folder)
    manifests = [_manifest(item) for item in folders]
    _abut(manifests)
    rank = {name: index for index, name in enumerate(manifests[0].get("rank", ()))}
    rows: list[tuple[int, int, int, Message]] = []
    for name, leaf in _LEAF.items():
        offset = 0
        for item in folders:
            file = item / f"{name}.parquet"
            if not file.exists():
                continue
            table = pq.read_table(file)
            symbols = table.column("symbol_id").to_pylist()
            stamps = table.column("recv_ms").to_pylist()
            for index, (got, stamp) in enumerate(zip(symbols, stamps)):
                if int(got) != symbol:
                    continue
                rows.append((int(stamp), rank.get(name, len(rank)), offset + index, _message(table, index, symbol, leaf, int(stamp))))
            offset += table.num_rows
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return _named([item[3] for item in rows])


def _logs(folder: Path) -> list[Path]:
    if (folder / "manifest.json").is_file():
        return [folder]
    found = [path for path in folder.iterdir() if path.is_dir() and (path / "manifest.json").is_file()]
    if not found:
        raise ValueError(f"{folder} holds no log")
    return sorted(found, key=lambda path: _manifest(path).get("window", [path.name])[0])


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def _abut(manifests: list[dict]) -> None:
    windows = [item.get("window") for item in manifests]
    if any(window is None for window in windows):
        if len(manifests) == 1:
            return
        raise ValueError("a chain names its windows")
    for left, right in zip(windows, windows[1:]):
        if left[1] != right[0]:
            raise ValueError(f"windows {left} and {right} do not abut")


def _named(rows: list[Message]) -> list[Message]:
    """Integer depth codes become bid and ask at the first uncrossed book. Words stay."""
    if all(row.side in ("", "bid", "ask") for row in rows):
        return rows
    names = _book_names(rows)
    named = []
    for row in rows:
        if row.stream != "depth":
            named.append(row)
            continue
        named.append(Message(row.symbol, row.stream, row.recv_ms, row.value, names[row.side], row.size))
    return named


def _book_names(rows: list[Message]) -> dict[str, str]:
    resting: dict[tuple[str, float], float] = {}
    for row in rows:
        if row.stream != "depth" or row.side in ("bid", "ask"):
            continue
        key = (row.side, row.value)
        if row.size == 0:
            resting.pop(key, None)
        else:
            resting[key] = row.size
        levels: dict[str, list[float]] = {}
        for (side, price), size in resting.items():
            if size > 0:
                levels.setdefault(side, []).append(price)
        if len(levels) < 2:
            continue
        left, right = list(levels)
        if max(levels[left]) < min(levels[right]):
            return {left: "bid", right: "ask"}
        if max(levels[right]) < min(levels[left]):
            return {right: "bid", left: "ask"}
    raise ValueError("a depth message names a side")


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

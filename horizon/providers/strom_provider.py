"""Farm mid path for the stream line. Depth builds the mid. Turns use the Cosmo hold."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

from orion.ingress.helios.catalog import chunks
from orion.ingress.helios.chunk import read as read_chunk
from orion.models.cosmo.config import HOLD_MS, LEAD_MS
from orion.models.cosmo.mark import near_scale
from orion.models.cosmo.path import _Carry, _message
from orion.models.cosmo.tape import Tape
from orion.models.cosmo.turn import find_points
from orion.orchestration.run import _env

CACHE = Path(os.environ.get("HORIZON_STROM_CACHE", "/tmp/horizon-strom"))
CACHE_VERSION = 1
WAREHOUSE = "s3://hekios/warehouse"


def parse_bound(text: str) -> int:
    raw = text.strip()
    if raw.isdigit():
        return int(raw)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if "T" in raw and len(raw) == 13:
        raw = raw + ":00:00+00:00"
    elif "T" in raw and "+" not in raw and raw.count(":") == 1:
        raw = raw + ":00+00:00"
    elif "T" in raw and "+" not in raw:
        raw = raw + "+00:00"
    return int(datetime.fromisoformat(raw).timestamp() * 1000)


def load_strom(symbol: int, start_ms: int, end_ms: int, root: str = WAREHOUSE) -> dict:
    proof = os.environ.get("HORIZON_PROOF", "").strip()
    if proof:
        return _proof(proof, symbol, start_ms, end_ms)
    cached = _read_cache(symbol, start_ms, end_ms)
    if cached is not None:
        return cached
    path = _depth_path(symbol, start_ms, end_ms, root)
    body = pack(symbol, start_ms, end_ms, path)
    _write_cache(symbol, start_ms, end_ms, body)
    return body


def _proof(path: str, symbol: int, start_ms: int, end_ms: int) -> dict:
    """The model's named Entry and Stop. The coming extreme stays out of those marks."""
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    if int(body["symbol"]) != int(symbol):
        raise ValueError("proof symbol")
    if int(body["start_ms"]) != int(start_ms) or int(body["end_ms"]) != int(end_ms):
        raise ValueError("proof window")
    points = [(int(row["t"]), float(row["p"])) for row in body["path"]]
    return {
        "symbol": int(body["symbol"]),
        "start_ms": int(body["start_ms"]),
        "end_ms": int(body["end_ms"]),
        "tick": float(body["tick"]),
        "lead_ms": int(body["lead_ms"]),
        "path": body["path"],
        "marks": body["marks"],
        "candles": candles_of(points),
    }


def pack(symbol: int, start_ms: int, end_ms: int, path: list[tuple[int, float]]) -> dict:
    tick = _tick(path)
    turns = find_points(path, symbol, LEAD_MS, tick) if path else []
    marks = marks_of(path, turns, tick)
    return {
        "symbol": symbol,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "tick": tick,
        "lead_ms": LEAD_MS,
        "path": [{"t": stamp, "p": price} for stamp, price in path],
        "marks": marks,
        "candles": candles_of(path),
    }


def marks_of(path: list[tuple[int, float]], turns, tick: float) -> list[dict]:
    found = []
    for turn in turns:
        named_at = _named_at(path, turn.at - LEAD_MS)
        if named_at is None:
            continue
        high = turn.price > turn.origin
        unit = near_scale(path, turn.origin_at, turn.at, tick)
        entry = float(turn.price)
        stop = entry + unit if high else entry - unit
        found.append(
            {
                "at": int(turn.at),
                "confirmed": int(turn.confirmed),
                "named_at": int(named_at),
                "price": entry,
                "entry": entry,
                "stop": float(stop),
                "high": high,
                "unit": float(unit),
            }
        )
    for index, mark in enumerate(found):
        nxt = found[index + 1] if index + 1 < len(found) else None
        mark["exit"] = None if nxt is None else nxt["entry"]
        mark["exit_at"] = None if nxt is None else nxt["named_at"]
    return found


def candles_of(path: list[tuple[int, float]], bucket_ms: int = 15_000) -> list[dict]:
    if not path:
        return []
    candles = []
    bucket = None
    opened = high = low = close = 0.0
    for stamp, price in path:
        key = (stamp // bucket_ms) * bucket_ms
        if bucket is None:
            bucket = key
            opened = high = low = close = price
            continue
        if key != bucket:
            candles.append(_candle(bucket, opened, high, low, close))
            bucket = key
            opened = high = low = close = price
            continue
        high = max(high, price)
        low = min(low, price)
        close = price
    candles.append(_candle(bucket, opened, high, low, close))
    return candles


def ensure_env() -> None:
    root = Path(__file__).resolve().parents[2]
    _env(root / ".env")


def _depth_path(symbol: int, start_ms: int, end_ms: int, root: str) -> list[tuple[int, float]]:
    tape = Tape()
    carry = _Carry()
    for chunk in _window_chunks(root, start_ms, end_ms):
        named = chunk.get("tables", {}).get("depth")
        if not named:
            continue
        tables = read_chunk({"id": chunk["id"], "tables": {"depth": named}}, symbol)
        table = tables.get("depth")
        if table is None or table.num_rows == 0:
            continue
        rows = []
        stamps = table.column("recv_ms").to_pylist()
        for index, stamp in enumerate(stamps):
            recv = int(stamp)
            if recv < start_ms or recv >= end_ms:
                continue
            rows.append(_message(table, index, symbol, "depth", recv))
        for message in carry.take(rows):
            tape.append(message)
    for message in carry.take([], final=True):
        tape.append(message)
    return tape.price_path()


def _window_chunks(root: str, start_ms: int, end_ms: int) -> list[dict]:
    kept = []
    for chunk in chunks(root):
        if chunk["through_recv_ms"] < start_ms - HOLD_MS:
            continue
        kept.append(chunk)
        if chunk["through_recv_ms"] >= end_ms + HOLD_MS:
            break
    return kept


def _tick(path: list[tuple[int, float]]) -> float:
    steps = [abs(right - left) for (_, left), (_, right) in zip(path, path[1:]) if right != left]
    return min(steps) if steps else 1e-8


def _named_at(path: list[tuple[int, float]], line: int) -> int | None:
    found = None
    for stamp, _price in path:
        if stamp <= line:
            found = stamp
        else:
            break
    return found


def _candle(bucket_ms: int, opened: float, high: float, low: float, close: float) -> dict:
    return {
        "time": bucket_ms // 1000,
        "open": opened,
        "high": high,
        "low": low,
        "close": close,
    }


def _cache_path(symbol: int, start_ms: int, end_ms: int) -> Path:
    return CACHE / f"v{CACHE_VERSION}-{symbol}-{start_ms}-{end_ms}.json"


def _read_cache(symbol: int, start_ms: int, end_ms: int) -> dict | None:
    file = _cache_path(symbol, start_ms, end_ms)
    if not file.is_file():
        return None
    return json.loads(file.read_text(encoding="utf-8"))


def _write_cache(symbol: int, start_ms: int, end_ms: int, body: dict) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    file = _cache_path(symbol, start_ms, end_ms)
    file.write_text(json.dumps(body), encoding="utf-8")

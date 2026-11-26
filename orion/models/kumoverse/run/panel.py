"""One decision close per symbol, with the history the four readings need."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from orion.ingress.nebula.read.exclude import TickRule
from orion.ingress.nebula.read.frame import hour_frames, read_hour
from orion.ingress.nebula.read.lake import enumerate_partitions
from orion.ingress.nebula.read.lanes import FEATURE_DIM

CANDLE_MS = 15_000
HISTORY_BARS = 512
CONTEXT_BARS = 256
ANOMALY_BARS = 100
ROOT = Path(__file__).resolve().parents[4]
PREFIX = "features/warm/sec15/"


def credentials() -> None:
    """Map the repo env onto the keys the lake reader expects."""

    from orion.models.forecasting.catboost.lake import dotenv

    dotenv()
    endpoint = os.environ.get("R2_ENDPOINT") or os.environ.get("AWS_ENDPOINT_URL")
    key = os.environ.get("R2_ACCESS_KEY_ID") or os.environ.get("AWS_ACCESS_KEY_ID")
    secret = os.environ.get("R2_SECRET_ACCESS_KEY") or os.environ.get("AWS_SECRET_ACCESS_KEY")
    if endpoint:
        os.environ["AWS_ENDPOINT_URL"] = endpoint
    if key:
        os.environ["AWS_ACCESS_KEY_ID"] = key
    if secret:
        os.environ["AWS_SECRET_ACCESS_KEY"] = secret
    os.environ.setdefault("AWS_DEFAULT_REGION", "auto")


def hours() -> list[str]:
    import boto3

    credentials()
    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("AWS_ENDPOINT_URL"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        region_name="auto",
    )
    parts = enumerate_partitions(
        bucket=os.environ["R2_BUCKET_NAME"],
        prefix=PREFIX,
        client=client,
    )
    return [part.hour for part in parts]


def uri(hour: str) -> str:
    bucket = os.environ["R2_BUCKET_NAME"]
    return f"s3://{bucket}/{PREFIX}p={hour}/dataset.lance"


def choose(tokens: list[str]) -> tuple[list[str], str, str]:
    """History hours, the decision hour, and the one later hour.

    512 bars are a little more than two hours. Four history hours sit in
    front of the decision hour so a symbol can reach that window.
    """

    if len(tokens) < 6:
        raise RuntimeError(f"need 6 sealed hours, found {len(tokens)}")
    later = tokens[-1]
    decision = tokens[-2]
    history = tokens[-6:-2]
    return history, decision, later


def _stitch(series_by_hour: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = np.concatenate([item.open_time_ms for item in series_by_hour])
    high = np.concatenate([item.high for item in series_by_hour])
    low = np.concatenate([item.low for item in series_by_hour])
    close = np.concatenate([item.close for item in series_by_hour])
    features = np.concatenate([item.features for item in series_by_hour])
    order = np.argsort(times, kind="stable")
    return times[order], high[order], low[order], close[order], features[order]


def _chain_end(times: np.ndarray, close_time: int) -> int | None:
    hits = np.flatnonzero(times == close_time)
    if hits.size == 0:
        return None
    index = int(hits[-1])
    start = index
    while start > 0 and int(times[start] - times[start - 1]) == CANDLE_MS:
        start -= 1
    if index - start + 1 < HISTORY_BARS:
        return None
    if index + 1 >= times.shape[0] or int(times[index + 1] - times[index]) != CANDLE_MS:
        return None
    return index


def build(history: list[str], decision: str, later: str) -> dict[str, np.ndarray]:
    """Eligible symbols at the last close of the decision hour."""

    series, ticks = _gather(history, [decision, later])
    rows = []
    for symbol, (times, high, low, close, features) in series.items():
        candidates = np.flatnonzero((times >= _hour_start_ms(decision)) & (times < _hour_end_ms(decision)))
        if candidates.size == 0:
            continue
        index = _chain_end(times, int(times[int(candidates[-1])]))
        row = None if index is None else _row(symbol, ticks[symbol], times, high, low, close, features, index)
        if row is not None:
            rows.append(row)
    if not rows:
        raise RuntimeError("no symbol had 512 closed bars at the decision hour")
    panel = _stack(rows)
    panel["decision"] = np.asarray(decision)
    return panel


def build_closes(history: list[str], decisions: list[str], per_hour: int, limit: int) -> dict[str, np.ndarray]:
    """Rows of close and symbol over several decision hours.

    Each decision hour gives per_hour closes, evenly spaced, with the next
    candle inside the same hour. The symbols are the first `limit` ids that
    are eligible at the first close. They stay fixed. A symbol that is not
    eligible at a later close leaves no row there.
    """

    series, ticks = _gather(history, decisions)
    step = 3_600_000 // per_hour
    moments = [
        _hour_start_ms(hour) + step // 2 + slot * step - CANDLE_MS
        for hour in decisions
        for slot in range(per_hour)
    ]
    chosen: list[int] | None = None
    rows = []
    for group, moment in enumerate(moments):
        found = []
        for symbol in sorted(series) if chosen is None else chosen:
            times, high, low, close, features = series[symbol]
            index = _chain_end(times, moment)
            row = None if index is None else _row(symbol, ticks[symbol], times, high, low, close, features, index)
            if row is not None:
                row["group"] = group
                row["close_ms"] = moment
                found.append(row)
            if chosen is None and len(found) == limit:
                break
        if chosen is None:
            chosen = [int(row["symbol"]) for row in found]
            print(f"closes symbols {len(chosen)}: {' '.join(str(s) for s in chosen)}", flush=True)
        print(f"close {group + 1}/{len(moments)} at {np.datetime64(moment, 'ms')} rows {len(found)}", flush=True)
        rows.extend(found)
    if not rows:
        raise RuntimeError("no row at any close")
    return _stack(rows)


def _gather(history: list[str], later: list[str]) -> tuple[dict[int, tuple], dict[int, int]]:
    """Stitched series per eligible symbol and its tick. The tick rule reads the history hours."""

    rule = TickRule()
    stored: dict[int, list] = {}
    for hour in history:
        table = read_hour(uri(hour))
        rule.add_hour(table)
        for series in hour_frames(table)[0]:
            stored.setdefault(int(series.symbol), []).append(series)
        print(f"read {hour}", flush=True)
    hidden = set(rule.excluded)
    for hour in later:
        table = read_hour(uri(hour))
        for series in hour_frames(table, skip=hidden)[0]:
            stored.setdefault(int(series.symbol), []).append(series)
        print(f"read {hour}", flush=True)
    out: dict[int, tuple] = {}
    ticks: dict[int, int] = {}
    for symbol, parts in stored.items():
        if symbol in hidden or symbol not in rule._ticks:
            continue
        tick = int(rule._ticks[symbol])
        if tick <= 0:
            continue
        stitched = _stitch(parts)
        if int(stitched[4].shape[1]) != FEATURE_DIM:
            continue
        out[symbol] = stitched
        ticks[symbol] = tick
    return out, ticks


def _row(symbol, tick, times, high, low, close, features, index) -> dict | None:
    window = slice(index - HISTORY_BARS + 1, index + 1)
    context = slice(index - CONTEXT_BARS, index)
    next_high = (high[context.start + 1 : index + 1] - close[context]) * 1e12 / tick
    next_low = (close[context] - low[context.start + 1 : index + 1]) * 1e12 / tick
    query_label_high = (high[index + 1] - close[index]) * 1e12 / tick
    query_label_low = (close[index] - low[index + 1]) * 1e12 / tick
    label_step = (close[index + 1] - close[index]) * 1e12 / tick
    if not np.isfinite([query_label_high, query_label_low, label_step]).all():
        return None
    finite = np.isfinite(next_high) & np.isfinite(next_low)
    if int(finite.sum()) < 16:
        return None
    return {
        "symbol": symbol,
        "query_x": np.asarray(features[index], dtype=np.float32),
        "context_x": np.asarray(features[context], dtype=np.float32),
        "context_high": next_high.astype(np.float32),
        "context_low": next_low.astype(np.float32),
        "label_high": float(query_label_high),
        "label_low": float(query_label_low),
        "label_step": float(label_step),
        "close": np.asarray(close[window], dtype=np.float32),
        "anomaly_close": np.asarray(close[index - ANOMALY_BARS + 1 : index + 1], dtype=np.float32),
        "tick": tick,
        "time": np.asarray(times[index - CONTEXT_BARS : index + 1], dtype=np.int64),
    }


def _stack(rows: list[dict]) -> dict[str, np.ndarray]:
    kinds = {"symbol": np.int32, "tick": np.int64, "group": np.int32, "close_ms": np.int64}
    out = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key in kinds:
            out[key] = np.asarray(values, dtype=kinds[key])
        elif np.ndim(values[0]):
            out[key] = np.stack(values)
        else:
            out[key] = np.asarray(values, dtype=np.float32)
    return out


def _hour_start_ms(token: str) -> int:
    import pandas as pd

    return int(pd.Timestamp(token).timestamp() * 1000)


def _hour_end_ms(token: str) -> int:
    return _hour_start_ms(token) + 3_600_000

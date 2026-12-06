"""The streams on the deal prints of one short window.

A decision is a deal print. Nothing here is a one-second clock and nothing
here is a fold width. Book, size, ticker, fair, index and funding are read
at or before that print. A depth row after the print is not in the sum.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.fs as pafs

from polaris.ingress.pin import pin

SYMBOL = 187
NAMES = (
    "deal_dp",
    "deal_qty",
    "tick_spread",
    "tick_last_dp",
    "tick_vol_dp",
    "tick_hold_dp",
    "tick_funding",
    "fair_dp",
    "index_dp",
    "fund_rate",
    "depth_bid_qty",
    "depth_ask_qty",
    "depth_flow",
    "top_bid_qty",
    "top_ask_qty",
    "top_flow",
    "step_spread",
    "step_bid_qty",
    "step_ask_qty",
    "step_flow",
    "depth_bid_last",
    "depth_ask_last",
    "depth_stand",
    "top_bid_last",
    "top_ask_last",
    "top_stand",
    "step_bid_last",
    "step_ask_last",
    "step_stand",
)
_STREAMS = ("deal", "depth", "depth_top", "depth_step", "ticker", "fair_price", "index_price", "funding")
_COLUMNS = {
    "deal": ("recv_ms", "price", "qty"),
    "depth": ("recv_ms", "side", "price", "qty"),
    "depth_top": ("recv_ms", "side", "price", "qty"),
    "depth_step": ("recv_ms", "side", "price", "qty", "bid_market_price", "ask_market_price"),
    "ticker": ("recv_ms", "bid1", "ask1", "last_price", "volume24", "hold_vol", "funding_rate"),
    "fair_price": ("recv_ms", "price"),
    "index_price": ("recv_ms", "price"),
    "funding": ("recv_ms", "rate"),
}


class SpectrumError(ValueError):
    """The window holds no deal print, or a stream the order names is missing."""


def load(order: dict, plan_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Deal prints and one column per name in ``NAMES``. Counts are rows read."""

    start = int(order["start_ms"])
    end = start + int(order["slice_ms"])
    symbol = int(order.get("symbol_id", SYMBOL))
    names = tuple(order.get("streams", _STREAMS))
    missing = [name for name in names if name not in _COLUMNS]
    if missing:
        raise SpectrumError(f"a stream has no columns in this pass: {missing}")
    body = pin(names, (start, end), Path(plan_dir) / "plan.json")
    frames = {name: _frame(body, name, symbol, start, end) for name in names}
    deal = frames["deal"]
    if deal is None or len(deal["recv_ms"]) == 0:
        raise SpectrumError(f"no deal print for symbol {symbol} in [{start}, {end})")
    order_ms = np.argsort(deal["recv_ms"], kind="stable")
    recv = deal["recv_ms"][order_ms]
    price = deal["price"][order_ms]
    qty = deal["qty"][order_ms]
    values = np.full((recv.size, len(NAMES)), np.nan)
    values[:, 0] = np.diff(price, prepend=np.nan)
    values[:, 1] = qty
    _ticker(frames.get("ticker"), recv, values)
    _delta(frames.get("fair_price"), "price", recv, values, 7)
    _delta(frames.get("index_price"), "price", recv, values, 8)
    _level(frames.get("funding"), "rate", recv, values, 9)
    _book(frames.get("depth"), recv, values, 10)
    _book(frames.get("depth_top"), recv, values, 13)
    _step(frames.get("depth_step"), recv, values)
    _stand(frames.get("depth"), recv, values, 20)
    _stand(frames.get("depth_top"), recv, values, 23)
    _stand(frames.get("depth_step"), recv, values, 26)
    counts = {name: 0 if frames.get(name) is None else int(len(frames[name]["recv_ms"])) for name in names}
    return recv, price, values, counts


def sums_between(deal_ms, event_ms, value, mask) -> np.ndarray:
    """Sum of ``value`` where the mask holds and the time falls in ``(previous deal, this deal]``."""

    deal_ms = np.asarray(deal_ms, dtype=np.int64)
    event_ms = np.asarray(event_ms, dtype=np.int64)
    out = np.zeros(deal_ms.size, dtype=np.float64)
    if event_ms.size == 0 or deal_ms.size == 0:
        return out
    chosen = np.where(np.asarray(mask, dtype=bool), np.asarray(value, dtype=np.float64), 0.0)
    prefix = np.cumsum(chosen)
    right = np.searchsorted(event_ms, deal_ms, side="right") - 1
    left = np.empty(deal_ms.size, dtype=np.int64)
    left[0] = -1
    if deal_ms.size > 1:
        left[1:] = np.searchsorted(event_ms, deal_ms[:-1], side="right") - 1
    out = _at(prefix, right) - _at(prefix, left)
    return out


def asof_level(deal_ms, event_ms, value) -> np.ndarray:
    """The last value at or before each deal. A later event is not read."""

    deal_ms = np.asarray(deal_ms, dtype=np.int64)
    event_ms = np.asarray(event_ms, dtype=np.int64)
    out = np.full(deal_ms.size, np.nan)
    if event_ms.size == 0:
        return out
    index = np.searchsorted(event_ms, deal_ms, side="right") - 1
    good = index >= 0
    out[good] = np.asarray(value, dtype=np.float64)[index[good]]
    return out


def asof_delta(deal_ms, event_ms, value) -> np.ndarray:
    """Last value minus the one before it, both at or before the deal."""

    deal_ms = np.asarray(deal_ms, dtype=np.int64)
    event_ms = np.asarray(event_ms, dtype=np.int64)
    out = np.full(deal_ms.size, np.nan)
    if event_ms.size < 2:
        return out
    index = np.searchsorted(event_ms, deal_ms, side="right") - 1
    good = index >= 1
    series = np.asarray(value, dtype=np.float64)
    out[good] = series[index[good]] - series[index[good] - 1]
    return out


def _frame(body: dict, name: str, symbol: int, start: int, end: int):
    entry = body["tables"][name]
    if not entry["files"]:
        return None
    chunks = [_table(file["path"], name, symbol, start, end) for file in entry["files"]]
    chunks = [chunk for chunk in chunks if chunk is not None]
    if not chunks:
        return None
    merged = {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}
    order = np.argsort(merged["recv_ms"], kind="stable")
    return {key: value[order] for key, value in merged.items()}


def _table(path: str, name: str, symbol: int, start: int, end: int):
    if path.startswith("s3://"):
        path = path[len("s3://") :]
    dataset = ds.dataset(path, filesystem=_store(), format="parquet")
    filt = (pc.field("symbol_id") == symbol) & (pc.field("recv_ms") >= start) & (pc.field("recv_ms") < end)
    table = dataset.to_table(columns=list(_COLUMNS[name]), filter=filt)
    if table.num_rows == 0:
        return None
    out = {"recv_ms": table.column("recv_ms").to_numpy()}
    for column in _COLUMNS[name]:
        if column == "recv_ms":
            continue
        out[column] = _float(table.column(column))
    return out


def _float(column) -> np.ndarray:
    array = column.cast("float64", safe=False) if str(column.type).startswith("decimal") else column
    return array.to_numpy(zero_copy_only=False).astype(np.float64)


def _store():
    env = os.environ
    endpoint = (env.get("R2_ENDPOINT") or env["AWS_ENDPOINT_URL"]).replace("https://", "").replace("http://", "")
    return pafs.S3FileSystem(
        access_key=env.get("R2_ACCESS_KEY_ID") or env["AWS_ACCESS_KEY_ID"],
        secret_key=env.get("R2_SECRET_ACCESS_KEY") or env["AWS_SECRET_ACCESS_KEY"],
        endpoint_override=endpoint,
        region=env.get("AWS_DEFAULT_REGION") or "auto",
    )


def _ticker(frame, recv, values) -> None:
    if frame is None:
        return
    bid = asof_level(recv, frame["recv_ms"], frame["bid1"])
    ask = asof_level(recv, frame["recv_ms"], frame["ask1"])
    values[:, 2] = ask - bid
    values[:, 3] = asof_delta(recv, frame["recv_ms"], frame["last_price"])
    values[:, 4] = asof_delta(recv, frame["recv_ms"], frame["volume24"])
    values[:, 5] = asof_delta(recv, frame["recv_ms"], frame["hold_vol"])
    values[:, 6] = asof_level(recv, frame["recv_ms"], frame["funding_rate"])


def _delta(frame, column: str, recv, values, index: int) -> None:
    if frame is not None:
        values[:, index] = asof_delta(recv, frame["recv_ms"], frame[column])


def _level(frame, column: str, recv, values, index: int) -> None:
    if frame is not None:
        values[:, index] = asof_level(recv, frame["recv_ms"], frame[column])


def _book(frame, recv, values, index: int) -> None:
    if frame is None:
        return
    bid, ask = _sides(frame["side"], frame["price"])
    values[:, index] = sums_between(recv, frame["recv_ms"], frame["qty"], frame["side"] == bid)
    values[:, index + 1] = sums_between(recv, frame["recv_ms"], frame["qty"], frame["side"] == ask)
    values[:, index + 2] = values[:, index] - values[:, index + 1]


def _step(frame, recv, values) -> None:
    if frame is None:
        return
    values[:, 16] = asof_level(recv, frame["recv_ms"], frame["ask_market_price"] - frame["bid_market_price"])
    bid, ask = _sides(frame["side"], frame["price"])
    values[:, 17] = sums_between(recv, frame["recv_ms"], frame["qty"], frame["side"] == bid)
    values[:, 18] = sums_between(recv, frame["recv_ms"], frame["qty"], frame["side"] == ask)
    values[:, 19] = values[:, 17] - values[:, 18]


def _stand(frame, recv, values, index: int) -> None:
    """The last size on each side at or before the print. Not the sum since the previous print."""

    if frame is None:
        return
    bid, ask = _sides(frame["side"], frame["price"])
    values[:, index] = _asof_masked(recv, frame["recv_ms"], frame["qty"], frame["side"] == bid)
    values[:, index + 1] = _asof_masked(recv, frame["recv_ms"], frame["qty"], frame["side"] == ask)
    values[:, index + 2] = values[:, index] - values[:, index + 1]


def _asof_masked(deal_ms, event_ms, value, mask) -> np.ndarray:
    keep = np.flatnonzero(np.asarray(mask, dtype=bool))
    if keep.size == 0:
        return np.full(np.asarray(deal_ms).size, np.nan)
    event_ms = np.asarray(event_ms)
    return asof_level(deal_ms, event_ms[keep], np.asarray(value)[keep])


def _sides(side, price) -> tuple[float, float]:
    codes = [float(code) for code in np.unique(side[np.isfinite(side)])]
    median = {code: float(np.median(price[side == code])) for code in codes if np.isfinite(price[side == code]).any()}
    if not median:
        return float("nan"), float("nan")
    bid = min(median, key=median.get)
    ask = max(median, key=median.get)
    return bid, ask


def _at(prefix: np.ndarray, index: np.ndarray) -> np.ndarray:
    out = np.zeros(index.size, dtype=np.float64)
    good = index >= 0
    out[good] = prefix[index[good]]
    return out

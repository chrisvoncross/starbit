"""Step 29: the 12h farm, symbol 187. Clocks, the four open rows, the small tables.

Depth prices stay out. They are the rest of the depth file. Nothing is installed.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as fs
import pyarrow.parquet as pq

from orion.models.cosmo.hound.clock import WIDTH, channels
from orion.models.cosmo.hound.scale import _unique, apply, parameters
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _legal
from orion.models.cosmo.scripts.scale.runs.digits.schritt24 import _back
from orion.orchestration.run import _env

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt29.txt"
CACHE = Path("/tmp/starbit-scale-12h")
SYMBOL = 187
BEGIN = 1797532027077
END = 1797575440917
MINUTE = 60_000
LOOK = 300_000
LIMIT = 32 * 64**2
WORKERS = 64
FOUR = ("ticker_hold_vol", "funding", "ticker_funding_rate", "ticker_high_24")
TABLES = {
    "ticker": (
        "ts_ns",
        "last_price",
        "fair_price",
        "index_price",
        "max_bid_price",
        "min_ask_price",
        "low_24",
        "high_24",
        "bid1",
        "ask1",
        "volume24",
        "hold_vol",
        "amount24",
        "rise_fall_rate",
        "rise_fall_value",
        "funding_rate",
    ),
    "funding": ("ts_ns", "rate", "max_rate", "min_rate", "next_settle_ms", "funding_type"),
    "deal": ("ts_ns", "cts_ns", "trade_id", "price", "qty", "t", "o", "m"),
    "fair_price": ("ts_ns", "price"),
    "index_price": ("ts_ns", "price"),
}
NAMES = {
    ("ticker", "ts_ns"): "ticker_ts_ns",
    ("ticker", "last_price"): "ticker",
    ("ticker", "fair_price"): "ticker_fair_price",
    ("ticker", "index_price"): "ticker_index_price",
    ("ticker", "max_bid_price"): "ticker_max_bid_price",
    ("ticker", "min_ask_price"): "ticker_min_ask_price",
    ("ticker", "low_24"): "ticker_low_24",
    ("ticker", "high_24"): "ticker_high_24",
    ("ticker", "bid1"): "ticker_bid1",
    ("ticker", "ask1"): "ticker_ask1",
    ("ticker", "volume24"): "ticker_volume24",
    ("ticker", "hold_vol"): "ticker_hold_vol",
    ("ticker", "amount24"): "ticker_amount24",
    ("ticker", "rise_fall_rate"): "ticker_rise_fall_rate",
    ("ticker", "rise_fall_value"): "ticker_rise_fall_value",
    ("ticker", "funding_rate"): "ticker_funding_rate",
    ("funding", "ts_ns"): "funding_ts_ns",
    ("funding", "rate"): "funding",
    ("funding", "max_rate"): "funding_max_rate",
    ("funding", "min_rate"): "funding_min_rate",
    ("funding", "next_settle_ms"): "funding_next_settle_ms",
    ("funding", "funding_type"): "funding_type",
    ("deal", "ts_ns"): "deal_ts_ns",
    ("deal", "cts_ns"): "deal_cts_ns",
    ("deal", "trade_id"): "deal_trade_id",
    ("deal", "price"): "deal",
    ("deal", "qty"): "deal_size",
    ("deal", "t"): "deal_t",
    ("deal", "o"): "deal_o",
    ("deal", "m"): "deal_m",
    ("fair_price", "ts_ns"): "fair_ts_ns",
    ("fair_price", "price"): "fair",
    ("index_price", "ts_ns"): "index_ts_ns",
    ("index_price", "price"): "index",
}
CLOCKS = (
    "ticker_ts_ns",
    "funding_ts_ns",
    "deal_ts_ns",
    "deal_cts_ns",
    "fair_ts_ns",
    "index_ts_ns",
)


def main() -> None:
    _env(Path("/workspace/starbit/.env"))
    s3 = _s3()
    lines = [
        "step 29 symbol 187",
        f"begin {BEGIN} end {END} hours {(END - BEGIN) / 3_600_000:.3f}",
    ]
    series = _small(s3, lines)
    lines.extend(_clocks(series, CLOCKS, WIDTH))
    lines.extend(_four(series))
    lines.extend(_numbers(series))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("small tables scored", flush=True)
    lines.extend(_depth(s3))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _s3():
    # One event-loop thread turns every column chunk into its own round trip
    # and sits near 3 MB/s. A whole-object GET on this box is about 60 MB/s.
    fs.initialize_s3(num_event_loop_threads=16)
    return fs.S3FileSystem(
        access_key=os.environ["R2_ACCESS_KEY_ID"],
        secret_key=os.environ["R2_SECRET_ACCESS_KEY"],
        endpoint_override=os.environ["R2_ENDPOINT"].replace("https://", ""),
        region="auto",
    )


def _paths(s3, table: str) -> list[str]:
    info = s3.get_file_info(fs.FileSelector(f"helios/warehouse/{table}", recursive=False))
    return sorted(item.path for item in info if item.path.endswith(".parquet"))


def _small(s3, lines: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    found: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for table, columns in TABLES.items():
        paths = _paths(s3, table)
        print(f"read {table} files {len(paths)}", flush=True)
        parts = list(_pool(s3, paths, ["symbol_id", "recv_ms", *columns], table))
        rows = sum(len(recv) for recv, _cols in parts)
        lines.append(f"table {table} files {len(paths)} symbol rows {rows}")
        for recv, cols in parts:
            if recv.size == 0:
                continue
            for name, values in cols.items():
                found.setdefault(NAMES[(table, name)], []).append((recv, values))
    out = {}
    for key, blocks in found.items():
        order = np.argsort(np.concatenate([recv for recv, _values in blocks]), kind="mergesort")
        recv = np.concatenate([recv for recv, _values in blocks])[order]
        values = np.concatenate([values for _recv, values in blocks])[order]
        keep = (recv >= BEGIN) & (recv < END) & np.isfinite(values)
        out[key] = (recv[keep], values[keep])
    return out


def _pool(s3, paths: list[str], columns: list[str], label: str):
    with ThreadPoolExecutor(WORKERS) as pool:
        pending = [pool.submit(_object, s3, path, columns) for path in paths]
        done = 0
        for fut in as_completed(pending):
            done += 1
            if done % 200 == 0 or done == len(paths):
                print(f"  {label} {done}/{len(paths)}", flush=True)
            yield fut.result()


def _object(s3, path: str, columns: list[str]):
    with s3.open_input_stream(path) as src:
        raw = src.read()
    table = pq.read_table(pa.py_buffer(raw), columns=columns, use_threads=False)
    table = table.filter(pc.equal(table["symbol_id"], SYMBOL))
    recv = table["recv_ms"].to_numpy()
    cols = {}
    for name in columns:
        if name in ("symbol_id", "recv_ms"):
            continue
        cols[name] = _float(table[name])
    return recv, cols


def _float(column) -> np.ndarray:
    array = column.cast("float64", safe=False) if str(column.type).startswith("decimal") else column
    return np.asarray(array.to_numpy(zero_copy_only=False), dtype=np.float64)


def _clocks(series, names, width: float) -> list[str]:
    lines = []
    for key in names:
        recv, values = series.get(key, (np.empty(0), np.empty(0)))
        if values.size == 0:
            lines.append(f"clock {key} empty")
            continue
        end = int(recv.max())
        fit = values[recv >= end - LOOK]
        center = float(np.median(_unique(fit))) if fit.size else float(np.median(_unique(values)))
        lines.append(_span(key, values, center, width))
    return lines


def _span(key: str, values: np.ndarray, center: float, width: float) -> str:
    distinct = _unique(values)
    index = np.empty(distinct.size, dtype=np.int64)
    chan = np.empty((distinct.size, 4), dtype=np.float64)
    for i, raw in enumerate(distinct):
        parts = channels(float(raw), center, width)
        chan[i] = parts
        offset = float(raw) - center
        index[i] = int((offset + width / 2) // width)
    back = np.array([_back(float(raw), center, width) for raw in distinct])
    legal = int(_legal(distinct, back).sum())
    gaze = chan.astype(np.float32)
    merges = int(np.sum(np.all(np.diff(gaze, axis=0) == 0, axis=1))) if distinct.size > 1 else 0
    far = int(np.max(np.abs(index))) if index.size else 0
    return (
        f"clock {key} n {distinct.size} center {center:.6g} W {width:.6g} "
        f"index {int(index.min())}..{int(index.max())} max {far} limit {LIMIT} "
        f"over {int(far >= LIMIT)} legal {legal}/{distinct.size} merges {merges}"
    )


def _four(series) -> list[str]:
    lines = ["four rows, width from every value up to the cut"]
    hours = int((END - BEGIN) // 3_600_000)
    for key in (*FOUR, "deal_size"):
        recv, values = series.get(key, (np.empty(0), np.empty(0)))
        held = flips = overs = merges = 0
        cuts = 0
        for hour in range(1, hours + 1):
            end = BEGIN + hour * 3_600_000
            if end > END:
                break
            seen = values[recv < end]
            fit = values[(recv >= end - LOOK) & (recv < end)]
            cuts += 1
            row = _digit_cut(seen, fit)
            if row is None:
                flips += 1
                continue
            held += 1
            overs += int(row[0] >= LIMIT)
            merges += row[1]
        lines.append(f"{key} cuts {cuts} encoded {held} flat {flips} over_limit {overs} merge_cuts {merges} rows {values.size}")
    return lines


def _digit_cut(seen: np.ndarray, fit: np.ndarray):
    basis = _unique(seen)
    if basis.size < 2:
        return None
    gaps = np.diff(basis)
    positive = gaps[gaps > 0]
    if positive.size == 0:
        return None
    width = 256.0 * float(positive.min())
    fit_u = _unique(fit) if fit.size else basis
    center_from = fit_u if fit_u.size >= 2 else basis
    center = float(np.median(center_from))
    distinct = basis
    far = 0
    prev = None
    merged = 0
    for raw in distinct:
        parts = tuple(np.float32(value) for value in channels(float(raw), center, width))
        offset = float(raw) - center
        far = max(far, abs(int((offset + width / 2) // width)))
        if prev is not None and parts == prev:
            merged += 1
        prev = parts
        back = _back(float(raw), center, width)
        if not bool(_legal(np.array([float(raw)]), np.array([back]))[0]):
            return (far, merged + 1)
    return (far, merged)


def _numbers(series) -> list[str]:
    lines = ["installed one-number rule, last hour as fit, earlier rows as past, step-21 bar"]
    end = END
    for key, (recv, values) in sorted(series.items()):
        if key in CLOCKS or key in FOUR or key == "deal_size":
            continue
        fit = values[(recv >= end - LOOK) & (recv < end)]
        past = values[recv < end - LOOK]
        if fit.size == 0:
            lines.append(f"{key} no fit rows")
            continue
        params = parameters(fit, past if past.size else None)
        whole = _unique(values[recv < end])
        mapped = np.array([apply(float(x), params) for x in whole])
        merges = int(np.sum(np.diff(np.sort(mapped).astype(np.float32)) == 0))
        fit_u = _unique(fit)
        fit_mapped = np.array([apply(float(x), params) for x in fit_u])
        peak_fit = float(np.max(np.abs(fit_mapped))) if fit_mapped.size else 0.0
        peak_all = float(np.max(np.abs(mapped))) if mapped.size else 0.0
        flat = fit_u.size <= 1
        if flat:
            ok = not (mapped.size and np.all(np.abs(mapped - 1.0) < 1e-6))
        else:
            ok = merges == 0 and 0.5 <= peak_fit <= 4.0 and peak_all <= 10.0 * max(peak_fit, 1e-6)
        lines.append(
            f"{key} {params[0]} fit {fit.size} band {whole.size} merges {merges} "
            f"fit_peak {peak_fit:.4g} prefix_peak {peak_all:.4g} ok {int(ok)}"
        )
    return lines


def _depth(s3) -> list[str]:
    paths = _paths(s3, "depth")
    print(f"read depth clocks files {len(paths)}", flush=True)
    recv_parts = []
    ts_parts = []
    cts_parts = []
    for recv, cols in _pool(s3, paths, ["symbol_id", "recv_ms", "ts_ns", "cts_ns"], "depth"):
        if recv.size:
            recv_parts.append(recv)
            ts_parts.append(cols["ts_ns"])
            cts_parts.append(cols["cts_ns"])
    if not recv_parts:
        return ["depth clocks empty"]
    recv = np.concatenate(recv_parts)
    order = np.argsort(recv, kind="mergesort")
    recv = recv[order]
    series = {
        "depth_ts_ns": (recv, np.concatenate(ts_parts)[order]),
        "depth_cts_ns": (recv, np.concatenate(cts_parts)[order]),
    }
    keep = (recv >= BEGIN) & (recv < END)
    series = {key: (stamp[keep], values[keep]) for key, (stamp, values) in series.items()}
    lines = [f"depth symbol rows {int(keep.sum())} recv {int(recv[keep].min())}..{int(recv[keep].max())}"]
    lines.extend(_clocks(series, ("depth_ts_ns", "depth_cts_ns"), WIDTH))
    return lines


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

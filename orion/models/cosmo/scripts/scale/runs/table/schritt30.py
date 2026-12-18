"""Step 30: five channels on the 12h farm. The fifth digit is already in the gaze.

Same window as step 29. Depth prices come out of the same file as the depth clocks.
Nothing else is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.clock import MIDS, WIDTH, channels, restore
from orion.models.cosmo.hound.scale import _unique, apply, parameters
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _legal
from orion.models.cosmo.scripts.scale.runs.table.schritt29 import (
    BEGIN,
    END,
    FOUR,
    LOOK,
    _paths,
    _pool,
    _s3,
    _small,
)
from orion.orchestration.run import _env

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt30.txt"
LIMIT = 32 * 64**MIDS
CLOCKS = (
    "ticker_ts_ns",
    "funding_ts_ns",
    "deal_ts_ns",
    "deal_cts_ns",
    "fair_ts_ns",
    "index_ts_ns",
    "depth_ts_ns",
    "depth_cts_ns",
)
PRICE = ("depth_bid", "depth_ask", "depth_bid_size", "depth_ask_size", "depth_version")
DEPTH_COLUMNS = (
    "symbol_id",
    "recv_ms",
    "ts_ns",
    "cts_ns",
    "version",
    "side",
    "price",
    "qty",
    "order_count",
    "flag",
)


def main() -> None:
    _check()
    _env(Path("/workspace/starbit/.env"))
    s3 = _s3()
    lines = [
        "step 30 symbol 187 five channels",
        f"begin {BEGIN} end {END} hours {(END - BEGIN) / 3_600_000:.3f}",
        f"limit {LIMIT}",
    ]
    series = _small(s3, lines)
    lines.extend(_clocks(series, CLOCKS[:6]))
    lines.extend(_four(series))
    lines.extend(_numbers(series))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("small tables scored", flush=True)
    depth, extra = _depth(s3)
    lines.extend(extra)
    lines.extend(_clocks(depth, ("depth_ts_ns", "depth_cts_ns")))
    lines.extend(_prices(depth))
    lines.extend(_numbers(depth))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _check() -> None:
    center = 1.79758e18
    width = float(WIDTH)
    for index in (0, 1, -1, 41, 168897, -168897, LIMIT - 1, 1 - LIMIT):
        for raw in (center + index * width, center + index * width + 1_000_000.0):
            parts = channels(float(raw), center, width)
            back = restore(parts, center, width)
            if not bool(_legal(np.array([float(raw)]), np.array([back]))[0]):
                raise SystemExit(f"restore failed {raw} {back} {parts}")
            if max(abs(part) for part in parts) > 2:
                raise SystemExit(f"channel over 2 {raw} {parts}")
            got, _index = _digits(np.array([float(raw)]), center, width)
            if not np.allclose(got[0], parts):
                raise SystemExit(f"vector digits differ {raw} {got[0]} {parts}")


def _digits(raw: np.ndarray, center: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    offset = raw - center
    index = np.floor((offset + width / 2) / width).astype(np.int64)
    folded = offset - index * width
    hi = folded >= width / 2
    lo = folded < -width / 2
    index = index + hi.astype(np.int64) - lo.astype(np.int64)
    folded = np.where(hi, folded - width, folded)
    folded = np.where(lo, folded + width, folded)
    parts = [folded / (width / 4)]
    q = index.copy()
    for _ in range(MIDS):
        parts.append((np.remainder(q, 64) - 32) / 16.0)
        q = np.floor_divide(q, 64)
    parts.append(q / 16.0)
    return np.stack(parts, axis=1), index


def _restore_many(parts: np.ndarray, center: float, width: float) -> np.ndarray:
    index = np.rint(parts[:, -1] * 16.0).astype(np.int64) * 64 ** (parts.shape[1] - 2)
    for place in range(1, parts.shape[1] - 1):
        index = index + (np.rint(parts[:, place] * 16.0).astype(np.int64) + 32) * 64 ** (place - 1)
    return center + index * width + parts[:, 0] * (width / 4)


def _span(key: str, values: np.ndarray, center: float, width: float) -> str:
    distinct = _unique(values)
    chan, index = _digits(distinct, center, width)
    legal = int(_legal(distinct, _restore_many(chan, center, width)).sum())
    gaze = chan.astype(np.float32)
    merges = int(np.sum(np.all(np.diff(gaze, axis=0) == 0, axis=1))) if distinct.size > 1 else 0
    far = int(np.max(np.abs(index))) if index.size else 0
    peak = float(np.max(np.abs(chan))) if chan.size else 0.0
    return (
        f"{key} n {distinct.size} center {center:.6g} W {width:.6g} "
        f"index {int(index.min()) if index.size else 0}..{int(index.max()) if index.size else 0} "
        f"max {far} limit {LIMIT} over {int(far >= LIMIT)} peak {peak:.4g} "
        f"legal {legal}/{distinct.size} merges {merges}"
    )


def _clocks(series, names) -> list[str]:
    lines = []
    for key in names:
        recv, values = series.get(key, (np.empty(0), np.empty(0)))
        if values.size == 0:
            lines.append(f"clock {key} empty")
            continue
        end = int(recv.max())
        fit = values[recv >= end - LOOK]
        basis = _unique(fit) if fit.size else _unique(values)
        center = float(np.median(basis))
        lines.append("clock " + _span(key, values, center, WIDTH))
    return lines


def _four(series, keys: tuple[str, ...] | None = None, title: str | None = None) -> list[str]:
    lines = [title or "four rows, width from every value up to the cut, five channels"]
    hours = int((END - BEGIN) // 3_600_000)
    for key in (keys if keys is not None else (*FOUR, "deal_size")):
        recv, values = series.get(key, (np.empty(0), np.empty(0)))
        held = flats = overs = merges = 0
        cuts = 0
        for hour in range(1, hours + 1):
            end = BEGIN + hour * 3_600_000
            if end > END:
                break
            seen_m = recv < end
            seen = values[seen_m]
            fit = values[(recv >= end - LOOK) & (recv < end)]
            cuts += 1
            row = _digit_cut(seen, fit)
            if row is None:
                flats += 1
                continue
            held += 1
            overs += int(row[0] >= LIMIT or row[2] > 2)
            merges += row[1]
        lines.append(
            f"{key} cuts {cuts} encoded {held} flat {flats} over_limit {overs} merge_cuts {merges} rows {values.size}"
        )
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
    center = float(np.median(fit_u if fit_u.size >= 2 else basis))
    chan, index = _digits(basis, center, width)
    legal = int(_legal(basis, _restore_many(chan, center, width)).sum())
    gaze = chan.astype(np.float32)
    merged = int(np.sum(np.all(np.diff(gaze, axis=0) == 0, axis=1))) if basis.size > 1 else 0
    if legal != basis.size:
        merged += basis.size - legal
    far = int(np.max(np.abs(index))) if index.size else 0
    peak = float(np.max(np.abs(chan))) if chan.size else 0.0
    return far, merged, peak


def _prices(series) -> list[str]:
    lines = ["book, width 256 times the smallest positive gap of the last five minutes"]
    for key in PRICE:
        recv, values = series.get(key, (np.empty(0), np.empty(0)))
        if values.size == 0:
            lines.append(f"{key} empty")
            continue
        end = int(recv.max())
        fit = values[recv >= end - LOOK]
        basis = _unique(fit)
        if basis.size < 2:
            lines.append(f"{key} fit flat rows {values.size} fit {fit.size}")
            continue
        gaps = np.diff(basis)
        positive = gaps[gaps > 0]
        if positive.size == 0:
            lines.append(f"{key} fit flat rows {values.size}")
            continue
        width = 256.0 * float(positive.min())
        center = float(np.median(basis))
        lines.append(_span(key, values, center, width) + f" gap {float(positive.min()):.6g}")
    return lines


def _numbers(series, skip_extra: tuple[str, ...] = ()) -> list[str]:
    lines = ["installed one-number rule, last five minutes as fit, step-21 bar"]
    end = END
    skip = set(CLOCKS) | set(FOUR) | set(PRICE) | {"deal_size"} | set(skip_extra)
    for key, (recv, values) in sorted(series.items()):
        if key in skip:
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
        if fit_u.size <= 1:
            ok = not (mapped.size and np.all(np.abs(mapped - 1.0) < 1e-6))
        else:
            ok = merges == 0 and 0.5 <= peak_fit <= 4.0 and peak_all <= 10.0 * max(peak_fit, 1e-6)
        lines.append(
            f"{key} {params[0]} fit {fit.size} band {whole.size} merges {merges} "
            f"fit_peak {peak_fit:.4g} prefix_peak {peak_all:.4g} ok {int(ok)}"
        )
    return lines


def _depth(s3) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], list[str]]:
    paths = _paths(s3, "depth")
    print(f"read depth files {len(paths)}", flush=True)
    blocks: dict[str, list[np.ndarray]] = {name: [] for name in DEPTH_COLUMNS if name != "symbol_id"}
    for recv, cols in _pool(s3, paths, list(DEPTH_COLUMNS), "depth"):
        if recv.size == 0:
            continue
        blocks["recv_ms"].append(recv)
        for name, values in cols.items():
            blocks[name].append(values)
    if not blocks["recv_ms"]:
        return {}, ["depth empty"]
    recv = np.concatenate(blocks["recv_ms"])
    order = np.argsort(recv, kind="mergesort")
    recv = recv[order]
    packed = {name: np.concatenate(parts)[order] for name, parts in blocks.items() if name != "recv_ms"}
    keep = (recv >= BEGIN) & (recv < END)
    recv = recv[keep]
    packed = {name: values[keep] for name, values in packed.items()}
    finite = np.isfinite(packed["price"]) & np.isfinite(packed["qty"])
    side = packed["side"]
    bid = finite & (side == 0)
    ask = finite & (side == 1)
    other = int((~((side == 0) | (side == 1))).sum())
    def kept(mask: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        good = mask & np.isfinite(values)
        return recv[good], values[good]

    series = {
        "depth_ts_ns": kept(np.ones(recv.size, dtype=bool), packed["ts_ns"]),
        "depth_cts_ns": kept(np.ones(recv.size, dtype=bool), packed["cts_ns"]),
        "depth_version": kept(np.ones(recv.size, dtype=bool), packed["version"]),
        "depth_order_count": kept(np.ones(recv.size, dtype=bool), packed["order_count"]),
        "depth_flag": kept(np.ones(recv.size, dtype=bool), packed["flag"]),
        "depth_bid": kept(bid, packed["price"]),
        "depth_ask": kept(ask, packed["price"]),
        "depth_bid_size": kept(bid, packed["qty"]),
        "depth_ask_size": kept(ask, packed["qty"]),
    }
    lines = [
        f"depth rows {recv.size} bid {int(bid.sum())} ask {int(ask.sum())} other_side {other} "
        f"recv {int(recv.min())}..{int(recv.max())}"
    ]
    return series, lines


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

"""Map of swing extremes on clock folds, 250 ms through 30 s.

One bucket is ``recv_ms // width``, aligned on the epoch. Its close is the
last print in it. Empty time is not a bucket. A step is this close minus the
previous close. A zero step stays in the current run. A run is the maximal
stretch of one sign. It is confirmed when the next step has the other sign.
The open run at the end of the window is not a turn.

The center is the first print that reaches the high of an up run or the low
of a down run. The bucket close is not the center. The late half of nothing
is read. No fold is ranked.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from polaris.ingress.band import pieces
from polaris.ingress.pin import WAREHOUSE, _access, _open, _reach

SYMBOL = 187
PIECE_MS = 300_000
LEAD_MS = 200
ROOT = Path(__file__).resolve().parents[1] / "docs" / "maps"


def main() -> None:
    _env()
    if len(sys.argv) > 1 and sys.argv[1] == "--show":
        _show(int(sys.argv[2]), int(sys.argv[3]))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--extend":
        _extend(Path(sys.argv[2]) if len(sys.argv) > 2 else _latest())
        return
    start, end, reach = _window()
    deals = _deals(start, end)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / stamp
    out.mkdir(parents=True, exist_ok=True)
    _write_deals(out, deals)
    rows = []
    lines = [_header(start, end, reach, deals)]
    for width in _widths():
        found = _extrema(deals, width)
        rows.extend(found)
        lines.append(_line(width, found))
        print(f"fold {width} ms  turns {len(found)}", file=sys.stderr)
    _write_extrema(out, rows)
    path = out / "summary.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)


def _widths() -> tuple[int, ...]:
    fine = tuple(range(250, 1001, 50))
    coarse = tuple(range(2000, 75_001, 1000))
    return fine + coarse


def _latest() -> Path:
    return max(path for path in ROOT.iterdir() if (path / "deals.parquet").exists())


def _extend(out: Path) -> None:
    """Folds past 30 s from the deals already stored. The lake is not read again."""
    table = pq.read_table(out / "deals.parquet")
    deals = [
        (int(stamp), Decimal(price))
        for stamp, price in zip(table.column("recv_ms").to_pylist(), table.column("price").to_pylist())
    ]
    have = set(pq.read_table(out / "extrema.parquet", columns=["fold_ms"]).column("fold_ms").to_pylist())
    fresh = [width for width in _widths() if width not in have and width >= 31_000]
    rows: list[dict] = []
    lines: list[str] = []
    for width in fresh:
        found = _extrema(deals, width)
        rows.extend(found)
        lines.append(_line(width, found))
        print(f"fold {width} ms  turns {len(found)}", file=sys.stderr)
    if rows:
        old = pq.read_table(out / "extrema.parquet")
        extra = _extrema_table(rows)
        pq.write_table(pa.concat_tables([old, extra]), out / "extrema.parquet")
    summary = out / "summary.txt"
    summary.write_text(summary.read_text(encoding="utf-8") + "\n".join(lines) + "\n", encoding="utf-8")
    print(summary)


def _window() -> tuple[int, int, tuple[int, int]]:
    """Longest deal-file span on the snapshot.

    The file bounds leave an 8.46 h hole after 2026-12-04 23:47:46 and a 91 s
    hole at 19:11. The last 12 h of the reach crosses the long hole. The map
    uses the covered span instead. Sub-second seams between files stay in.
    """
    table = _open("deal", WAREHOUSE.rstrip("/"), _access())
    snap = table.current_snapshot()
    low, high = _reach("deal", table, snap, table.schema().find_field("recv_ms"))
    reach = (int(low), int(high) + 1)
    start = int(datetime(2026, 12, 4, 9, 15, 24, tzinfo=timezone.utc).timestamp() * 1000)
    end = int(datetime(2026, 12, 4, 19, 11, 55, tzinfo=timezone.utc).timestamp() * 1000)
    return start, end, reach


def _deals(start: int, end: int) -> list[tuple[int, Decimal]]:
    deals: list[tuple[int, Decimal]] = []
    for piece in pieces("deal", (start, end), PIECE_MS, ["symbol_id", "recv_ms", "price"]):
        try:
            for batch in piece.batches():
                got = batch.to_pydict()
                for index, symbol in enumerate(got["symbol_id"]):
                    if symbol != SYMBOL:
                        continue
                    deals.append((int(got["recv_ms"][index]), got["price"][index]))
        finally:
            piece.close()
        print(f"deal piece {_clock(piece.start)}", file=sys.stderr)
    deals.sort()
    return deals


def _extrema(deals: list[tuple[int, Decimal]], width: int) -> list[dict]:
    buckets = _buckets(deals, width)
    if len(buckets) < 2:
        return []
    found: list[dict] = []
    direction = 0
    run_start = 0
    for index in range(1, len(buckets)):
        delta = buckets[index][3] - buckets[index - 1][3]
        if delta == 0:
            continue
        sign = 1 if delta > 0 else -1
        if direction == 0:
            direction = sign
            run_start = index - 1
            continue
        if sign == direction:
            continue
        found.append(_center(deals, buckets, run_start, index - 1, direction, width))
        direction = sign
        run_start = index - 1
    return found


def _buckets(deals: list[tuple[int, Decimal]], width: int) -> list[tuple[int, int, int, Decimal]]:
    """``(bucket, first deal, end deal, close)``. End is exclusive."""
    buckets = []
    index = 0
    count = len(deals)
    while index < count:
        bucket = deals[index][0] // width
        end = index + 1
        while end < count and deals[end][0] // width == bucket:
            end += 1
        buckets.append((bucket, index, end, deals[end - 1][1]))
        index = end
    return buckets


def _center(deals, buckets, start: int, end: int, direction: int, width: int) -> dict:
    first = buckets[start][1]
    last = buckets[end][2]
    stamp, price = deals[first]
    extreme_at = stamp
    extreme = price
    for index in range(first + 1, last):
        nxt_at, nxt = deals[index]
        if direction == 1 and nxt > extreme:
            extreme_at, extreme = nxt_at, nxt
        elif direction == -1 and nxt < extreme:
            extreme_at, extreme = nxt_at, nxt
    start_price = deals[first][1]
    run_bps = float(abs(extreme - start_price) / start_price * Decimal(10_000)) if start_price > 0 else 0.0
    return {
        "fold_ms": width,
        "extreme_ms": extreme_at,
        "price": str(extreme),
        "side": "high" if direction == 1 else "low",
        "run_start_ms": deals[first][0],
        "run_end_ms": deals[last - 1][0],
        "run_bps": run_bps,
        "deals": last - first,
    }


def _header(start: int, end: int, reach: tuple[int, int], deals: list[tuple[int, Decimal]]) -> str:
    gaps = [b[0] - a[0] for a, b in zip(deals, deals[1:]) if b[0] > a[0]]
    over_200 = sum(1 for gap in gaps if gap >= LEAD_MS)
    over_1s = sum(1 for gap in gaps if gap >= 1000)
    widest = max(gaps) if gaps else 0
    return "\n".join(
        [
            "map: clock folds, confirmed runs only, center is the first extreme print",
            f"symbol: BTC_USDT {SYMBOL}",
            f"window_utc: {_clock(start)} .. {_clock(end)}",
            f"reach_utc: {_clock(reach[0])} .. {_clock(reach[1])}",
            f"deals: {len(deals)}",
            f"print_gap_max_ms: {widest}",
            f"print_gaps_ge_200ms: {over_200}",
            f"print_gaps_ge_1s: {over_1s}",
            "fold_ms turns run_ms_p50 run_bps_p50 approach_ms_p50 approach_ge_200ms",
        ]
    )


def _line(width: int, found: list[dict]) -> str:
    run_ms = [row["run_end_ms"] - row["run_start_ms"] for row in found]
    approach = [row["extreme_ms"] - row["run_start_ms"] for row in found]
    bps = [row["run_bps"] for row in found]
    long = sum(1 for value in approach if value >= LEAD_MS)
    share = (long / len(found)) if found else 0.0
    return (
        f"{width} {len(found)} {_median(run_ms)} {_median(bps)} {_median(approach)} {share:.4f}"
    )


def _median(values: list[float]) -> str:
    if not values:
        return "none"
    ordered = sorted(values)
    return f"{ordered[len(ordered) // 2]:.6g}"


def _write_deals(out: Path, deals: list[tuple[int, Decimal]]) -> None:
    table = pa.table(
        {
            "recv_ms": pa.array([stamp for stamp, _price in deals], pa.int64()),
            "price": pa.array([str(price) for _stamp, price in deals], pa.string()),
        }
    )
    pq.write_table(table, out / "deals.parquet")


def _extrema_table(rows: list[dict]) -> pa.Table:
    return pa.table(
        {
            "fold_ms": pa.array([row["fold_ms"] for row in rows], pa.int32()),
            "extreme_ms": pa.array([row["extreme_ms"] for row in rows], pa.int64()),
            "price": pa.array([row["price"] for row in rows], pa.string()),
            "side": pa.array([row["side"] for row in rows], pa.string()),
            "run_start_ms": pa.array([row["run_start_ms"] for row in rows], pa.int64()),
            "run_end_ms": pa.array([row["run_end_ms"] for row in rows], pa.int64()),
            "run_bps": pa.array([row["run_bps"] for row in rows], pa.float64()),
            "deals": pa.array([row["deals"] for row in rows], pa.int32()),
        }
    )


def _write_extrema(out: Path, rows: list[dict]) -> None:
    pq.write_table(_extrema_table(rows), out / "extrema.parquet")


def _show(width: int, extreme_ms: int) -> None:
    out = max(path for path in ROOT.iterdir() if path.is_dir())
    table = pq.read_table(out / "extrema.parquet").to_pylist()
    near = [row for row in table if row["fold_ms"] == width]
    if not near:
        raise SystemExit(f"no turns at fold {width}")
    row = min(near, key=lambda item: abs(item["extreme_ms"] - extreme_ms))
    deals = pq.read_table(
        out / "deals.parquet",
        filters=[
            ("recv_ms", ">=", row["run_start_ms"]),
            ("recv_ms", "<=", row["run_end_ms"]),
        ],
    ).to_pylist()
    print(
        f"fold {width} {row['side']} extreme {_clock(row['extreme_ms'])} price {row['price']} "
        f"run {_clock(row['run_start_ms'])} .. {_clock(row['run_end_ms'])} bps {row['run_bps']:.6g} deals {row['deals']}"
    )
    for deal in deals:
        mark = "  <" if deal["recv_ms"] == row["extreme_ms"] else ""
        print(f"{deal['recv_ms']} {_clock(deal['recv_ms'])} {deal['price']}{mark}")


def _clock(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _env() -> None:
    import os

    for line in Path("/workspace/starbit/.env").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


if __name__ == "__main__":
    main()

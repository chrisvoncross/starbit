"""A clock stamp as five numbers. One float32 cannot keep a millisecond across hours.

The width is 0.256 s. The fraction within that window is the first number, in [-2, 2).
The window index is split in base 64 into four more numbers, each at most 2 in magnitude.
Five channels cover about 25 days either side of the fit median.
"""

from __future__ import annotations

WIDTH = 2**8 * 1_000_000
MIDS = 3
PARTS = ("fine", "mid0", "mid1", "mid2", "top")
SERIES = (
    "depth_ts_ns",
    "depth_cts_ns",
    "deal_ts_ns",
    "deal_cts_ns",
    "ticker_ts_ns",
    "fair_ts_ns",
    "index_ts_ns",
    "funding_ts_ns",
)
_BASE = 64
_HALF = 32


def token(series: str, part: str) -> str:
    return f"{series}_{part}"


# Prices and counts whose one-step gap is smaller than a float can carry across the band.
# The width is 256 times the smallest positive gap in the fit, so one such step is 0.015625.
PRICE = ("depth_bid", "depth_ask", "depth_bid_size", "depth_ask_size", "depth_version")

# One number fails here. The last five minutes set a loudness the earlier prints do not share.
# The width is 256 times the smallest positive gap of every distinct value already printed.
WIDE = (
    "deal_trade_id",
    "ticker_volume24",
    "ticker_amount24",
    "index",
    "ticker_index_price",
    "ticker_max_bid_price",
    "ticker_min_ask_price",
    "ticker_hold_vol",
    "funding",
    "ticker_funding_rate",
    "ticker_high_24",
    "deal_size",
)


def channels(raw: float, center: float, width: float = WIDTH) -> tuple[float, ...]:
    offset = float(raw) - float(center)
    index = int((offset + width / 2) // width)
    folded = offset - index * width
    if folded >= width / 2:
        index += 1
        folded -= width
    elif folded < -width / 2:
        index -= 1
        folded += width
    fine = folded / (width / 4)
    q = index
    mids = []
    for _ in range(MIDS):
        mids.append((q % _BASE - _HALF) / 16.0)
        q = q // _BASE
    return (fine, *mids, q / 16.0)


def restore(parts: tuple[float, ...] | list[float], center: float, width: float = WIDTH) -> float:
    """The raw value from ``channels``. The fine fraction uses this width."""
    fine = float(parts[0])
    mids = parts[1:-1]
    top = float(parts[-1])
    index = int(round(top * 16.0)) * _BASE ** len(mids)
    for place, mid in enumerate(mids):
        index += (int(round(float(mid) * 16.0)) + _HALF) * _BASE**place
    return float(center) + index * float(width) + fine * (float(width) / 4.0)

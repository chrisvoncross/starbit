"""Optimum marks and 15-second candles from a mid path. No network."""

from providers.strom_provider import candles_of, marks_of, pack
from orion.models.cosmo.turn import find_points


def _path():
    # Rise to 1.10, hold down 200 ms, fall to 1.00, hold up 200 ms.
    return [
        (0, 1.00),
        (50, 1.05),
        (100, 1.10),
        (300, 1.10),
        (320, 1.04),
        (400, 1.00),
        (600, 1.00),
        (620, 1.06),
        (820, 1.06),
    ]


def test_optimum_sits_on_the_extreme_with_stop_beyond():
    path = _path()
    turns = find_points(path, 187, 200, 0.01)
    marks = marks_of(path, turns, 0.01)
    assert marks
    high = next(mark for mark in marks if mark["high"])
    assert high["entry"] == high["price"] == 1.10
    assert high["stop"] > high["entry"]
    assert high["named_at"] <= high["at"] - 200
    low = next(mark for mark in marks if not mark["high"])
    assert low["entry"] == low["price"] == 1.00
    assert low["stop"] < low["entry"]
    assert high["exit"] == low["entry"]


def test_candles_keep_the_mid_extremes():
    candles = candles_of(_path(), 200)
    assert candles[0]["time"] == 0
    assert candles[0]["high"] == 1.10
    packed = pack(187, 0, 1000, _path())
    assert packed["path"][2]["t"] == 100
    assert packed["marks"]

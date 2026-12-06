"""The grid on the printed part: carried prices, whole ticks, nothing after the decision."""

from __future__ import annotations

import numpy as np
import pytest

from polaris import prefix
from polaris.tests import build
from polaris.tests.conftest import CHANNELS, GRID_MS, same

RECV = [1000, 1040, 1100, 1260, 1900, 1900, 2075]
PRICES = ["10.0", "10.3", "10.2", "10.2", "10.6", "10.1", "10.4"]


def hand() -> prefix.Tape:
    return prefix.tape(RECV, PRICES)


def cut(decision_ms: int, **change) -> prefix.Prefix:
    fields = {"fold_ms": 250, "side": "high", "left_ms": 1040, "left_tick": 103, "decision_ms": decision_ms}
    fields.update(change)
    return prefix.cut(hand(), 50, [100, 250], **fields)


def test_prices_become_whole_ticks_at_the_finest_scale_they_use():
    band = hand()
    assert band.scale == 1
    assert band.ticks.tolist() == [100, 103, 102, 102, 106, 101, 104]
    assert prefix.tape([1, 2], ["50766.400000000000", "50766.450000000000"]).ticks.tolist() == [5076640, 5076645]
    assert prefix.tape([1], ["7"]).ticks.tolist() == [7]


def test_equal_changes_are_exact_ties():
    band = prefix.tape([0, 50, 100, 150], ["50766.3", "50766.4", "50800.4", "50800.5"])
    fine = prefix.channels(band, 50, [100]).values[:, 0]
    assert fine[1] == fine[3] == 1.0


def test_a_tape_out_of_order_or_with_a_bad_price_is_refused():
    with pytest.raises(prefix.PrefixError, match="ordered"):
        prefix.tape([2, 1], ["1", "1"])
    with pytest.raises(prefix.PrefixError, match="decimal"):
        prefix.tape([1], ["abc"])
    with pytest.raises(prefix.PrefixError, match="zero or negative"):
        prefix.tape([1], ["0"])
    with pytest.raises(prefix.PrefixError, match="whole tick"):
        hand().tick(["10.25"])


def test_the_grid_runs_from_the_first_point_at_or_after_the_left_extreme_to_the_decision():
    assert cut(1300).steps.tolist() == [1050, 1100, 1150, 1200, 1250, 1300]
    assert cut(1300, left_ms=1100, left_tick=102).steps.tolist() == [1100, 1150, 1200, 1250, 1300]


def test_a_grid_point_holds_the_last_print_at_or_before_it():
    assert cut(1300).price.tolist() == [103, 102, 102, 102, 102, 102]
    assert cut(1900).price[-1] == 101


def test_a_quiet_step_carries_the_price_and_its_change_is_zero():
    fine = cut(1300).series[:, 0]
    assert fine.tolist() == [3, -1, 0, 0, 0, 0]


def test_a_channel_is_the_change_over_its_own_width_ending_at_the_point():
    piece = cut(1300)
    assert piece.names == ("fine", "100", "250")
    assert piece.series[:, 1].tolist()[-2:] == [0, 0]
    assert piece.series[:, 1].tolist()[1] == 2
    assert piece.series[:, 2].tolist()[-1] == -1


def test_a_channel_without_a_print_at_or_before_the_start_of_its_width_is_missing():
    piece = cut(1300)
    assert np.isnan(piece.series[0, 1]) and np.isnan(piece.series[0, 2])
    assert np.isnan(piece.series[:4, 2]).all() and np.isfinite(piece.series[4:, 2]).all()


def test_a_longer_span_has_more_steps_and_none_is_stretched():
    short, long = cut(1300), cut(2050)
    assert long.steps.size == 21 and short.steps.size == 6
    assert np.all(np.diff(long.steps) == 50)
    assert same(long.series[:6], short.series)


def test_the_prefix_holds_the_prints_from_the_extreme_through_the_decision():
    piece = cut(1900)
    assert piece.recv.tolist() == [1040, 1100, 1260, 1900, 1900]
    assert piece.ticks.tolist() == [103, 102, 102, 106, 101]
    assert cut(1250).recv.tolist() == [1040, 1100]


def test_prints_after_the_decision_change_nothing():
    before = cut(1300)
    later = prefix.tape(RECV[:4] + [1301, 1302, 5000], PRICES[:4] + ["99.9", "0.1", "55.5"])
    after = prefix.cut(later, 50, [100, 250], fold_ms=250, side="high", left_ms=1040, left_tick=103, decision_ms=1300)
    assert same(before.series, after.series) and same(before.price, after.price)
    assert before.ticks.tolist() == after.ticks.tolist()


def test_the_decision_is_on_the_grid_and_not_before_the_extreme():
    with pytest.raises(prefix.PrefixError, match="grid"):
        cut(1310)
    with pytest.raises(prefix.PrefixError, match="before"):
        cut(1000)
    with pytest.raises(prefix.PrefixError, match="not a print"):
        cut(1300, left_tick=999)


def test_the_extreme_is_the_first_print_at_its_time_with_its_price():
    band = hand()
    assert prefix.extreme(band, np.array([1900]), np.array([101])).tolist() == [5]
    assert prefix.extreme(band, np.array([1900]), np.array([106])).tolist() == [4]


def test_the_channel_grid_of_the_whole_tape_is_the_prefix_of_every_decision(world):
    grid = world.tool.grid
    assert grid.names == ("fine", "250", "500", "1000", "2000")
    for at in np.random.default_rng(3).choice(len(world.rows), 40, replace=False):
        piece = world.cut(int(at))
        lo, hi = int(grid.row(piece.steps[0])), int(grid.row(piece.steps[-1]))
        assert same(grid.values[lo : hi + 1], piece.series)


def test_order_codes_rank_like_the_values(world):
    grid = world.tool.grid
    for column in range(len(grid.names)):
        begin = int(grid.start[column])
        assert np.all(grid.codes[:begin, column] == -1)
        values, codes = grid.values[begin:, column], grid.codes[begin:, column]
        order = np.argsort(values, kind="stable")
        assert np.all(np.diff(codes[order]) >= 0)
        assert np.array_equal(np.diff(values[order]) == 0, np.diff(codes[order]) == 0)


def test_a_row_begins_at_the_earliest_print_it_reads():
    band = hand()
    left = np.array([1260])
    assert prefix.reach(band, 50, 250, left, np.array([1100])).tolist() == [1010]
    assert prefix.reach(band, 50, 100, left, np.array([1100])).tolist() == [1100]
    assert prefix.reach(band, 50, 100, left, np.array([1250])).tolist() == [1100]
    assert prefix.reach(band, 50, 2000, left, np.array([1100])).tolist() == [-740]


def test_the_clock_holds_the_multiples_inside_the_range():
    assert prefix.clock(1000, 2000, 500).tolist() == [1000, 1500]
    assert prefix.clock(1001, 2001, 500).tolist() == [1500, 2000]
    with pytest.raises(prefix.PrefixError):
        prefix.clock(2000, 2000, 500)
    with pytest.raises(prefix.PrefixError):
        prefix.clock(0, 10, 0)


def test_the_hand_map_is_read_back_as_written(world):
    assert np.array_equal(world.band.recv, world.recv)
    assert np.array_equal(world.band.ticks, world.ticks)
    assert world.tool.grid.grid_ms == GRID_MS
    assert world.tool.grid.widths == (GRID_MS, *CHANNELS)
    assert build.price(507664) == "50766.400000000000"

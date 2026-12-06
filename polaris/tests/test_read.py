"""The embargo on the whole piece of a row, and one count of the frozen rule."""

from __future__ import annotations

import numpy as np
import pytest

from polaris import read, select


def test_the_edge_is_the_latest_confirmation_among_the_discover_rows():
    assert read.edge(np.array([5000, 9000, 7000])) == 9000
    with pytest.raises(read.ReadError, match="no discover row"):
        read.edge(np.array([]))


def test_a_read_row_stays_only_if_its_piece_begins_after_the_edge_plus_the_embargo():
    lo = np.array([8000, 9000, 9001, 9500, 9501, 12000])
    assert read.keep(lo, 9000, 0).tolist() == [False, False, True, True, True, True]
    assert read.keep(lo, 9000, 500).tolist() == [False, False, False, False, True, True]
    with pytest.raises(read.ReadError, match="embargo_ms"):
        read.keep(lo, 9000, -1)


def test_a_fixed_distance_of_the_horizon_does_not_separate_the_ranges():
    horizon_ms = 1200
    discover_end, hi_of_last_discover_row = 10_000, 10_000 + 40_000
    lo_of_read_row = discover_end + horizon_ms + 1
    assert lo_of_read_row > discover_end + horizon_ms
    assert not read.keep(np.array([lo_of_read_row]), hi_of_last_discover_row, 0)[0]


def test_the_count_uses_the_frozen_threshold_and_takes_no_quantile():
    rule = select.Rule("x", ">", 0.9, 10.0)
    values = np.array([11.0, 12.0, 13.0, 9.0, 14.0, 15.0])
    positive = np.array([True, False, True, True, False, True])
    turn = np.array([1, 1, 2, 3, 4, 5])
    got = read.count(rule, values, positive, turn, 2)
    assert (got.score.fires, got.score.hits, got.score.turns, got.score.hit_turns) == (5, 3, 4, 3)
    assert got.score.precision == pytest.approx(3 / 5) and got.result is True
    assert got.rule.threshold == 10.0


def test_the_base_rate_is_over_the_read_rows_where_the_column_has_a_value():
    rule = select.Rule("x", "<=", 0.1, 0.0)
    values = np.array([np.nan, np.nan, 1.0, -1.0, 2.0, -2.0])
    positive = np.array([True, True, True, False, False, False])
    got = read.count(rule, values, positive, np.arange(6), 1)
    assert got.base_rate == pytest.approx(1 / 4)
    assert (got.rows, got.valued) == (6, 4)
    assert got.score.fires == 2 and got.score.hits == 0


def test_under_min_hits_the_count_is_not_a_result():
    rule = select.Rule("x", ">", 0.5, 0.0)
    got = read.count(rule, np.array([1.0, 2.0, 3.0]), np.array([True, True, False]), np.array([1, 1, 2]), 2)
    assert (got.score.hit_turns, got.score.turns) == (1, 2)
    assert got.result is False
    assert got.score.ratio == pytest.approx(2 / 3) and got.score.precision == 0.0


def test_no_read_row_is_a_count_of_nothing():
    got = read.count(select.Rule("x", ">", 0.5, 0.0), np.array([]), np.array([], dtype=bool), np.array([]), 1)
    assert got.rows == 0 and got.result is False and np.isnan(got.base_rate)

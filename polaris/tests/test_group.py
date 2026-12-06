"""Precision counts rows. A fire outside the horizon is a miss."""

from __future__ import annotations

import numpy as np
import pytest

from polaris.group import GroupError, score, split


def test_precision_is_hit_turns_over_fired_turns():
    turn = np.array([1, 1, 1, 2, 2, 3, 4])
    fire = np.array([1, 1, 0, 1, 0, 1, 0], dtype=bool)
    positive = np.array([0, 1, 1, 0, 1, 0, 1], dtype=bool)
    got = score(fire, positive, turn, 1)
    assert (got.fires, got.hits, got.turns, got.hit_turns, got.misses) == (4, 1, 3, 1, 2)
    assert got.precision == pytest.approx(1 / 4)


def test_rows_of_one_extreme_count_once():
    turn = np.array([7] * 50 + [8])
    fire = np.ones(51, dtype=bool)
    positive = np.array([True] * 50 + [False])
    got = score(fire, positive, turn, 1)
    assert (got.fires, got.hits) == (51, 50)
    assert (got.turns, got.hit_turns) == (2, 1)
    assert got.precision == pytest.approx(50 / 51)


def test_a_turn_is_hit_when_one_fired_row_of_it_is_positive():
    turn = np.array([1, 1, 1])
    fire = np.array([True, True, False])
    assert score(fire, np.array([False, True, False]), turn, 1).hit_turns == 1
    assert score(fire, np.array([False, False, True]), turn, 1).hit_turns == 0


def test_under_min_hits_the_precision_is_zero_and_min_hits_counts_turns():
    turn = np.array([1, 1, 1, 1, 2])
    fire = np.ones(5, dtype=bool)
    positive = np.array([True, True, True, True, False])
    got = score(fire, positive, turn, 2)
    assert got.hits == 4 and got.hit_turns == 1
    assert got.ratio == pytest.approx(4 / 5)
    assert got.precision == 0.0 and got.reached is False
    assert score(fire, positive, turn, 1).precision == pytest.approx(4 / 5)


def test_a_rule_that_never_fires_has_precision_zero():
    got = score(np.zeros(3, dtype=bool), np.ones(3, dtype=bool), np.arange(3), 1)
    assert (got.fires, got.turns, got.precision) == (0, 0, 0.0)


def test_min_hits_is_a_count_of_one_or_more():
    for bad in (0, -1, 1.5, True):
        with pytest.raises(GroupError):
            score(np.ones(1, dtype=bool), np.ones(1, dtype=bool), np.zeros(1), bad)


def test_the_ranges_are_half_open_and_the_rest_is_in_neither():
    decision = np.array([999, 1000, 1999, 2000, 2500, 2999, 3000, 3500])
    discover, read = split(decision, (1000, 2000), (2500, 3000))
    assert discover.tolist() == [False, True, True, False, False, False, False, False]
    assert read.tolist() == [False, False, False, False, True, True, False, False]
    assert not (discover & read).any()
    assert (~discover & ~read).sum() == 4


def test_overlapping_ranges_are_refused():
    with pytest.raises(GroupError, match="after discover"):
        split(np.array([1]), (1000, 2000), (1999, 3000))


def test_read_before_discover_is_refused():
    with pytest.raises(GroupError, match="after discover"):
        split(np.array([1]), (2000, 3000), (1000, 2000))


def test_an_empty_range_is_refused():
    with pytest.raises(GroupError, match="discover"):
        split(np.array([1]), (2000, 2000), (2000, 3000))

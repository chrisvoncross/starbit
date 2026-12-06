"""The reversal is confirmed by the hold, and a decision does not read the future."""

from __future__ import annotations

import numpy as np
import pytest

from polaris.mark.reversal import ReversalError, reversals
from polaris.mark.run import _approach, _channels, _lead, _step_shrink
from polaris.mark.spectrum import asof_delta, sums_between
from polaris.prefix.grid import tape


def test_a_counter_move_shorter_than_the_hold_is_not_a_reversal():
    recv = np.array([0, 100, 150, 300])
    ticks = np.array([100, 110, 105, 112])
    ms, _price, _side = reversals(recv, ticks, 200)
    assert ms.size == 0


def test_a_hold_of_200ms_confirms_the_extreme_and_a_longer_one_stays():
    recv = np.array([0, 100, 150, 360, 400, 450, 700])
    ticks = np.array([100, 110, 105, 104, 90, 95, 96])
    ms, price, side = reversals(recv, ticks, 200)
    assert ms.tolist() == [100, 400]
    assert price.tolist() == [110, 90]
    assert side.tolist() == [1, -1]


def test_a_new_extreme_before_the_hold_replaces_the_candidate():
    recv = np.array([0, 100, 150, 200, 450, 700])
    ticks = np.array([100, 110, 105, 112, 100, 101])
    ms, price, side = reversals(recv, ticks, 200)
    assert ms.tolist() == [200]
    assert price.tolist() == [112]
    assert side.tolist() == [1]


def test_the_hold_must_be_a_duration():
    with pytest.raises(ReversalError):
        reversals(np.array([0, 1]), np.array([1, 2]), 0)


def test_a_decision_uses_prints_at_or_before_it():
    band = tape([0, 100, 1000, 5000], ["10", "11", "12", "100"])
    values = _channels(band, np.array([1000]), (1000, 1000))
    assert values[0, 0] == 1
    assert values[0, 1] == 2


def test_a_depth_row_after_the_print_is_not_in_the_sum_and_the_delta_ignores_it():
    deal = np.array([100, 300])
    event = np.array([50, 100, 250, 400])
    assert sums_between(deal, event, np.array([1, 10, 100, 1000]), np.array([1, 1, 1, 1], dtype=bool)).tolist() == [11, 100]
    assert asof_delta(np.array([100]), event, np.array([5.0, 9.0, 40.0, 80.0])).tolist() == [4.0]
    assert asof_delta(np.array([300]), event, np.array([5.0, 9.0, 40.0, 80.0])).tolist() == [31.0]


def test_only_the_near_half_of_the_path_counts_and_the_last_200ms_do_not():
    _lead_ms, _turn, positive = _approach(np.array([100, 600, 900]), np.array([0, 1000]), 200)
    assert positive.tolist() == [False, True, False]


def test_a_lead_under_200ms_is_not_a_hit_and_the_next_extreme_is_the_target():
    lead, turn = _lead(np.array([0, 100, 900]), np.array([150, 2000]), 200)
    assert lead.tolist() == [150, 50, 1100]
    assert turn.tolist() == [0, 0, 1]
    assert (lead >= 200).tolist() == [False, False, True]


def test_a_shorter_step_than_the_legs_own_median_fires_and_the_step_into_the_leg_does_not():
    price = np.array([0, 10, 20, 30, 100, 106, 111, 115, 118], dtype=np.float64)
    start = np.array([0, 0, 0, 0, 4, 4, 4, 4, 4])
    fire = _step_shrink(price, start, 3)
    assert fire.tolist() == [False, False, False, False, False, False, False, False, True]
    flat = _step_shrink(np.array([0, 1, 2, 3, 4], dtype=np.float64), np.zeros(5, dtype=np.int64), 3)
    assert not flat.any()

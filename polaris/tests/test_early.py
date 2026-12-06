"""Early is the lead and nothing fitted."""

from __future__ import annotations

import numpy as np
import pytest

from polaris.early import EarlyError, early


def test_early_means_the_extreme_is_at_least_the_lead_ahead():
    assert bool(early(200, 200)) is True
    assert bool(early(199, 200)) is False
    assert bool(early(-50, 0)) is False


def test_the_gate_marks_rows_and_removes_none():
    remain = np.array([900, 200, 199, 0, -300])
    got = early(remain, 200)
    assert got.shape == remain.shape
    assert got.tolist() == [True, True, False, False, False]


def test_the_lead_is_a_whole_number_of_milliseconds_zero_or_more():
    for bad in (-1, 0.2, True, "200"):
        with pytest.raises(EarlyError):
            early(100, bad)

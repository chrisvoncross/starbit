"""An order states everything before it runs, or it does not run."""

from __future__ import annotations

import hashlib

import pytest

from polaris import family
from polaris.order import FIELDS, OrderError, check, load
from polaris.tests import build


def body(**change) -> dict:
    fields = {
        "family": "first",
        "map": "hand",
        "target_folds": [250],
        "channel_folds": [250, 500, 1000, 2000],
        "grid_ms": 50,
        "decide_ms": 500,
        "lead_ms": 200,
        "horizon_ms": 700,
        "min_hits": 5,
        "min_points": 3,
        "quantiles": [0.25, 0.5, 0.75],
        "discover": [1000, 2000],
        "read": [2000, 3000],
        "embargo_ms": 0,
        "columns": 40,
        "candidates": 240,
    }
    fields.update(change)
    return fields


def test_a_complete_order_loads_and_carries_the_digest_of_its_file(tmp_path):
    path = tmp_path / "order.toml"
    path.write_text(build.order_text(**body()), encoding="utf-8")
    order = load(path)
    assert order.digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert order.target_folds == (250,)
    assert order.quantiles == (0.25, 0.5, 0.75)
    assert (order.columns, order.candidates) == (40, 240)


@pytest.mark.parametrize("name", FIELDS)
def test_an_order_that_leaves_one_field_open_does_not_run(name):
    fields = body()
    del fields[name]
    with pytest.raises(OrderError, match=name):
        check(fields)


def test_a_field_the_pass_does_not_know_is_refused():
    with pytest.raises(OrderError, match="min_hit"):
        check(body(min_hit=3))


def test_one_target_and_four_channels_are_forty_columns():
    assert family.count(1, 4) == 40
    assert len(family.names([250], [250, 500, 1000, 2000])) == 40


def test_the_stated_counts_must_be_the_counts_of_the_lists():
    with pytest.raises(OrderError, match="columns"):
        check(body(columns=41))
    with pytest.raises(OrderError, match="candidates"):
        check(body(candidates=241))
    with pytest.raises(OrderError, match="columns"):
        check(body(columns=40.0))


def test_all_ninety_folds_are_a_legal_order():
    folds = list(range(250, 1001, 50)) + list(range(2000, 75001, 1000))
    assert len(folds) == 90
    order = check(body(target_folds=folds, channel_folds=folds, columns=12826, candidates=12826 * 3 * 2))
    assert order.columns == 5 * 90 + 12285 + 91
    assert order.candidates == 76956


def test_a_shorter_channel_list_is_a_smaller_order_not_a_requirement():
    small = check(body(channel_folds=[1000], columns=5 + 3 + 2, candidates=60))
    assert small.columns == 10


def test_decide_ms_must_be_a_multiple_of_grid_ms():
    with pytest.raises(OrderError, match="multiple"):
        check(body(decide_ms=520))


def test_the_horizon_must_outlast_the_lead():
    with pytest.raises(OrderError, match="horizon_ms"):
        check(body(horizon_ms=200))
    with pytest.raises(OrderError, match="lead_ms"):
        check(body(lead_ms=-1))


def test_read_lies_after_discover_and_does_not_overlap_it():
    with pytest.raises(OrderError, match="read"):
        check(body(read=[1999, 3000]))
    with pytest.raises(OrderError, match="read"):
        check(body(discover=[2000, 3000], read=[1000, 2000]))
    with pytest.raises(OrderError, match="discover"):
        check(body(discover=[2000, 2000]))
    assert check(body(read=[2500, 3000])).read == (2500, 3000)


def test_min_points_is_at_least_three_and_min_hits_at_least_one():
    with pytest.raises(OrderError, match="min_points"):
        check(body(min_points=2))
    with pytest.raises(OrderError, match="min_hits"):
        check(body(min_hits=0))


def test_quantiles_are_a_fixed_ascending_tuple_inside_zero_and_one():
    for bad in ([], [0.5, 0.25], [0.5, 0.5], [0.5, 1.5], "0.5"):
        with pytest.raises(OrderError, match="quantiles"):
            check(body(quantiles=bad))


def test_the_embargo_is_not_negative():
    with pytest.raises(OrderError, match="embargo_ms"):
        check(body(embargo_ms=-1))


def test_only_the_first_family_is_computed():
    with pytest.raises(OrderError, match="family"):
        check(body(family="lag"))


def test_a_fold_is_named_once():
    with pytest.raises(OrderError, match="twice"):
        check(body(channel_folds=[250, 250, 500, 1000]))
    with pytest.raises(OrderError, match="target_folds"):
        check(body(target_folds=[]))

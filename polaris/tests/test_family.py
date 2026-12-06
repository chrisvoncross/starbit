"""The columns: fixed names, run direction, scipy's statistic, and missing instead of invented."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from polaris import family, prefix
from polaris.tests.conftest import CHANNELS, TARGETS, same


def piece(recv, prices, *, side, left_ms, left_tick, decision_ms, folds=(100, 250)) -> prefix.Prefix:
    return prefix.cut(
        prefix.tape(recv, prices), 50, folds, fold_ms=250, side=side, left_ms=left_ms, left_tick=left_tick, decision_ms=decision_ms
    )


def test_the_names_are_fixed_and_a_pair_has_one_name():
    names = family.names([250], [1000, 250, 2000, 500])
    assert len(names) == len(set(names)) == 40 == family.count(1, 4)
    assert names[:5] == tuple(f"within:250:{name}" for name in family.WITHIN)
    assert names[5:8] == ("pair:fine:250:pearson", "pair:fine:250:spearman", "pair:fine:250:against")
    assert "pair:250:2000:spearman" in names and "pair:2000:250:spearman" not in names
    assert names[-5:] == tuple(f"level:{name}:robust_z" for name in ("fine", "250", "500", "1000", "2000"))
    assert family.names([250], [250, 500, 1000, 2000]) == names


def test_the_count_is_the_formula_of_the_lists():
    for targets, series in ((1, 4), (2, 4), (90, 90), (3, 1)):
        expect = 5 * targets + 3 * series * (series + 1) // 2 + series + 1
        assert family.count(targets, series) == expect
        assert len(family.names(range(1, targets + 1), range(100, 100 + series))) == expect
    assert family.count(90, 90) == 12826
    assert family.candidates(40, 3) == 240


def test_a_row_has_exactly_the_columns_of_its_fold(world):
    found = family.row(world.cut(0), 3)
    fold = int(world.rows.seen.fold_ms[0])
    assert set(found) == {name for name in world.tool.names if not name.startswith("within:") or name.startswith(f"within:{fold}:")}


def test_net_bps_is_the_decline_after_a_high_and_the_rise_after_a_low():
    recv = [1000, 1040, 1100, 1260]
    after_high = piece(recv, ["10.0", "10.4", "10.2", "10.1"], side="high", left_ms=1040, left_tick=104, decision_ms=1300)
    after_low = piece(recv, ["10.4", "10.0", "10.2", "10.3"], side="low", left_ms=1040, left_tick=100, decision_ms=1300)
    assert family.within(after_high)["net_bps"] == pytest.approx(3 / 104 * 1e4)
    assert family.within(after_low)["net_bps"] == pytest.approx(3 / 100 * 1e4)
    assert family.within(after_high)["net_bps"] > 0 and family.within(after_low)["net_bps"] > 0


def test_a_negative_net_bps_is_a_move_against_the_run_on_either_side():
    recv = [1000, 1040, 1100]
    above_high = piece(recv, ["10.0", "10.4", "10.6"], side="high", left_ms=1040, left_tick=104, decision_ms=1300)
    below_low = piece(recv, ["10.4", "10.0", "9.8"], side="low", left_ms=1040, left_tick=100, decision_ms=1300)
    assert family.within(above_high)["net_bps"] < 0
    assert family.within(below_low)["net_bps"] < 0


def test_the_side_is_not_a_sign_in_any_within_column():
    recv = [1000, 1040, 1100, 1160, 1260]
    down = piece(recv, ["100", "104", "102", "103", "101"], side="high", left_ms=1040, left_tick=104, decision_ms=1300)
    up = piece(recv, ["108", "104", "106", "105", "107"], side="low", left_ms=1040, left_tick=104, decision_ms=1300)
    assert family.within(down) == family.within(up)


def test_age_and_prints_count_from_the_extreme_through_the_decision():
    found = family.within(piece([1000, 1040, 1100, 1260, 1900], ["10", "10.4", "10.2", "10.1", "10.0"], side="high", left_ms=1040, left_tick=104, decision_ms=1300))
    assert found["age_ms"] == 260.0
    assert found["n_prints"] == 3.0


def test_against_share_counts_signed_grid_steps_only():
    recv = [1000, 1040, 1100, 1160, 1260]
    found = family.within(piece(recv, ["100", "104", "102", "103", "101"], side="high", left_ms=1040, left_tick=104, decision_ms=1400))
    assert found["against_share"] == pytest.approx(1 / 3)


def test_against_share_is_missing_when_no_grid_step_has_a_sign():
    quiet = piece([1000, 1040], ["10.0", "10.4"], side="high", left_ms=1040, left_tick=104, decision_ms=1400)
    found = family.within(quiet)
    assert np.isnan(found["against_share"])
    assert found["net_bps"] == 0.0 and found["adverse_bps"] == 0.0 and found["n_prints"] == 1.0


def test_adverse_bps_is_the_largest_move_of_the_prints_against_the_run():
    recv = [1000, 1040, 1100, 1160, 1200, 1260]
    after_high = piece(recv, ["100", "110", "104", "107", "101", "103"], side="high", left_ms=1040, left_tick=110, decision_ms=1300)
    after_low = piece(recv, ["120", "110", "116", "113", "119", "117"], side="low", left_ms=1040, left_tick=110, decision_ms=1300)
    assert family.within(after_high)["adverse_bps"] == pytest.approx(3 / 110 * 1e4)
    assert family.within(after_low)["adverse_bps"] == pytest.approx(3 / 110 * 1e4)


def test_pearson_and_spearman_are_the_statistic_of_scipy():
    rng = np.random.default_rng(5)
    x = np.rint(rng.normal(0, 4, 60))
    y = np.rint(x * 0.5 + rng.normal(0, 3, 60))
    pearson, spearman, _against = family.pair(x, y, 3)
    assert pearson == float(stats.pearsonr(x, y).statistic)
    assert spearman == float(stats.spearmanr(x, y).statistic)


def test_points_that_are_not_finite_are_removed_before_the_call():
    x = np.array([np.nan, 1.0, 2.0, 4.0, 3.0, np.inf, 6.0])
    y = np.array([5.0, 2.0, np.nan, 3.0, 5.0, 1.0, 9.0])
    keep = [1, 3, 4, 6]
    pearson, spearman, _against = family.pair(x, y, 3)
    assert pearson == float(stats.pearsonr(x[keep], y[keep]).statistic)
    assert spearman == float(stats.spearmanr(x[keep], y[keep]).statistic)
    assert np.isfinite(pearson) and np.isfinite(spearman)


def test_a_pair_under_min_points_has_no_value():
    x, y = np.array([1.0, 2.0, 4.0, np.nan]), np.array([2.0, 1.0, 5.0, 7.0])
    assert all(np.isfinite(value) for value in family.pair(x, y, 3))
    assert all(np.isnan(value) for value in family.pair(x, y, 4))
    assert all(np.isnan(value) for value in family.pair(x[:2], y[:2], 3))
    with pytest.raises(family.FamilyError, match="min_points"):
        family.pair(x, y, 2)


def test_a_constant_channel_is_missing_not_zero():
    pearson, spearman, against = family.pair(np.full(6, 2.0), np.arange(6.0), 3)
    assert np.isnan(pearson) and np.isnan(spearman)
    assert against == 0.0


def test_the_opposite_share_counts_points_where_both_channels_have_a_sign():
    x = np.array([1.0, -1.0, 0.0, 2.0, -3.0, 0.0])
    y = np.array([2.0, 5.0, 1.0, 0.0, -1.0, 0.0])
    assert family.pair(x, y, 3)[2] == pytest.approx(1 / 3)
    assert np.isnan(family.pair(np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 2.0]), 3)[2])


def test_robust_z_leaves_the_scored_point_out_of_median_and_mad():
    series = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    expect = (100.0 - 3.0) / (1.4826 * 1.0)
    assert family.robust_z(series, 3) == pytest.approx(expect)
    inside = (100.0 - np.median(series)) / (1.4826 * np.median(np.abs(series - np.median(series))))
    assert family.robust_z(series, 3) != pytest.approx(inside)
    assert family.robust_z(series, 3) == pytest.approx((100.0 - 3.0) / stats.median_abs_deviation(series[:-1], scale=1 / 1.4826))


def test_a_zero_mad_is_missing_not_infinite():
    assert np.isnan(family.robust_z(np.array([0.0, 0.0, 0.0, 1.0, 0.0, 7.0]), 3))


def test_robust_z_needs_min_points_before_the_scored_point():
    series = np.array([1.0, 2.0, 4.0, 9.0])
    assert np.isfinite(family.robust_z(series, 3))
    assert np.isnan(family.robust_z(series, 4))
    assert np.isnan(family.robust_z(np.array([np.nan, 2.0, 4.0, 9.0]), 3))
    assert np.isnan(family.robust_z(np.array([1.0, 2.0, 4.0, np.nan]), 3))


def test_the_frame_holds_the_numbers_of_the_contract_for_every_row(world):
    frame = family.frame(world.tool, world.rows.seen)
    names = world.tool.names
    assert frame.shape == (len(world.rows), family.count(len(TARGETS), len(CHANNELS)))
    early = np.argsort(world.rows.seen.decision_ms)[:60]
    picked = np.unique(np.concatenate((early, np.random.default_rng(0).choice(len(world.rows), 240, replace=False))))
    for at in picked:
        found = family.row(world.cut(int(at)), 3)
        expect = np.array([found.get(name, np.nan) for name in names])
        assert np.array_equal(np.isnan(frame[at]), np.isnan(expect))
        exact = [index for index, name in enumerate(names) if name.startswith(("within:", "level:")) or name.endswith(":against")]
        assert same(frame[at, exact], expect[exact])
        assert np.allclose(frame[at], expect, rtol=0, atol=1e-12, equal_nan=True)


def test_the_first_rows_of_the_tape_have_missing_channels_and_stay_missing(world):
    frame = family.frame(world.tool, world.rows.seen)
    wide = world.tool.names.index("level:2000:robust_z")
    first = np.argsort(world.rows.seen.decision_ms)[0]
    assert world.rows.seen.decision_ms[first] - world.recv[0] < 2000 + 50 * 3
    assert np.isnan(frame[first, wide])
    assert np.isfinite(frame[:, wide]).any()
    assert not np.isinf(frame).any()


def test_a_column_alone_has_the_same_numbers_as_in_the_frame(world):
    some = slice(None, None, 9)
    frame = family.frame(world.tool, world.rows.seen)[some]
    seen = world.rows.seen.take(some)
    for index, name in enumerate(world.tool.names):
        assert same(family.column(world.tool, name, seen), frame[:, index]), name


def test_picked_columns_have_the_numbers_they_have_in_the_whole_frame(world):
    some = slice(None, None, 7)
    seen = world.rows.seen.take(some)
    frame = family.frame(world.tool, world.rows.seen)[some]
    units = family.units(world.tool)
    assert [unit.size for unit in units] == [15, 10, 10, 10]
    assert np.array_equal(np.sort(np.concatenate(units)), np.arange(len(world.tool.names)))
    names = world.tool.names
    assert [names[index] for index in units[0].tolist()[-5:]] == [name for name in names if name.startswith("level:")]
    for stat, unit in zip(family.STATS, units[1:]):
        assert all(names[index].endswith(":" + stat) for index in unit.tolist())
    picks = [*units, units[2][3:5], np.array([0, 9, 11, 12, 30, 44]), np.array([17]), np.arange(0)]
    for pick in picks:
        got = family.frame(world.tool, seen, pick)
        assert got.shape == (len(seen), pick.size)
        assert same(got, frame[:, pick])


def test_a_pick_that_is_not_ascending_positions_of_the_family_is_refused(world):
    seen = world.rows.seen.take(slice(0, 3))
    for pick in ([3, 2], [4, 4], [-1], [len(world.tool.names)]):
        with pytest.raises(family.FamilyError, match="picked"):
            family.frame(world.tool, seen, pick)


def test_a_row_of_another_fold_has_no_value_in_a_within_column(world):
    frame = family.frame(world.tool, world.rows.seen)
    mine = world.rows.seen.fold_ms == 250
    block = frame[:, [world.tool.names.index(f"within:250:{name}") for name in ("age_ms", "n_prints", "net_bps", "adverse_bps")]]
    assert np.isfinite(block[mine]).all() and np.isnan(block[~mine]).all()


def test_the_frame_reads_no_print_after_the_decision(world):
    cut_ms = int(np.median(world.rows.seen.decision_ms))
    past = world.rows.seen.decision_ms <= cut_ms
    keep = world.recv <= cut_ms
    recv = np.concatenate((world.recv[keep], world.recv[~keep]))
    ticks = np.concatenate((world.ticks[keep], world.ticks[~keep][::-1] + 37))
    other = family.engine(prefix.Tape(recv, ticks, world.band.scale), TARGETS, CHANNELS, world.tool.grid.grid_ms, 3)
    seen = world.rows.seen.take(past)
    assert past.sum() > 100 and (~past).sum() > 100
    assert same(family.frame(other, seen), family.frame(world.tool, seen))


def test_a_column_that_is_not_in_the_family_is_refused(world):
    with pytest.raises(family.FamilyError, match="not a column"):
        family.column(world.tool, "pair:fine:750:pearson", world.rows.seen)
    with pytest.raises(family.FamilyError, match="not a column"):
        family.column(world.tool, "within:250:remain_ms", world.rows.seen)

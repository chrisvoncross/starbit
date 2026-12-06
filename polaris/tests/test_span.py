"""The row: a fixed clock, a confirmed left extreme, and a label that drops nothing."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from polaris import prefix, span
from polaris.tests import build


def fold(known, extreme, high, *, width=1000) -> span.Turns:
    """Turns written by hand. Only the fields the clock and the label read are meaningful."""

    known = np.asarray(known, dtype=np.int64)
    extreme = np.asarray(extreme, dtype=np.int64)
    return span.Turns(
        fold_ms=width,
        extreme_ms=extreme,
        tick=np.full(known.size, 100, dtype=np.int64),
        high=np.asarray(high, dtype=bool),
        run_start_ms=extreme - 10,
        known_ms=known,
        at=np.arange(known.size, dtype=np.int64),
    )


HAND = fold(known=[2000, 6000, 9000], extreme=[1200, 4700, 7900], high=[True, False, True])


def test_known_ms_is_the_close_of_the_bucket_of_the_first_print_after_the_run():
    recv = np.array([100, 900, 1100, 1250, 1999, 2000, 2600])
    assert span.known(recv, 1000, np.array([900])).tolist() == [2000]
    assert span.known(recv, 1000, np.array([1999])).tolist() == [3000]
    assert span.known(recv, 250, np.array([1100])).tolist() == [1500]


def test_known_ms_is_where_the_map_confirmed_the_run(world):
    for turns in world.folds:
        closed = [row["closed_ms"] for row in build.extrema(world.recv, world.ticks, turns.fold_ms)]
        assert turns.known_ms.tolist() == closed
        assert np.all(turns.known_ms > turns.extreme_ms)


def test_a_run_without_a_print_after_it_is_not_confirmed():
    with pytest.raises(span.SpanError, match="no print after"):
        span.known(np.array([100, 900]), 1000, np.array([900]))


def test_every_clock_point_between_the_two_confirmations_is_a_row():
    clock = prefix.clock(0, 12_000, 500)
    table = span.rows(HAND, clock)
    assert table.seen.decision_ms.tolist() == list(range(2000, 9000, 500))
    first = table.seen.decision_ms < 6000
    assert set(table.seen.left_ms[first].tolist()) == {1200}
    assert set(table.right_ms[first].tolist()) == {4700}
    assert set(table.hi[first].tolist()) == {6000}
    assert set(table.seen.left_ms[~first].tolist()) == {4700}
    assert set(table.turn[first].tolist()) == {1} and set(table.turn[~first].tolist()) == {2}
    assert set(table.seen.direction[first].tolist()) == {-1} and set(table.seen.direction[~first].tolist()) == {1}


def test_no_row_before_the_left_extreme_is_confirmed_and_none_without_a_right_extreme():
    table = span.rows(HAND, prefix.clock(0, 12_000, 500))
    assert table.seen.decision_ms.min() == 2000
    assert table.seen.decision_ms.max() == 8500
    assert np.all(table.seen.decision_ms >= 1200 + 800)


def test_the_clock_is_fixed_on_the_epoch_and_not_set_from_an_extreme():
    assert prefix.clock(1_250, 3_000, 500).tolist() == [1500, 2000, 2500]
    table = span.rows(HAND, prefix.clock(0, 12_000, 500))
    assert np.all(table.seen.decision_ms % 500 == 0)


def test_the_label_is_the_remaining_time_inside_lead_and_horizon():
    table = span.rows(HAND, prefix.clock(0, 12_000, 500))
    got = dict(zip(table.seen.decision_ms.tolist(), span.positive(table, 200, 1200).tolist()))
    assert got[3500] is True and got[4000] is True and got[4500] is True
    assert got[3000] is False
    assert got[2000] is False


def test_the_edges_of_the_label_window_are_inside():
    table = span.rows(fold([1000, 9000], [500, 5000], [True, False]), np.array([3799, 3800, 4800, 4801]))
    assert span.positive(table, 200, 1200).tolist() == [False, True, True, False]


def test_a_late_decision_is_a_negative_row_and_is_not_dropped():
    table = span.rows(HAND, prefix.clock(0, 12_000, 500))
    label = dict(zip(table.seen.decision_ms.tolist(), span.positive(table, 200, 1200).tolist()))
    assert 4600 not in label
    assert label[5000] is False and label[5500] is False
    late = (table.right_ms - table.seen.decision_ms) < 200
    assert late.sum() == 4
    assert not span.positive(table, 200, 1200)[late].any()


def test_an_extreme_that_has_printed_and_is_not_confirmed_is_still_a_row():
    table = span.rows(HAND, np.array([5000, 5500]))
    assert (table.right_ms - table.seen.decision_ms).tolist() == [-300, -800]
    assert span.positive(table, 0, 10_000).tolist() == [False, False]


def test_a_successor_printed_before_the_left_extreme_is_known_makes_every_row_negative():
    early_right = fold(known=[2000, 6000], extreme=[1200, 1900], high=[True, False])
    table = span.rows(early_right, prefix.clock(0, 12_000, 500))
    assert len(table) == 8
    assert not span.positive(table, 0, 60_000).any()


def test_the_rows_do_not_depend_on_lead_or_horizon():
    clock = prefix.clock(0, 12_000, 500)
    table = span.rows(HAND, clock)
    for lead_ms, horizon_ms in ((0, 1), (200, 1200), (5000, 60_000)):
        assert span.positive(table, lead_ms, horizon_ms).size == len(table) == 14


def test_decide_gives_the_same_row_as_the_clock():
    table = span.rows(HAND, prefix.clock(0, 12_000, 500))
    label = span.positive(table, 200, 1200)
    for at in range(len(table)):
        left = 0 if table.seen.decision_ms[at] < 6000 else 1
        row = span.decide(HAND.span(left), int(table.seen.decision_ms[at]), 200, 1200)
        assert row.positive == bool(label[at])
        assert row.span.right_ms == table.right_ms[at]
        assert row.span.side == ("high" if table.seen.direction[at] < 0 else "low")


def test_decide_refuses_a_decision_that_is_no_row_of_the_span():
    first = HAND.span(0)
    for decision_ms in (1500, 1999, 6000, 7000):
        with pytest.raises(span.SpanError, match="no row"):
            span.decide(first, decision_ms, 200, 1200)
    assert span.decide(first, 5999, 200, 1200).positive is False


def test_the_horizon_is_longer_than_the_lead():
    with pytest.raises(span.SpanError, match="horizon_ms"):
        span.decide(HAND.span(0), 3000, 200, 200)
    with pytest.raises(span.SpanError, match="horizon_ms"):
        span.positive(span.rows(HAND, np.array([3000])), 500, 100)


def test_what_a_column_may_read_holds_no_remaining_time_and_no_right_extreme():
    names = {field.name for field in fields(span.Seen)}
    assert names == {"fold_ms", "decision_ms", "left_ms", "left_tick", "left_at", "direction"}
    assert not any("right" in name or "remain" in name or "hi" == name for name in names)
    assert "remain_ms" not in {field.name for field in fields(span.Decision)}


def test_the_sides_of_a_fold_alternate(world):
    for turns in world.folds:
        assert np.all(turns.high[1:] != turns.high[:-1])
    broken = span.Extrema(
        fold_ms=world.extrema.fold_ms,
        extreme_ms=world.extrema.extreme_ms,
        price=world.extrema.price,
        high=np.ones_like(world.extrema.high),
        run_start_ms=world.extrema.run_start_ms,
        run_end_ms=world.extrema.run_end_ms,
    )
    with pytest.raises(span.SpanError, match="same side"):
        span.turns(world.band, broken, 250)


def test_a_fold_the_map_does_not_have_is_refused(world):
    with pytest.raises(span.SpanError, match="no fold"):
        span.turns(world.band, world.extrema, 333)


def test_the_extreme_is_a_print_on_the_tape(world):
    for turns in world.folds:
        assert np.array_equal(world.band.recv[turns.at], turns.extreme_ms)
        assert np.array_equal(world.band.ticks[turns.at], turns.tick)


def test_rows_of_one_fold_keep_their_turns_together_and_folds_do_not_share_a_turn(world):
    turn = world.rows.turn
    begins = np.concatenate(([0], np.flatnonzero(np.diff(turn) != 0) + 1))
    assert np.unique(turn[begins]).size == begins.size
    first = world.rows.seen.fold_ms == 250
    assert not set(turn[first].tolist()) & set(turn[~first].tolist())

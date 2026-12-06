"""Depth one: frozen thresholds, two rules each, one winner by precision in rows."""

from __future__ import annotations

import numpy as np
import pytest

from polaris import select
from polaris.group import score

QUANTILES = (0.25, 0.5, 0.75)


def table(seed: int = 0, rows: int = 400, turns: int = 60):
    rng = np.random.default_rng(seed)
    turn = np.sort(rng.integers(0, turns, rows))
    positive = rng.random(rows) < 0.3
    values = np.rint(rng.normal(0, 5, (6, rows)))
    values[1, rng.random(rows) < 0.4] = np.nan
    values[2] = np.where(positive, values[2] + 6, values[2])
    values[3] = 4.0
    values[4] = np.nan
    values[5, 3:] = np.nan
    return values, positive, turn


def test_thresholds_come_from_the_finite_values_only():
    values = np.array([np.nan, 1.0, 2.0, np.inf, 3.0, 4.0, -np.inf, np.nan])
    assert select.thresholds(values, QUANTILES).tolist() == np.quantile([1.0, 2.0, 3.0, 4.0], QUANTILES).tolist()
    assert select.thresholds(values, (0.5,)).tolist() == [2.5]
    assert select.thresholds(np.array([np.nan, np.inf]), QUANTILES).size == 0


def test_a_missing_value_fires_neither_rule():
    values = np.array([np.nan, 1.0, 5.0, np.inf, -np.inf])
    below = select.Rule("x", "<=", 0.5, 2.0)
    above = select.Rule("x", ">", 0.5, 2.0)
    assert below.fire(values).tolist() == [False, True, False, False, False]
    assert above.fire(values).tolist() == [False, False, True, False, False]


def test_the_rule_name_holds_column_side_and_quantile():
    assert select.Rule("pair:fine:250:pearson", "<=", 0.05, -0.3).name == "pair:fine:250:pearson<=q0.05"
    assert select.Rule("within:250:age_ms", ">", 0.9, 800.0).name == "within:250:age_ms>q0.9"


def test_every_rule_is_counted_as_the_group_counts_it():
    values, positive, turn = table()
    begins = select.groups(turn)
    for index in (0, 1, 2):
        cuts = select.thresholds(values[index], QUANTILES)
        every = []
        for side in select.SIDES:
            for quantile, cut in zip(QUANTILES, cuts):
                rule = select.Rule(f"c{index}", side, quantile, float(cut))
                every.append((rule, score(rule.fire(values[index]), positive, turn, 5)))
        best_rule, best_score = min(every, key=lambda pair: select.rank(*pair))
        got = select.column(f"c{index}", values[index], positive, begins, QUANTILES, 5)
        assert got.rule == best_rule
        assert got.score == best_score
        assert got.state == select.OK


def test_the_winner_is_precision_then_hit_turns_then_the_name():
    def entry(name, turns, hit_turns, fires=0):
        return select.Column(name, select.OK, 10, select.Rule(name, "<=", 0.5, 0.0), score_of(fires, turns, hit_turns))

    def score_of(fires, turns, hit_turns):
        from polaris.group import Score

        return Score(turns, hit_turns, turns, hit_turns, 3)

    assert select.choose([entry("a", 10, 5), entry("b", 10, 6)], 3).winner.column == "b"
    assert select.choose([entry("a", 10, 5), entry("b", 20, 10)], 3).winner.column == "b"
    assert select.choose([entry("b", 10, 5), entry("a", 10, 5)], 3).winner.column == "a"
    assert select.choose([entry("a", 4, 4), entry("b", 100, 99)], 3).winner.column == "a"


def test_row_counts_do_not_rank():
    def entry(name, fires, turns, hit_turns):
        from polaris.group import Score

        return select.Column(name, select.OK, 10, select.Rule(name, "<=", 0.5, 0.0), Score(fires, fires, turns, hit_turns, 3))

    many_rows = entry("many", 100_000, 10, 5)
    few_rows = entry("few", 12, 10, 6)
    assert select.choose([many_rows, few_rows], 3).winner.column == "few"
    tie = select.choose([entry("b", 9_999, 10, 5), entry("a", 11, 10, 5)], 3)
    assert tie.winner.column == "a"


def test_a_span_with_many_decision_times_does_not_win_on_its_rows():
    turn = np.concatenate((np.zeros(200, dtype=int), np.arange(1, 9)))
    positive = np.concatenate((np.ones(200, dtype=bool), np.array([1, 1, 1, 1, 1, 0, 0, 0], dtype=bool)))
    long_span = np.concatenate((np.zeros(200), np.ones(8)))
    found = select.search(["long"], long_span[None, :], positive, turn, (0.5,), 2)
    assert found.winner.name == "long>q0.5"
    assert (found.score.fires, found.score.hits, found.score.turns, found.score.hit_turns) == (8, 5, 8, 5)


def test_under_min_hits_there_is_no_winner_and_nothing_to_read():
    values, positive, turn = table()
    found = select.search([f"c{i}" for i in range(6)], values, positive, turn, QUANTILES, 10_000)
    assert found.winner is None and found.score is None
    assert all(entry.score.precision == 0.0 for entry in found.columns if entry.rule is not None)


def test_a_thin_an_empty_and_a_constant_column_are_named_as_such():
    values, positive, turn = table()
    found = select.search([f"c{i}" for i in range(6)], values, positive, turn, QUANTILES, 5)
    state = {entry.name: entry.state for entry in found.columns}
    assert state == {"c0": "ok", "c1": "ok", "c2": "ok", "c3": "constant", "c4": "empty", "c5": "few"}
    assert found.columns[4].rule is None and found.columns[5].rule is None
    assert found.columns[5].finite == 3
    assert found.ran == 4 * len(QUANTILES) * 2


def test_the_search_finds_the_column_that_carries_the_label():
    values, positive, turn = table()
    found = select.search([f"c{i}" for i in range(6)], values, positive, turn, QUANTILES, 5)
    assert found.winner.column == "c2" and found.winner.side == ">"
    assert found.winner.threshold == float(np.quantile(values[2], found.winner.quantile))
    assert found.score.precision == max(entry.score.precision for entry in found.columns if entry.rule is not None)


def test_the_frozen_threshold_is_a_number_and_does_not_follow_new_values():
    values, positive, turn = table()
    found = select.search(["c2"], values[2:3], positive, turn, QUANTILES, 5)
    shifted = values[2] + 100
    assert found.winner.fire(shifted).all()
    assert found.winner.threshold == float(np.quantile(values[2], found.winner.quantile))


def test_the_rows_of_one_turn_stand_together():
    with pytest.raises(select.SelectError, match="together"):
        select.groups(np.array([1, 1, 2, 1]))
    assert select.groups(np.array([4, 4, 2, 9, 9, 9])).tolist() == [0, 2, 3]


def test_quantiles_are_fixed_and_ascending():
    for bad in ((), (0.5, 0.5), (0.9, 0.1), (-0.1,), (1.1,)):
        with pytest.raises(select.SelectError):
            select.levels(bad)
    assert select.levels([0, 0.5, 1]) == (0.0, 0.5, 1.0)

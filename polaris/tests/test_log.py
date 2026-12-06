"""Two logs. The discover log names the family only. The read log is one line."""

from __future__ import annotations

import pytest

from polaris import family, log, read, select
from polaris.group import Score
from polaris.order import check

NAMES = family.names([250], [250, 500])


def order(**change):
    fields = {
        "family": "first",
        "map": "hand",
        "target_folds": [250],
        "channel_folds": [250, 500],
        "grid_ms": 50,
        "decide_ms": 500,
        "lead_ms": 200,
        "horizon_ms": 700,
        "min_hits": 2,
        "min_points": 3,
        "quantiles": [0.5],
        "discover": [1000, 2000],
        "read": [2000, 3000],
        "embargo_ms": 0,
        "columns": 17,
        "candidates": 34,
    }
    fields.update(change)
    return check(fields, digest="ab" * 32, source="orders/hand.toml")


def found() -> select.Selection:
    columns = []
    for index, name in enumerate(NAMES):
        if index == 3:
            columns.append(select.Column(name, select.EMPTY, 0, None, None))
        elif index == 4:
            columns.append(select.Column(name, select.FEW, 1, None, None))
        else:
            state = select.CONSTANT if index == 5 else select.OK
            columns.append(select.Column(name, state, 40, select.Rule(name, ">", 0.5, 1.25), Score(9, 4, 6, 3 + (index == 7), 2)))
    return select.choose(columns, 1)


def test_the_discover_log_has_one_line_for_every_column_of_the_family_and_no_other():
    text = log.discover(order(), found(), rows=40, positive_rows=9, turns=12, positive_turns=5)
    lines = text.splitlines()
    table = lines[lines.index(log.HEAD) + 1 :]
    assert [line.split()[0] for line in table] == list(NAMES)
    assert all(len(line.split()) == len(log.HEAD.split()) for line in table)


def test_the_discover_log_names_the_state_the_best_rule_and_its_counts():
    text = log.discover(order(), found(), rows=40, positive_rows=9, turns=12, positive_turns=5)
    lines = text.splitlines()
    table = {line.split()[0]: line.split() for line in lines[lines.index(log.HEAD) + 1 :]}
    assert table[NAMES[0]] == [NAMES[0], "ok", "40", ">q0.5", "1.25", "9", "4", "6", "3", "3", "0.444444"]
    assert table[NAMES[3]][1:] == ["empty", "0"] + ["-"] * 8
    assert table[NAMES[4]][1:] == ["few", "1"] + ["-"] * 8
    assert table[NAMES[5]][1] == "constant"
    assert f"winner: {NAMES[7]}>q0.5 threshold=1.25 fires=9 hits=4 turns=6 hit_turns=4 misses=2 precision=0.444444" in lines
    assert "candidates_run: 30 of 34" in lines
    assert "rows: 40 positive_rows: 9 turns: 12 positive_turns: 5" in lines


def test_the_discover_log_holds_nothing_of_the_read_range():
    text = log.discover(order(read=[2222, 3333], embargo_ms=77), found(), rows=40, positive_rows=9, turns=12, positive_turns=5)
    assert "2222" not in text and "3333" not in text and "77" not in text
    assert "read" not in text and "embargo" not in text


def test_without_a_winner_the_discover_log_says_so():
    none = select.Selection(None, None, found().columns, 30)
    text = log.discover(order(), none, rows=40, positive_rows=9, turns=12, positive_turns=5)
    assert "winner: none, no rule reached min_hits=2" in text.splitlines()


def test_the_read_log_is_one_line_with_the_count_and_the_candidates():
    rule = select.Rule(NAMES[7], ">", 0.5, 1.25)
    reading = read.Reading(rule, Score(20, 8, 10, 7, 2), 0.125, 400, 380)
    text = log.read(order(), reading, 30)
    assert text.count("\n") == 1 and text.endswith("\n")
    fields = log.parse(text)
    assert fields == {
        "rule": f"{NAMES[7]}>q0.5",
        "threshold": "1.25",
        "fires": "20",
        "hits": "8",
        "turns": "10",
        "hit_turns": "7",
        "precision": "0.400000",
        "base_rate": "0.125000",
        "candidates": "30",
        "min_hits": "2",
        "result": "yes",
        "rows": "400",
        "valued": "380",
        "map": "hand",
        "read": "2000:3000",
        "order": "ab" * 8,
    }


def test_a_count_under_min_hits_is_marked_as_no_result():
    reading = read.Reading(select.Rule(NAMES[7], ">", 0.5, 1.25), Score(3, 1, 2, 1, 2), 0.1, 50, 50)
    fields = log.parse(log.read(order(), reading, 30))
    assert fields["result"] == "no" and fields["precision"] == "0.333333"


def test_the_read_log_names_one_rule_and_proposes_no_column():
    rule = select.Rule(NAMES[7], ">", 0.5, 1.25)
    text = log.read(order(), read.Reading(rule, Score(20, 8, 10, 7, 2), 0.125, 400, 380), 30)
    named = [name for name in NAMES if name in text]
    assert named == [NAMES[7]]


def test_a_read_range_named_in_a_read_log_is_spent(tmp_path):
    rule = select.Rule(NAMES[7], ">", 0.5, 1.25)
    reading = read.Reading(rule, Score(20, 8, 10, 7, 2), 0.125, 400, 380)
    log.write(tmp_path / "20260101T000000Z" / log.READ, log.read(order(), reading, 30))
    log.write(tmp_path / "20260102T000000Z" / log.READ, log.unread(order(read=[5000, 6000]), 30))
    assert log.taken(tmp_path) == [("hand", 2000, 3000, str(tmp_path / "20260101T000000Z" / log.READ))]
    assert log.taken(tmp_path / "nowhere") == []


def test_a_read_log_that_is_not_one_line_is_refused(tmp_path):
    log.write(tmp_path / "a" / log.READ, "rule=x map=hand read=1:2\nrule=y map=hand read=3:4\n")
    with pytest.raises(log.LogError, match="one line"):
        log.taken(tmp_path)


def test_a_log_is_written_whole(tmp_path):
    path = log.write(tmp_path / "deep" / "run" / log.DISCOVER, "text\n")
    assert path.read_text() == "text\n"
    assert [entry.name for entry in path.parent.iterdir()] == [log.DISCOVER]

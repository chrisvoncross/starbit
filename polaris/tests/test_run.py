"""One order, end to end, on a map written by hand."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import polaris
from polaris import family, log, prefix, select, span
from polaris.order import load
from polaris.order import run as pass_
from polaris.tests import build
from polaris.tests.conftest import CHANNELS, DECIDE_MS, GRID_MS, TARGETS

LEAD_MS, HORIZON_MS, EMBARGO_MS = 200, 700, 2000
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def write_order(home: Path, world, **change) -> Path:
    start, end = int(world.recv[0]), int(world.recv[-1])
    cut = start + (end - start) * 45 // 100
    columns = family.count(len(TARGETS), len(CHANNELS))
    fields = {
        "family": "first",
        "map": world.home.name,
        "target_folds": TARGETS,
        "channel_folds": CHANNELS,
        "grid_ms": GRID_MS,
        "decide_ms": DECIDE_MS,
        "lead_ms": LEAD_MS,
        "horizon_ms": HORIZON_MS,
        "min_hits": 5,
        "min_points": 3,
        "quantiles": QUANTILES,
        "discover": (start, cut),
        "read": (cut, end),
        "embargo_ms": EMBARGO_MS,
        "columns": columns,
        "candidates": columns * len(QUANTILES) * 2,
    }
    fields.update(change)
    path = home / "order.toml"
    path.write_text(build.order_text(**fields), encoding="utf-8")
    return path


@pytest.fixture()
def small_parts(monkeypatch):
    """Several parts and several column blocks, so the store is really read in pieces."""

    monkeypatch.setattr(pass_, "PART_ROWS", 300)
    monkeypatch.setattr(pass_, "BLOCK_COLUMNS", 7)


@pytest.fixture(scope="module")
def done(world, tmp_path_factory):
    """One pass on the hand map, shared by the tests that only read its logs."""

    home = tmp_path_factory.mktemp("pass")
    path = write_order(home, world)
    old = pass_.PART_ROWS, pass_.BLOCK_COLUMNS
    pass_.PART_ROWS, pass_.BLOCK_COLUMNS = 300, 3
    try:
        outcome = pass_.run(
            path, maps=world.home.parent, runs=home / "runs", scratch=home / "scratch",
            scratch_bytes=room(path, world, 6), workers=1,
        )
    finally:
        pass_.PART_ROWS, pass_.BLOCK_COLUMNS = old
    return home, path, outcome


def room(path: Path, world, columns: int) -> int:
    """Scratch bytes that hold this many columns of the discover frame, so the pass has to take groups."""

    order = load(path)
    return len(pass_.open_stage(order, world.home.parent).rows(order.discover)) * 8 * columns


def test_a_pass_leaves_the_two_logs_and_nothing_else(done):
    home, _path, outcome = done
    assert sorted(entry.name for entry in outcome.directory.iterdir()) == [log.DISCOVER, log.READ]
    assert outcome.directory.parent == home / "runs"
    assert not any((home / "scratch").glob("*/part-*"))


def test_the_discover_log_lists_the_family_of_the_order(done, world):
    _home, path, outcome = done
    order = load(path)
    lines = (outcome.directory / log.DISCOVER).read_text().splitlines()
    table = lines[lines.index(log.HEAD) + 1 :]
    assert [line.split()[0] for line in table] == list(family.names(TARGETS, CHANNELS))
    assert len(table) == order.columns == 45
    assert f"order: {path} sha256={order.digest}" in lines
    assert f"target_folds: 2 channel_folds: 4 columns: 45 candidates: {order.candidates}" in lines
    assert f"candidates_run: {outcome.found.ran} of {order.candidates}" in lines
    assert outcome.found.ran <= order.candidates


def test_the_winner_reached_min_hits_on_discover_and_is_the_best_line(done):
    _home, _path, outcome = done
    assert outcome.found.winner is not None and outcome.found.score.reached
    ran = [entry for entry in outcome.found.columns if entry.rule is not None]
    assert outcome.found.score.precision == max(entry.score.precision for entry in ran)
    assert min(ran, key=lambda entry: select.rank(entry.rule, entry.score)).rule == outcome.found.winner


def test_the_read_log_is_one_line_of_the_frozen_rule(done):
    _home, path, outcome = done
    text = (outcome.directory / log.READ).read_text()
    assert text.count("\n") == 1
    fields = log.parse(text)
    assert fields["rule"] == outcome.found.winner.name
    assert float(fields["threshold"]) == outcome.found.winner.threshold
    assert int(fields["candidates"]) == outcome.found.ran
    assert fields["order"] == load(path).digest[:16]
    assert fields["result"] in ("yes", "no")


def test_the_read_count_is_the_count_of_the_contract(done, world):
    """Recount the read line one decision at a time, through ``decide`` and ``row``."""

    _home, path, outcome = done
    order = load(path)
    rule = outcome.found.winner
    widest = max(GRID_MS, *CHANNELS)

    def rows_of(bounds):
        out, base = [], 0
        for turns in world.folds:
            for decision_ms in prefix.clock(bounds[0], bounds[1], DECIDE_MS).tolist():
                left = int(np.searchsorted(turns.known_ms, decision_ms, side="right")) - 1
                if left < 0 or left + 1 >= turns.known_ms.size:
                    continue
                out.append((turns, left, decision_ms, base + left + 1))
            base += turns.known_ms.size
        return out

    edge = max(int(turns.known_ms[left + 1]) for turns, left, _decision, _turn in rows_of(order.discover))
    fires = hits = valued = positives = kept = 0
    fired, struck = set(), set()
    for turns, left, decision_ms, turn in rows_of(order.read):
        row = span.decide(turns.span(left), decision_ms, LEAD_MS, HORIZON_MS)
        first_step = -(-row.span.left_ms // GRID_MS) * GRID_MS
        held = world.recv[world.recv <= first_step - widest]
        begins = min(row.span.run_start_ms, row.span.left_ms - widest, int(held[-1]) if held.size else row.span.left_ms)
        if not begins > edge + EMBARGO_MS:
            continue
        kept += 1
        piece = prefix.cut(
            world.band, GRID_MS, CHANNELS, fold_ms=turns.fold_ms, side=row.span.side,
            left_ms=row.span.left_ms, left_tick=row.span.left_tick, decision_ms=decision_ms,
        )
        value = family.row(piece, order.min_points).get(rule.column, float("nan"))
        if not np.isfinite(value):
            continue
        valued += 1
        positives += row.positive
        if (value <= rule.threshold) if rule.side == "<=" else (value > rule.threshold):
            fires += 1
            fired.add(turn)
            if row.positive:
                hits += 1
                struck.add(turn)
    fields = log.parse((outcome.directory / log.READ).read_text())
    assert kept > 200 and fires > 0
    assert (int(fields["rows"]), int(fields["valued"])) == (kept, valued)
    assert (int(fields["fires"]), int(fields["hits"])) == (fires, hits)
    assert (int(fields["turns"]), int(fields["hit_turns"])) == (len(fired), len(struck))
    assert fields["precision"] == f"{hits / fires:.6f}"
    assert fields["base_rate"] == f"{positives / valued:.6f}"
    assert fields["result"] == ("yes" if len(struck) >= order.min_hits else "no")


def test_the_embargo_removed_read_rows_and_no_kept_row_touches_a_discover_piece(done, world):
    _home, path, outcome = done
    order = load(path)
    stage = pass_.open_stage(order, world.home.parent)
    found_rows, read_rows = stage.rows(order.discover), stage.rows(order.read)
    lo = prefix.reach(stage.band, GRID_MS, max(stage.tool.grid.widths), read_rows.seen.left_ms, read_rows.run_start_ms)
    keep = lo > found_rows.hi.max() + EMBARGO_MS
    assert 0 < keep.sum() < len(read_rows)
    assert int(log.parse((outcome.directory / log.READ).read_text())["rows"]) == int(keep.sum())
    assert not set(read_rows.turn[keep].tolist()) & set(found_rows.turn.tolist())
    assert read_rows.seen.decision_ms[keep].min() > found_rows.hi.max()


def test_the_discover_log_does_not_move_when_the_tape_changes_after_its_last_label(done, world, tmp_path, small_parts):
    _home, path, outcome = done
    order = load(path)
    stage = pass_.open_stage(order, world.home.parent)
    edge = int(stage.rows(order.discover).hi.max())
    later = world.recv >= edge
    ticks = world.ticks.copy()
    ticks[later] = ticks[later][0] + np.cumsum(np.diff(ticks[later], prepend=ticks[later][0])[::-1])
    assert later.sum() > 500 and (ticks > 0).all()
    build.write_map(tmp_path / "maps" / world.home.name, world.recv, ticks, sorted(set(TARGETS) | set(CHANNELS)))
    other = pass_.run(path, maps=tmp_path / "maps", runs=tmp_path / "runs", workers=1)
    assert (other.directory / log.DISCOVER).read_bytes() == (outcome.directory / log.DISCOVER).read_bytes()
    assert (other.directory / log.READ).read_text() != (outcome.directory / log.READ).read_text()


def test_one_worker_and_two_workers_write_the_same_logs(done, world, tmp_path, small_parts):
    _home, path, outcome = done
    again = pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", workers=2)
    for name in (log.DISCOVER, log.READ):
        assert (again.directory / name).read_bytes() == (outcome.directory / name).read_bytes()


def test_the_column_groups_do_not_change_the_logs(done, world, tmp_path, small_parts):
    """The shared pass took groups of six columns. One column at a time and all at once give the same."""

    _home, path, outcome = done
    for index, limit in enumerate((room(path, world, 1), room(path, world, 10_000))):
        again = pass_.run(path, maps=world.home.parent, runs=tmp_path / f"runs{index}", scratch_bytes=limit, workers=1)
        for name in (log.DISCOVER, log.READ):
            assert (again.directory / name).read_bytes() == (outcome.directory / name).read_bytes()


def test_the_plan_cuts_the_family_into_groups_that_fit_and_keeps_them(world, tmp_path):
    rows = len(world.rows)
    whole = pass_._plan(tmp_path, world.tool, rows, rows * 8 * 10_000)
    assert [group.size for group in whole] == [15, 10, 10, 10]
    assert np.array_equal(np.sort(np.concatenate(whole)), np.arange(45))
    again = pass_._plan(tmp_path, world.tool, rows, rows * 8)
    assert [group.tolist() for group in again] == [group.tolist() for group in whole]
    (tmp_path / pass_.PLAN).unlink()
    small = pass_._plan(tmp_path, world.tool, rows, rows * 8 * 4 + 7)
    assert max(group.size for group in small) == 4 and len(small) == 4 + 3 + 3 + 3
    assert np.array_equal(np.sort(np.concatenate(small)), np.arange(45))
    names = world.tool.names
    for group in small:
        kinds = {names[index].split(":")[-1] if names[index].startswith("pair:") else "light" for index in group.tolist()}
        assert len(kinds) == 1


def test_a_scratch_directory_with_the_plan_of_another_family_is_refused(world, tmp_path):
    np.save(tmp_path / pass_.PLAN, np.zeros(7, dtype=np.int64))
    with pytest.raises(pass_.RunError, match="another pass"):
        pass_._plan(tmp_path, world.tool, len(world.rows), 10**12)


def test_a_read_range_is_read_once(done, world, tmp_path):
    home, path, _outcome = done
    with pytest.raises(pass_.RunError, match="read once"):
        pass_.run(path, maps=world.home.parent, runs=home / "runs", workers=1)
    order = load(path)
    touching = write_order(tmp_path, world, discover=(order.discover[0], order.read[1] - 1000), read=(order.read[1] - 1000, order.read[1] + 5000))
    with pytest.raises(pass_.RunError, match="read once"):
        pass_.spent(load(touching), home / "runs")
    clear = write_order(tmp_path, world, read=(order.read[1], order.read[1] + 5000))
    pass_.spent(load(clear), home / "runs")
    assert len(list((home / "runs").iterdir())) == 1


def test_without_a_winner_the_read_range_stays_unread(world, tmp_path, small_parts, monkeypatch):
    path = write_order(tmp_path, world, min_hits=100_000)
    monkeypatch.setattr(span, "positive", _only_on_discover(load(path)))
    outcome = pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", workers=1)
    assert outcome.found.winner is None and outcome.reading is None
    text = (outcome.directory / log.READ).read_text()
    assert text.count("\n") == 1
    assert log.parse(text)["rule"] == "none" and log.parse(text)["read"] == log.UNREAD
    assert "winner: none, no rule reached min_hits=100000" in (outcome.directory / log.DISCOVER).read_text()
    assert log.taken(tmp_path / "runs") == []
    pass_.spent(load(path), tmp_path / "runs")


def test_the_labels_of_the_read_range_are_taken_after_the_discover_log_is_written(world, tmp_path, small_parts, monkeypatch):
    path = write_order(tmp_path, world)
    order = load(path)
    runs = tmp_path / "runs"
    real = span.positive
    seen = []

    def watched(table, lead_ms, horizon_ms):
        inside_read = bool(np.any(table.seen.decision_ms >= order.read[0]))
        seen.append((inside_read, any(runs.glob(f"*/{log.DISCOVER}"))))
        return real(table, lead_ms, horizon_ms)

    monkeypatch.setattr(span, "positive", watched)
    pass_.run(path, maps=world.home.parent, runs=runs, workers=1)
    assert seen == [(False, False), (True, True)]


def test_a_stopped_pass_resumes_on_its_scratch_directory(done, world, tmp_path, small_parts, monkeypatch):
    _home, path, whole = done
    scratch = tmp_path / "scratch"
    limit = room(path, world, 6)
    real_search, real_frame = pass_._search, family.frame
    calls = []

    def stop_at_the_second_group(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("stopped")
        return real_search(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pass_, "_search", stop_at_the_second_group)
        with pytest.raises(RuntimeError, match="stopped"):
            pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", scratch=scratch, scratch_bytes=limit, workers=1)
    (home,) = scratch.glob("frame-*")
    plan = np.load(home / pass_.PLAN)
    assert sorted(entry.name for entry in home.glob("found-*")) == ["found-000.pickle"]
    assert len(list(home.glob("part-001-*.npy"))) > 3 and not list(home.glob("part-000-*"))
    assert not list((tmp_path / "runs").glob("*/*.txt"))
    picked = []

    def watched(tool, seen, pick=None):
        picked.extend(np.asarray(pick).tolist())
        return real_frame(tool, seen, pick)

    with monkeypatch.context() as patch:
        patch.setattr(family, "frame", watched)
        outcome = pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", scratch=scratch, workers=1)
    assert picked and not set(picked) & set(np.flatnonzero(plan <= 1).tolist())
    assert set(picked) == set(np.flatnonzero(plan > 1).tolist())
    for name in (log.DISCOVER, log.READ):
        assert (outcome.directory / name).read_bytes() == (whole.directory / name).read_bytes()
    assert not list(scratch.glob("frame-*"))


def test_a_scratch_directory_that_cannot_hold_one_column_is_refused_before_any_row_is_computed(world, tmp_path, monkeypatch):
    path = write_order(tmp_path, world)
    monkeypatch.setattr(family, "frame", lambda *_args: pytest.fail("a row was computed"))
    monkeypatch.setattr(span, "positive", lambda *_args: pytest.fail("a label was read"))
    with pytest.raises(pass_.RunError, match="scratch"):
        pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", scratch_bytes=room(path, world, 1) - 1, workers=1)
    monkeypatch.setattr(pass_.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": 10})())
    with pytest.raises(pass_.RunError, match="scratch"):
        pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", workers=1)
    assert not (tmp_path / "runs").exists()


def test_the_pass_takes_half_of_what_the_scratch_directory_reports_free(world, tmp_path, monkeypatch):
    rows = len(world.rows)
    monkeypatch.setattr(pass_.shutil, "disk_usage", lambda _path: type("Usage", (), {"free": rows * 8 * 10})())
    assert max(group.size for group in pass_._plan(tmp_path, world.tool, rows, None)) == 5


def test_the_cost_of_an_order_is_reported_without_a_label(world, tmp_path, monkeypatch):
    path = write_order(tmp_path, world)
    monkeypatch.setattr(span, "positive", lambda *_args: pytest.fail("a label was read"))
    got = pass_.facts(path, maps=world.home.parent, sample=50)
    assert got["columns"] == 45 and got["candidates"] == 450
    assert got["frame_bytes"] == got["discover_rows"] * 45 * 8
    assert got["largest_unit_bytes"] == got["discover_rows"] * 15 * 8
    assert 0 < got["read_rows_after_embargo"] < got["read_rows"]
    assert got["sample_rows"] == 50 and got["sample_seconds"] > 0


def test_an_order_for_a_map_that_is_not_there_is_refused(world, tmp_path):
    path = write_order(tmp_path, world, map="nowhere")
    with pytest.raises(pass_.RunError, match="no deals.parquet"):
        pass_.run(path, maps=world.home.parent, runs=tmp_path / "runs", workers=1)


def test_the_command_line_runs_the_order_and_prints_the_two_logs(world, tmp_path, small_parts, capsys):
    path = write_order(tmp_path, world)
    code = pass_.main([str(path), "--maps", str(world.home.parent), "--runs", str(tmp_path / "runs"), "--workers", "1"])
    out = capsys.readouterr().out.split()
    assert code == 0 and [Path(line).name for line in out] == [log.DISCOVER, log.READ]
    assert all(Path(line).is_file() for line in out)


def test_the_first_pass_imports_no_search_library_and_nothing_outside_polaris():
    root = Path(polaris.__file__).resolve().parent
    banned = ("orion", "stumpy", "aeon", "hyppo", "pysubgroup", "statsmodels", "dcor", "sklearn", "torch")
    for package in ("span", "early", "group", "prefix", "family", "select", "read", "log", "order"):
        for path in sorted((root / package).glob("*.py")):
            for line in path.read_text(encoding="utf-8").splitlines():
                words = line.split()
                if words[:1] in (["import"], ["from"]):
                    assert words[1].split(".")[0] not in banned, f"{path.name}: {line}"
                    assert "starlabs" not in line and "ingress" not in line, f"{path.name}: {line}"


def _only_on_discover(order):
    real = span.positive

    def guarded(table, lead_ms, horizon_ms):
        assert np.all(table.seen.decision_ms < order.discover[1]), "a read label was taken without a winner"
        return real(table, lead_ms, horizon_ms)

    return guarded

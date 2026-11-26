"""The ring, the gap, the batch, and the resume point. No network."""

from __future__ import annotations

import numpy as np

from orion.ingress.nebula import Feed, Stream
from orion.ingress.nebula.read.stream import FeedError
from orion.ingress.nebula.tests.tables import BASE, STEP, flat, moving, raises, reader, table

HOUR = 3_600_000


def _feed(hours, tables, *, lookback, batch, mark=None, seed=0, holdout=(), aux=None, aux_width=0):
    seen = []
    stream = Stream(hours, reader(tables, seen), holdout=holdout)
    feed = Feed(stream, lookback=lookback, batch=batch, mark=mark, seed=seed, aux=aux, aux_width=aux_width)
    return stream, feed, seen


def _batches(feed):
    out = []
    while True:
        try:
            out.append(next(feed))
        except StopIteration:
            return out


def _same(left, right):
    assert len(left) == len(right)
    assert np.array_equal(left.symbol, right.symbol)
    assert np.array_equal(left.open_time_ms, right.open_time_ms)
    assert np.array_equal(left.valid, right.valid)
    assert np.allclose(left.features, right.features, equal_nan=True)
    assert np.allclose(left.open, right.open, equal_nan=True)
    assert np.allclose(left.high, right.high, equal_nan=True)
    assert np.allclose(left.low, right.low, equal_nan=True)
    assert np.allclose(left.close, right.close, equal_nan=True)
    assert np.allclose(left.ref, right.ref, equal_nan=True)
    assert list(left.label) == list(right.label)
    if left.window_aux is None or right.window_aux is None:
        assert left.window_aux is None and right.window_aux is None
    else:
        assert left.window_aux.shape == right.window_aux.shape
        assert np.allclose(left.window_aux, right.window_aux, equal_nan=True)


def _resume(hours, tables, state, *, lookback, batch, mark=None, holdout=(), aux=None, aux_width=0):
    seen = []
    stream = Stream(
        hours,
        reader(tables, seen),
        holdout=holdout,
        start=state.hour,
        excluded=state.tick.stuck,
        last_trade_ms=state.last_trade_ms,
        tick=state.tick,
    )
    feed = Feed(
        stream,
        lookback=lookback,
        batch=batch,
        mark=mark,
        resume=state,
        aux=aux,
        aux_width=aux_width,
    )
    return stream, feed, seen


def test_a_missing_15s_candle_stays_in_the_window_and_is_noted():
    rows = [
        flat(2, 0, BASE),
        flat(2, STEP, BASE + 100),
        flat(2, 3 * STEP, BASE + 200),
        flat(2, 4 * STEP, BASE + 300),
    ]
    _stream, feed, _seen = _feed(("h0",), {"h0": table(rows, lane0="time")}, lookback=4, batch=8)
    batches = _batches(feed)
    _stream.close()
    assert len(batches) == 1
    batch = batches[0]
    assert sorted(batch.open_time_ms.tolist()) == [STEP, 3 * STEP, 4 * STEP]
    by_time = {int(batch.open_time_ms[index]): float(batch.close[index]) for index in range(len(batch))}
    assert by_time[STEP] == (BASE + 100) / 1e8
    assert by_time[3 * STEP] == (BASE + 200) / 1e8
    assert by_time[4 * STEP] == (BASE + 300) / 1e8
    noted = [gap for gap in feed.gaps if gap.reason == "candle" and gap.symbol == 2]
    assert len(noted) == 1
    assert noted[0].earlier_ms == STEP
    assert noted[0].later_ms == 3 * STEP
    hole = int(np.flatnonzero(batch.open_time_ms == 3 * STEP)[0])
    assert batch.valid[hole].tolist() == [False, True, True, True]
    assert batch.features[hole, 1, 0] == 0
    assert batch.features[hole, 2, 0] == STEP
    assert np.isnan(batch.features[hole, 3]).all()
    assert np.isnan(batch.ref[hole])
    later = int(np.flatnonzero(batch.open_time_ms == 4 * STEP)[0])
    assert batch.valid[later].tolist() == [True, True, True, True]
    assert batch.features[later, 0, 0] == 0
    assert batch.features[later, 1, 0] == STEP
    assert np.isnan(batch.features[later, 2]).all()
    assert batch.features[later, 3, 0] == 3 * STEP


def test_a_gap_longer_than_the_lookback_ages_the_old_candles_out():
    rows = [
        flat(2, 0, BASE),
        flat(2, STEP, BASE + 100),
        flat(2, 5 * STEP, BASE + 200),
        flat(2, 6 * STEP, BASE + 300),
    ]
    _stream, feed, _seen = _feed(("h0",), {"h0": table(rows, lane0="time")}, lookback=2, batch=8)
    batch = _batches(feed)[0]
    _stream.close()
    assert sorted(batch.open_time_ms.tolist()) == [STEP, 5 * STEP, 6 * STEP]
    aged = int(np.flatnonzero(batch.open_time_ms == 6 * STEP)[0])
    assert batch.valid[aged].tolist() == [True, True]
    assert np.isnan(batch.features[aged, 0]).all()
    assert batch.features[aged, 1, 0] == 5 * STEP


def test_a_hole_an_empty_hour_and_a_holdout_drop_the_waiting_row():
    # Five moving candles keep the symbol inside the tick rule. The candle at
    # 5*STEP is exactly one step after the last candle and must not be its target.
    hour0 = table([moving(2, index * STEP, index) for index in range(5)], lane0="time")
    later = table([moving(2, index * STEP, index) for index in (5, 6)], lane0="time")
    empty = table([])
    for token, stored, reason in (
        ("missing", None, "hole"),
        ("empty", empty, "empty"),
        ("hold", None, "holdout"),
    ):
        tables = {"h0": hour0, "h2": later}
        if stored is not None:
            tables[token] = stored
        holdout = {"hold"} if token == "hold" else ()
        _stream, feed, seen = _feed(("h0", token, "h2"), tables, lookback=4, batch=8, holdout=holdout)
        batch = _batches(feed)[0]
        _stream.close()
        assert sorted(batch.open_time_ms.tolist()) == [STEP, 2 * STEP, 3 * STEP, 4 * STEP, 6 * STEP], reason
        row = int(np.flatnonzero(batch.open_time_ms == 6 * STEP)[0])
        assert batch.features[row, -1, 0] == 5 * STEP
        assert bool(batch.valid[row, -1]) and not bool(batch.valid[row, 0])
        if reason == "holdout":
            assert token not in seen
        if reason == "hole":
            assert feed.holes == ["missing"]
            assert seen.count("missing") == 1


def test_batches_keep_hour_order_and_a_short_tail_is_only_at_the_end():
    def hour(index, count):
        return table([moving(2, index * HOUR + step * STEP, step) for step in range(count)], lane0="time")

    tables = {"h0": hour(0, 4), "h1": hour(1, 4)}
    _stream, feed, seen = _feed(("h0", "h1"), tables, lookback=4, batch=4, seed=7)
    batches = _batches(feed)
    _stream.close()
    assert [len(batch) for batch in batches] == [4, 3]
    assert seen == ["h0", "h1"]
    stamps = [int(stamp) for batch in batches for stamp in batch.open_time_ms]
    assert any(stamp < HOUR for stamp in stamps)
    assert any(stamp >= HOUR for stamp in stamps)
    opened = int(np.flatnonzero(batches[0].open_time_ms == HOUR)[0])
    assert np.isnan(batches[0].features[opened]).all()
    assert batches[0].valid[opened].tolist() == [True, True, True, True]
    row = int(np.flatnonzero(batches[0].open_time_ms == STEP)[0])
    assert batches[0].ref[row] == BASE / 1e8
    assert batches[0].close[row] == (BASE + 10_000) / 1e8


def test_resume_skips_rows_already_taken_and_does_not_advance_the_ring():
    rows = [flat(2, index * STEP, BASE + index * 100) for index in range(7)]
    tables = {"h0": table(rows, lane0="time")}
    _stream, feed, _seen = _feed(("h0",), tables, lookback=4, batch=2, seed=11, mark=lambda candle: candle.close)
    first = next(feed)
    state = feed.resume_state()
    assert state.hour == 0
    assert state.skip == 2
    assert state.taken == 1
    assert state.rings[2].last_time == 2 * STEP
    assert int(state.rings[2].filled) == 3
    assert state.rings[2].valid.tolist() == [False, True, True, True]
    rest = _batches(feed)
    _stream.close()
    _stream2, resumed, seen = _resume(("h0",), tables, state, lookback=4, batch=2, mark=lambda candle: candle.close)
    # The restored ring is the one already past the taken rows.
    assert resumed._rings[2].last_time == 2 * STEP
    assert resumed._rings[2].filled == 3
    resumed_batches = _batches(resumed)
    assert len(resumed_batches) == len(rest)
    for left, right in zip(rest, resumed_batches):
        _same(left, right)
    # Skipping did not push the taken candles again: the next target is still one step later.
    assert 2 * STEP not in resumed_batches[0].open_time_ms.tolist()
    assert STEP not in resumed_batches[0].open_time_ms.tolist()
    for batch in (first, *resumed_batches):
        for index in range(len(batch)):
            assert batch.label[index] == batch.close[index]
    _stream2.close()
    assert seen == ["h0"]


def test_resume_does_not_double_count_the_index_hour():
    def quiet(index):
        stamp = index * HOUR
        rows = [flat(9, stamp), flat(9, stamp + STEP)]
        rows += [moving(2, stamp + step * STEP, step) for step in range(5)]
        return table(rows)

    def traded(index):
        stamp = index * HOUR
        return table(
            [
                flat(9, stamp),
                (9, stamp + STEP, BASE, BASE + 20, BASE + 1),
                *[moving(2, stamp + (step + 2) * STEP, step) for step in range(5)],
            ]
        )

    tokens = ("h0", "h1", "h2")
    tables = {"h0": quiet(0), "h1": traded(1), "h2": traded(2)}
    stream, feed, _seen = _feed(tokens, tables, lookback=4, batch=5)
    batches = []
    state = None
    while True:
        try:
            batches.append(next(feed))
        except StopIteration:
            break
        if state is None and feed.resume_state().hour == 1 and feed.resume_state().skip == 0:
            state = feed.resume_state()
    assert state is not None
    assert len(state.tick.spans[9]) == 1
    assert len(state.tick.spans[2]) == 1
    assert 9 not in state.tick.stuck
    assert state.tick.stuck == frozenset()
    full = stream.tick_state()
    stream.close()
    resumed_stream, resumed, seen = _resume(tokens, tables, state, lookback=4, batch=5)
    resumed_batches = _batches(resumed)
    assert "h0" not in seen
    assert resumed_stream.tick_state().spans == full.spans
    assert resumed_stream.tick_state().ticks == full.ticks
    assert resumed_stream.tick_state().closes == full.closes
    assert resumed_stream.tick_state().stuck == frozenset()
    assert any(9 in batch.symbol.tolist() for batch in resumed_batches)
    assert [len(batch) for batch in resumed_batches] == [len(batch) for batch in batches[1:]]
    for left, right in zip(batches[1:], resumed_batches):
        _same(left, right)
    resumed_stream.close()


def test_a_wrapped_ring_snapshots_the_logical_window_and_restores_it():
    from orion.ingress.nebula.feed.ring import Ring

    ring = Ring(4, width=1)
    for value in range(6):
        ring.push(value * STEP, float(value), np.array([float(value)]))
    snap = ring.snapshot()
    assert snap.features.shape == (4, 1)
    assert snap.features[:, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert snap.valid.tolist() == [True, True, True, True]
    fresh = Ring(4, width=1)
    fresh.restore(snap)
    viewed, valid = fresh.view()
    assert viewed[:, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert valid.tolist() == [True, True, True, True]
    fresh.restart(99, 7.0, np.array([7.0]))
    restarted, restarted_valid = fresh.view()
    assert restarted[:, 0].tolist() == [0.0, 0.0, 0.0, 7.0]
    assert restarted_valid.tolist() == [False, False, False, True]
    fresh.push(99 + STEP, 8.0, np.array([8.0]))
    fresh.cover(2, STEP)
    covered, covered_valid = fresh.view()
    assert covered[0, 0] == 7.0
    assert covered[1, 0] == 8.0
    assert np.isnan(covered[-2:, 0]).all()
    assert covered_valid.tolist() == [True, True, True, True]
    assert fresh.last_close is None
    assert fresh.last_time == 99 + 3 * STEP


def test_an_auxiliary_ring_stays_with_the_feature_slots():
    from orion.ingress.nebula.feed.ring import Ring

    ring = Ring(4, width=1, aux=1)
    for value in range(6):
        ring.push(value * STEP, float(value), np.array([float(value)]), np.array([float(value)]))
    viewed, valid = ring.view()
    assert viewed[:, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert ring.view_aux()[:, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert valid.tolist() == [True, True, True, True]
    snap = ring.snapshot()
    fresh = Ring(4, width=1, aux=1)
    fresh.restore(snap)
    assert fresh.view_aux()[:, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    bare = Ring(4, width=1)
    assert raises(ValueError, lambda: bare.restore(snap))
    assert raises(ValueError, lambda: fresh.restore(bare.snapshot()))
    wide = Ring(4, width=1, aux=2)
    assert raises(ValueError, lambda: wide.restore(snap))
    fresh.restart(99, 7.0, np.array([7.0]), np.array([7.0]))
    assert fresh.view()[0][:, 0].tolist() == [0.0, 0.0, 0.0, 7.0]
    assert np.isnan(fresh.view_aux()[:3, 0]).all()
    assert fresh.view_aux()[3, 0] == 7.0
    fresh.push(99 + STEP, 8.0, np.array([8.0]), np.array([8.0]))
    fresh.cover(2, STEP)
    covered, covered_valid = fresh.view()
    assert covered[:, 0].tolist()[:2] == [7.0, 8.0]
    assert np.isnan(covered[-2:, 0]).all()
    assert covered_valid.tolist() == [True, True, True, True]
    assert np.isnan(fresh.view_aux()[-2:, 0]).all()
    assert fresh.view_aux()[:2, 0].tolist() == [7.0, 8.0]
    assert raises(ValueError, lambda: fresh.push(99 + 4 * STEP, 9.0, np.array([9.0]), np.array([9.0, 9.0])))


def test_the_auxiliary_window_excludes_the_labeled_candle():
    calls = []

    def aux(candle):
        calls.append((int(candle.symbol), int(candle.open_time_ms)))
        return np.array([float(candle.open_time_ms)])

    rows = [
        flat(2, 0, BASE),
        flat(9, 0, BASE),
        flat(2, STEP, BASE + 100),
        flat(9, STEP, BASE + 100),
        flat(2, 3 * STEP, BASE + 200),
    ]
    stream, feed, _seen = _feed(("h0",), {"h0": table(rows, lane0="time")}, lookback=4, batch=8, aux=aux, aux_width=1)
    batches = _batches(feed)
    stream.close()
    assert calls == [(2, 0), (9, 0), (2, STEP), (9, STEP), (2, 3 * STEP)]
    batch = batches[0]
    assert batch.window_aux.shape == (len(batch), 4, 1)
    for index in range(len(batch)):
        stamp = int(batch.open_time_ms[index])
        finite = batch.window_aux[index, :, 0]
        finite = finite[np.isfinite(finite)]
        assert finite.size
        assert np.all(finite < stamp)
        assert stamp not in finite.tolist()
    hole = int(np.flatnonzero(batch.open_time_ms == 3 * STEP)[0])
    assert np.isnan(batch.window_aux[hole, 0, 0])
    assert batch.window_aux[hole, 1, 0] == 0
    assert batch.window_aux[hole, 2, 0] == STEP
    assert np.isnan(batch.window_aux[hole, 3, 0])


def test_mark_can_read_the_prefetched_hour_without_writing_the_ring():
    from orion.ingress.nebula.read import frame as frame_mod
    from orion.ingress.nebula.read.frame import hour_frames

    h1_rows = [
        moving(2, HOUR, 0),
        moving(2, HOUR, 5),
        moving(2, HOUR + STEP, 1),
    ]
    tables = {
        "h0": table([moving(2, step * STEP, step) for step in range(4)], lane0="time"),
        "h1": table(h1_rows, lane0="time"),
        "h2": table([moving(2, 2 * HOUR + step * STEP, step) for step in range(2)], lane0="time"),
    }
    seen_ahead = []

    def mark(candle, ahead=None):
        path = None if ahead is None else ahead()
        assert path is candle.ahead()
        stamp = int(candle.open_time_ms)
        if stamp < HOUR:
            assert "h2" not in seen
            assert seen.count("h1") == 1
            assert path is not None and path.token == "h1"
            assert len(path.series) == 1
            assert path.series[0].open_time_ms.tolist() == [HOUR, HOUR + STEP]
        seen_ahead.append(None if path is None else (path.token, path.hole, len(path.series)))
        if path is not None:
            assert not hasattr(path.series[0], "features")
        return stamp

    calls = {"n": 0}
    real = frame_mod.decode_feature_vec

    def wrapped(column):
        calls["n"] += 1
        return real(column)

    frame_mod.decode_feature_vec = wrapped
    stream = None
    try:
        stream, feed, seen = _feed(("h0", "h1", "h2"), tables, lookback=4, batch=8, mark=mark)
        batches = _batches(feed)
        assert calls["n"] == 3
    finally:
        frame_mod.decode_feature_vec = real
        if stream is not None:
            stream.close()
    assert ("h1", False, 1) in seen_ahead
    assert ("h2", False, 1) in seen_ahead
    assert any(item is None for item in seen_ahead)
    built, _trades = hour_frames(tables["h1"])
    assert len(built) == 1
    assert built[0].open_time_ms.tolist() == [HOUR, HOUR + STEP]
    kept = (BASE) / 1e8
    duplicate = (BASE + 5 * 10_000) / 1e8
    assert built[0].open[0] == kept
    assert duplicate not in built[0].open.tolist()
    for batch in batches:
        for index in range(len(batch)):
            stamp = int(batch.open_time_ms[index])
            lane = batch.features[index, :, 0]
            if stamp < HOUR:
                assert HOUR not in lane.tolist()
                assert HOUR + STEP not in lane.tolist()
            if stamp == HOUR:
                assert batch.open[index] == kept
                assert HOUR + STEP not in lane.tolist()
            assert batch.label[index] == stamp
    assert seen.count("h1") == 1
    assert seen.count("h2") == 1


def test_an_unread_lookahead_does_not_block_the_batch():
    import threading

    release = threading.Event()
    entered = threading.Event()
    tables = {
        "h0": table([moving(2, step * STEP, step) for step in range(4)], lane0="time"),
        "h1": table([moving(2, HOUR + step * STEP, step) for step in range(2)], lane0="time"),
    }

    def read(token):
        if token == "h1":
            entered.set()
            if not release.wait(2):
                raise TimeoutError(token)
        return tables[token]

    def mark(candle, ahead=None):
        assert ahead is not None
        return int(candle.open_time_ms)

    stream = Stream(("h0", "h1"), read)
    feed = Feed(stream, lookback=4, batch=2, mark=mark)
    box = {}

    def pull():
        try:
            box["batch"] = next(feed)
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=pull)
    thread.start()
    assert entered.wait(1)
    thread.join(0.3)
    finished = not thread.is_alive()
    release.set()
    thread.join(2)
    stream.close()
    assert finished
    assert not box.get("error"), box.get("error")
    assert len(box["batch"]) == 2


def test_a_one_argument_mark_still_receives_one_candle():
    class Mark:
        def __init__(self):
            self.paths = []

        def __call__(self, candle):
            self.paths.append(candle.ahead())
            return int(candle.close)

    mark = Mark()
    tables = {
        "h0": table([moving(2, step * STEP, step) for step in range(3)], lane0="time"),
        "h1": table([moving(2, HOUR + step * STEP, step) for step in range(2)], lane0="time"),
    }
    stream, feed, seen = _feed(("h0", "h1"), tables, lookback=4, batch=8, mark=mark)
    try:
        _batches(feed)
    finally:
        stream.close()
    assert mark.paths
    assert any(path is not None and path.token == "h1" and path.series for path in mark.paths)
    assert seen.count("h1") == 1


def _aux_books():
    books = {}

    def aux(candle):
        hour = int(candle.open_time_ms) // HOUR
        key = (int(candle.symbol), hour)
        count = books.get(key, 0)
        books[key] = count + 1
        return np.array(
            [float(candle.open), float(candle.high), float(candle.low), float(candle.close), float(count)],
            dtype=np.float64,
        )

    return aux


def test_resume_with_aux_rebuilds_the_same_window():
    start = HOUR - 6 * STEP
    tables = {
        "h0": table([moving(2, start + step * STEP, step) for step in range(6)], lane0="time"),
        "h1": table([moving(2, HOUR + step * STEP, 100 + step) for step in range(6)], lane0="time"),
    }
    tokens = ("h0", "h1")

    def mark(candle):
        return int(candle.open_time_ms)

    full_stream, full_feed, _full_seen = _feed(
        tokens, tables, lookback=4, batch=2, seed=5, mark=mark, aux=_aux_books(), aux_width=5
    )
    full = _batches(full_feed)
    full_stream.close()
    stream, feed, _seen = _feed(
        tokens, tables, lookback=4, batch=2, seed=5, mark=mark, aux=_aux_books(), aux_width=5
    )
    taken = []
    state = None
    while True:
        try:
            taken.append(next(feed))
        except StopIteration:
            break
        point = feed.resume_state()
        if point.hour == 1 and point.skip > 0:
            state = point
            break
    assert state is not None
    assert state.rings[2].aux is not None
    plain_stream, plain_feed, _plain_seen = _feed(tokens, tables, lookback=4, batch=2, seed=5, mark=mark)
    plain_taken = []
    plain = None
    for _batch in taken:
        plain_taken.append(next(plain_feed))
        plain = plain_feed.resume_state()
    assert plain is not None
    assert plain.hour == state.hour
    assert plain.skip == state.skip
    assert plain.taken == state.taken
    assert plain.seed == state.seed
    assert plain.rings[2].aux is None
    assert np.allclose(plain.rings[2].features, state.rings[2].features, equal_nan=True)
    assert np.array_equal(plain.rings[2].valid, state.rings[2].valid)
    for left, right in zip(taken, plain_taken):
        assert np.array_equal(left.symbol, right.symbol)
        assert np.array_equal(left.open_time_ms, right.open_time_ms)
        assert np.allclose(left.features, right.features, equal_nan=True)
        assert np.array_equal(left.valid, right.valid)
    resumed_stream, resumed, seen = _resume(
        tokens, tables, state, lookback=4, batch=2, mark=mark, aux=_aux_books(), aux_width=5
    )
    resumed_batches = _batches(resumed)
    assert "h0" not in seen
    assert resumed_batches
    for left, right in zip(full[len(taken) :], resumed_batches):
        _same(left, right)
    assert len(resumed_batches) == len(full) - len(taken)
    plain_stream2, plain_resumed, _plain_seen2 = _resume(tokens, tables, plain, lookback=4, batch=2, mark=mark)
    plain_rest = _batches(plain_resumed)
    assert [batch.open_time_ms.tolist() for batch in plain_rest] == [batch.open_time_ms.tolist() for batch in resumed_batches]
    assert [batch.symbol.tolist() for batch in plain_rest] == [batch.symbol.tolist() for batch in resumed_batches]
    for left, right in zip(plain_rest, resumed_batches):
        assert np.allclose(left.features, right.features, equal_nan=True)
        assert np.array_equal(left.valid, right.valid)
        assert list(left.label) == list(right.label)
    prior_open = (BASE + 5 * 10_000) / 1e8
    second_open = (BASE + 101 * 10_000) / 1e8
    saw_prior = False
    saw_second = False
    for batch in resumed_batches:
        opens = batch.window_aux[:, :, 0]
        counts = batch.window_aux[:, :, 4]
        if np.isclose(opens, prior_open, rtol=0, atol=1e-6).any():
            saw_prior = True
        hit = np.isclose(opens, second_open, rtol=0, atol=1e-6)
        if hit.any():
            assert np.all(counts[hit] == 1.0)
            saw_second = True
    assert saw_prior and saw_second
    full_features, full_valid = full_feed._rings[2].view()
    resumed_features, resumed_valid = resumed._rings[2].view()
    assert np.allclose(full_features, resumed_features, equal_nan=True)
    assert np.array_equal(full_valid, resumed_valid)
    assert np.allclose(full_feed._rings[2].view_aux(), resumed._rings[2].view_aux(), equal_nan=True)
    bad = Stream(
        tokens,
        reader(tables, []),
        start=state.hour,
        excluded=state.tick.stuck,
        last_trade_ms=state.last_trade_ms,
        tick=state.tick,
    )
    try:
        caught = raises(
            FeedError,
            lambda: Feed(bad, lookback=4, batch=2, aux=lambda candle: np.zeros(1), aux_width=1, resume=state),
        )
    finally:
        bad.close()
    assert "aux" in str(caught).lower()
    stream.close()
    plain_stream.close()
    resumed_stream.close()
    plain_stream2.close()


def test_collate_keeps_hours_in_order_and_shuffles_inside_the_hour():
    from orion.ingress.nebula.feed.batch import Row, collate

    def row(hour, symbol, stamp):
        return Row(
            hour,
            symbol,
            stamp,
            np.zeros((2, 216)),
            np.ones(2, dtype=bool),
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            None,
        )

    rows = [row(0, 2, 1), row(0, 7, 2), row(1, 2, 3), row(1, 7, 4)]
    swapped = False
    for seed in range(30):
        batch, _seed = collate(rows, seed)
        times = [int(stamp) for stamp in batch.open_time_ms]
        assert set(times[:2]) == {1, 2}, seed
        assert set(times[2:]) == {3, 4}, seed
        if int(batch.symbol[0]) == 7:
            swapped = True
    assert swapped
    aux = np.zeros((2, 1))
    with_aux = [row(0, 2, 1), row(0, 7, 2)]
    for item in with_aux:
        item.window_aux = aux
    stacked, _seed = collate(with_aux, 0)
    assert stacked.window_aux.shape == (2, 2, 1)
    mixed = [row(0, 2, 1), row(0, 7, 2)]
    mixed[0].window_aux = aux
    assert raises(ValueError, lambda: collate(mixed, 0))
    other = np.zeros((2, 2))
    mismatch = [row(0, 2, 1), row(0, 7, 2)]
    mismatch[0].window_aux = aux
    mismatch[1].window_aux = other
    assert raises(ValueError, lambda: collate(mismatch, 0))


def test_a_batch_across_hours_keeps_the_earlier_hour_first():
    tables = {
        "h0": table([moving(2, step * STEP, step) for step in range(4)], lane0="time"),
        "h1": table([moving(2, (4 + step) * STEP, step) for step in range(4)], lane0="time"),
    }
    _stream, feed, _seen = _feed(("h0", "h1"), tables, lookback=4, batch=4, seed=1)
    batches = _batches(feed)
    _stream.close()
    first = [int(stamp) for stamp in batches[0].open_time_ms]
    assert first[-1] == 4 * STEP
    assert set(first[:-1]) == {STEP, 2 * STEP, 3 * STEP}


def test_a_symbol_released_this_hour_is_still_logged_as_tick():
    hour0 = table(
        [flat(9, 0), flat(9, STEP)] + [moving(2, step * STEP, step) for step in range(5)],
        lane0="time",
    )
    hour1 = table(
        [flat(9, HOUR), (9, HOUR + STEP, BASE, BASE + 20, BASE + 1), moving(2, HOUR + 2 * STEP, 1)],
        lane0="time",
    )
    hour2 = table(
        [
            flat(9, 2 * HOUR),
            (9, 2 * HOUR + STEP, BASE, BASE + 20, BASE + 1),
            moving(2, 2 * HOUR + 2 * STEP, 2),
        ],
        lane0="time",
    )
    stream, feed, _seen = _feed(
        ("h0", "h1", "h2"),
        {"h0": hour0, "h1": hour1, "h2": hour2},
        lookback=4,
        batch=8,
    )
    batches = _batches(feed)
    stream.close()
    reasons = {gap.symbol: gap.reason for gap in feed.gaps}
    assert reasons[9] == "tick"
    released = [
        int(stamp)
        for batch in batches
        for stamp, symbol in zip(batch.open_time_ms, batch.symbol)
        if int(symbol) == 9 and int(stamp) >= 2 * HOUR
    ]
    assert released


def test_a_tick_hidden_symbol_is_not_logged_as_absent():
    hour0 = table(
        [flat(9, 0), flat(9, STEP)]
        + [moving(7, step * STEP, step) for step in range(4)]
        + [moving(2, step * STEP, step) for step in range(4)],
        lane0="time",
    )
    hour1 = table([moving(2, (4 + step) * STEP, step) for step in range(4)], lane0="time")
    _stream, feed, _seen = _feed(("h0", "h1"), {"h0": hour0, "h1": hour1}, lookback=4, batch=8)
    _batches(feed)
    _stream.close()
    reasons = {gap.symbol: gap.reason for gap in feed.gaps}
    assert reasons[9] == "tick"
    assert reasons[7] == "absent"


def test_a_middle_holdout_gap_names_the_holdout(tmp_path):
    import json

    from orion.ingress.nebula.logger import Log

    path = tmp_path / "ingress.jsonl"
    log = Log(path)
    seen = []
    hour0 = table([moving(2, index * STEP, index) for index in range(5)], lane0="time")
    later = table([moving(2, index * STEP, index) for index in (5, 6)], lane0="time")
    stream = Stream(
        ("h0", "hold-a", "hold-b", "h2"),
        reader({"h0": hour0, "h2": later}, seen),
        holdout={"hold-a", "hold-b"},
        log=log,
    )
    feed = Feed(stream, lookback=4, batch=8, log=log)
    _batches(feed)
    stream.close()
    assert "hold-a" not in seen and "hold-b" not in seen
    gaps = [line for line in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()) if line["kind"] == "gap"]
    assert len(gaps) == 1
    assert gaps[0]["token"] == "hold-a"
    assert gaps[0]["reason"] == "holdout"
    assert gaps[0]["later_ms"] is None


def test_a_trailing_holdout_drops_the_waiting_row(tmp_path):
    import json

    from orion.ingress.nebula.logger import Log

    path = tmp_path / "ingress.jsonl"
    log = Log(path)
    seen = []
    hour0 = table([moving(2, index * STEP, index) for index in range(5)], lane0="time")
    stream = Stream(("h0", "hold"), reader({"h0": hour0}, seen), holdout={"hold"}, log=log)
    feed = Feed(stream, lookback=4, batch=8, log=log)
    batches = _batches(feed)
    stream.close()
    assert "hold" not in seen
    assert stream.trailed_holdout == "hold"
    noted = [gap for gap in feed.gaps if gap.reason == "holdout" and gap.symbol == 2]
    assert len(noted) == 1
    assert noted[0].earlier_ms == 4 * STEP
    assert noted[0].later_ms is None
    assert {int(stamp) for stamp in batches[0].open_time_ms} == {STEP, 2 * STEP, 3 * STEP, 4 * STEP}
    gaps = [line for line in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()) if line["kind"] == "gap"]
    assert len(gaps) == 1
    assert gaps[0]["token"] == "hold"
    assert gaps[0]["reason"] == "holdout"
    assert gaps[0]["later_ms"] is None

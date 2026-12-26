import torch

from orion.models.cosmo.interpret import Message
import orion.orchestration.along as along
from orion.orchestration.along import _follow


def _deal(rows: list[tuple[int, float, float]]) -> list[Message]:
    return [Message(1, "deal", stamp, price, "", size) for stamp, price, size in rows]


def test_silence_ranks_below_a_short_walk_when_naming_was_possible():
    from orion.models.cosmo.hound.net import Net
    from orion.models.cosmo.tape import Tape
    from orion.models.cosmo.turn import Turn
    from orion.orchestration.along import _graded

    net = Net()
    net.fit_vocab()
    turn = Turn(1, 1000, 1.0, 1000, 1.0, 0, 1.0)
    graded, _example, _walks = _graded(net, [], Tape(), [], turn, 200)
    assert len(graded) == 1
    assert all(item[2] == "sit" for item in graded)
    assert all(item[1] == -4.0 for item in graded)
    closed = Turn(1, 100, 1.0, 150, 1.0, 0, 1.0)
    quiet, _example, _walks = _graded(net, [], Tape(), [], closed, 200)
    assert all(item[1] == 0.0 for item in quiet)


def test_a_short_move_has_no_mark():
    first = [
        Message(1, "depth", 0, 10.0, "bid", 1.0),
        Message(1, "depth", 0, 12.0, "ask", 1.0),
        Message(1, "depth", 50, 10.0, "bid", 0.0),
        Message(1, "depth", 50, 14.0, "bid", 1.0),
        Message(1, "depth", 50, 12.0, "ask", 0.0),
        Message(1, "depth", 50, 16.0, "ask", 1.0),
    ]
    second = [
        Message(1, "depth", 400, 14.0, "bid", 0.0),
        Message(1, "depth", 400, 10.0, "bid", 1.0),
        Message(1, "depth", 400, 16.0, "ask", 0.0),
        Message(1, "depth", 400, 12.0, "ask", 1.0),
        Message(1, "depth", 600, 10.0, "bid", 0.0),
        Message(1, "depth", 600, 9.0, "bid", 1.0),
        Message(1, "depth", 600, 12.0, "ask", 0.0),
        Message(1, "depth", 600, 11.0, "ask", 1.0),
    ]
    ride = _follow(iter(first + second), 1, 200, 1.0, 1e-3, None)
    assert ride.rows == len(first) + len(second)
    assert ride.turns == 1
    assert ride.hits == 0


def test_a_group_moves_by_the_distance_from_its_mean():
    depth = [
        Message(1, "depth", 0, 10.0, "bid", 1.0),
        Message(1, "depth", 0, 12.0, "ask", 1.0),
        Message(1, "depth", 300, 10.0, "bid", 0.0),
        Message(1, "depth", 300, 14.0, "bid", 1.0),
        Message(1, "depth", 300, 12.0, "ask", 0.0),
        Message(1, "depth", 300, 16.0, "ask", 1.0),
        Message(1, "depth", 400, 14.0, "bid", 0.0),
        Message(1, "depth", 400, 10.0, "bid", 1.0),
        Message(1, "depth", 400, 16.0, "ask", 0.0),
        Message(1, "depth", 400, 12.0, "ask", 1.0),
        Message(1, "depth", 600, 10.0, "bid", 0.0),
        Message(1, "depth", 600, 9.0, "bid", 1.0),
        Message(1, "depth", 600, 12.0, "ask", 0.0),
        Message(1, "depth", 600, 11.0, "ask", 1.0),
    ]
    deal = _deal([(0, 20.0, 1.0), (300, 21.0, 1.0), (600, 19.0, 1.0)])
    mixed = sorted(deal + depth, key=lambda row: (row.recv_ms, 0 if row.stream == "depth" else 1))
    ride = _follow(iter(mixed), 1, 200, 1.0, 1e-3, None, keep=None)
    assert ride.turns == 1
    assert ride.steps == 1


def test_a_draw_can_build_a_price():
    from orion.models.cosmo.grammar import order, render, vocab
    from orion.models.cosmo.hound.pick import price_draw

    names = vocab()

    def score(prefix):
        raw = [-100.0] * len(names)
        if prefix == ():
            raw[names.index("hold")] = 50.0
        elif prefix == ("hold",):
            raw[names.index("book")] = 50.0
        elif prefix == ("hold", "book"):
            raw[names.index("below")] = 50.0
        return raw

    assert render(order(price_draw(score))) == "hold(book,below)"


def test_a_thought_can_be_a_sentence_that_is_not_a_price():
    from orion.models.cosmo.grammar import order, render, vocab
    from orion.models.cosmo.hound.pick import draw

    names = vocab()

    def score(prefix):
        raw = [-100.0] * len(names)
        if prefix == ():
            raw[names.index("not")] = 50.0
        elif prefix == ("not",):
            raw[names.index("deal")] = 50.0
        return raw

    assert render(order(draw(score, price=False))) == "not(deal)"


def test_the_line_reads_the_column_that_arrived_on_the_clock():
    from orion.models.cosmo.grammar import parse
    from orion.models.cosmo.interpret import numbers_at

    ticker = [Message(1, "ticker", 0, 11.0, "", None, (("bid1", 10.5),), (("zone", "UTC"),))]
    first = [
        Message(1, "depth", 0, 10.0, "bid", 1.0),
        Message(1, "depth", 0, 12.0, "ask", 1.0),
        Message(1, "depth", 50, 10.0, "bid", 0.0),
        Message(1, "depth", 50, 14.0, "bid", 1.0),
        Message(1, "depth", 50, 12.0, "ask", 0.0),
        Message(1, "depth", 50, 16.0, "ask", 1.0),
    ]
    second = [
        Message(1, "depth", 400, 14.0, "bid", 0.0),
        Message(1, "depth", 400, 10.0, "bid", 1.0),
        Message(1, "depth", 400, 16.0, "ask", 0.0),
        Message(1, "depth", 400, 12.0, "ask", 1.0),
        Message(1, "depth", 600, 10.0, "bid", 0.0),
        Message(1, "depth", 600, 9.0, "bid", 1.0),
        Message(1, "depth", 600, 12.0, "ask", 0.0),
        Message(1, "depth", 600, 11.0, "ask", 1.0),
    ]
    mixed = ticker + first + second
    seen = []
    real = along._graded

    def spy(net, context, tape, path, turn, hold_ms, tick=1.0, greedy=False):
        seen.append(numbers_at(parse("ticker_bid1"), tape, [0]))
        return real(net, context, tape, path, turn, hold_ms, tick, greedy)

    along._graded = spy
    try:
        ride = _follow(iter(mixed), 1, 200, 1.0, 1e-3, None)
    finally:
        along._graded = real
    assert ride.turns == 1
    assert seen == [[10.5]]


def test_a_clock_column_stays_an_integer():
    from orion.models.cosmo.path import _message
    import pyarrow as pa

    table = pa.table({"symbol_id": [187], "recv_ms": [100], "price": [4.2], "ts_ns": [1796499300138000000]})
    row = _message(table, 0, 187, "fair", 100)
    assert dict(row.columns)["ts_ns"] == 1796499300138000000
    assert isinstance(dict(row.columns)["ts_ns"], int)


def test_the_log_shows_the_group_the_trail_and_the_spoken_chain():
    depth = [
        Message(1, "depth", 0, 10.0, "bid", 1.0),
        Message(1, "depth", 0, 12.0, "ask", 1.0),
        Message(1, "depth", 300, 10.0, "bid", 0.0),
        Message(1, "depth", 300, 14.0, "bid", 1.0),
        Message(1, "depth", 300, 12.0, "ask", 0.0),
        Message(1, "depth", 300, 16.0, "ask", 1.0),
        Message(1, "depth", 400, 14.0, "bid", 0.0),
        Message(1, "depth", 400, 10.0, "bid", 1.0),
        Message(1, "depth", 400, 16.0, "ask", 0.0),
        Message(1, "depth", 400, 12.0, "ask", 1.0),
        Message(1, "depth", 600, 10.0, "bid", 0.0),
        Message(1, "depth", 600, 9.0, "bid", 1.0),
        Message(1, "depth", 600, 12.0, "ask", 0.0),
        Message(1, "depth", 600, 11.0, "ask", 1.0),
    ]
    deal = _deal([(0, 20.0, 1.0), (300, 21.0, 1.0), (600, 19.0, 1.0)])
    mixed = sorted(deal + depth, key=lambda row: (row.recv_ms, 0 if row.stream == "depth" else 1))
    seen = []
    real_graded = along._graded
    along._graded = lambda net, context, tape, path, turn, hold_ms, tick=1.0, greedy=True: ([
        ((("depth",), ("book",), ("deal",)), 0.0, "depth book deal hit"),
    ], "depth book deal hit", [([], None, [])])
    real_teach = along._teach_task
    along._teach_task = lambda *_args, **_kwargs: True
    try:
        ride = _follow(iter(mixed), 1, 200, 1.0, 1e-3, seen.append, keep=None)
    finally:
        along._graded = real_graded
        along._teach_task = real_teach
    assert ride.steps == 1
    kinds = [row["event"] for row in seen]
    assert kinds[0] == "follow_start"
    assert "step" in kinds
    assert kinds[-1] == "follow_done"
    step = next(row for row in seen if row["event"] == "step")
    assert step["hit_n"] == 1
    assert step["miss_n"] == 0
    assert step["draws"] == ["depth book deal hit"]
    assert "trail_n" in step
    assert step["said"] == "depth book deal hit"


def test_an_empty_stream_stays_a_mask_on_the_farm_walk():
    depth = [
        Message(1, "depth", 0, 10.0, "bid", 1.0),
        Message(1, "depth", 0, 12.0, "ask", 1.0),
        Message(1, "depth", 50, 10.0, "bid", 0.0),
        Message(1, "depth", 50, 14.0, "bid", 1.0),
        Message(1, "depth", 50, 12.0, "ask", 0.0),
        Message(1, "depth", 50, 16.0, "ask", 1.0),
    ]
    seen = []
    ride = _follow(iter(depth), 1, 200, 1.0, 1e-3, seen.append)
    assert ride.rows == len(depth)
    done = next(row for row in seen if row["event"] == "follow_done")
    assert "index_price" in done["empty_streams"]
    assert "fair_price" in done["empty_streams"]
    assert done["streams"]["depth"] == len(depth)


def test_the_default_window_is_the_live_farm():
    import inspect
    from orion.orchestration.along import CHAMPIONS, along as walk_along

    assert inspect.signature(walk_along).parameters["window"].default is None
    assert len(CHAMPIONS) == 26
    assert CHAMPIONS[0] == 187
    assert 650 in CHAMPIONS


def _turn_book(symbol: int) -> list[Message]:
    depth = [
        Message(symbol, "depth", 0, 10.0, "bid", 1.0),
        Message(symbol, "depth", 0, 12.0, "ask", 1.0),
        Message(symbol, "depth", 300, 10.0, "bid", 0.0),
        Message(symbol, "depth", 300, 14.0, "bid", 1.0),
        Message(symbol, "depth", 300, 12.0, "ask", 0.0),
        Message(symbol, "depth", 300, 16.0, "ask", 1.0),
        Message(symbol, "depth", 400, 14.0, "bid", 0.0),
        Message(symbol, "depth", 400, 10.0, "bid", 1.0),
        Message(symbol, "depth", 400, 16.0, "ask", 0.0),
        Message(symbol, "depth", 400, 12.0, "ask", 1.0),
        Message(symbol, "depth", 600, 10.0, "bid", 0.0),
        Message(symbol, "depth", 600, 9.0, "bid", 1.0),
        Message(symbol, "depth", 600, 12.0, "ask", 0.0),
        Message(symbol, "depth", 600, 11.0, "ask", 1.0),
    ]
    deal = [Message(symbol, "deal", stamp, price, "", size) for stamp, price, size in ((0, 20.0, 1.0), (300, 21.0, 1.0), (600, 19.0, 1.0))]
    return sorted(deal + depth, key=lambda row: (row.recv_ms, 0 if row.stream == "depth" else 1))


def test_merge_keeps_receive_order_across_symbols():
    from orion.orchestration.along import _merge

    left = iter([Message(1, "deal", 10, 1.0, "", 1.0), Message(1, "deal", 30, 1.1, "", 1.0)])
    right = iter([Message(2, "deal", 20, 2.0, "", 1.0), Message(2, "deal", 30, 2.1, "", 1.0)])
    got = [(row.recv_ms, row.symbol) for row in _merge({1: left, 2: right})]
    assert got == [(10, 1), (20, 2), (30, 1), (30, 2)]


def test_two_symbols_learn_on_one_net_before_either_book_ends():
    seen = []
    real = along._graded

    def spy(net, context, tape, path, turn, hold_ms, tick=1.0, greedy=False):
        seen.append(tape.symbol)
        return real(net, context, tape, path, turn, hold_ms, tick, greedy)

    mixed = list(_merge_rows(_turn_book(1) + _turn_book(2)))
    along._graded = spy
    try:
        ride = _follow(iter(mixed), None, 200, 1.0, 1e-3, None, keep=None)
    finally:
        along._graded = real
    assert ride.turns == 2
    assert set(seen) == {1, 2}
    assert seen.index(1) < len(seen)
    assert seen.index(2) < len(seen)


def _merge_rows(rows: list[Message]) -> list[Message]:
    from orion.orchestration.along import _merge

    by_symbol: dict[int, list[Message]] = {}
    for row in rows:
        by_symbol.setdefault(row.symbol, []).append(row)
    return list(_merge({symbol: iter(items) for symbol, items in by_symbol.items()}))


def test_a_later_turn_print_does_not_hide_the_arrived_look():
    from orion.models.cosmo.hound.look import seal
    from orion.models.cosmo.tape import Tape
    from orion.orchestration.see import missing_look

    tape = Tape()
    message = Message(7, "deal", 10, 1.0, "", 1.0)
    tape.append(message)
    serial = tape._seq
    seal(tape, 10)
    tape.append(Message(7, "turn", 10, 0.1))
    tape.append(Message(7, "origin", 10, 1.0))
    tape.append(Message(7, "scale", 10, 0.01))
    seal(tape, 10)
    assert missing_look(tape, message, serial) == []
    assert missing_look(tape, message) != []
    assert serial in tape.serials["deal"]
    assert serial in tape.serials["deal_size"]


def test_a_follow_keeps_every_print():
    from orion.models.cosmo.config import BEAT_ROWS
    from orion.orchestration.along import _follow

    rows = [
        Message(1, "depth", 0, 10.0, "bid", 1.0),
        Message(1, "depth", 0, 12.0, "ask", 1.0),
    ]
    for stamp in range(1, 40):
        rows.append(Message(1, "deal", stamp * 30_000, 11.0, "", 1.0))
    assert len(rows) < BEAT_ROWS
    seen = []
    ride = _follow(iter(rows), 1, 200, 1.0, 1e-3, seen.append, keep=None)
    assert ride.turns == 0
    assert ride.rows == len(rows)
    done = next(row for row in seen if row["event"] == "follow_done")
    assert done["rows"] == len(rows)


def test_a_quiet_turn_writes_the_confirmed_leaves_onto_the_tape():
    from orion.models.cosmo.grammar import parse
    from orion.models.cosmo.interpret import at

    seen = []
    real = along._learn

    def spy(net, opt, anchor, tape, path, turn, context, hold_ms, tick, steps, hits, quiet, hours=None, greedy=False, hunt_walk=True):
        got = real(net, opt, anchor, tape, path, turn, context, hold_ms, tick, steps, hits, quiet, hours, greedy, hunt_walk)
        seen.append((at(parse("origin"), tape, turn.at - 200), at(parse("origin"), tape, turn.confirmed), turn.origin))
        return got

    along._learn = spy
    try:
        ride = _follow(iter(_turn_book(1)), 1, 200, 1.0, 1e-3, None, keep=None)
    finally:
        along._learn = real
    assert ride.turns == 1
    assert seen[0][0] is None
    assert seen[0][1] == seen[0][2]


def test_a_middle_hour_keeps_the_quote_and_takes_no_step():
    from orion.models.cosmo.hours import Hours

    hours = Hours((0, 100), (100, 200), (200, 1000), (1000, 2000))
    seen = []
    real = along._teach_task

    def spy(*_args, **_kwargs):
        seen.append(True)
        return real(*_args, **_kwargs)

    along._teach_task = spy
    try:
        ride = _follow(iter(_turn_book(1)), 1, 200, 1.0, 1e-3, None, keep=None, hours=hours)
    finally:
        along._teach_task = real
    assert ride.turns == 1
    assert ride.steps == 0
    assert ride.quote_turns == 1
    assert seen == []


def test_an_all_miss_group_still_moves_when_the_rest_differs():
    ride = _follow(iter(_turn_book(1)), 1, 200, 1.0, 1e-3, None, keep=None)
    assert ride.turns == 1
    assert ride.steps == 1
    assert ride.hits == 0


def test_the_judge_binds_the_stop_to_the_named_entry():
    from orion.models.cosmo.grammar import parse
    from orion.models.cosmo.tape import Tape
    from orion.models.cosmo.turn import Turn
    from orion.orchestration.along import _judge

    tape = Tape()
    tape.append(Message(1, "depth", 0, 10.0, "bid", 1.0))
    tape.append(Message(1, "depth", 0, 12.0, "ask", 1.0))
    tape.append(Message(1, "deal", 100, 12.0, "", 1.0))
    path = [(0, 11.0), (100, 12.0), (400, 13.0), (700, 12.0)]
    turn = Turn(1, 400, 13.0, 700, 11.0, 0, 1.0)
    flag, gap, entry_gap, stop_gap = _judge(tape, path, turn, (11.0, 11.0), 100, 200, 1.0)
    assert flag is None and gap == 3.0
    assert entry_gap == 3.0 and stop_gap == 3.0
    flag, gap, entry_gap, stop_gap = _judge(tape, path, turn, (12.0, 23.0), 100, 200, 1.0)
    assert flag is False
    assert 1.0 <= gap < 2.0
    flag, gap, entry_gap, stop_gap = _judge(tape, path, turn, (13.0, 12.0), 100, 200, 1.0)
    assert flag is None and gap == 3.0
    assert entry_gap == 3.0


def test_pretrain_teaches_the_task_only_when_the_coming_extreme_is_readable():
    from orion.models.cosmo.hound.fit import Anchor, reference
    from orion.models.cosmo.hound.net import Net
    from orion.models.cosmo.tape import Tape
    from orion.models.cosmo.turn import Turn
    from orion.orchestration.along import _learn

    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    anchor = Anchor(reference(net))
    tape = Tape()
    for message in _deal([(0, 11.0, 1.0), (400, 12.0, 1.0), (800, 11.0, 1.0)]):
        tape.append(message)
    turn = Turn(1, 400, 12.0, 800, 11.0, 0, 1.0)
    path = [(0, 11.0), (400, 12.0), (800, 11.0)]
    _steps, _hits, _quiet, _trail, _said, closed = _learn(net, opt, anchor, tape, path, turn, [], 200, 1.0, 0, 0, 0)
    assert closed["taught"] is True
    tape._sight = {}
    _steps, _hits, _quiet, _trail, _said, closed_again = _learn(net, opt, anchor, tape, path, turn, [], 200, 1.0, 0, 0, 0)
    assert closed_again["taught"] is True


def test_pretrain_keeps_the_proof_hour_out():
    from orion.models.cosmo.config import FARM_START
    from orion.orchestration.along import pretrain

    try:
        pretrain((FARM_START, FARM_START + 1000), (187,), 200, 1.0, 1e-3, None, None)
    except ValueError as err:
        assert "proof hour" in str(err)
    else:
        raise AssertionError("the proof hour stayed in pretrain")


def test_the_lasting_trail_keeps_the_grade_and_not_the_winning_pair():
    from orion.models.cosmo.trace.block import Block, SpanNote
    from orion.orchestration.along import _kept

    asked = [Block((("line", 100.0),), "learn", None, (), ("deal",), (SpanNote((), 12.0, None),), None, False, None, None, None, None)]
    kept = _kept(
        [
            (((("book",), True), (("ticker",), True)), -1.4, "book ticker miss"),
            (((("book",), True), (("book",), True)), -3.0, "book book failed"),
        ],
        [(asked, 100, []), ([], 100, [])],
    )
    assert kept[0] is asked[0]
    assert kept[-1].sentence == ()
    assert kept[-1].spans[0].score == -1.4
    assert all(block.sentence != ("book",) and block.sentence != ("ticker",) for block in kept)

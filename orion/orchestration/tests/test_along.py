import pyarrow as pa

import orion.orchestration.along as along
from orion.orchestration.along import _follow


def _depth(rows: list[tuple[int, int, float, float]]) -> pa.RecordBatch:
    return pa.table(
        {
            "symbol_id": [1] * len(rows),
            "recv_ms": [stamp for stamp, _side, _price, _size in rows],
            "side": [side for _stamp, side, _price, _size in rows],
            "price": [price for _stamp, _side, price, _size in rows],
            "qty": [size for _stamp, _side, _price, size in rows],
        }
    ).to_batches()[0]


def _deal(rows: list[tuple[int, float, float]]) -> pa.RecordBatch:
    return pa.table(
        {
            "symbol_id": [1] * len(rows),
            "recv_ms": [stamp for stamp, _price, _size in rows],
            "price": [price for _stamp, price, _size in rows],
            "qty": [size for _stamp, _price, size in rows],
        }
    ).to_batches()[0]


def test_a_silent_turn_keeps_every_draw_at_zero():
    from orion.models.cosmo.hound.net import Net
    from orion.models.cosmo.tape import Tape
    from orion.models.cosmo.turn import Turn
    from orion.orchestration.along import _graded

    net = Net()
    net.fit_vocab()
    turn = Turn(1, 1000, 1.0, 1000, 1.0, 0, 1.0)
    graded, _example = _graded(net, [], Tape(), [], turn, 200)
    assert len(graded) == 16
    assert all(reward == 0.0 for _sentences, reward, _said in graded)


def test_a_short_move_has_no_mark_and_takes_no_step():
    first = _depth([(0, 0, 10.0, 1.0), (0, 1, 12.0, 1.0), (50, 0, 10.0, 0.0), (50, 0, 14.0, 1.0), (50, 1, 12.0, 0.0), (50, 1, 16.0, 1.0)])
    second = _depth(
        [
            (400, 0, 14.0, 0.0),
            (400, 0, 10.0, 1.0),
            (400, 1, 16.0, 0.0),
            (400, 1, 12.0, 1.0),
            (600, 0, 10.0, 0.0),
            (600, 0, 9.0, 1.0),
            (600, 1, 12.0, 0.0),
            (600, 1, 11.0, 1.0),
        ]
    )
    ride = _follow(iter([("depth", first), ("depth", second)]), 1, 200, 1.0, 1e-3, None)
    assert ride.rows == first.num_rows + second.num_rows
    assert ride.turns == 1
    assert ride.steps == 0
    assert ride.hits == 0


def test_a_group_moves_by_the_distance_from_its_mean():
    depth = _depth(
        [
            (0, 0, 10.0, 1.0),
            (0, 1, 12.0, 1.0),
            (300, 0, 10.0, 0.0),
            (300, 0, 14.0, 1.0),
            (300, 1, 12.0, 0.0),
            (300, 1, 16.0, 1.0),
            (400, 0, 14.0, 0.0),
            (400, 0, 10.0, 1.0),
            (400, 1, 16.0, 0.0),
            (400, 1, 12.0, 1.0),
            (600, 0, 10.0, 0.0),
            (600, 0, 9.0, 1.0),
            (600, 1, 12.0, 0.0),
            (600, 1, 11.0, 1.0),
        ]
    )
    deal = _deal([(0, 20.0, 1.0), (300, 21.0, 1.0), (600, 19.0, 1.0)])
    seen = []
    real_steer = along.steer
    real_graded = along._graded

    def spy(net, opt, anchor, context, draws):
        seen.append(draws)
        return real_steer(net, opt, anchor, context, draws)

    along.steer = spy
    along._graded = lambda net, context, tape, path, turn, hold_ms: ([
        ((("depth",), ("book",), ("deal",)), 1.0, "depth book deal"),
        ((("hold", "book", "below"), ("book",), ("deal",)), 0.0, "hold(book,below) book deal"),
    ], "")
    try:
        ride = _follow(iter([("deal", deal), ("depth", depth)]), 1, 200, 1.0, 1e-3, None)
    finally:
        along.steer = real_steer
        along._graded = real_graded
    assert ride.turns == 1
    assert ride.steps == 1
    assert ride.hits == 1
    assert seen[0][0][0] == (("depth",), ("book",), ("deal",))
    assert seen[0][1][1] == 0.0
    assert ("turn",) not in seen[0][0][0]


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

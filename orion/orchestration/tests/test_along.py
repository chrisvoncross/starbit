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
    graded, _example, _gaze = _graded(net, [], Tape(), [], turn, 200)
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

    def spy(net, opt, anchor, context, draws, gaze=None):
        seen.append(draws)
        return real_steer(net, opt, anchor, context, draws, gaze)

    along.steer = spy
    along._graded = lambda net, context, tape, path, turn, hold_ms: ([
        ((("depth",), ("book",), ("deal",)), 1.0, "depth book deal"),
        ((("hold", "book", "below"), ("book",), ("deal",)), 0.0, "hold(book,below) book deal"),
    ], "", None)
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


def test_the_line_reads_the_column_that_arrived_on_the_clock():
    from orion.models.cosmo.grammar import parse
    from orion.models.cosmo.interpret import numbers_at

    ticker = pa.table(
        {"symbol_id": [1], "recv_ms": [0], "last_price": [11.0], "bid1": [10.5], "zone": ["UTC"]}
    ).to_batches()[0]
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
    seen = []
    real = along._graded

    def spy(net, context, tape, path, turn, hold_ms):
        seen.append(numbers_at(parse("ticker_bid1"), tape, [0]))
        return real(net, context, tape, path, turn, hold_ms)

    along._graded = spy
    try:
        ride = _follow(iter([("ticker", ticker), ("depth", first), ("depth", second)]), 1, 200, 1.0, 1e-3, None)
    finally:
        along._graded = real
    assert ride.turns == 1
    assert seen == [[10.5]]


def test_a_ticker_row_keeps_every_column_and_a_missing_price_keeps_the_rest():
    from decimal import Decimal

    batch = pa.table(
        {
            "symbol_id": [187, 187],
            "recv_ms": [100, 200],
            "ts_ns": [1, 2],
            "last_price": [None, Decimal("5.0")],
            "fair_price": [Decimal("4.8"), Decimal("4.8")],
            "index_price": [Decimal("4.7"), Decimal("4.7")],
            "max_bid_price": [Decimal("4.9"), Decimal("4.9")],
            "min_ask_price": [Decimal("5.1"), Decimal("5.1")],
            "low_24": [Decimal("1"), Decimal("1")],
            "high_24": [Decimal("9"), Decimal("9")],
            "bid1": [Decimal("4.0"), Decimal("4.5")],
            "ask1": [Decimal("5.5"), Decimal("5.5")],
            "volume24": [10, 11],
            "hold_vol": [2, 2],
            "amount24": [Decimal("3.5"), Decimal("3.5")],
            "rise_fall_rate": [Decimal("0.01"), Decimal("0.01")],
            "rise_fall_value": [Decimal("0.2"), Decimal("0.2")],
            "funding_rate": [Decimal("0.0001"), Decimal("0.0001")],
            "zone": ["UTC", "UTC"],
            "rise_fall_rates": [[Decimal("0.1"), Decimal("0.2")], [Decimal("0.1")]],
            "rise_fall_rates_of_timezone": [[Decimal("0.3")], [Decimal("0.3")]],
        }
    ).to_batches()[0]
    rows = along._messages("ticker", batch, 187)
    assert len(rows) == 2
    blank, row = rows
    assert blank.recv_ms == 100
    assert blank.value is None
    assert dict(blank.columns)["bid1"] == 4.0
    assert dict(blank.rest)["rise_fall_rates"] == (0.1, 0.2)
    row = rows[1]
    assert row.recv_ms == 200
    assert row.value == 5.0
    assert row.size is None
    got = dict(row.columns)
    assert got["bid1"] == 4.5
    assert "last_price" not in got
    kept = dict(row.rest)
    assert kept["zone"] == "UTC"
    assert kept["rise_fall_rates"] == (0.1,)
    fund = pa.table(
        {
            "symbol_id": [187],
            "recv_ms": [100],
            "ts_ns": [9],
            "rate": [0.0001],
            "max_rate": [0.01],
            "min_rate": [-0.01],
            "next_settle_ms": [200],
            "funding_type": [1],
        }
    ).to_batches()[0]
    funded = along._messages("funding", fund, 187)[0]
    assert funded.stream == "funding"
    assert funded.value == 0.0001
    assert funded.size is None
    assert dict(funded.columns)["max_rate"] == 0.01
    fair = pa.table({"symbol_id": [187], "recv_ms": [100], "price": [4.2], "ts_ns": [3]}).to_batches()[0]
    priced = along._messages("fair_price", fair, 187)[0]
    assert priced.stream == "fair"
    assert priced.value == 4.2
    assert priced.size is None
    assert dict(priced.columns)["ts_ns"] == 3.0

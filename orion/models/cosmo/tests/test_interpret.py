import math

import pytest

from orion.models.cosmo.grammar import parse
from orion.models.cosmo.interpret import Message, at, interpret, numbers_at
from orion.models.cosmo.tape import Tape


def deal(at, value):
    return Message(7, "deal", at, value)


def depth(at, side, price, size):
    return Message(7, "depth", at, price, side, size)


def test_a_message_after_t_is_refused():
    with pytest.raises(ValueError):
        interpret(parse("deal"), [deal(300, 1.0)], 200)


def test_one_sentence_is_one_number():
    rows = [deal(100, 5.0), deal(140, 7.0)]
    assert interpret(parse("deal"), rows, 200) == 7.0
    later = rows + [deal(400, 11.0)]
    tape = Tape.from_messages(later)
    assert at(parse("deal"), tape, 200) == 7.0
    assert at(parse("sum(deal,time(deal))"), tape, 200) == interpret(parse("sum(deal,time(deal))"), rows, 200)
    assert interpret(parse("time(deal)"), rows, 200) == 60.0
    assert interpret(parse("plus(deal,deal)"), rows, 200) == 14.0


def test_size_is_the_quantity_and_the_price_stays_the_price():
    rows = [
        depth(50, "bid", 10.0, 1.0),
        depth(50, "ask", 12.0, 1.0),
        Message(7, "deal", 100, 5.0, "", 2.0),
        Message(7, "deal", 140, 7.0, "", 3.0),
        Message(7, "deal", 160, 8.0, "", 0.0),
    ]
    assert interpret(parse("deal"), rows, 200) == 8.0
    assert interpret(parse("size(deal)"), rows, 200) == 0.0
    assert interpret(parse("sum(deal,time(book))"), rows, 200) == 20.0
    assert interpret(parse("sum(size(deal),time(book))"), rows, 200) == 5.0


def test_the_mid_uses_resting_prices_and_zero_removes_one_price():
    rows = [
        depth(100, "bid", 10.0, 1.0),
        depth(100, "ask", 12.0, 1.0),
        depth(120, "bid", 10.0, 0.0),
        depth(120, "bid", 9.0, 1.0),
        deal(140, 7.0),
    ]
    assert interpret(parse("book"), rows, 200) == 10.5
    assert interpret(parse("distance(book,deal)"), rows, 200) == 3.5


def test_a_count_uses_only_values_after_a_known_moment():
    rows = [
        depth(100, "bid", 10.0, 1.0),
        depth(100, "ask", 12.0, 1.0),
        deal(80, 5.0),
        deal(120, 6.0),
        deal(160, 4.0),
        deal(180, 9.0),
    ]
    assert interpret(parse("count(deal,above,time(book))"), rows, 200) == 2.0
    assert interpret(parse("count(deal,below,time(book))"), rows, 200) == 1.0


def test_a_closed_gate_has_no_number():
    rows = [deal(100, 5.0), deal(140, 7.0)]
    assert interpret(parse("gate(time(deal),deal)"), rows, 200) == 7.0
    assert interpret(parse("gate(time(deal,deal),deal)"), rows, 200) is None


def test_sum_extreme_product_and_a_closed_count_can_open():
    rows = [
        depth(100, "bid", 10.0, 1.0),
        depth(100, "ask", 12.0, 1.0),
        deal(80, 5.0),
        deal(120, 6.0),
        deal(180, 9.0),
        Message(7, "turn", 90, 4.0),
    ]
    assert interpret(parse("sum(deal,time(book))"), rows, 200) == 15.0
    assert interpret(parse("extreme(deal,above,time(book))"), rows, 200) == 9.0
    assert interpret(parse("product(deal,deal)"), rows, 200) == 81.0
    assert interpret(parse("turn"), rows, 200) == 4.0
    quiet = [depth(100, "bid", 10.0, 1.0), depth(100, "ask", 12.0, 1.0), deal(80, 5.0)]
    assert interpret(parse("gate(not(count(deal,above,time(book))),deal)"), quiet, 200) == 5.0


def test_a_composed_sentence_is_a_series():
    rows = [
        depth(100, "bid", 10.0, 1.0),
        depth(100, "ask", 12.0, 1.0),
        deal(120, 6.0),
        deal(180, 9.0),
    ]
    assert interpret(parse("sum(distance(deal,book),time(book))"), rows, 200) == 7.0
    assert interpret(parse("extreme(distance(deal,book),above,time(book))"), rows, 200) == 5.0
    assert interpret(parse("extreme(distance(deal,book),below,time(book))"), rows, 200) == 2.0
    assert interpret(parse("first(deal,time(book))"), rows, 200) == 6.0
    assert interpret(parse("log(deal)"), rows, 200) == math.log(9.0)
    assert interpret(parse("root(deal)"), rows, 200) == 3.0
    assert interpret(parse("factor(product(log(deal),log(deal)),0.5)"), rows, 200) == 0.5 * math.log(9.0) ** 2
    earlier = [deal(100, 5.0), deal(140, 7.0), deal(180, 9.0)]
    assert interpret(parse("shift(deal,1)"), earlier, 200) == 7.0
    assert interpret(parse("shift(deal,2)"), earlier, 200) == 5.0
    assert interpret(parse("shift(deal,3)"), earlier, 200) is None
    assert interpret(parse("recur(deal,0.5)"), earlier, 200) == 7.5
    assert interpret(parse("recur(deal,1)"), earlier, 200) == 9.0
    assert interpret(parse("root(deal)"), [deal(100, -4.0)], 200) is None
    band = [deal(100, 5.0), deal(120, 3.0), deal(140, 4.0), deal(160, 2.0)]
    assert interpret(parse("hold(deal,below)"), band, 200) == 2.0
    assert interpret(parse("hold(deal,above)"), band, 200) == 5.0
    early = [deal(100, 5.0), deal(120, 0.0), deal(130, 0.0), deal(140, 0.0)]
    later = early + [deal(160, 9.0), Message(7, "turn", 180, 1.0)]
    assert interpret(parse("latch(not(deal),turn)"), early, 150) == 1.0
    assert interpret(parse("latch(not(deal),turn)"), later, 200) == 0.0
    assert interpret(parse("step(not(deal),turn,1,1,3)"), early, 150) == 3.0
    assert interpret(parse("step(not(deal),turn,1,1,3)"), later, 200) == 1.0
    both = [deal(100, 0.0), Message(7, "turn", 100, 1.0)]
    assert interpret(parse("latch(not(deal),turn)"), both, 100) == 0.0
    assert interpret(parse("step(not(deal),turn,1,1,3)"), both, 100) == 1.0
    negative = [deal(100, 2.0), deal(140, 5.0)]
    assert interpret(parse("log(relation(deal,plus(deal,deal),difference))"), negative, 200) is None


def test_a_window_over_a_sum_reads_the_column_once():
    rows = [depth(50, "bid", 10.0, 1.0), depth(50, "ask", 12.0, 1.0), deal(80, 5.0), deal(140, 7.0)]
    tape = Tape.from_messages(rows)
    term = parse("sum(plus(deal,time(depth)),time(book))")
    stamps = [80, 140, 200]
    expect = [at(term, tape, stamp) for stamp in stamps]
    import orion.models.cosmo.interpret as interpret

    def refuse(*_args, **_kwargs):
        raise AssertionError("a window reread the stamp")

    interpret.at = refuse
    try:
        assert numbers_at(term, tape, stamps) == expect
    finally:
        interpret.at = at


def test_many_stamps_read_one_series():
    rows = [
        depth(50, "bid", 10.0, 1.0),
        depth(50, "ask", 12.0, 1.0),
        deal(80, 5.0),
        deal(100, 9.0),
        deal(100, 4.0),
        deal(140, 7.0),
        deal(180, 2.0),
    ]
    tape = Tape.from_messages(rows)
    stamps = [40, 50, 80, 100, 120, 140, 180, 200]
    sentences = [
        "hold(deal,above)",
        "hold(plus(deal,time(depth)),below)",
        "extreme(deal,above,time(book))",
        "gate(plus(deal,time(depth)),deal)",
        "count(deal,above,time(book))",
        "first(deal,time(book))",
        "latch(not(deal),time(book))",
        "sum(plus(deal,time(depth)),time(book))",
        "extreme(plus(deal,time(depth)),above,time(book))",
        "extreme(plus(time(depth),deal),below,time(book))",
        "first(product(deal,time(depth)),time(book))",
        "count(distance(deal,time(depth)),above,time(book))",
        "sum(relation(deal,time(depth),difference),time(book))",
        "extreme(relation(deal,time(depth),ratio),above,time(book))",
        "count(relation(time(depth),deal,ratio),below,time(book))",
    ]
    for text in sentences:
        term = parse(text)
        got = numbers_at(term, tape, stamps)
        assert got == [at(term, tape, stamp) for stamp in stamps]


def test_a_column_stays_the_column():
    row = Message(
        7, "ticker", 100, 5.0, "", None,
        (("bid1", 4.5), ("fair_price", 4.8)),
        (("zone", "UTC"), ("rise_fall_rates", (0.1, 0.2))),
    )
    tape = Tape()
    tape.append(row)
    assert at(parse("ticker"), tape, 100) == 5.0
    assert at(parse("ticker_bid1"), tape, 100) == 4.5
    assert numbers_at(parse("ticker_bid1"), tape, [100]) == [4.5]
    assert at(parse("size(ticker)"), tape, 100) is None
    assert tape._rest["ticker"][0][1][0] == ("zone", "UTC")
    assert tape._rest["ticker"][0][1][1] == ("rise_fall_rates", (0.1, 0.2))
    tape.append(Message(7, "funding", 100, 0.0001, "", None, (("max_rate", 0.01),)))
    assert at(parse("funding"), tape, 100) == 0.0001
    assert at(parse("funding_max_rate"), tape, 100) == 0.01

import math

import pytest

from orion.models.cosmo.grammar import parse
from orion.models.cosmo.interpret import Message, interpret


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
    negative = [deal(100, 2.0), deal(140, 5.0)]
    assert interpret(parse("log(relation(deal,plus(deal,deal),difference))"), negative, 200) is None

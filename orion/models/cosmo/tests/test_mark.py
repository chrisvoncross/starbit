from orion.models.cosmo.grammar import parse
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.mark import follow, hit, lines, price


def test_three_readings_name_the_lines_and_silence_names_none():
    rows = [
        Message(7, "deal", 0, 10.0),
        Message(7, "depth", 0, 9.0, "bid", 1.0),
        Message(7, "depth", 0, 11.0, "ask", 1.0),
        Message(7, "deal", 100, 12.0),
        Message(7, "depth", 100, 9.0, "bid", 0.0),
        Message(7, "depth", 100, 11.0, "ask", 0.0),
        Message(7, "depth", 100, 10.0, "bid", 1.0),
        Message(7, "depth", 100, 12.0, "ask", 1.0),
    ]
    assert lines(parse("book"), parse("hold(deal,below)"), parse("deal"), rows, 100) == (11.0, 10.0, 12.0)
    assert lines(parse("deal"), parse("time(deal)"), parse("plus(deal,deal)"), rows, 100) is None
    assert lines(parse("size(deal)"), parse("turn"), parse("scale"), rows, 100) is None
    assert price(parse("deal")) and price(parse("book")) and price(parse("origin"))
    assert not price(parse("funding")) and not price(parse("size(deal)"))


def test_a_hit_trades_through_the_entry_and_the_exit_and_not_the_stop():
    path = [(100, 100.0), (400, 101.0), (500, 102.0), (800, 101.0)]
    assert hit(path, 100, 100.5, 99.0, 101.5, 500, 800) is True
    assert hit(path, 100, 100.5, 99.0, 103.0, 500, 800) is False
    pierced = [(100, 100.0), (250, 100.0), (400, 101.0), (500, 102.0), (800, 101.0)]
    assert hit(pierced, 100, 100.5, 100.2, 101.5, 500, 800) is False
    assert hit(path, 400, 100.5, 99.0, 101.5, 500, 800) is False
    assert hit([(100, 100.0), (400, 99.0), (500, 98.0), (800, 99.0)], 100, 99.5, 101.0, 98.5, 500, 800) is True


def test_a_chain_joins_the_exit_of_one_fire_to_the_entry_of_the_next():
    assert follow([(10.0, 9.0, 12.0)]) is None
    assert follow([(10.0, 9.0, 12.0), (12.0, 10.0, 14.0)]) == 1.0
    assert follow([(10.0, 9.0, 12.0), (11.0, 10.0, 14.0)]) == 0.0

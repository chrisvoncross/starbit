from orion.models.cosmo.grammar import parse
from orion.models.cosmo.interpret import Message, interpret


def test_a_gate_drops_the_point_where_the_condition_is_zero():
    rows = [
        Message(7, "scale", 50, 1.0),
        Message(7, "origin", 100, 0.0),
        Message(7, "deal", 110, 4.0),
        Message(7, "origin", 160, 1.0),
        Message(7, "deal", 160, 8.0),
    ]
    assert interpret(parse("sum(gate(origin,deal),time(scale))"), rows, 200) == 8.0

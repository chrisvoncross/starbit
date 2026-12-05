from orion.models.cosmo.interpret import Message
from orion.models.cosmo.turn import find, y_of, prices


def test_a_held_reversal_confirms_the_extreme():
    rows = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (600, 4), (700, 3), (800, 2), (900, 1))]
    turns = find(rows, q=2.0, hold_ms=200, tick=1.0)
    assert len(turns) == 1
    assert turns[0].at == 500
    assert turns[0].price == 5
    assert turns[0].confirmed == 900
    labeled = y_of(turns, prices(rows), 0, 200, 1.0)
    assert labeled is not None
    assert labeled[1] == 5
    assert y_of(turns, prices(rows), 100, 200, 1.0) is None
    quiet = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (700, 3), (5700, 3))]
    held = find(quiet, q=2.0, hold_ms=200, tick=1.0)
    assert len(held) == 1
    assert held[0].confirmed == 900
    assert held[0].origin == 0.0

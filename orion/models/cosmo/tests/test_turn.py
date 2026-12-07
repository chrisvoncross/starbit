from orion.models.cosmo.interpret import Message
from orion.models.cosmo.turn import Walk, find, find_points, prices


def test_a_held_reversal_confirms_the_extreme():
    rows = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (600, 4), (700, 3), (800, 2), (900, 1))]
    turns = find(rows, hold_ms=200, tick=1.0)
    assert len(turns) == 1
    assert turns[0].at == 500
    assert turns[0].price == 5
    assert turns[0].confirmed == 800
    quiet = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (700, 3), (5700, 3))]
    held = find(quiet, hold_ms=200, tick=1.0)
    assert len(held) == 1
    assert held[0].confirmed == 900
    assert held[0].origin == 0.0


def test_a_growing_path_confirms_the_same_turns():
    rows = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (600, 4), (700, 3), (800, 2), (900, 1))]
    whole = prices(rows)
    walk = Walk()
    walk.extend(whole[:7], 7, 200, 1.0)
    assert walk.turns == []
    walk.extend(whole, 7, 200, 1.0, closed=True)
    assert [(turn.at, turn.confirmed) for turn in walk.turns] == [(turn.at, turn.confirmed) for turn in find_points(whole, 7, 200, 1.0)]


def test_a_one_point_reversal_is_a_turn():
    rows = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (300, 0), (500, 0))]
    turns = find(rows, hold_ms=200, tick=1.0)
    assert len(turns) == 1
    assert turns[0].at == 100
    assert turns[0].price == 1
    assert turns[0].confirmed == 500

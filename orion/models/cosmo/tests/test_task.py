from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.read.grammar import parse, render
from orion.models.cosmo.read.interpret import at
from orion.models.cosmo.config import LEAD_MS, SLOTS
from orion.models.cosmo.task.mark import hit, holds, quote, task, task_tokens
from orion.models.cosmo.task.turn import Turn, Walk, advance, find, heading, held


def test_the_one_task_writing_matches_the_judge():
    assert SLOTS == 2 and LEAD_MS == 200
    assert tuple(render(sentence) for sentence in task()) == (
        "direction",
        "band(entry,peak,width,below)",
        "beyond(stop,peak,width,above)",
        "band(entry,peak,width,above)",
        "beyond(stop,peak,width,below)",
    )
    assert task_tokens()[0] == "hold"
    assert quote(True, 102.0, 1.0) == (102.0, 103.0)
    assert holds(101.5, 102.5, 102.0, True, 1.0)
    high = [(100, 100.0), (400, 101.0), (500, 102.0), (800, 101.0)]
    assert hit(high, 100, 101.5, 102.5, 500, 800, True, tick=1.0) is True
    assert hit(high, 300, 101.5, 102.5, 500, 800, True, tick=1.0) is True
    assert hit(high, 400, 101.5, 102.5, 500, 800, True, tick=1.0) is False
    assert hit(high, 100, 101.5, 102.5, 500, 800, True) is False
    turn = Turn(7, 500, 102.0, 800, 100.0, 100, 1.0)
    assert held(turn, 100) and held(turn, 300) and not held(turn, 400)


def test_a_held_reversal_confirms_the_extreme():
    rows = [Message(7, "deal", at, price) for at, price in ((0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (600, 4), (700, 3), (800, 2), (900, 1))]
    turns = find(rows, hold_ms=200, tick=1.0)
    assert len(turns) == 1
    assert turns[0].at == 500
    assert turns[0].price == 5
    assert turns[0].confirmed == 800
    assert parse("direction").grip == "direction"


def test_heading_reads_the_open_run_after_a_confirmed_turn():
    tape = Tape()
    tape.append(Message(7, "contract", 0, None, "", 0.0, (("price_unit", 1.0),)))
    for stamp, price in ((0, 0.0), (100, 1.0), (200, 2.0), (300, 3.0), (400, 4.0), (500, 5.0), (600, 4.0), (700, 3.0), (800, 2.0), (900, 1.0)):
        tape.append(Message(7, "deal", stamp, price))
        if stamp == 800:
            tape.append(Message(7, "turn", 800, 5.0))
            tape.append(Message(7, "origin", 800, 0.0))
    assert heading(tape, 900) == -1.0
    assert at(parse("direction"), tape, 900) == -1.0


def test_hold_finishes_on_the_living_clock_without_a_new_mid():
    tape = Tape()
    walker = Walk()
    tape.append(Message(7, "contract", 0, None, "", 0.0, (("price_unit", 1.0),)))
    rows = (
        Message(7, "deal", 0, 0.0),
        Message(7, "deal", 100, 1.0),
        Message(7, "deal", 200, 2.0),
        Message(7, "deal", 300, 1.0),
        Message(7, "ticker", 500, 1.0),
    )
    fresh = []
    for message in rows:
        _path, got = advance(tape, walker, message, 7)
        fresh.extend(got)
    assert len(fresh) == 1
    assert fresh[0].at == 200
    assert fresh[0].confirmed == 500
    assert heading(tape, 500) == -1.0

import pytest

from orion.models.cosmo.grammar import Term, parse, render


def test_a_written_number_round_trips_and_a_step_cannot_look_ahead():
    assert render(parse("factor(deal,0.50)")) == "factor(deal,0.5)"
    assert render(parse("shift(deal,1)")) == "shift(deal,1)"
    assert render(parse("recur(log(deal),-0.25)")) == "recur(log(deal),-0.25)"
    assert render(parse("root(deal)")) == "root(deal)"
    assert render(parse("hold(deal,below)")) == "hold(deal,below)"
    assert render(parse("latch(deal,turn)")) == "latch(deal,turn)"
    assert render(parse("step(not(deal),turn,0.02,0.020,0.2)")) == "step(not(deal),turn,0.02,0.02,0.2)"
    with pytest.raises(ValueError):
        parse("shift(deal,0)")
    with pytest.raises(ValueError):
        parse("shift(deal,-1)")
    with pytest.raises(ValueError):
        parse("factor(deal)")


def test_an_unknown_grip_is_refused_and_a_sentence_parses_back():
    with pytest.raises(ValueError):
        Term("extremum")
    with pytest.raises(ValueError):
        Term("count", (Term("book"), "above", Term("book")))
    sentence = "distance(book,deal)"
    assert render(parse(sentence)) == sentence

import pytest

from orion.models.cosmo.grammar import Term, parse, render


def test_an_unknown_grip_is_refused_and_a_sentence_parses_back():
    with pytest.raises(ValueError):
        Term("extremum")
    with pytest.raises(ValueError):
        Term("count", (Term("book"), "above", Term("book")))
    sentence = "distance(book,deal)"
    assert render(parse(sentence)) == sentence

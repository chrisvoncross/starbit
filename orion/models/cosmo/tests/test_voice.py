import pytest

from orion.models.cosmo.grammar import bodies, forget, parse
from orion.models.cosmo.interpret import Message, interpret
from orion.models.cosmo.voice.embed import carry
from orion.models.cosmo.voice.fold import body
from orion.models.cosmo.voice.run import accept, run


def test_a_body_returns_a_number_and_an_import_is_refused():
    source = "def body(series):\n    return series[-1][1]\n"
    assert run(source, ((10, 1.5), (20, 2.5)), 2.0) == 2.5
    with pytest.raises(ValueError):
        accept("import os\ndef body(series):\n    return 1\n")
    assert run("def body(series):\n    return None\n", ((10, 1.0),), 2.0) is None


def test_a_kept_body_is_a_grip_and_the_vector_names_none():
    source = "def body(series):\n    return series[-1][1]\n"
    body("flow", source)
    rows = [Message(7, "deal", 100, 4.0), Message(7, "deal", 140, 9.0)]
    try:
        assert "flow" in bodies()
        assert interpret(parse("flow(deal)"), rows, 200) == 9.0
    finally:
        forget()
    assert carry("flow(deal)", 4).shape == (4,)

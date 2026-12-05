from orion.models.cosmo.grammar import parse
from orion.models.cosmo.interpret import Message, interpret
from orion.models.cosmo.sweep import sweep


def test_one_pass_matches_one_sentence():
    rows = [Message(7, "deal", 100, 5.0), Message(7, "deal", 140, 7.0)]
    sentences = [parse("deal"), parse("plus(deal,deal)")]
    assert sweep(sentences, rows, 200) == [interpret(sentence, rows, 200) for sentence in sentences]

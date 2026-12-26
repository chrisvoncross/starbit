import torch

from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.read.grammar import allows, parse, render, vocab
from orion.models.cosmo.read.interpret import at, interpret
from orion.models.cosmo.voyager.search import read_sentence


def test_a_sentence_parses_and_reads_the_closed_tape():
    assert render(parse("distance(book,deal)")) == "distance(book,deal)"
    rows = [Message(7, "deal", 100, 5.0), Message(7, "deal", 140, 7.0)]
    assert interpret(parse("deal"), rows, 200) == 7.0
    tape = Tape.from_messages(rows + [Message(7, "deal", 400, 11.0)])
    assert at(parse("deal"), tape, 200) == 7.0
    assert "ask" not in vocab()
    assert allows("expr4", "deal")
    assert not allows("expr0", "plus")
    net = Net().to(torch.device("cuda"))
    reading = read_sentence(net, tape, 200)
    assert reading is None or render(parse(reading)) == reading
    assert read_sentence.__doc__
    from orion.models.cosmo.voyager.search import PLACES, _gpu_grammar
    table = _gpu_grammar(vocab(), torch.device("cuda"))
    assert table["legal"].shape[0] == len(PLACES)
    assert table["legal"].is_cuda

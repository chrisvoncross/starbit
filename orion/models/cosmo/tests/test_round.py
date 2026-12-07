from orion.models.cosmo.grammar import parse, vocab
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.islands import Islands
from orion.models.cosmo.looks import Looks
from orion.models.cosmo.round import exam, play


def _score(killed, legal):
    names = vocab()

    def score(_prefix):
        logits = [0.0] * len(names)
        logits[names.index("deal")] = legal
        logits[names.index("above")] = killed
        return logits

    return score


def test_ask_is_not_a_look_and_the_candidate_is_the_next_trial(tmp_path):
    book = Looks(tmp_path / "looks.json")
    islands = Islands(1, 2, tmp_path / "islands.json")
    hours = Hours((0, 10), (10, 20), (20, 30), (30, 40))
    rows = [Message(7, "deal", 1, 1.0)]

    def post(_url, _payload):
        return "sentence deal"

    blocks = play(blocks=[], messages=rows, hours=hours, score=_score(5.0, 1.0), islands=islands, book=book, usual={7: 1.0}, post=post, url="http://llm", model="qwen")
    assert blocks[0].ask and blocks[0].verdict is None
    assert blocks[1].verdict == "dead"
    assert book.middle == 0
    assert exam("stand", book, 0.1, 0.2) == "line"
    assert exam("other", book, 0.4, 0.2) == "soldier"


def test_a_pair_is_kept_when_price_trades_through_the_entry(tmp_path):
    book = Looks(tmp_path / "looks.json")
    islands = Islands(1, 2, tmp_path / "islands.json")
    hours = Hours((0, 1000), (1000, 2000), (2000, 4000), (4000, 5000))
    rows = [
        Message(7, "deal", 100, 10.0),
        Message(7, "deal", 400, 10.0),
        Message(7, "deal", 2000, 10.0),
        Message(7, "deal", 2100, 9.0),
        Message(7, "deal", 2300, 10.0),
        Message(7, "deal", 2500, 10.0),
        Message(7, "deal", 2600, 11.0),
        Message(7, "deal", 2800, 30.0),
        Message(7, "deal", 3000, 20.0),
        Message(7, "deal", 3200, 20.0),
    ]
    blocks = play(
        blocks=[],
        messages=rows,
        hours=hours,
        score=None,
        islands=islands,
        book=book,
        usual={},
        entry=parse("deal"),
        stop=parse("time(deal)"),
        exit=parse("plus(deal,deal)"),
        repeats=[0.0, 0.0],
    )
    assert blocks[-1].verdict == "kept"
    assert blocks[-1].spans[-1].score == (0.0 + 0.0 + 1.0) / 3

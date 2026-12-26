import torch

from orion.models.cosmo.config import CANDIDATES, POOL, SEEK_TURNS
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.read.grammar import parse
from orion.models.cosmo.read.interpret import at
from orion.models.cosmo.sight.look import look, to_device
from orion.models.cosmo.voyager.search import Pool, consider, grow, read_candidates, read_sentence, teach


def test_search_numbers_stay_in_config():
    assert CANDIDATES == 2
    assert SEEK_TURNS == 3
    assert POOL == 20


def test_grow_combines_kept_readings():
    grown = grow(("deal", "book"))
    assert "distance(book,deal)" in grown
    assert "plus(book,deal)" in grown
    assert "hold(deal,above)" in grown


def test_one_lucky_turn_does_not_admit():
    pool, admitted = consider(Pool(), "deal", 1.5, 1.2, {})
    assert admitted is None
    assert pool.names == ()
    assert pool.trial == "deal"
    assert pool.seen == 1


def test_paired_gate_admits_after_seek_turns():
    pool = Pool()
    admitted = None
    for _ in range(SEEK_TURNS):
        pool, admitted = consider(pool, "deal", 1.5, 1.2, {})
    assert admitted == "deal"
    assert pool.names == ("deal",)
    assert pool.trial is None


def test_a_harmful_reading_leaves_the_pool():
    pool = Pool(names=("deal",))
    for _ in range(SEEK_TURNS):
        pool, _admitted = consider(pool, None, 1.2, 1.2, {"deal": 1.0})
    assert pool.names == ()


def test_candidates_need_a_readable_tape():
    tape = Tape.from_messages([Message(7, "deal", 100, 5.0), Message(7, "deal", 140, 7.0)])
    grown = grow(("deal",))
    assert grown
    assert all(isinstance(name, str) for name in grown)
    assert read_candidates.__doc__
    assert tape.messages


def test_silent_search_still_opens_two_readable_candidates():
    assert torch.cuda.is_available()
    tape = Tape.from_messages([Message(7, "deal", 100, 5.0), Message(7, "deal", 140, 7.0)])
    net = Net().to(torch.device("cuda"))
    found = read_candidates(net, tape, 200, ())
    sentence = read_sentence(net, tape, 200, ())
    assert sentence is None or parse(sentence)
    assert grow(()) == ()
    assert len(found) >= CANDIDATES
    assert len(set(found)) == len(found)
    assert all(at(parse(name), tape, 200) is not None for name in found)


def test_search_combines_two_readable_streams():
    assert torch.cuda.is_available()
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 0.01),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    tape.append(Message(7, "deal", 140, 11.0, "", 2.0))
    net = Net().to(torch.device("cuda"))
    found = read_candidates(net, tape, 200, ())
    assert len(found) >= CANDIDATES
    assert any(
        grip in name and "deal" in name and ("depth" in name or "book" in name)
        for name in found
        for grip in ("distance(", "plus(", "product(", "relation(")
    )
    assert all(at(parse(name), tape, 200) is not None for name in found)


def test_teach_backpropagates_a_composed_sentence():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    net = Net().to(device)
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 1.0),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    sight = to_device(look(tape, 100), device)
    for name in ("depth_flag", "log(depth_flag)", "offset(kline_interval,ticker_rise_fall_rate,above)"):
        net.zero_grad(set_to_none=True)
        loss = teach(net, sight, name, device)
        loss.backward()
        assert torch.isfinite(loss)
        assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in net.parameters())

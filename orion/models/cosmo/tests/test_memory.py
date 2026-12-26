import torch

from orion.models.cosmo.config import MEMORY_STEPS, STATE, WIDTH
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.memory import Memory, dump, load
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.run.train import name_step
from orion.models.cosmo.sight.look import attach, look, to_device
from orion.models.cosmo.voyager.name import speak


def test_memory_numbers_stay_in_config():
    assert STATE == WIDTH
    assert MEMORY_STEPS == 1


def test_carry_writes_a_state_and_the_next_stamp_reads_it():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    net = Net().to(device)
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 1.0),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    first = speak(net, tape, 100)
    assert first["memory"] is not None
    assert first["memory"].shape[-1] == STATE
    assert float(first["memory"].detach().float().norm()) > 0.0
    tape.append(Message(7, "deal", 140, 11.0, "", 1.0))
    carried = speak(net, tape, 140, memory=first["memory"])
    fresh = speak(net, tape, 140)
    assert carried["memory"] is not None
    assert not torch.allclose(carried["memory"].float(), first["memory"].float())
    sight_carried = to_device(attach(look(tape, 140), first["memory"]), device)
    sight_fresh = to_device(attach(look(tape, 140), None), device)
    with torch.no_grad():
        _a, heads_carried, _p = net(sight_carried)
        _b, heads_fresh, _p2 = net(sight_fresh)
    assert not torch.allclose(heads_carried.float(), heads_fresh.float())
    held = dump(carried["memory"])
    again = load(held, device)
    assert again is not None
    assert torch.allclose(again.float().cpu(), held.float())


def test_empty_memory_starts_at_zero():
    memory = Memory()
    empty = memory.empty(2, torch.device("cpu"))
    assert empty.shape == (2, STATE)
    assert float(empty.norm()) == 0.0


def test_write_gets_gradient_from_the_next_stamp():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 1.0),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    first = speak(net, tape, 100)
    tape.append(Message(7, "deal", 140, 11.0, "", 1.0))
    prev = attach(look(tape, 100), None)
    sight = attach(look(tape, 140), first["memory"])
    loss = name_step(net, opt, [{"sight": sight, "prev": prev, "act": 2, "target": (11.0, 12.0), "book": 11.0, "scale": 1.0, "kept_name": None}], device)
    assert loss == loss
    grads = [parameter.grad for parameter in net.memory.gate.parameters()] + [parameter.grad for parameter in net.memory.cand.parameters()]
    assert any(grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0 for grad in grads)

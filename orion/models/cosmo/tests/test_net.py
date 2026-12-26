import torch

from orion.models.cosmo.config import DEVICE, EVENT, HEADS, LAYERS, PARAMS, WIDTH
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net, count_params
from orion.models.cosmo.read.grammar import vocab
from orion.models.cosmo.sight.look import look, to_device
from orion.models.cosmo.voyager.name import ACTS, act


def test_the_net_runs_on_cuda_and_is_near_one_million():
    assert torch.cuda.is_available()
    assert DEVICE == "cuda"
    net = Net().to(torch.device("cuda"))
    n = count_params(net)
    assert WIDTH == 128 and LAYERS == 5 and HEADS == 8
    assert PARAMS == 1_000_000
    assert 500_000 < n < 2_000_000
    tape = Tape()
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    tape.append(Message(7, "deal", 140, 11.0, "", 1.0))
    sight = to_device(look(tape, 140), torch.device("cuda"))
    logits, heads, prices = net(sight)
    stream_logits, event = net.ahead(sight)
    assert logits.is_cuda and heads.is_cuda and prices.is_cuda
    assert stream_logits.is_cuda and event.is_cuda
    assert logits.shape[-1] == len(vocab())
    assert heads.shape[-1] == len(ACTS)
    assert prices.shape[-1] == 2
    assert event.shape[-1] == EVENT == 5
    assert act(net, tape, 140) in ACTS

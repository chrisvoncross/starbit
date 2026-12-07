import torch

from orion.models.cosmo.hound.decoder import Decoder
from orion.models.cosmo.hound.fit import fit, step
from orion.models.cosmo.hound.mask import table
from orion.models.cosmo.hound.memory import Memory
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.probe import probe
from orion.models.cosmo.trace.block import Block, SpanNote


def _block():
    return Block((), "learn", None, (), ("deal",), (SpanNote((), None, 1.0),), None, False, None, None, None, None)


def test_a_later_block_does_not_move_an_earlier_number():
    from orion.models.cosmo.hound.encode import mark, sequence

    def blocks(later: float):
        return [
            Block((), "learn", None, (), ("deal",), (SpanNote((), 10.0, None),), None, False, None, None, None, None),
            Block((), "learn", None, (), ("deal",), (SpanNote((), later, None),), None, False, None, None, None, None),
        ]

    def quiet(later: float):
        ids, values, missing, _allowed = sequence(blocks(later))
        token = mark("quiet")
        return [float(values[0, index]) for index, got in enumerate(ids[0].tolist()) if got == token and not bool(missing[0, index])]

    early = quiet(1000.0)
    other = quiet(-1000.0)
    assert early[0] == 0.0
    assert other[0] == early[0]
    assert early[1] == 1.0
    assert other[1] == -1.0


def test_the_mask_tensor_comes_from_the_grammar_and_a_past_token_ignores_the_future():
    mask = table()
    assert mask.dtype == torch.bool
    assert mask.shape[0] == 4
    layer = Decoder(width=32, layers=1, heads=4)
    left = torch.zeros(1, 3, 32)
    right = left.clone()
    right[0, -1] = 1
    allowed = torch.tril(torch.ones(3, 3, dtype=torch.bool)).unsqueeze(0)
    with torch.no_grad():
        a = layer(left, allowed)
        b = layer(right, allowed)
    assert torch.allclose(a[0, 0], b[0, 0])


def test_a_step_keeps_the_same_memory():
    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    blocks = [_block(), _block()]
    step(net, opt, blocks[:1])
    step(net, opt, blocks)
    state = next(iter(opt.state.values()))
    assert int(state["step"]) == 2


def test_fit_and_probe_run_and_a_repeat_surprises_less(tmp_path):
    net = Net()
    blocks = [_block()]
    fit(net, blocks, steps=1, path=tmp_path / "stand.pt")
    assert (tmp_path / "stand.pt").exists()
    counted = probe(net, blocks)
    assert set(counted) == {"cross", "number"}
    memory = Memory(4)
    query = torch.ones(4)
    value = torch.ones(4)
    first = memory.write(query, value)
    second = memory.write(query, value)
    assert second < first

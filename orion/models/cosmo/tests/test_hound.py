import torch

from orion.models.cosmo.hound.decoder import Decoder
from orion.models.cosmo.hound.fit import fit
from orion.models.cosmo.hound.mask import table
from orion.models.cosmo.hound.memory import Memory
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.probe import probe
from orion.models.cosmo.trace.block import Block, SpanNote


def _block():
    return Block((), "learn", None, (), ("deal",), (SpanNote((), None, 1.0),), None, False, None, None, None, None)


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

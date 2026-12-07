import torch

from orion.models.cosmo.hound.decoder import Decoder
from orion.models.cosmo.hound.fit import Anchor, _policy, reference, steer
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


def test_a_flat_group_does_not_move_and_a_higher_score_gains():
    from orion.models.cosmo.grammar import vocab

    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=1e-1)
    anchor = Anchor(reference(net))
    names = vocab()
    flat = [( (("book",),), 1.0 ), ( (("deal",),), 1.0 )]
    before = [parameter.detach().clone() for parameter in net.parameters()]
    assert steer(net, opt, anchor, [], flat) is False
    for old, parameter in zip(before, net.parameters()):
        assert torch.equal(old, parameter)

    def margin():
        raw = net.logits([], ()).detach()
        return float(raw[names.index("book")] - raw[names.index("deal")])

    start = margin()
    assert steer(net, opt, anchor, [], [( (("book",),), 1.0 ), ( (("deal",),), 0.0 )]) is True
    assert margin() > start
    assert int(next(iter(opt.state.values()))["step"]) == 1
    assert not any(parameter.requires_grad for parameter in anchor.net.parameters())


def test_a_chain_of_sentences_still_takes_the_group_step():
    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=1e-1)
    anchor = Anchor(reference(net))
    hit = ((("not", "deal"), False), (("book",), True))
    miss = ((("not", "deal"), False), (("deal",), True))
    assert steer(net, opt, anchor, [], [(hit, 1.0), (miss, 0.0)]) is True


def test_the_clip_keeps_a_large_step_inside_the_published_bound():
    assert float(_policy(torch.tensor(100.0), torch.tensor(1.0))) == 11.0
    assert float(_policy(torch.tensor(100.0), torch.tensor(-1.0))) == -100.0


def test_the_reference_is_replaced_after_the_published_count():
    net = Net()
    net.fit_vocab()
    anchor = Anchor(reference(net))
    with torch.no_grad():
        net.grip.weight.add_(1.0)
    assert not torch.equal(net.grip.weight, anchor.net.grip.weight)
    anchor.updates = 399
    opt = torch.optim.Adam(net.parameters(), lr=1e-1)
    assert steer(net, opt, anchor, [], [( (("book",),), 1.0 ), ( (("deal",),), 0.0 )]) is True
    assert anchor.updates == 0
    assert torch.equal(net.grip.weight, anchor.net.grip.weight)


def test_a_killed_step_reloads_the_weights_the_memory_and_the_reference(tmp_path=None):
    import random
    import tempfile
    from pathlib import Path

    from orion.models.cosmo.hound.keep import load, save

    root = Path(tempfile.mkdtemp()) if tmp_path is None else Path(tmp_path)
    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=1e-1)
    anchor = Anchor(reference(net))
    assert steer(net, opt, anchor, [], [( (("book",),), 1.0 ), ( (("deal",),), 0.0 )]) is True
    anchor.updates = 7
    random.seed(5)
    for step in range(1, 5):
        save(root, net, opt, anchor, step, 2, 11)
    again = Net()
    again.fit_vocab()
    other = torch.optim.Adam(again.parameters(), lr=1e-1)
    twin = Anchor(reference(again))
    random.seed(0)
    record = load(root, again, other, twin)
    assert record == {"steps": 4, "hits": 2, "quiet": 11}
    assert torch.equal(again.grip.weight, net.grip.weight)
    assert torch.equal(twin.net.grip.weight, anchor.net.grip.weight)
    assert twin.updates == 7
    assert int(next(iter(other.state.values()))["step"]) == 1
    assert random.random() == random.Random(5).random()
    named = sorted(path.name for path in root.glob("step_*.pt"))
    assert named == ["step_000002.pt", "step_000003.pt", "step_000004.pt"]
    assert (root / "last.pt").is_file()
    assert not (root / "best.pt").exists()


def test_fit_and_probe_run_and_a_repeat_surprises_less():
    net = Net()
    blocks = [_block()]
    counted = probe(net, blocks)
    assert set(counted) == {"cross", "number"}
    memory = Memory(4)
    query = torch.ones(4)
    value = torch.ones(4)
    first = memory.write(query, value)
    second = memory.write(query, value)
    assert second < first

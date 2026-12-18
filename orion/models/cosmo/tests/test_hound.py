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
    torch.manual_seed(0)
    layer = Decoder(width=32, layers=1, heads=4)
    left = torch.randn(1, 3, 32)
    right = left.clone()
    right[0, -1] = right[0, -1] + 1
    allowed = torch.tril(torch.ones(3, 3, dtype=torch.bool)).unsqueeze(0)
    with torch.no_grad():
        a = layer(left, allowed)
        b = layer(right, allowed)
    assert torch.allclose(a[0, 0], b[0, 0])


def test_a_new_token_matches_the_full_reading_and_a_closed_sentence_does_too():
    from orion.models.cosmo.hound.encode import mark, token_id
    from orion.models.cosmo.hound.fit import link

    net = Net()
    net.fit_vocab()
    past = net.remember([])
    stand, logits = net.push_many([past, past], [mark("check"), mark("check")])
    assert torch.allclose(logits[0], net.logits([], ()), atol=1e-5)
    assert torch.allclose(logits[1], logits[0], atol=1e-5)
    stand, logits = net.push_many(stand, [token_id("deal"), token_id("book")])
    assert torch.allclose(logits[0], net.logits([], ("deal",)), atol=1e-5)
    assert torch.allclose(logits[1], net.logits([], ("book",)), atol=1e-5)
    block = link(("deal",))
    closed = net.close(past, [], block)
    stand, logits = net.push_many([closed], [mark("check")])
    assert torch.allclose(logits[0], net.logits([block], ()), atol=1e-5)
    stand, logits = net.push_many(stand, [token_id("book")])
    assert torch.allclose(logits[0], net.logits([block], ("book",)), atol=1e-5)


def test_a_scored_block_appends_without_rebuilding_the_stand():
    from orion.models.cosmo.hound.encode import block_rows, held_numbers, mark, sequence
    from orion.models.cosmo.trace.block import SpanNote

    def scored(sentence, score):
        return Block((), "learn", None, (), sentence, (SpanNote((), score, 0.0),), None, False, None, None, None, None)

    past = [scored(("not", "deal"), 100.0), scored(("book",), 0.0)]
    added = scored(("hold", "book", "below"), 1.0)
    ids, values, missing, allowed = sequence(past + [added])
    old = sequence(past)[0].shape[1]
    rows, got_values, got_missing = block_rows(added, held_numbers(past))
    assert torch.equal(ids[:, old:], rows)
    assert torch.equal(values[:, old:], got_values)
    assert torch.equal(missing[:, old:], got_missing)
    assert not torch.equal(got_values, block_rows(added, [])[1])
    net = Net()
    net.fit_vocab()
    stand = net.remember(past)
    stand = net.close(stand, past, added)
    whole = net.remember(past + [added])
    for (left_key, left_value), (right_key, right_value) in zip(stand, whole):
        assert torch.allclose(left_key, right_key, atol=1e-5)
        assert torch.allclose(left_value, right_value, atol=1e-5)
    opened, logits = net.push_many([stand], [mark("check")])
    assert torch.allclose(logits[0], net.logits(past + [added], ()), atol=1e-5)
    del opened, allowed


def test_one_forward_names_the_same_tokens():
    from orion.models.cosmo.grammar import vocab
    from orion.models.cosmo.hound.fit import _tokens, link
    from orion.models.cosmo.hound.pick import price_mask, sentence_slots

    net = Net()
    net.fit_vocab()
    names = vocab()
    context = [link(("deal",))]
    sentences = [(("hold", "deal", "above"), True), (("book",), True)]
    got = _tokens(net, context, sentences, grad=False)
    spoken = list(context)
    expect = []
    for sentence in sentences:
        tokens, as_price = sentence
        slots = sentence_slots(tokens, as_price)
        prefix: tuple[str, ...] = ()
        for token, (place, need) in zip(tokens, slots):
            raw = net.logits(spoken, prefix)
            legal = torch.tensor(price_mask(place, need, raw.shape[0]), dtype=torch.bool)
            masked = raw.masked_fill(~legal, float("-inf"))
            expect.append(torch.log_softmax(masked, dim=-1)[names.index(token)])
            prefix = prefix + (token,)
        spoken.append(link(tokens))
    assert got is not None
    assert torch.allclose(got, torch.stack(expect), atol=1e-5)
    from orion.models.cosmo.hound.fit import _group_tokens

    groups = [[(("book",), True)], [(("hold", "deal", "above"), True)]]
    together = _group_tokens(net, context, groups, grad=False)
    apart = [_tokens(net, context, group, grad=False) for group in groups]
    for left, right in zip(together, apart):
        assert left is not None and right is not None
        assert torch.allclose(left, right, atol=1e-5)
    live = _tokens(net, context, sentences, grad=True)
    live.sum().backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0 for parameter in net.parameters())


def test_a_flat_group_stays_flat_after_the_weights_have_moved():
    net = Net()
    net.fit_vocab()
    opt = torch.optim.Adam(net.parameters(), lr=1e-1)
    anchor = Anchor(reference(net))
    assert steer(net, opt, anchor, [], [( (("book",),), 1.0 ), ( (("deal",),), 0.0 )]) is True
    before = [parameter.detach().clone() for parameter in net.parameters()]
    assert steer(net, opt, anchor, [], [( (("book",),), 0.0 ), ( (("deal",),), 0.0 )]) is False
    for old, parameter in zip(before, net.parameters()):
        assert torch.equal(old, parameter)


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


def test_the_piece_up_to_the_line_changes_the_next_token_and_the_future_stays_out():
    from orion.models.cosmo.hound.encode import mark
    from orion.models.cosmo.hound.look import patches
    from orion.models.cosmo.interpret import Message
    from orion.models.cosmo.tape import Tape

    def piece(late: float) -> Tape:
        tape = Tape()
        tape.append(Message(7, "deal", 0, 10.0))
        tape.append(Message(7, "deal", 1500, 12.0))
        tape.append(Message(7, "deal", 3000, late))
        return tape

    early = patches(piece(9.0), 1600)
    assert 0 in early[3] and 1500 in early[3]
    assert all(stamp <= 1600 for stamp in early[3])
    assert patches(piece(9.0), 1600)[1] == patches(piece(99.0), 1600)[1]
    net = Net()

    def nxt(gaze):
        _grown, outs = net.push_many([net.see(*gaze)], [mark("check")])
        return outs[0]

    assert not torch.allclose(nxt(patches(piece(9.0), 3000)), nxt(patches(piece(99.0), 3000)))


def test_a_print_inside_the_second_changes_the_grade_and_stays_in_the_piece():
    from orion.models.cosmo.grammar import parse
    from orion.models.cosmo.hound.look import patches
    from orion.models.cosmo.interpret import Message
    from orion.models.cosmo.mark import hit, lines
    from orion.models.cosmo.tape import Tape

    def rows(spike: float) -> list[Message]:
        return [Message(7, "deal", stamp, price) for stamp, price in ((0, 100.0), (1000, 108.0), (1400, spike), (1500, 104.0))]

    def piece(spike: float) -> Tape:
        tape = Tape()
        for row in rows(spike):
            tape.append(row)
        return tape

    future = [(1800, 106.0), (2000, 110.0), (2300, 107.0)]
    entry, stop, exit = parse("deal"), parse("hold(deal,below)"), parse("hold(deal,above)")

    def graded(spike: float) -> bool:
        asked, protected, target = lines(entry, stop, exit, rows(spike), 1600)
        return hit(future, 1600, asked, protected, target, 2000, 2300)

    assert graded(112.0) is False
    assert graded(101.0) is True
    high = patches(piece(112.0), 1600)
    low = patches(piece(101.0), 1600)
    assert 1400 in high[3] and high[1] != low[1]
    assert [stamp for stamp in high[3] if stamp <= 1000] == [stamp for stamp in low[3] if stamp <= 1000]
    left = Tape()
    right = Tape()
    left.append(Message(7, "ticker", 0, 1.0, "", None, columns=(("bid1", 10.0),)))
    right.append(Message(7, "ticker", 0, 1.0, "", None, columns=(("bid1", 20.0),)))
    assert patches(left, 0)[1] != patches(right, 0)[1]


def test_a_level_stays_a_point_and_a_small_series_keeps_its_own_scale():
    from orion.models.cosmo.hound.clock import PARTS, token
    from orion.models.cosmo.hound.encode import token_id
    from orion.models.cosmo.hound.look import patches
    from orion.models.cosmo.interpret import Message
    from orion.models.cosmo.tape import Tape

    def path(prices: list[float]) -> list[float]:
        tape = Tape()
        for stamp, price in enumerate(prices):
            tape.append(Message(7, "deal", stamp, price))
        return patches(tape, len(prices))[1]

    assert path([10.0]) != path([20.0])
    moved = path([100.0, 108.0, 104.0])
    assert abs(moved[0] - moved[1]) > 0.5
    tape = Tape()
    tape.append(Message(7, "deal", 0, 10000.0))
    tape.append(Message(7, "deal", 1, 10008.0))
    tape.append(Message(7, "funding", 0, 0.01))
    tape.append(Message(7, "funding", 1, 0.02))
    tape.append(Message(7, "ticker", 0, 1.0, "", None, rest=(("rise_fall_rates", (0.1, 0.2)), ("zone", "UTC"))))
    ids, values, _missing, _stamps = patches(tape, 1)
    fine = [
        value
        for got, value in zip(ids, values)
        if got == token_id(token("funding", "fine"))
    ]
    assert len(fine) == 2 and abs(fine[0] - fine[1]) > 0.01
    for part in PARTS:
        got = [value for ident, value in zip(ids, values) if ident == token_id(token("funding", part))]
        assert len(got) == 2
    rates = [value for got, value in zip(ids, values) if got == token_id("ticker_rise_fall_rates")]
    assert rates[0] != rates[1]


def test_a_column_without_a_token_and_a_flag_still_reach_the_gaze():
    from orion.models.cosmo.hound.encode import token_id
    from orion.models.cosmo.hound.look import patches
    from orion.models.cosmo.interpret import Message
    from orion.models.cosmo.tape import Tape

    tape = Tape()
    tape.append(Message(7, "ticker", 0, None, "", None, (("spread_bp", 3.0),), (("flags", (True, False)),)))
    tape.append(Message(7, "ticker", 1, 5.0))
    ids, values, _missing, stamps = patches(tape, 1)
    spread = token_id("ticker_spread_bp")
    flag = token_id("ticker_flags")
    assert spread in ids and flag in ids
    assert values[ids.index(spread)] != 0.0
    flagged = [values[index] for index, token in enumerate(ids) if token == flag]
    assert len(flagged) == 2 and flagged[0] != flagged[1]
    assert 0 in stamps and 1 in stamps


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

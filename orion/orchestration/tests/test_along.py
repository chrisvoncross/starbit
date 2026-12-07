import pyarrow as pa

import orion.orchestration.along as along
from orion.orchestration.along import _follow


def _depth(rows: list[tuple[int, int, float, float]]) -> pa.RecordBatch:
    return pa.table(
        {
            "symbol_id": [1] * len(rows),
            "recv_ms": [stamp for stamp, _side, _price, _size in rows],
            "side": [side for _stamp, side, _price, _size in rows],
            "price": [price for _stamp, _side, price, _size in rows],
            "qty": [size for _stamp, _side, _price, size in rows],
        }
    ).to_batches()[0]


def _deal(rows: list[tuple[int, float, float]]) -> pa.RecordBatch:
    return pa.table(
        {
            "symbol_id": [1] * len(rows),
            "recv_ms": [stamp for stamp, _price, _size in rows],
            "price": [price for _stamp, price, _size in rows],
            "qty": [size for _stamp, _price, size in rows],
        }
    ).to_batches()[0]


def test_a_short_move_has_no_mark_and_takes_no_step():
    first = _depth([(0, 0, 10.0, 1.0), (0, 1, 12.0, 1.0), (50, 0, 10.0, 0.0), (50, 0, 14.0, 1.0), (50, 1, 12.0, 0.0), (50, 1, 16.0, 1.0)])
    second = _depth(
        [
            (400, 0, 14.0, 0.0),
            (400, 0, 10.0, 1.0),
            (400, 1, 16.0, 0.0),
            (400, 1, 12.0, 1.0),
            (600, 0, 10.0, 0.0),
            (600, 0, 9.0, 1.0),
            (600, 1, 12.0, 0.0),
            (600, 1, 11.0, 1.0),
        ]
    )
    ride = _follow(iter([("depth", first), ("depth", second)]), 1, 200, 1.0, 1e-3, None)
    assert ride.rows == first.num_rows + second.num_rows
    assert ride.turns == 1
    assert ride.steps == 0
    assert ride.hits == 0


def test_a_step_learns_the_proposal_the_rule_scored():
    depth = _depth(
        [
            (0, 0, 10.0, 1.0),
            (0, 1, 12.0, 1.0),
            (300, 0, 10.0, 0.0),
            (300, 0, 14.0, 1.0),
            (300, 1, 12.0, 0.0),
            (300, 1, 16.0, 1.0),
            (400, 0, 14.0, 0.0),
            (400, 0, 10.0, 1.0),
            (400, 1, 16.0, 0.0),
            (400, 1, 12.0, 1.0),
            (600, 0, 10.0, 0.0),
            (600, 0, 9.0, 1.0),
            (600, 1, 12.0, 0.0),
            (600, 1, 11.0, 1.0),
        ]
    )
    deal = _deal([(0, 20.0, 1.0), (300, 21.0, 1.0), (600, 19.0, 1.0)])
    from orion.models.cosmo.grammar import Term

    proposal = (Term("leaf", ("depth",)), Term("book"), Term("leaf", ("deal",)))
    seen = []
    real_step = along.step
    real_propose = along._propose

    def spy(net, opt, blocks, sharp=1.0, curve=None):
        seen.append(blocks)
        return real_step(net, opt, blocks, sharp, curve)

    along.step = spy
    along._propose = lambda net, context, open_names: proposal
    try:
        ride = _follow(iter([("deal", deal), ("depth", depth)]), 1, 200, 1.0, 1e-3, None)
    finally:
        along.step = real_step
        along._propose = real_propose
    assert ride.turns == 1
    assert ride.steps == 1
    assert [block.sentence for block in seen[0]] == [("depth",), ("book",), ("deal",)]
    assert seen[0][0].spans[0].score == float(ride.hits)
    assert ("turn",) not in [block.sentence for block in seen[0]]


def test_the_proposal_is_the_nets_order():
    from orion.models.cosmo.grammar import order, render, vocab
    from orion.models.cosmo.hound.net import Net

    net = Net()
    net.fit_vocab()
    open_names = ("depth", "deal", "book")
    proposal = along._propose(net, [], open_names)
    said = [render(order(term)) for term in proposal]
    raw = net.logits([], ()).detach()
    rank = {name: float(raw[index]) for index, name in enumerate(vocab())}
    assert said == sorted(open_names, key=lambda name: rank[name], reverse=True)

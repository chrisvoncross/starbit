import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.models.cosmo.forecast import Forecast
from orion.models.cosmo.grammar import tokens, parse
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.islands import Islands
from orion.models.cosmo.looks import Looks
from orion.models.cosmo.start import first, second
from orion.models.cosmo.trace.store import load, parameters


def test_a_zigzag_leaves_a_rest_and_the_searcher_is_the_mouth(tmp_path):
    log = tmp_path / "log"
    log.mkdir()
    leg = (0, 1, 2, 3, 4, 5, 4, 3, 2, 1)
    stamps = []
    prices = []
    qty = []
    at = 0
    for _ in range(6):
        for price in leg:
            stamps.append(at)
            prices.append(float(price))
            qty.append(float((at // 100) % 4 + 1))
            at += 100
    (log / "manifest.json").write_text(json.dumps({"rank": ["deal"]}), encoding="utf-8")
    pq.write_table(pa.table({"symbol_id": [7] * len(stamps), "recv_ms": stamps, "price": prices, "qty": qty}), log / "deal.parquet")
    hours = Hours((0, 2000), (2000, 4500), (4500, 7000), (7000, 9000), ((2000, 3000), (3000, 4500)))
    out = tmp_path / "trace"
    trail = first(log, 7, hours, out, steps=2, lr=0.05)
    assert trail
    assert all(len(block.spans) == 2 and block.island is None and block.ask is False for block in trail)
    assert len({block.sentence for block in trail}) == len(trail)
    marked = tokens(parse("time(deal)"))
    quantity = tokens(parse("sum(size(deal),time(deal))"))
    chosen = next(block for block in trail if block.sentence == marked)
    amount = next(block for block in trail if block.sentence == quantity)
    assert chosen.spans[0].residual is not None and chosen.spans[1].residual is not None
    assert amount.spans[0].residual is not None and amount.spans[1].residual is not None
    assert chosen.spans[0].score is None and chosen.verdict is None

    def post(_url, _payload):
        return "sentence deal"

    short = [block for block in trail if block.sentence in {marked, quantity, tokens(parse("deal")), tokens(parse("size(deal)"))}]
    done = second(
        short,
        load_rows(log),
        hours,
        Islands(1, 2, tmp_path / "islands.json"),
        Looks(tmp_path / "looks.json"),
        {7: 0.0},
        Forecast(),
        [],
        out,
        post=post,
        url="http://llm",
        model="qwen",
        steps=1,
    )
    assert len(done) > len(short)
    assert done[len(short)].origin == "check"
    assert done[len(short)].lage == short[-1].lage
    fresh = load(out)[len(trail):]
    assert fresh[0].sentence == done[len(short)].sentence
    recorded = parameters(out)
    assert recorded[0]["kind"] == "first" and recorded[0]["line_steps"] == 2
    assert recorded[1]["kind"] == "second"
    assert recorded[1]["curve"] == "1+abs(residual)"
    assert recorded[1]["window"] == "all"
    assert recorded[1]["beam"] == 4
    assert recorded[1]["width"] == 32
    assert recorded[1]["repeats"] == []


def load_rows(log):
    from orion.models.cosmo.path import read

    return read(log, 7)

import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.models.cosmo.grammar import parse
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.start import first
from orion.models.cosmo.tape import Tape
from orion.models.cosmo.trace.first import _queries
from orion.models.cosmo.trace.first import ingest, probe, write
from orion.models.cosmo.trace.store import append, load, parameters
from orion.models.cosmo.turn import find


def test_the_first_trail_has_no_island_and_no_ask(tmp_path):
    rows = [Message(7, "deal", 10, 1.0), Message(7, "deal", 20, 2.0)]
    hours = Hours((0, 10), (10, 20), (20, 30), (30, 40))
    blocks = write(rows, hours)
    assert ingest(iter(rows), hours)[0].sentence == blocks[0].sentence
    assert blocks
    assert all(len(block.spans) == 1 for block in blocks)
    assert all(block.ask is False and block.verdict is None and block.island is None for block in blocks)
    assert all(note.residual is None for block in blocks for note in block.spans)
    folder = tmp_path / "trace"
    append(folder, blocks[:2])
    assert load(folder)[0].sentence == blocks[0].sentence


def test_the_line_target_is_the_miss_of_the_three_prices():
    rows = [Message(7, "deal", stamp, float(price)) for stamp, price in (
        (0, 0), (100, 1), (200, 2), (300, 3), (400, 4), (500, 5), (600, 4), (800, 2), (900, 1),
    )]
    hours = Hours((0, 1000), (1000, 2000), (2000, 3000), (3000, 4000))
    turns = find(rows, hold_ms=200, tick=1.0)
    tape = Tape.from_messages(rows)
    queries = _queries(tape, turns, hours, 1.0, 200, parse("shift(deal,1)"), parse("hold(deal,below)"), parse("deal"))
    assert queries
    assert all(item[2] in (0.0, 1.0) for item in queries)
    assert all(item[2] != (item[3].price - item[3].origin) / 1.0 for item in queries)


def test_an_empty_rest_is_stored(tmp_path):
    log = tmp_path / "log"
    log.mkdir()
    (log / "manifest.json").write_text(json.dumps({"rank": ["deal"]}), encoding="utf-8")
    pq.write_table(pa.table({"symbol_id": [7], "recv_ms": [5], "price": [3.0]}), log / "deal.parquet")
    hours = Hours((0, 10), (10, 20), (20, 30), (30, 40))
    out = tmp_path / "trace"
    blocks = first(log, 7, hours, out, steps=1)
    assert blocks
    assert all(note.residual is None for block in blocks for note in block.spans)
    assert parameters(out)[0]["kind"] == "first"
    assert parameters(out)[0]["line_steps"] == 1


def test_the_menu_is_scored_and_the_search_half_keeps_nothing():
    rows = []
    previous = None
    for stamp, mid in ((0, 100.0), (100, 101.0), (200, 102.0), (300, 103.0), (400, 104.0), (500, 105.0), (600, 104.0), (800, 102.0), (900, 101.0)):
        if previous is not None:
            rows.append(Message(7, "depth", stamp, previous - 1.0, "bid", 0.0))
            rows.append(Message(7, "depth", stamp, previous + 1.0, "ask", 0.0))
        rows.append(Message(7, "depth", stamp, mid - 1.0, "bid", 1.0))
        rows.append(Message(7, "depth", stamp, mid + 1.0, "ask", 1.0))
        rows.append(Message(7, "deal", stamp, 90.0, "", 1.0))
        previous = mid
    hours = Hours((0, 1000), (1000, 2000), (2000, 3000), (3000, 4000))
    found = probe(Tape.from_messages(rows), hours, tick=1.0, hold_ms=200)
    assert len(found) == 7 ** 3
    assert all("size" not in name and name not in ("turn", "scale", "funding") for row in found for name in row[:3])
    assert any(item[3] > 0 for item in found)
    assert all(item[5] == 0 and item[6] == 0 for item in found)

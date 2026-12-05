import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.models.cosmo.hours import Hours
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.start import first
from orion.models.cosmo.trace.first import write
from orion.models.cosmo.trace.store import append, load, parameters


def test_the_first_trail_has_no_island_and_no_ask(tmp_path):
    rows = [Message(7, "deal", 10, 1.0), Message(7, "deal", 20, 2.0)]
    hours = Hours((0, 10), (10, 20), (20, 30), (30, 40))
    blocks = write(rows, hours)
    assert blocks
    assert all(len(block.spans) == 1 for block in blocks)
    assert all(block.ask is False and block.verdict is None and block.island is None for block in blocks)
    assert all(note.residual is None for block in blocks for note in block.spans)
    folder = tmp_path / "trace"
    append(folder, blocks[:2])
    assert load(folder)[0].sentence == blocks[0].sentence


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

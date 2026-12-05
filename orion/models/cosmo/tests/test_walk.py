import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.models.cosmo.grammar import vocab
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.islands import Islands
from orion.models.cosmo.looks import Looks
from orion.models.cosmo.path import read
from orion.models.cosmo.round import play
from orion.models.cosmo.trace.first import write


def test_the_chain_runs_from_the_log_to_a_candidate(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"rank": ["deal"]}), encoding="utf-8")
    pq.write_table(pa.table({"symbol_id": [7], "recv_ms": [5], "price": [3.0]}), tmp_path / "deal.parquet")
    rows = read(tmp_path, 7)
    hours = Hours((0, 2), (2, 4), (4, 6), (6, 8))
    trail = write(rows, hours)
    assert trail and all(block.ask is False and block.island is None for block in trail)
    names = vocab()
    logits = Net().logits(trail[:1], ()).detach().tolist()
    assert len(logits) == len(names)

    def score(_prefix):
        raw = [0.0] * len(names)
        raw[names.index("deal")] = 1.0
        raw[names.index("above")] = 5.0
        return raw

    def post(_url, _payload):
        return "sentence deal"

    done = play(
        trail,
        rows,
        hours,
        score,
        Islands(1, 2, tmp_path / "islands.json"),
        Looks(tmp_path / "looks.json"),
        {7: 1.0},
        post=post,
        url="http://llm",
        model="qwen",
    )
    assert done[len(trail)].ask
    assert done[-1].verdict == "dead"

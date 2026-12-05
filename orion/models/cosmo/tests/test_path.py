import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.models.cosmo.path import read


def test_one_symbol_follows_the_manifest_rank(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"rank": ["depth", "deal"]}), encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "symbol_id": [7, 3],
                "recv_ms": [100, 100],
                "price": [5.0, 9.0],
                "side": ["bid", "bid"],
                "qty": [1.0, 1.0],
            }
        ),
        tmp_path / "depth.parquet",
    )
    pq.write_table(
        pa.table({"symbol_id": [7], "recv_ms": [100], "price": [4.0], "qty": [2.0]}),
        tmp_path / "deal.parquet",
    )
    rows = read(tmp_path, 7)
    assert [row.stream for row in rows] == ["depth", "deal"]
    assert rows[0].side == "bid"
    assert rows[0].size == 1.0
    assert rows[1].value == 4.0
    assert rows[1].size == 2.0

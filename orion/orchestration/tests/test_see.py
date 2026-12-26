import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.ingress.helios.catalog import RANK
from orion.orchestration.see import see


def _write(folder, name, table):
    pq.write_table(table, folder / f"{name}.parquet")


def _farm(root, symbol=7):
    chunk = root / "a"
    chunk.mkdir(parents=True)
    (root / "snapshots").mkdir(parents=True)
    books = {
        "symbol_id": [symbol, symbol],
        "recv_ms": [100, 100],
        "price": [10.0, 12.0],
        "side": ["bid", "ask"],
        "qty": [1.0, 1.0],
    }
    _write(chunk, "depth", pa.table(books))
    _write(chunk, "depth_top", pa.table(books))
    _write(chunk, "depth_step", pa.table(books))
    _write(chunk, "deal", pa.table({"symbol_id": [symbol], "recv_ms": [110], "price": [11.0], "qty": [2.0]}))
    _write(
        chunk,
        "ticker",
        pa.table(
            {
                "symbol_id": [symbol],
                "recv_ms": [120],
                "last_price": [11.0],
                "index_price": [11.2],
                "fair_price": [11.1],
            }
        ),
    )
    _write(chunk, "fair_price", pa.table({"symbol_id": [symbol], "recv_ms": [130], "price": [11.1]}))
    _write(chunk, "index_price", pa.table({"symbol_id": [symbol], "recv_ms": [140], "price": [11.2]}))
    _write(chunk, "funding", pa.table({"symbol_id": [symbol], "recv_ms": [150], "rate": [0.0001]}))
    _write(chunk, "kline", pa.table({"symbol_id": [symbol], "recv_ms": [160], "c": [11.3]}))
    _write(chunk, "contract", pa.table({"symbol_id": [symbol], "recv_ms": [170], "maker_fee": [0.0]}))
    tables = {name: f"warehouse/a/{name}.parquet" for name in RANK}
    (root / "snapshots" / "a.json").write_text(
        json.dumps({"id": "a", "through_recv_ms": 170, "tables": tables}),
        encoding="utf-8",
    )


def test_see_reads_the_same_reader_and_passes_a_complete_farm(tmp_path):
    root = tmp_path / "warehouse"
    _farm(root)
    report = see(7, root=f"file://{root}", log=lambda _line: None)
    assert report["gapless"] is True
    assert report["all_streams"] is True
    assert report["all_values_seen"] is True
    assert report["rows"] > 0


def test_see_keeps_a_table_absent_from_the_walk_as_a_mask(tmp_path):
    root = tmp_path / "warehouse"
    _farm(root)
    body = json.loads((root / "snapshots" / "a.json").read_text(encoding="utf-8"))
    del body["tables"]["funding"]
    (root / "snapshots" / "a.json").write_text(json.dumps(body), encoding="utf-8")
    report = see(7, root=f"file://{root}", log=lambda _line: None)
    assert report["gapless"] is True
    assert report["all_values_seen"] is True
    assert report["streams"]["funding"] == 0
    assert "funding" in report["empty_streams"]


def test_see_keeps_an_empty_series_as_a_mask(tmp_path):
    root = tmp_path / "warehouse"
    _farm(root)
    _write(
        root / "a",
        "index_price",
        pa.table({"symbol_id": [8], "recv_ms": [140], "price": [11.2]}),
    )
    report = see(7, root=f"file://{root}", log=lambda _line: None)
    assert report["gapless"] is True
    assert report["all_values_seen"] is True
    assert report["streams"]["index_price"] == 0
    assert "index_price" in report["empty_streams"]
    assert "index_price" in report["fields"]["ticker"]
    assert "fair_price" in report["fields"]["ticker"]
    assert report["streams"]["ticker"] > 0


def test_see_and_along_share_the_empty_stream_count():
    from orion.orchestration.see import empty_streams

    assert empty_streams({"index": 0, "fair": 2}) == [
        "depth",
        "deal",
        "ticker",
        "index_price",
        "funding",
        "contract",
        "kline",
        "depth_top",
        "depth_step",
    ]


def test_the_default_see_window_is_the_live_farm():
    import inspect

    assert inspect.signature(see).parameters["limit"].default is None

import decimal
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq

from orion.asof.build import build, read as chain
from orion.asof import source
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


def test_an_integer_side_is_named_from_the_first_uncrossed_book(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"rank": ["depth"]}), encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "symbol_id": [7, 7, 7],
                "recv_ms": [1, 2, 3],
                "price": [10.0, 12.0, 11.0],
                "side": [0, 1, 0],
                "qty": [1.0, 1.0, 2.0],
            }
        ),
        tmp_path / "depth.parquet",
    )
    rows = read(tmp_path, 7)
    assert [row.side for row in rows] == ["bid", "ask", "bid"]


def test_one_symbol_crosses_abutting_windows_in_recv_order(tmp_path):
    root = tmp_path / "logs"
    _window(root / "w0", 0, 100, [(7, 10, 1.0), (2, 50, 9.0)])
    _window(root / "w1", 100, 200, [(2, 120, 8.0), (7, 110, 3.0)])
    rows = read(root, 7)
    assert [(row.stream, row.recv_ms, row.value) for row in rows] == [("depth", 10, 1.0), ("depth", 110, 3.0)]


def test_from_the_scan_to_the_symbol_the_chain_is_one_sort(tmp_path, monkeypatch):
    rows = [
        (7, 40, decimal.Decimal("4"), 1),
        (2, 50, decimal.Decimal("2"), 1),
        (7, 10, decimal.Decimal("1"), 1),
        (7, 40, decimal.Decimal("5"), 1),
        (7, 100, decimal.Decimal("6"), 1),
        (7, 110, decimal.Decimal("3"), 1),
        (2, 150, decimal.Decimal("8"), 1),
        (2, 120, decimal.Decimal("7"), 1),
        (7, 200, decimal.Decimal("9"), 1),
    ]
    lake = tmp_path / "lake.parquet"
    fields = (("symbol_id", pa.int32()), ("recv_ms", pa.int64()), ("price", pa.decimal128(38, 12)), ("qty", pa.int64()))
    table = pa.table(
        [pa.array(column, kind) for column, (_, kind) in zip(zip(*rows), fields)],
        schema=pa.schema(
            [pa.field(name, kind, nullable=False, metadata={"PARQUET:field_id": str(number)}) for number, (name, kind) in enumerate(fields, start=1)]
        ),
    )
    pq.write_table(table, lake, row_group_size=2)

    def pin(tables, window, out):
        body = {
            "window": list(window),
            "tables": {
                "deal": {
                    "metadata": "built",
                    "snapshot_id": 1,
                    "sequence_number": 1,
                    "sealed_ms": 0,
                    "schema": [
                        {"id": number, "name": name, "type": "built", "required": True}
                        for number, (name, _kind) in enumerate(fields, start=1)
                    ],
                    "reach": [0, 10_000],
                    "files": [{"path": str(lake), "size": lake.stat().st_size, "rows": len(rows), "recv_ms": [10, 200]}],
                }
            },
        }
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        out.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
        return body

    monkeypatch.setattr(source, "pin", pin)
    build((0, 100), tmp_path / "w0", ("deal",), 0)
    build((100, 200), tmp_path / "w1", ("deal",), 0)
    served = [
        (symbol, stamp, price)
        for _name, batch in chain((tmp_path / "w0", tmp_path / "w1"))
        for symbol, stamp, price in zip(batch.column("symbol_id").to_pylist(), batch.column("recv_ms").to_pylist(), batch.column("price").to_pylist())
        if symbol == 7
    ]
    assert served == [
        (7, 10, decimal.Decimal("1")),
        (7, 40, decimal.Decimal("4")),
        (7, 40, decimal.Decimal("5")),
        (7, 100, decimal.Decimal("6")),
        (7, 110, decimal.Decimal("3")),
    ]
    model = read(tmp_path, 7)
    assert [(row.recv_ms, row.value) for row in model] == [(10, 1.0), (40, 4.0), (40, 5.0), (100, 6.0), (110, 3.0)]


def _window(folder, start, end, rows):
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(
        json.dumps({"rank": ["depth"], "window": [start, end]}),
        encoding="utf-8",
    )
    pq.write_table(
        pa.table(
            {
                "symbol_id": [symbol for symbol, _stamp, _price in rows],
                "recv_ms": [stamp for _symbol, stamp, _price in rows],
                "price": [price for _symbol, _stamp, price in rows],
                "side": ["bid"] * len(rows),
                "qty": [1.0] * len(rows),
            }
        ),
        folder / "depth.parquet",
    )

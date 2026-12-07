"""Parquet files and a plan written by hand. No Iceberg, no bucket."""

from __future__ import annotations

import decimal
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from orion.ingress.helios.scan import ScanError, _inside, scan

FIELDS = (("symbol_id", pa.int32()), ("recv_ms", pa.int64()), ("price", pa.decimal128(38, 12)), ("qty", pa.int64()))


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def schema(ids=(1, 2, 3, 4)) -> pa.Schema:
    return pa.schema(
        [
            pa.field(name, kind, nullable=False, metadata={"PARQUET:field_id": str(number)})
            for (name, kind), number in zip(FIELDS, ids)
        ]
    )


def price(text: str) -> decimal.Decimal:
    return decimal.Decimal(text)


def sealed(path: Path, rows, *, group: int = 2, ids=(1, 2, 3, 4)) -> dict:
    """Rows are ``(symbol_id, recv_ms, price, qty)``. ``group`` rows per row group."""
    table = pa.table([pa.array(column, kind) for column, (_, kind) in zip(zip(*rows), FIELDS)], schema=schema(ids))
    pq.write_table(table, path, row_group_size=group)
    stamps = [row[1] for row in rows]
    return {"path": str(path), "size": path.stat().st_size, "rows": len(rows), "recv_ms": [min(stamps), max(stamps)]}


def plan(tmp_path: Path, window, files, name: str = "deal") -> Path:
    body = {
        "window": list(window),
        "tables": {
            name: {
                "metadata": "built",
                "snapshot_id": 1,
                "sequence_number": 1,
                "sealed_ms": 0,
                "schema": [
                    {"id": number, "name": field, "type": "built", "required": True}
                    for number, (field, _) in enumerate(FIELDS, start=1)
                ],
                "reach": [0, 10_000],
                "files": files,
            }
        },
    }
    body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(body, separators=(",", ":")) + "\n", encoding="utf-8")
    return path


FIRST = [(7, 1300, price("0.000248300000"), 5), (2, 1100, price("60928.400000000000"), 0), (7, 1200, price("1.5"), 9)]
SECOND = [(2, 1250, price("2.97200E-7"), 1), (2, 1250, price("3"), 2)]


def test_rows_come_in_plan_order_unsorted_and_unchanged(tmp_path):
    files = [sealed(tmp_path / "b.parquet", FIRST), sealed(tmp_path / "a.parquet", SECOND)]
    batches = list(scan(plan(tmp_path, (0, 10_000), files), "deal", ["symbol_id", "recv_ms", "price", "qty"]))
    table = pa.Table.from_batches(batches)
    assert table.to_pylist() == [
        dict(zip(("symbol_id", "recv_ms", "price", "qty"), row)) for row in FIRST + SECOND
    ]
    assert table.schema.field("price").type == pa.decimal128(38, 12)
    assert table["price"].to_pylist()[3] == decimal.Decimal("0.000000297200")


def test_rows_outside_the_window_are_not_emitted(tmp_path):
    files = [sealed(tmp_path / "b.parquet", FIRST), sealed(tmp_path / "a.parquet", SECOND)]
    batches = list(scan(plan(tmp_path, (1200, 1300), files), "deal", ["recv_ms", "qty"]))
    assert pa.Table.from_batches(batches)["recv_ms"].to_pylist() == [1200, 1250, 1250]
    assert pa.Table.from_batches(batches)["qty"].to_pylist() == [9, 1, 2]


def test_every_row_group_is_read_and_only_the_window_is_emitted(tmp_path):
    rows = [(1, 100, price("1"), 1), (1, 200, price("1"), 1), (1, 900, price("1"), 1), (1, 950, price("1"), 1)]
    file = sealed(tmp_path / "a.parquet", rows, group=2)
    footer = pq.ParquetFile(tmp_path / "a.parquet").metadata
    assert footer.num_row_groups == 2
    assert _inside(footer, 900, 951) == [0, 1]
    assert _inside(footer, 0, 100) == [0, 1]
    assert pa.Table.from_batches(scan(plan(tmp_path, (900, 951), [file]), "deal", ["recv_ms"]))["recv_ms"].to_pylist() == [900, 950]
    assert list(scan(plan(tmp_path, (300, 800), [file]), "deal", ["recv_ms"])) == []


def test_a_file_that_lies_about_its_bounds_stops_the_run(tmp_path):
    file = sealed(tmp_path / "a.parquet", FIRST)
    file["recv_ms"] = [FIRST[0][1], FIRST[0][1]]
    assert "not spec-true" in str(raises(ScanError, lambda: list(scan(plan(tmp_path, (0, 10_000), [file]), "deal", ["recv_ms"]))))


def test_columns_come_as_named_and_the_clock_is_not_added(tmp_path):
    file = sealed(tmp_path / "a.parquet", FIRST)
    batch = next(scan(plan(tmp_path, (0, 10_000), [file]), "deal", ["qty", "symbol_id"]))
    assert batch.schema.names == ["qty", "symbol_id"]
    raises(ScanError, lambda: list(scan(plan(tmp_path, (0, 10_000), [file]), "deal", ["bid"])))
    raises(ScanError, lambda: list(scan(plan(tmp_path, (0, 10_000), [file]), "deal", [])))
    raises(ScanError, lambda: list(scan(plan(tmp_path, (0, 10_000), [file]), "depth", ["qty"])))


def test_a_planned_file_that_is_gone_ends_the_run(tmp_path):
    files = [sealed(tmp_path / "a.parquet", FIRST), sealed(tmp_path / "b.parquet", SECOND)]
    path = plan(tmp_path, (0, 10_000), files)
    (tmp_path / "b.parquet").unlink()
    stream = scan(path, "deal", ["recv_ms"])
    assert next(stream).num_rows == 3
    assert "is gone" in str(raises(ScanError, lambda: next(stream)))


def test_a_file_that_is_not_the_planned_one_ends_the_run(tmp_path):
    moved = sealed(tmp_path / "a.parquet", FIRST, ids=(1, 2, 4, 3))
    assert "field IDs" in str(raises(ScanError, lambda: list(scan(plan(tmp_path, (0, 10_000), [moved]), "deal", ["qty"]))))
    short = {**sealed(tmp_path / "b.parquet", FIRST), "rows": 4}
    assert "the plan says 4" in str(raises(ScanError, lambda: list(scan(plan(tmp_path, (0, 10_000), [short]), "deal", ["qty"]))))


def test_a_plan_edited_after_the_pin_is_refused(tmp_path):
    path = plan(tmp_path, (0, 10_000), [sealed(tmp_path / "a.parquet", FIRST)])
    body = json.loads(path.read_text())
    body["window"] = [0, 20_000]
    path.write_text(json.dumps(body))
    assert "hash" in str(raises(ScanError, lambda: list(scan(path, "deal", ["qty"]))))


def test_an_empty_plan_gives_no_batch(tmp_path):
    assert list(scan(plan(tmp_path, (0, 10), []), "deal", ["qty"])) == []

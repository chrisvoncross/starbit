"""A plan and parquet written by hand. No Iceberg, no bucket."""

from __future__ import annotations

import decimal
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from polaris.ingress.band import BandError, cuts, load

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


def sealed(path: Path, rows, *, group: int = 2) -> dict:
    table = pa.table([pa.array(column, kind) for column, (_, kind) in zip(zip(*rows), FIELDS)], schema=schema())
    pq.write_table(table, path, row_group_size=group)
    stamps = [row[1] for row in rows]
    return {"path": str(path), "size": path.stat().st_size, "rows": len(rows), "recv_ms": [min(stamps), max(stamps)]}


def plan(tmp_path: Path, window, files) -> Path:
    body = {
        "window": list(window),
        "tables": {
            "deal": {
                "metadata": "built",
                "snapshot_id": 1,
                "sequence_number": 1,
                "sealed_ms": 0,
                "schema": [
                    {"id": number, "name": field, "type": kind, "required": True}
                    for number, (field, kind) in enumerate(
                        (("symbol_id", "int"), ("recv_ms", "long"), ("price", "decimal(38, 12)"), ("qty", "long")),
                        start=1,
                    )
                ],
                "reach": [0, 10_000],
                "files": files,
            }
        },
    }
    body["hash"] = hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "hash"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(body) + "\n", encoding="utf-8")
    return path


FIRST = [(7, 1300, price("1.5"), 9), (2, 1100, price("2"), 0), (7, 1200, price("1.25"), 4)]
SECOND = [(2, 1250, price("3"), 1), (2, 1250, price("4"), 2)]


def test_rows_are_ordered_by_symbol_then_recv_and_ties_keep_plan_order(tmp_path):
    files = [sealed(tmp_path / "b.parquet", FIRST), sealed(tmp_path / "a.parquet", SECOND)]
    table = load(plan(tmp_path, (0, 10_000), files), "deal")
    assert table.select(["symbol_id", "recv_ms", "qty"]).to_pylist() == [
        {"symbol_id": 2, "recv_ms": 1100, "qty": 0},
        {"symbol_id": 2, "recv_ms": 1250, "qty": 1},
        {"symbol_id": 2, "recv_ms": 1250, "qty": 2},
        {"symbol_id": 7, "recv_ms": 1200, "qty": 4},
        {"symbol_id": 7, "recv_ms": 1300, "qty": 9},
    ]


def test_the_boundary_belongs_to_the_next_piece(tmp_path):
    rows = [(1, 999, price("1"), 1), (1, 1000, price("2"), 2), (1, 1001, price("3"), 3)]
    files = [sealed(tmp_path / "one.parquet", rows)]
    left = load(plan(tmp_path, (0, 1000), files), "deal", ["recv_ms"])
    right = load(plan(tmp_path, (1000, 2000), files), "deal", ["recv_ms"])
    assert left.column("recv_ms").to_pylist() == [999]
    assert right.column("recv_ms").to_pylist() == [1000, 1001]


def test_an_empty_piece_keeps_the_schema(tmp_path):
    files = [sealed(tmp_path / "one.parquet", FIRST)]
    table = load(plan(tmp_path, (0, 1), files), "deal", ["price"])
    assert table.num_rows == 0
    assert table.schema.names == ["price"]
    assert table.schema.field("price").type == pa.decimal128(38, 12)


def test_a_sort_under_the_memory_cap_keeps_arrival_order(tmp_path):
    count = 100_000
    rows = [((index * 17) % 50, (index * 13) % 10_000, price("1"), index) for index in range(count)]
    files = [sealed(tmp_path / "shuffled.parquet", rows, group=20_000)]
    table = load(plan(tmp_path, (0, 100_000), files), "deal", ["symbol_id", "recv_ms", "qty"], memory_bytes=32 * 1024 * 1024)
    got = list(zip(table.column("symbol_id").to_pylist(), table.column("recv_ms").to_pylist(), table.column("qty").to_pylist()))
    expect = sorted(((row[0], row[1], row[3]) for row in rows), key=lambda row: (row[0], row[1], row[2]))
    assert got == expect


def test_memory_below_the_spill_floor_is_refused():
    from polaris.ingress.band import _memory

    raises(BandError, lambda: _memory(1024))


def test_cuts_abut_and_cover_the_window():
    assert cuts((0, 2500), 1000) == ((0, 1000), (1000, 2000), (2000, 2500))


def test_a_missing_symbol_is_refused(tmp_path):
    path = tmp_path / "one.parquet"
    table = pa.table(
        {
            "symbol_id": pa.array([None], pa.int32()),
            "recv_ms": pa.array([5], pa.int64()),
            "price": pa.array([price("1")], pa.decimal128(38, 12)),
            "qty": pa.array([1], pa.int64()),
        },
        schema=pa.schema(
            [
                pa.field("symbol_id", pa.int32(), nullable=True, metadata={"PARQUET:field_id": "1"}),
                pa.field("recv_ms", pa.int64(), nullable=False, metadata={"PARQUET:field_id": "2"}),
                pa.field("price", pa.decimal128(38, 12), nullable=False, metadata={"PARQUET:field_id": "3"}),
                pa.field("qty", pa.int64(), nullable=False, metadata={"PARQUET:field_id": "4"}),
            ]
        ),
    )
    pq.write_table(table, path)
    sealed_file = {"path": str(path), "size": path.stat().st_size, "rows": 1, "recv_ms": [5, 5]}
    raises(BandError, lambda: load(plan(tmp_path, (0, 10), [sealed_file]), "deal"))


def test_ingress_imports_nothing_outside_itself():
    root = Path(__file__).resolve().parents[1]
    text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
    assert "orion" not in text
    assert "import " in text

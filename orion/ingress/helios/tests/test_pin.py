"""Tables built in a temp folder. The bucket is not opened."""

from __future__ import annotations

import datetime as dt
import decimal
import json
from pathlib import Path

import pyarrow as pa
from pyiceberg.catalog.memory import InMemoryCatalog
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import DateType, DecimalType, IntegerType, LongType, NestedField

from orion.ingress.helios.pin import HINT, PinError, digest, pin
from orion.ingress.helios.scan import scan

DAY = dt.date(2026, 11, 26)
PRICE = decimal.Decimal("60928.400000000000")
SCHEMA = Schema(
    NestedField(1, "symbol_id", IntegerType(), required=True),
    NestedField(2, "event_day", DateType(), required=True),
    NestedField(3, "recv_ms", LongType(), required=True),
    NestedField(4, "price", DecimalType(38, 12), required=True),
)
ARROW = pa.schema(
    [
        pa.field("symbol_id", pa.int32(), nullable=False),
        pa.field("event_day", pa.date32(), nullable=False),
        pa.field("recv_ms", pa.int64(), nullable=False),
        pa.field("price", pa.decimal128(38, 12), nullable=False),
    ]
)
BY_DAY = PartitionSpec(PartitionField(source_id=2, field_id=1000, transform=IdentityTransform(), name="event_day"))


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def rows(start: int) -> pa.Table:
    """Three rows. ``recv_ms`` runs back inside the file, as on the band."""
    return pa.table(
        {
            "symbol_id": [2, 1, 2],
            "event_day": [DAY] * 3,
            "recv_ms": [start + 5, start, start + 9],
            "price": [PRICE] * 3,
        },
        schema=ARROW,
    )


def lake(tmp_path: Path, name: str = "deal", starts=(3000, 1000, 2000), *, spec=BY_DAY, version: str = "2"):
    """One table under ``tmp_path/warehouse``, one sealed file per start, and the hint."""
    root = f"file://{tmp_path}/warehouse"
    catalog = InMemoryCatalog("built", warehouse=root)
    catalog.create_namespace("lake")
    table = catalog.create_table(
        f"lake.{name}",
        schema=SCHEMA,
        location=f"{root}/{name}",
        partition_spec=spec,
        properties={"format-version": version},
    )
    for start in starts:
        table.append(rows(start))
    hint(tmp_path, name, table.metadata_location.rsplit("/", 1)[1] + "\n")
    return root, table


def hint(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / "warehouse" / name / "metadata" / HINT).write_text(text, encoding="utf-8")


def test_the_hint_is_stripped_and_the_named_metadata_json_is_opened(tmp_path):
    root, table = lake(tmp_path)
    plan = pin(["deal"], (0, 10_000), tmp_path / "plan.json", root=root)
    entry = plan["tables"]["deal"]
    assert entry["metadata"] == table.metadata_location
    assert entry["metadata"].endswith(".metadata.json")
    snap = table.current_snapshot()
    assert entry["snapshot_id"] == snap.snapshot_id
    assert entry["sequence_number"] == snap.sequence_number
    assert entry["sealed_ms"] == snap.timestamp_ms
    assert [(field["id"], field["name"]) for field in entry["schema"]] == [
        (1, "symbol_id"),
        (2, "event_day"),
        (3, "recv_ms"),
        (4, "price"),
    ]
    assert entry["schema"][3]["type"] == "decimal(38, 12)"


def test_a_hint_that_names_no_metadata_json_aborts(tmp_path):
    root, _ = lake(tmp_path)
    hint(tmp_path, "deal", "4\n")
    assert "does not name a metadata.json" in str(raises(PinError, lambda: pin(["deal"], (0, 10), tmp_path / "p.json", root=root)))
    hint(tmp_path, "deal", "00009-gone.metadata.json\n")
    assert "is gone" in str(raises(PinError, lambda: pin(["deal"], (0, 10), tmp_path / "p.json", root=root)))
    assert not (tmp_path / "p.json").exists()


def test_the_plan_filters_on_recv_ms_and_orders_files_by_their_lower_bound(tmp_path):
    root, _ = lake(tmp_path)
    plan = pin(["deal"], (1005, 2006), tmp_path / "plan.json", root=root)
    files = plan["tables"]["deal"]["files"]
    assert [file["recv_ms"] for file in files] == [[1000, 1009], [2000, 2009]]
    for file in files:
        assert file["rows"] == 3
        assert file["size"] == Path(file["path"].removeprefix("file://")).stat().st_size
    assert plan["window"] == [1005, 2006]
    assert plan["tables"]["deal"]["reach"] == [1000, 3009]


def test_files_with_the_same_lower_bound_stand_in_path_order(tmp_path):
    root, _ = lake(tmp_path, starts=(1000, 1000, 1000))
    paths = [file["path"] for file in pin(["deal"], (0, 5000), tmp_path / "plan.json", root=root)["tables"]["deal"]["files"]]
    assert len(paths) == 3
    assert paths == sorted(paths)


def test_an_empty_plan_is_a_result_and_names_the_reach_of_the_whole_snapshot(tmp_path):
    root, _ = lake(tmp_path)
    plan = pin(["deal"], (5000, 6000), tmp_path / "plan.json", root=root)
    assert plan["tables"]["deal"]["files"] == []
    assert plan["tables"]["deal"]["reach"] == [1000, 3009]
    assert json.loads((tmp_path / "plan.json").read_text()) == plan


def test_each_table_keeps_its_own_snapshot_and_reach(tmp_path):
    root, _ = lake(tmp_path, "deal")
    catalog_root, _ = lake(tmp_path, "depth", starts=(1500,))
    assert catalog_root == root
    plan = pin(["depth", "deal"], (0, 10_000), tmp_path / "plan.json", root=root)
    assert list(plan["tables"]) == ["depth", "deal"]
    assert plan["tables"]["depth"]["reach"] == [1500, 1509]
    assert plan["tables"]["deal"]["reach"] == [1000, 3009]
    assert plan["tables"]["depth"]["snapshot_id"] != plan["tables"]["deal"]["snapshot_id"]


def test_the_hash_covers_the_plan_and_the_keys_stay_out(tmp_path, monkeypatch):
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "built-key-name")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "built-key-value")
    monkeypatch.setenv("R2_ENDPOINT", "http://127.0.0.1:9")
    root, _ = lake(tmp_path)
    plan = pin(["deal"], (0, 10_000), tmp_path / "plan.json", root=root)
    text = (tmp_path / "plan.json").read_text()
    assert plan["hash"] == digest(plan)
    assert digest({**plan, "window": [0, 10_001]}) != plan["hash"]
    for secret in ("built-key-name", "built-key-value", "127.0.0.1"):
        assert secret not in text


def test_pin_reads_no_data_row(tmp_path):
    root, _ = lake(tmp_path)
    for file in (tmp_path / "warehouse" / "deal" / "data").rglob("*.parquet"):
        file.write_bytes(b"\0" * file.stat().st_size)
    plan = pin(["deal"], (0, 10_000), tmp_path / "plan.json", root=root)
    assert len(plan["tables"]["deal"]["files"]) == 3


def test_a_planned_file_that_is_gone_or_has_another_size_aborts(tmp_path):
    root, _ = lake(tmp_path)
    files = sorted((tmp_path / "warehouse" / "deal" / "data").rglob("*.parquet"))
    files[0].write_bytes(files[0].read_bytes() + b"x")
    assert "the manifest says" in str(raises(PinError, lambda: pin(["deal"], (0, 10_000), tmp_path / "p.json", root=root)))
    files[0].unlink()
    assert "is gone" in str(raises(PinError, lambda: pin(["deal"], (0, 10_000), tmp_path / "p.json", root=root)))


def test_a_table_the_scan_cannot_read_aborts(tmp_path):
    root, _ = lake(tmp_path, "old", version="1")
    assert "format version 1" in str(raises(PinError, lambda: pin(["old"], (0, 10), tmp_path / "p.json", root=root)))

    _, flat = lake(tmp_path, "flat", spec=PartitionSpec())
    assert flat.spec().fields == ()
    assert "identity(event_day)" in str(raises(PinError, lambda: pin(["flat"], (0, 10), tmp_path / "p.json", root=root)))

    _, grown = lake(tmp_path, "grown")
    with grown.update_schema() as update:
        update.add_column("late", LongType())
    hint(tmp_path, "grown", grown.metadata_location.rsplit("/", 1)[1] + "\n")
    assert "2 schemas" in str(raises(PinError, lambda: pin(["grown"], (0, 10), tmp_path / "p.json", root=root)))

    (tmp_path / "warehouse" / "none" / "metadata").mkdir(parents=True)
    assert "no version-hint.text" in str(raises(PinError, lambda: pin(["none"], (0, 10), tmp_path / "p.json", root=root)))


def test_a_window_or_a_table_list_that_says_nothing_aborts(tmp_path):
    root, _ = lake(tmp_path)
    raises(PinError, lambda: pin(["deal"], (10, 10), tmp_path / "p.json", root=root))
    raises(PinError, lambda: pin([], (0, 10), tmp_path / "p.json", root=root))
    raises(PinError, lambda: pin(["deal", "deal"], (0, 10), tmp_path / "p.json", root=root))


def test_scan_reads_what_pin_planned_without_iceberg(tmp_path):
    root, _ = lake(tmp_path)
    pin(["deal"], (1005, 2006), tmp_path / "plan.json", root=root)
    batches = list(scan(tmp_path / "plan.json", "deal", ["symbol_id", "recv_ms", "price"]))
    table = pa.Table.from_batches(batches)
    assert table["recv_ms"].to_pylist() == [1005, 1009, 2005, 2000]
    assert table["symbol_id"].to_pylist() == [2, 2, 2, 1]
    assert table.schema.field("price").type == pa.decimal128(38, 12)
    assert table["price"].to_pylist() == [PRICE] * 4

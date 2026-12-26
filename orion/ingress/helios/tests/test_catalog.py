"""Built snapshots in a temp folder. The bucket is not opened."""

from __future__ import annotations

import json
from pathlib import Path

from orion.ingress.helios.catalog import CatalogError, chunks


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def test_chunks_stand_in_seal_order(tmp_path):
    root = tmp_path / "warehouse"
    (root / "snapshots").mkdir(parents=True)
    (root / "deal").mkdir()
    for seal, name in ((30, "b"), (10, "a"), (20, "c")):
        (root / "snapshots" / f"{name}.json").write_text(
            json.dumps(
                {
                    "id": name,
                    "through_recv_ms": seal,
                    "tables": {"deal": f"warehouse/deal/{name}.parquet"},
                }
            ),
            encoding="utf-8",
        )
    found = chunks(f"file://{root}")
    assert [chunk["id"] for chunk in found] == ["a", "c", "b"]
    assert found[0]["tables"]["deal"].endswith("/deal/a.parquet")


def test_a_snapshot_without_a_seal_is_refused(tmp_path):
    root = tmp_path / "warehouse"
    (root / "snapshots").mkdir(parents=True)
    (root / "snapshots" / "bad.json").write_text(json.dumps({"id": "bad", "tables": {}}), encoding="utf-8")
    assert "through_recv_ms" in str(raises(CatalogError, lambda: chunks(f"file://{root}")))


def test_a_new_snapshot_is_seen_after_the_first_read(tmp_path):
    root = tmp_path / "warehouse"
    (root / "snapshots").mkdir(parents=True)
    (root / "snapshots" / "a.json").write_text(
        json.dumps({"id": "a", "through_recv_ms": 10, "tables": {"deal": "warehouse/deal/a.parquet"}}),
        encoding="utf-8",
    )
    assert [chunk["id"] for chunk in chunks(f"file://{root}")] == ["a"]
    (root / "snapshots" / "b.json").write_text(
        json.dumps({"id": "b", "through_recv_ms": 20, "tables": {"deal": "warehouse/deal/b.parquet"}}),
        encoding="utf-8",
    )
    assert [chunk["id"] for chunk in chunks(f"file://{root}")] == ["a", "b"]

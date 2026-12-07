"""Built batches behind a built pin and a built scan. The bucket is not opened."""

from __future__ import annotations

import decimal
import hashlib
import inspect
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from orion.asof import build as build_module
from orion.asof import source
from orion.asof.build import MANIFEST, BuildError, build, read
from orion.asof.source import PLAN, RANK, SourceError

A, B, SLACK = 1_000, 2_000, 50
ALL = ("depth", "deal", "ticker", "fair_price", "index_price", "funding", "contract")


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def batch(rows) -> pa.RecordBatch:
    """Rows are ``(symbol_id, recv_ms, version, price)``."""
    symbols, stamps, versions, prices = zip(*rows)
    return pa.record_batch(
        [
            pa.array(symbols, pa.int32()),
            pa.array(stamps, pa.int64()),
            pa.array(versions, pa.int64()),
            pa.array([decimal.Decimal(price) for price in prices], pa.decimal128(38, 12)),
        ],
        schema=pa.schema(
            [
                pa.field("symbol_id", pa.int32(), nullable=False, metadata={"PARQUET:field_id": "1"}),
                pa.field("recv_ms", pa.int64(), nullable=False, metadata={"PARQUET:field_id": "2"}),
                pa.field("version", pa.int64(), nullable=False, metadata={"PARQUET:field_id": "3"}),
                pa.field("price", pa.decimal128(38, 12), nullable=False, metadata={"PARQUET:field_id": "4"}),
            ]
        ),
    )


DEPTH = [
    batch([(7, 1500, 30, "2.5"), (2, 1900, 29, "60928.4"), (7, 1500, 28, "2.4")]),
    batch([(2, 1000, 5, "60928.3"), (7, 1100, 4, "0.000000297200"), (7, 1500, 3, "2.6")]),
]
DEAL = [batch([(7, 1500, 0, "2.5"), (2, 1001, 0, "60928.4")])]
CONTRACT = [batch([(7, 1000, 0, "0.1")])]


class Band:
    """A built pin and a built scan in place of Helios."""

    def __init__(self, monkeypatch, batches=None, reach=None, files=None):
        self.batches = {"depth": DEPTH, "deal": DEAL, "contract": CONTRACT} if batches is None else batches
        self.reach = reach or {}
        self.files = files or {}
        self.pins = 0
        monkeypatch.setattr(source, "pin", self.pin)
        monkeypatch.setattr(source, "scan", self.scan)

    def pin(self, tables, window, out):
        self.pins += 1
        body = {"window": list(window), "tables": {}}
        for name in tables:
            parts = self.batches.get(name, [])
            count = self.files.get(name, len(parts))
            body["tables"][name] = {
                "snapshot_id": 1,
                "schema": [{"id": index + 1, "name": field} for index, field in enumerate(DEPTH[0].schema.names)],
                "reach": self.reach.get(name, [A - 10, B + SLACK]),
                "files": [{"path": f"built/{name}/{index}.parquet", "size": 10 + index, "rows": 3} for index in range(count)],
            }
        body["hash"] = "built-" + "-".join(tables)
        Path(out).write_text(json.dumps(body), encoding="utf-8")
        return body

    def scan(self, plan, table, columns):
        assert Path(plan).name == PLAN
        assert list(columns) == DEPTH[0].schema.names
        return iter(self.batches.get(table, []))


def test_the_log_holds_one_ordered_file_per_stream_with_the_columns_of_the_exchange(tmp_path, monkeypatch):
    Band(monkeypatch)
    out = tmp_path / "log"
    manifest = build((A, B), out, ALL, SLACK)

    depth = pq.ParquetFile(out / "depth.parquet")
    table = depth.read()
    assert table.schema.names == ["symbol_id", "recv_ms", "version", "price"]
    assert table.schema.field("price").type == pa.decimal128(38, 12)
    assert table.schema.field("price").metadata == {b"PARQUET:field_id": b"4"}
    assert table["symbol_id"].to_pylist() == [2, 2, 7, 7, 7, 7]
    assert table["recv_ms"].to_pylist() == [1000, 1900, 1100, 1500, 1500, 1500]
    assert table["version"].to_pylist() == [5, 29, 4, 30, 28, 3]
    assert table["price"].to_pylist()[2] == decimal.Decimal("0.000000297200")
    sorting = depth.metadata.row_group(0).sorting_columns
    assert [(column.column_index, column.descending) for column in sorting] == [(0, False), (1, False)]

    assert manifest == json.loads((out / MANIFEST).read_text())
    assert manifest["window"] == [A, B]
    assert manifest["slack_ms"] == SLACK
    assert manifest["streams"] == list(ALL)
    assert manifest["rank"] == list(RANK) == list(ALL)
    assert manifest["plan"] == json.loads((out / PLAN).read_text())["hash"]
    assert manifest["log"]["depth"] == {
        "file": "depth.parquet",
        "rows": 6,
        "reach": [A - 10, B + SLACK],
        "reach_checked": True,
        "planned_files": 2,
    }
    assert manifest["log"]["deal"]["rows"] == 2
    assert sorted(path.name for path in out.iterdir()) == [
        "contract.parquet",
        "deal.parquet",
        "depth.parquet",
        MANIFEST,
        PLAN,
    ]


def test_the_file_hash_is_over_path_size_and_rows_of_every_planned_file(tmp_path, monkeypatch):
    Band(monkeypatch)
    manifest = build((A, B), tmp_path / "log", ("deal", "depth"), SLACK)
    listed = sorted(
        [f"built/{name}/{index}.parquet", 10 + index, 3] for name, count in (("depth", 2), ("deal", 1)) for index in range(count)
    )
    assert manifest["files"] == hashlib.sha256(json.dumps(listed, separators=(",", ":")).encode()).hexdigest()
    again = build((A, B), tmp_path / "again", ("depth", "deal"), SLACK)
    assert again["files"] == manifest["files"]
    assert again["plan"] != manifest["plan"]


def test_the_same_window_is_not_sorted_again(tmp_path, monkeypatch):
    band = Band(monkeypatch)
    out = tmp_path / "log"
    first = build((A, B), out, ("depth", "deal"), SLACK)
    assert build((A, B), out, ("depth", "deal"), SLACK) == first
    assert band.pins == 1


def test_abutting_windows_are_read_in_order_and_a_gap_is_refused(tmp_path, monkeypatch):
    Band(monkeypatch, batches={"depth": DEPTH, "deal": DEAL}, reach={"depth": [A - 10, 3_000 + SLACK], "deal": [A - 10, 3_000 + SLACK]})
    left = build((A, B), tmp_path / "left", ("depth", "deal"), SLACK)
    right = build((B, 3_000), tmp_path / "right", ("depth", "deal"), SLACK)
    assert left["window"][1] == right["window"][0]
    assert raises(BuildError, lambda: list(read((tmp_path / "right", tmp_path / "left"))))


def test_one_symbol_across_abutting_windows_is_the_single_sort(tmp_path, monkeypatch):
    """Per stream and per symbol, abutting logs equal one sort of the union.

    The raw chain is window by window. That sequence is not the symbol sequence.
    """

    depth_rows = [(2, 50, 1, "1"), (7, 10, 2, "1"), (7, 40, 3, "1"), (7, 40, 4, "1"), (2, 120, 1, "1"), (2, 150, 1, "1"), (7, 110, 1, "1")]
    deal_rows = [(7, 30, 1, "1"), (7, 130, 1, "1"), (2, 90, 1, "1")]
    band = Band(
        monkeypatch,
        batches={"depth": [batch(depth_rows)], "deal": [batch(deal_rows)]},
        reach={"depth": [0, 10_000], "deal": [0, 10_000]},
    )

    def scan(plan, table, columns):
        body = json.loads(Path(plan).read_text(encoding="utf-8"))
        start, end = body["window"]
        found = []
        for item in band.batches.get(table, []):
            stamps = item.column("recv_ms").to_pylist()
            keep = pa.array([start <= stamp < end for stamp in stamps])
            if keep.to_pylist().count(True):
                found.append(item.filter(keep))
        return iter(found)

    monkeypatch.setattr(source, "scan", scan)
    build((0, 100), tmp_path / "w0", ("depth", "deal"), 0)
    build((100, 200), tmp_path / "w1", ("depth", "deal"), 0)
    chain = [(name, symbol, stamp, version) for name, item in read((tmp_path / "w0", tmp_path / "w1")) for symbol, stamp, version in zip(item.column("symbol_id").to_pylist(), item.column("recv_ms").to_pylist(), item.column("version").to_pylist())]
    per_symbol = {}
    for name, symbol, stamp, version in chain:
        per_symbol.setdefault((name, symbol), []).append((stamp, version))
    assert per_symbol[("depth", 2)] == [(50, 1), (120, 1), (150, 1)]
    assert per_symbol[("depth", 7)] == [(10, 2), (40, 3), (40, 4), (110, 1)]
    assert per_symbol[("deal", 2)] == [(90, 1)]
    assert per_symbol[("deal", 7)] == [(30, 1), (130, 1)]
    depth = [(symbol, stamp) for name, symbol, stamp, _version in chain if name == "depth"]
    assert depth == [(2, 50), (2, 120), (2, 150), (7, 10), (7, 40), (7, 40), (7, 110)]


def test_a_folder_with_a_manifest_is_not_written_again(tmp_path, monkeypatch):
    band = Band(monkeypatch)
    out = tmp_path / "log"
    build((A, B), out, ("depth", "deal"), SLACK)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    assert "already holds a log" in str(raises(BuildError, lambda: build((A, B), out, ("depth", "deal", "contract"), SLACK)))
    assert band.pins == 1
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_a_steady_stream_that_does_not_cover_the_window_ends_the_run(tmp_path, monkeypatch):
    for index, reach in enumerate(([A + 1, B + SLACK], [A, B + SLACK - 1], None)):
        for name in ("depth", "deal", "ticker", "fair_price", "index_price", "funding"):
            Band(monkeypatch, reach={name: reach})
            out = tmp_path / f"{name}-{index}"
            assert name in str(raises(SourceError, lambda: build((A, B), out, ALL, SLACK)))
            assert not (out / MANIFEST).exists()
            assert not list(out.glob("*.parquet"))
    Band(monkeypatch, reach={"depth": [A, B + SLACK]})
    assert build((A, B), tmp_path / "edge", ALL, SLACK)["log"]["depth"]["reach"] == [A, B + SLACK]


def test_depth_and_deal_without_a_planned_file_end_the_run(tmp_path, monkeypatch):
    for name in ("depth", "deal"):
        Band(monkeypatch, files={name: 0})
        out = tmp_path / name
        assert "no planned file" in str(raises(SourceError, lambda: build((A, B), out, ALL, SLACK)))
        assert not (out / MANIFEST).exists()


def test_the_other_four_may_stay_without_a_row_and_the_manifest_names_zero_files(tmp_path, monkeypatch):
    Band(monkeypatch)
    out = tmp_path / "log"
    manifest = build((A, B), out, ALL, SLACK)
    for name in ("ticker", "fair_price", "index_price", "funding"):
        assert manifest["log"][name] == {
            "file": None,
            "rows": 0,
            "reach": [A - 10, B + SLACK],
            "reach_checked": True,
            "planned_files": 0,
        }
        assert not (out / f"{name}.parquet").exists()


def test_the_reach_of_contract_is_not_checked_and_the_manifest_says_so(tmp_path, monkeypatch):
    Band(monkeypatch, reach={"contract": [A + 400, A + 400]})
    manifest = build((A, B), tmp_path / "log", ALL, SLACK)
    assert manifest["log"]["contract"]["reach_checked"] is False
    assert manifest["log"]["contract"]["reach"] == [A + 400, A + 400]
    assert manifest["log"]["contract"]["rows"] == 1
    assert [name for name, entry in manifest["log"].items() if not entry["reach_checked"]] == ["contract"]


def test_a_written_file_with_another_row_count_ends_the_run(tmp_path, monkeypatch):
    Band(monkeypatch)
    monkeypatch.setattr(build_module, "order", lambda stream: stream.slice(1))
    out = tmp_path / "log"
    assert "the scan gave 6" in str(raises(BuildError, lambda: build((A, B), out, ("depth", "deal"), SLACK)))
    assert not (out / MANIFEST).exists()
    assert not list(out.glob("depth*"))


def test_a_stream_outside_the_seven_is_refused(tmp_path, monkeypatch):
    band = Band(monkeypatch)
    for name in ("depth_top", "depth_step", "kline"):
        raises(SourceError, lambda: build((A, B), tmp_path / name, ("depth", "deal", name), SLACK))
    raises(SourceError, lambda: build((A, B), tmp_path / "twice", ("depth", "depth"), SLACK))
    raises(SourceError, lambda: build((A, B), tmp_path / "none", (), SLACK))
    assert band.pins == 0


def test_slack_has_no_default_and_must_be_a_whole_number(tmp_path, monkeypatch):
    Band(monkeypatch)
    parameters = inspect.signature(build).parameters
    assert list(parameters) == ["window", "out", "streams", "slack_ms"]
    assert all(parameter.default is inspect.Parameter.empty for parameter in parameters.values())
    for slack in (-1, 1.5, None, True):
        raises(SourceError, lambda: build((A, B), tmp_path / f"slack-{slack}", ("depth", "deal"), slack))
    assert build((A, B), tmp_path / "zero", ("depth", "deal"), 0)["slack_ms"] == 0

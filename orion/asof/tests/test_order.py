"""Built batches. The promise in the footer of the log rests on these checks."""

from __future__ import annotations

import decimal
from pathlib import Path

import numpy as np
import pyarrow as pa

from orion.asof.order import OrderError, _Memory, disorder, order, reorder


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def stream(symbols, stamps, **more) -> pa.Table:
    columns = {
        "symbol_id": pa.array(symbols, pa.int32()),
        "recv_ms": pa.array(stamps, pa.int64()),
        "place": pa.array(range(len(symbols)), pa.int64()),
    }
    columns.update(more)
    return pa.table(columns)


def test_rows_stand_by_symbol_then_recv_ms():
    ordered = order(stream([7, 2, 7, 2, 5], [30, 20, 10, 5, 99]))
    assert ordered["symbol_id"].to_pylist() == [2, 2, 5, 7, 7]
    assert ordered["recv_ms"].to_pylist() == [5, 20, 99, 10, 30]


def test_rows_with_the_same_key_keep_the_order_of_the_plan():
    ordered = order(stream([3, 3, 1, 3, 1, 3], [50, 50, 9, 50, 9, 40]))
    assert ordered["place"].to_pylist() == [2, 4, 5, 0, 1, 3]


def test_the_sort_is_stable_on_many_ties_across_batches():
    rng = np.random.default_rng(7)
    count = 300_000
    symbols = rng.integers(0, 12, count)
    stamps = rng.integers(0, 40, count)
    whole = stream(symbols, stamps)
    pieces = pa.Table.from_batches(whole.to_batches(max_chunksize=4_099))
    assert pieces["symbol_id"].num_chunks > 50
    ordered = order(pieces)
    got = np.stack([ordered[name].to_numpy() for name in ("symbol_id", "recv_ms", "place")])
    want = np.lexsort((np.arange(count), stamps, symbols))
    assert np.array_equal(got[2], want)
    assert np.array_equal(got[0], symbols[want])
    assert np.array_equal(got[1], stamps[want])


def test_ts_cts_and_the_version_are_not_keys():
    ordered = order(
        stream(
            [1, 1, 1],
            [100, 100, 100],
            ts_ns=pa.array([9, 5, 7], pa.int64()),
            cts_ns=pa.array([3, 2, 1], pa.int64()),
            version=pa.array([12, 11, 10], pa.int64()),
        )
    )
    assert ordered["version"].to_pylist() == [12, 11, 10]
    assert ordered["ts_ns"].to_pylist() == [9, 5, 7]


def test_no_row_is_dropped_and_no_value_is_changed():
    price = pa.array([decimal.Decimal("60928.400000000000"), decimal.Decimal("0.000000297200"), None], pa.decimal128(38, 12))
    before = stream([2, 1, 2], [5, 5, 5], price=price)
    after = order(before)
    assert after.schema == before.schema
    assert after.num_rows == before.num_rows
    assert sorted(after.to_pylist(), key=lambda row: row["place"]) == before.to_pylist()
    assert after["price"].to_pylist() == [decimal.Decimal("0.000000297200"), decimal.Decimal("60928.400000000000"), None]


def test_a_stream_without_a_key_is_refused():
    assert "recv_ms" in str(raises(OrderError, lambda: order(pa.table({"symbol_id": pa.array([1], pa.int32())}))))
    holed = pa.table({"symbol_id": pa.array([1, None], pa.int32()), "recv_ms": pa.array([1, 2], pa.int64())})
    assert "symbol_id" in str(raises(OrderError, lambda: order(holed)))


def _batch(rows: list[tuple[int, int]]) -> pa.RecordBatch:
    return pa.table(
        {"symbol_id": [symbol for symbol, _stamp in rows], "recv_ms": [stamp for _symbol, stamp in rows], "qty": [1] * len(rows)}
    ).to_batches()[0]


def _pairs(batches) -> list[tuple[int, int]]:
    out = []
    for batch in batches:
        out.extend(zip(batch.column("symbol_id").to_pylist(), batch.column("recv_ms").to_pylist()))
    return out


def test_the_disorder_is_the_largest_step_backward():
    assert disorder(iter([_batch([(7, 0), (7, 100), (7, 40), (7, 90)])]), 7) == 60
    assert disorder(iter([_batch([(1, 5), (7, 0), (7, 10)])]), 7) == 0


def test_a_row_leaves_before_the_scan_ends(tmp_path):
    seen = []

    def batches():
        yield _batch([(7, 0), (7, 10)])
        seen.append("second")
        yield _batch([(7, 50)])
        seen.append("third")
        yield _batch([(7, 100)])

    released = reorder(batches(), 30, tmp_path)
    assert _pairs([next(released)]) == [(7, 0), (7, 10)]
    assert seen == ["second"]
    assert _pairs(released) == [(7, 50), (7, 100)]


def test_a_row_past_the_bound_stops_the_run(tmp_path):
    def batches():
        yield _batch([(7, 0), (7, 100)])
        yield _batch([(7, 40)])

    assert "40" in str(raises(OrderError, lambda: _pairs(reorder(batches(), 50, tmp_path))))


def test_a_spill_stays_on_the_scratch_and_the_order_holds(tmp_path):
    rows = [(1, 0), (2, 5), (1, 3), (2, 8), (1, 100)]
    found = []

    def batches():
        yield _batch(rows[:2])
        found.extend(tmp_path.glob("run-*.parquet"))
        yield _batch(rows[2:])

    assert _pairs(reorder(batches(), 10, tmp_path, spill_at=2)) == [(1, 0), (1, 3), (1, 100), (2, 5), (2, 8)]
    assert found
    assert list(tmp_path.glob("run-*.parquet")) == []


def test_another_symbol_is_not_kept(tmp_path):
    seen = []

    def batches():
        yield _batch([(8, 0), (7, 0), (8, 1), (7, 10)] + [(8, index) for index in range(1000)])
        seen.append("second")
        yield _batch([(7, 50)])

    released = reorder(batches(), 30, tmp_path, symbol=7)
    assert _pairs([next(released)]) == [(7, 0), (7, 10)]
    assert seen == ["second"]
    assert _pairs(released) == [(7, 50)]


def test_a_taken_row_frees_its_batch():
    memory = _Memory()
    index = memory.add_batch(_batch([(7, 1), (7, 2)]))
    memory.note(0, index, 0)
    memory.note(1, index, 1)
    assert memory.take([0]).column("recv_ms").to_pylist() == [1]
    assert memory.batches[0] is not None
    assert memory.take([1]).column("recv_ms").to_pylist() == [2]
    assert memory.batches == [None]
    assert memory.where == {}


def test_scratch_on_the_network_volume_is_refused():
    assert "container" in str(raises(OrderError, lambda: _pairs(reorder(iter(()), 1_000, Path("/workspace/starbit-stream")))))

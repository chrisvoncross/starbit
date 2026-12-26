"""Built chunk files. The bucket is not opened."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from orion.ingress.helios.chunk import ChunkError, read


def raises(kind, call):
    try:
        call()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def test_a_chunk_opens_only_the_named_files_and_keeps_one_symbol(tmp_path):
    deal = tmp_path / "deal.parquet"
    other = tmp_path / "other.parquet"
    pq.write_table(pa.table({"symbol_id": [7, 2, 7], "recv_ms": [1, 2, 3], "price": [1.0, 2.0, 3.0]}), deal)
    pq.write_table(pa.table({"symbol_id": [7], "recv_ms": [9], "price": [9.0]}), other)
    chunk = {"id": "one", "through_recv_ms": 3, "tables": {"deal": str(deal)}}
    held = read(chunk, 7)
    assert list(held) == ["deal"]
    assert held["deal"]["recv_ms"].to_pylist() == [1, 3]
    assert held["deal"]["price"].to_pylist() == [1.0, 3.0]


def test_a_named_file_that_is_gone_ends_the_run(tmp_path):
    chunk = {"id": "one", "through_recv_ms": 1, "tables": {"deal": str(tmp_path / "gone.parquet")}}
    assert "gone" in str(raises(ChunkError, lambda: read(chunk)))

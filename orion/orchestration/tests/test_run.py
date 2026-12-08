from pathlib import Path

import pyarrow as pa

import orion.asof.source as source
import orion.orchestration.run as caller
from orion.asof.order import OrderError, reorder
from orion.orchestration.run import run


def _batch(rows: list[tuple[int, int]]) -> pa.RecordBatch:
    return pa.table({"symbol_id": [symbol for symbol, _stamp in rows], "recv_ms": [stamp for _symbol, stamp in rows]}).to_batches()[0]


def test_the_run_releases_rows_from_container_disk(tmp_path, monkeypatch):
    def fake_plan(streams, window, out):
        assert Path(out) == tmp_path
        assert streams == ("depth",)
        return {"window": window, "tables": {name: {"schema": [{"name": "symbol_id"}, {"name": "recv_ms"}]} for name in streams}}

    def fake_close(body, slack_ms):
        assert slack_ms == 0
        return {name: True for name in body["tables"]}

    def fake_rows(body, stream, out):
        assert stream == "depth"
        yield _batch([(2, 5), (1, 0), (1, 40)])

    monkeypatch.setattr(source, "plan", fake_plan)
    monkeypatch.setattr(source, "close", fake_close)
    monkeypatch.setattr(source, "rows", fake_rows)
    got = []
    for name, batch in run((0, 15), 1, scratch=tmp_path, streams=("depth",)):
        got.append((name, list(zip(batch.column("symbol_id").to_pylist(), batch.column("recv_ms").to_pylist()))))
    assert got == [("depth", [(1, 0), (1, 40)])]
    assert not (tmp_path / "plan.json").exists()


def test_the_streams_leave_on_one_clock(tmp_path, monkeypatch):
    def fake_plan(streams, window, out):
        assert Path(out) == tmp_path
        return {"window": window, "tables": {name: {"schema": [{"name": "symbol_id"}, {"name": "recv_ms"}]} for name in streams}}

    def fake_close(body, slack_ms):
        return {name: True for name in body["tables"]}

    def fake_rows(body, stream, out):
        if stream == "depth":
            yield _batch([(1, 0), (1, 10)])
        elif stream == "deal":
            yield _batch([(1, 10), (1, 20)])
        else:
            raise AssertionError(stream)

    monkeypatch.setattr(source, "plan", fake_plan)
    monkeypatch.setattr(source, "close", fake_close)
    monkeypatch.setattr(source, "rows", fake_rows)
    got = []
    for name, batch in run((0, 50), 1, scratch=tmp_path, streams=("depth", "deal")):
        for stamp in batch.column("recv_ms").to_pylist():
            got.append((name, stamp))
    assert got == [("depth", 0), ("depth", 10), ("deal", 10), ("deal", 20)]


def test_a_stream_without_a_measured_bound_does_not_start(tmp_path):
    try:
        list(run((0, 15), 187, scratch=tmp_path, streams=("contract",)))
    except OrderError as error:
        assert "contract" in str(error)
    else:
        raise AssertionError("contract started")


def test_the_caller_uses_the_one_order():
    assert caller.source is source
    assert caller.reorder is reorder

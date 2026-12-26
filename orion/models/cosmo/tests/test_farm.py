from orion.ingress.helios.catalog import RANK
from orion.models.cosmo.config import ARROW_CPU, ARROW_IO, CHAMPIONS, ENV_ACCESS_KEY, ENV_ENDPOINT, ENV_SECRET_KEY, FARM_BUCKET, FARM_START, FARM_WORKERS, LOOKBACK_MS, MEASURED_MS, TORCH_THREADS, WAREHOUSE, bind, farm_ready
from orion.models.cosmo.farm.scale import Hear, fit_last, hear, restore
from orion.models.cosmo.farm.stream import LEAF, Message, farm_pool, walk_many
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.read.grammar import STREAMS


def test_farm_source_lives_in_config_and_reads_env_names():
    assert FARM_BUCKET == "hekios"
    assert WAREHOUSE == "s3://hekios/warehouse"
    assert ENV_ENDPOINT == "R2_ENDPOINT"
    assert ENV_ACCESS_KEY == "R2_ACCESS_KEY_ID"
    assert ENV_SECRET_KEY == "R2_SECRET_ACCESS_KEY"
    assert farm_ready() == WAREHOUSE
    assert tuple(LEAF) == RANK
    assert set(MEASURED_MS) == set(LEAF)
    assert set(LEAF.values()) <= set(STREAMS)
    bind()
    import pyarrow as pa
    import torch
    assert FARM_WORKERS == len(CHAMPIONS)
    assert ARROW_CPU == FARM_WORKERS
    assert torch.get_num_threads() == TORCH_THREADS
    assert pa.cpu_count() == ARROW_CPU
    assert pa.io_thread_count() == ARROW_IO
    assert farm_pool()._max_workers == FARM_WORKERS


def test_until_keeps_every_print_and_hides_later_rows():
    tape = Tape()
    tape.append(Message(7, "deal", 100, 5.0, "", 1.0))
    tape.append(Message(7, "deal", 200, 6.0, "", 1.0))
    tape.append(Message(7, "ticker", 200, 6.0))
    seen = tape.until(150)
    assert [message.recv_ms for message in seen] == [100]
    assert [message.recv_ms for message in tape.until(200)] == [100, 200, 200]
    assert not hasattr(tape, "_recv")
    assert not hasattr(tape, "_value")
    assert not hasattr(tape, "_size")
    assert tape.points("deal", 200) == ((100, 5.0), (200, 6.0))


def test_scale_round_trips_a_heard_number():
    heard = hear(12.0, 10.0, 2.0)
    assert abs(restore(heard, 10.0, 2.0) - 12.0) < 1e-9


def test_trim_keeps_the_window_and_the_heard_floor():
    from orion.models.cosmo.config import KEEP_MS
    from orion.models.cosmo.farm.scale import fit
    from orion.models.cosmo.sight.look import look

    tape = Tape()
    start = 1_000_000
    for index in range(40):
        stamp = start + index * 20_000
        tape.append(Message(7, "depth", stamp, 100.0 + index, "bid" if index % 2 == 0 else "ask", 1.0))
        tape.append(Message(7, "deal", stamp, 100.5 + index, "", 1.0))
        tape.trim(stamp)
    last = start + 39 * 20_000
    assert min(message.recv_ms for message in tape.messages) >= last - KEEP_MS
    assert len(tape.messages) < 40
    full = Tape()
    for index in range(40):
        stamp = start + index * 20_000
        full.append(Message(7, "deal", stamp, 100.5 + index, "", 1.0))
    trimmed = Tape()
    for index in range(40):
        stamp = start + index * 20_000
        trimmed.append(Message(7, "deal", stamp, 100.5 + index, "", 1.0))
        trimmed.trim(stamp)
    stamps = [start + index * 20_000 for index in range(40)]
    values = [100.5 + index for index in range(40)]
    heard, _loc, _scale = fit(stamps, values)
    assert abs(trimmed.heard(-1, None)[0] - float(heard[-1])) < 1e-9
    sight = look(tape, last)
    assert sight.stream.numel() > 0
    assert sight.stream.numel() <= 2048


def test_contract_writes_the_tick_on_the_tape():
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 0.01),)))
    assert tape.tick_at(90) == 0.01
    assert tape.tick_at(89) is None
    held = Tape.restore(tape.hold())
    assert held.tick_at(90) == 0.01


def test_running_hear_matches_fit_last():
    tape = Tape()
    hear_run = Hear()
    stamps = []
    values = []
    for index in range(40):
        stamp = 1_000_000 + index * 1_000
        value = 100.0 + index * 0.5
        tape.append(Message(7, "deal", stamp, value, "", 1.0))
        stamps.append(stamp)
        values.append(value)
        heard, loc, scale = fit_last(stamps, values)
        assert abs(tape.heard(-1, None)[0] - float(heard)) < 1e-9
        assert abs(hear_run.push(stamp, value) - float(heard)) < 1e-9
        fitted = tape.path_fit(stamp)
        assert fitted is not None
        assert abs(fitted[0] - loc) < 1e-9
        assert abs(fitted[1] - scale) < 1e-9
    assert tape.series("deal", "value", stamps[-1])[-1] == (stamps[-1], values[-1])
    assert tape.price_path()[-1] == (stamps[-1], values[-1])
    times, heard_path = tape.path_heard(stamps[-1])
    view_t, view_v, view_h = tape.path_view(stamps[-1])
    assert len(times) == len(stamps)
    assert view_t.tolist() == times.tolist()
    assert view_v.tolist() == values
    assert view_h.tolist() == heard_path.tolist()
    assert abs(float(heard_path[-1]) - tape.heard(-1, None)[0]) < 1e-9
    wide = Tape()
    wide_stamps = []
    wide_values = []
    for index in range(40):
        stamp = 1_000_000 + index * 20_000
        value = 100.0 + index * 0.5
        wide.append(Message(7, "deal", stamp, value, "", 1.0))
        wide_stamps.append(stamp)
        wide_values.append(value)
        left = 0
        while left < len(wide_stamps) and wide_stamps[left] < stamp - LOOKBACK_MS:
            left += 1
        _heard, loc, scale = fit_last(wide_stamps[left:], wide_values[left:])
        fitted = wide.path_fit(stamp)
        assert fitted is not None
        assert abs(fitted[0] - loc) < 1e-9
        assert abs(fitted[1] - scale) < 1e-9
        assert fitted[2] == wide_values[left]
        assert fitted[3] == value


def test_hold_restores_the_living_tape():
    tape = Tape()
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    tape.append(Message(7, "deal", 140, 11.0, "", 1.0))
    held = tape.hold()
    again = Tape.restore(held)
    assert again.price_path() == tape.price_path()
    assert again.heard(-1, None) == tape.heard(-1, None)
    assert again.path_heard(140)[1].tolist() == tape.path_heard(140)[1].tolist()
    assert again.seq == tape.seq
    nxt = Message(7, "deal", 180, 11.5, "", 1.0)
    tape.append(nxt)
    again.append(nxt)
    assert again.price_path() == tape.price_path()
    assert again.heard(-1, None) == tape.heard(-1, None)
    assert again.path_heard(180)[1].tolist() == tape.path_heard(180)[1].tolist()


def test_walk_many_merges_champions_by_receive_time():
    windows = {CHAMPIONS[0]: (FARM_START, FARM_START + 30_000), CHAMPIONS[1]: (FARM_START, FARM_START + 30_000)}
    prev = None
    symbols = set()
    n = 0
    for symbol, message in walk_many(windows, limit=4):
        assert message.symbol == symbol
        if prev is not None:
            assert message.recv_ms >= prev
        prev = message.recv_ms
        symbols.add(symbol)
        n += 1
        if n >= 400:
            break
    assert n > 0
    assert symbols == set(windows)

import math

import numpy as np
import torch

from orion.models.cosmo.config import CONTEXT, EVENT, SEQ_LEN
from orion.models.cosmo.farm.scale import fit_last
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.read.grammar import token_id, tokens, parse
from orion.models.cosmo.read.interpret import at, points_at
from orion.models.cosmo.sight.look import look, to_device, visible_move
from orion.models.cosmo.task.mark import task_tokens


def test_look_packs_the_stream_sequence_and_the_task():
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 0.01),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    tape.append(Message(7, "deal", 140, 11.0, "", 2.0))
    tape.append(Message(7, "ticker", 180, 11.0))
    tape.append(Message(7, "deal", 400, 15.0, "", 1.0))
    sight = look(tape, 200)
    assert sight.task.numel() == len(task_tokens())
    assert sight.stream.numel() == SEQ_LEN
    assert int((~sight.pad).sum()) == 5
    assert sight.event.shape[-1] == EVENT
    assert sight.context.numel() == CONTEXT
    assert np.isfinite(sight.context).all()
    assert np.isfinite(sight.event[:, 4]).all()
    assert sight.book == 11.0
    assert sight.scale == 0.01
    later = look(tape, 400)
    assert later.stream.numel() == SEQ_LEN
    assert int((~later.pad).sum()) == 6
    seen = visible_move(tape, 200)
    assert seen["window_n"] == 5
    assert seen["path_last"] == 11.0
    assert seen["drift"] == 0.0
    assert seen["heading"] in (-1.0, 0.0, 1.0)
    moved = to_device(sight, torch.device("cuda"))
    assert moved.stream.is_cuda
    assert moved.ready is not None
    again = look(tape, 400)
    moved_again = to_device(again, torch.device("cuda"))
    net = Net().to(torch.device("cuda"))
    with torch.no_grad():
        net(moved)
        net(moved_again)
    del moved
    torch.cuda.empty_cache()
    with torch.no_grad():
        net(moved_again)
    reading = "distance(book,deal)"
    kept = look(tape, 200, (reading,))
    want = [token_id(token) for token in tokens(parse(reading))]
    assert kept.kept_id.tolist() == want
    assert all(index > 0 for index in kept.kept_id.tolist())
    assert kept.task.tolist() == [token_id(name) for name in task_tokens()]
    points = points_at(parse(reading), tape, 200)
    stamps = np.fromiter((stamp for stamp, _value in points), dtype=np.int64, count=len(points))
    values = np.fromiter((value for _stamp, value in points), dtype=np.float64, count=len(points))
    heard, _loc, _scale = fit_last(stamps, values)
    assert abs(float(kept.kept_val[-1]) - float(heard)) < 1e-6


def test_look_has_no_scale_without_tick_or_path():
    tape = Tape()
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    assert look(tape, 100).scale is None
    tape.append(Message(7, "contract", 110, None, "", 0.0, (("price_unit", 0.01),)))
    assert look(tape, 110).scale == 0.01


def test_look_hears_a_kept_reading_and_keeps_the_reader_raw():
    tape = Tape()
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0, (("version", 5_495_287_808),)))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0, (("version", 5_495_287_808),)))
    tape.append(Message(7, "deal", 140, 11.0, "", 2.0))
    raw_book = at(parse("book"), tape, 140)
    raw_version = at(parse("depth_version"), tape, 140)
    raw_size = at(parse("size(deal)"), tape, 140)
    assert raw_book == 11.0
    assert raw_version == 5_495_287_808
    assert raw_size == 2.0
    book = look(tape, 140, ("book",))
    version = look(tape, 140, ("depth_version",))
    size = look(tape, 140, ("size(deal)",))
    points = points_at(parse("book"), tape, 140)
    stamps = np.fromiter((stamp for stamp, _value in points), dtype=np.int64, count=len(points))
    values = np.fromiter((value for _stamp, value in points), dtype=np.float64, count=len(points))
    heard, _loc, _scale = fit_last(stamps, values)
    assert abs(float(book.kept_val[-1]) - float(heard)) < 1e-6
    assert abs(float(version.kept_val[-1]) - math.asinh(raw_version)) < 1e-5
    assert abs(float(size.kept_val[-1]) - math.log1p(raw_size)) < 1e-6
    assert abs(float(version.kept_val[-1])) < 40.0

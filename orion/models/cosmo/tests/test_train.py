import torch

from orion.models.cosmo.config import AMP_DTYPE, BATCH, CHAMPIONS, EPOCHS, FARM_END, FARM_START, LR, PATIENCE, PROOF_MS, PROOF_SYMBOL, STREAM_EVERY, VAL_MS
from orion.models.cosmo.farm.stream import Message
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.run.train import _print_key, _tape_bag, close_turn, name_step, stream_step, train_windows, val_window
from orion.models.cosmo.task.turn import Walk, held
from orion.models.cosmo.voyager.name import carry, price_many, speak_many, standing
from orion.models.cosmo.sight.look import look, to_device
from orion.models.cosmo.task.turn import Turn


def test_speak_many_names_a_living_batch_on_one_forward():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    net = Net().to(device)
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 1.0),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    rows = speak_many(net, ((tape, 100, (), None), (tape, 100, (), None)))
    assert len(rows) == 2
    assert all(row["action"] in ("sit", "ask", "name") for row in rows)
    assert all(row["sight"].pad is not None for row in rows)
    priced = price_many(net, ((tape, 100, (), None), (tape, 100, (), None)))
    assert len(priced) == 2


def test_train_windows_keep_proof_out_and_validation_at_the_tail():
    assert EPOCHS == 10 and BATCH == 32 and STREAM_EVERY == 32 and PATIENCE == 2
    assert AMP_DTYPE == "bfloat16"
    windows = train_windows(PROOF_SYMBOL)
    assert windows == [(FARM_START + PROOF_MS, FARM_END - VAL_MS)]
    other = train_windows(805)
    assert other == [(FARM_START, FARM_END - VAL_MS)]
    assert val_window() == (FARM_END - VAL_MS, FARM_END)
    for start, end in windows + other:
        assert end <= FARM_END - VAL_MS
        assert start >= FARM_START
    assert len(CHAMPIONS) == 26


def test_resume_skips_prints_already_on_the_tape():
    tape = Tape()
    first = Message(7, "deal", 100, 5.0, "", 1.0)
    second = Message(7, "deal", 200, 6.0, "", 1.0)
    tape.append(first)
    bag = _tape_bag(tape)
    assert bag[_print_key(first)] == 1
    assert _print_key(second) not in bag


def test_stream_and_name_steps_move_the_acting_heads():
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR)
    tape = Tape()
    tape.append(Message(7, "contract", 90, None, "", 0.0, (("price_unit", 1.0),)))
    tape.append(Message(7, "depth", 100, 10.0, "bid", 1.0))
    tape.append(Message(7, "depth", 100, 12.0, "ask", 1.0))
    before = to_device(look(tape, 100), device)
    message = Message(7, "deal", 140, 11.0, "", 1.0)
    tape.append(message)
    stream_loss = stream_step(net, opt, before, message, tape, device)
    assert stream_loss == stream_loss
    tape.append(Message(7, "depth", 160, 10.0, "bid", 1.0, (("version", 5_495_287_808),)))
    kept_sight = to_device(look(tape, 160, ("depth_version",)), device)
    arrived = Message(7, "deal", 180, 11.0, "", 1.0)
    tape.append(arrived)
    kept_loss = stream_step(net, opt, kept_sight, arrived, tape, device)
    assert kept_loss == kept_loss
    assert all(torch.isfinite(parameter).all() for parameter in net.parameters())
    turn = Turn(7, 500, 102.0, 800, 100.0, 100, 1.0)
    path = [(100, 100.0), (400, 101.0), (500, 102.0), (800, 101.0)]
    assert held(turn, 100) and held(turn, 300) and not held(turn, 400)
    early = {"stamp": 160, "chose": "name", "action": "name", "pair": (11.0, 10.0), "reading": None, "book": 11.0, "scale": 1.0}
    late = {"stamp": 400, "chose": "name", "action": "name", "pair": (11.0, 10.0), "reading": None, "book": 11.0, "scale": 1.0}
    assert standing([early, late], turn)["stamp"] == 160
    kept_name = {"stamp": 520, "chose": "name", "action": "name", "pair": (11.0, 10.0), "reading": None, "book": 11.0, "scale": 1.0}
    lane = {"tape": tape, "walker": Walk(), "pool": (), "names": [early, late, kept_name], "marks": [100, 160, 400, 520]}
    samples, _kept, note = close_turn(net, lane, path, turn, device)
    assert note["stamp"] == 160
    assert [row["stamp"] for row in lane["names"]] == [520]
    assert lane["marks"] == [520]
    assert carry([100, 500, 520], turn) == [500, 520]
    assert samples
    assert all(sample["act"] in (0, 1, 2) for sample in samples)
    assert any(sample["act"] == 2 for sample in samples)
    loss = name_step(net, opt, samples[:BATCH], device)
    assert loss == loss
    kept = dict(samples[0])
    kept["kept_name"] = "log(depth_flag)"
    kept_loss = name_step(net, opt, [kept], device)
    assert kept_loss == kept_loss
    try:
        name_step(net, opt, samples * (BATCH + 1), device)
    except RuntimeError as err:
        assert "BATCH" in str(err)
    else:
        raise AssertionError("a name step took more than BATCH sights")
    grads = [parameter.grad for parameter in net.act.parameters()] + [parameter.grad for parameter in net.price.parameters()]
    assert any(grad is not None and torch.isfinite(grad).all() and float(grad.abs().sum()) > 0 for grad in grads)

"""Offline Multi-Epoch. Strom, Nennen, Werkzeug. GPU-Hot-Path. Kein Vorladen."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from orion.models.cosmo.config import bind

bind()

import numpy as np
import torch

from orion.models.cosmo.config import (
    AMP,
    BATCH,
    CHAMPIONS,
    CLIP,
    DEVICE,
    EPOCHS,
    FARM_END,
    FARM_START,
    HUBER_DELTA,
    KEEP_MS,
    LR,
    MEASURED_MS,
    PATIENCE,
    PROOF_MS,
    PROOF_SYMBOL,
    SAVE_EVERY,
    STITCH_MS,
    STREAM_EVERY,
    VAL_MS,
    WEIGHT_DECAY,
)
from orion.models.cosmo.farm.stream import walk_many
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.memory import dump, load, norm
from orion.models.cosmo.net.net import Net, count_params, mixed
from orion.models.cosmo.run.ckpt import KEEP, load_latest, pack, restore, save
from orion.models.cosmo.run import log
from orion.models.cosmo.sight.look import SIDE, STREAM_ID, attach, collate, heard_mid, look, to_device
from orion.models.cosmo.task.mark import quote, sell
from orion.models.cosmo.task.turn import Walk, advance, held
from orion.models.cosmo.voyager.name import ACTS, carry, judge, settle, speak_many, standing
from orion.models.cosmo.voyager.search import as_pool, teach


def train(limit: int | None = None) -> Path:
    """Walk every champion on the farm clock. Learn stream, naming, and kept readings. Stop on validation."""
    if DEVICE != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("training needs CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    net = Net().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    step = 0
    epoch0 = 0
    kept = {symbol: as_pool(()) for symbol in CHAMPIONS}
    best = None
    wait = 0
    payload = load_latest()
    resume_recv = None
    held_lanes = None
    if payload is not None:
        try:
            step, held = restore(payload, net, opt)
            kept = {symbol: as_pool(held.get(symbol) if symbol in held else held.get(str(symbol))) for symbol in CHAMPIONS}
            if not all(torch.isfinite(parameter).all() for parameter in net.parameters()):
                raise RuntimeError("checkpoint is not finite")
            if "lanes" not in payload:
                raise RuntimeError("checkpoint has no tape state")
            held_lanes = payload.get("lanes") or {}
            if not isinstance(held_lanes, dict):
                raise RuntimeError("checkpoint has no tape state")
            epoch0 = int(payload.get("epoch") or 0)
            best = payload.get("best")
            wait = int(payload.get("wait") or 0)
            if held_lanes:
                missing = [symbol for symbol in CHAMPIONS if symbol not in held_lanes and str(symbol) not in held_lanes]
                if missing:
                    raise RuntimeError("checkpoint tape state is incomplete")
                resume_recv = int(payload.get("recv_ms") or 0)
            else:
                held_lanes = None
                resume_recv = None
            log.write("resume", step=step, epoch=epoch0)
        except RuntimeError as err:
            log.write("fresh", reason=str(err))
            net = Net().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            step = 0
            epoch0 = 0
            kept = {symbol: as_pool(()) for symbol in CHAMPIONS}
            best = None
            wait = 0
            resume_recv = None
            held_lanes = None
    log.write("start", params=count_params(net), device=str(device), amp=AMP)
    saver = ThreadPoolExecutor(max_workers=1)
    pending = None
    started = time.perf_counter()
    last_recv = 0
    try:
        for epoch in range(epoch0, EPOCHS):
            net.train()
            hits = 0
            named_n = 0
            tally = _tally()
            skip = {}
            if held_lanes:
                lanes = _lanes(kept, held_lanes)
                for symbol, lane in lanes.items():
                    skip[symbol] = _tape_bag(lane["tape"])
                    if lane["tape"].messages:
                        lane["before"] = to_device(attach(look(lane["tape"], lane["tape"].messages[-1].recv_ms, lane["pool"].names), lane.get("memory")), device)
                held_lanes = None
            else:
                lanes = _lanes(kept)
            open_loss = None
            batch: list[dict] = []
            pending_speak: list[tuple] = []
            windows = {}
            for symbol in CHAMPIONS:
                got = train_windows(symbol)
                if got:
                    start, end = got[0]
                    if resume_recv:
                        start = max(start, resume_recv - STITCH_MS - max(MEASURED_MS.values()))
                    windows[symbol] = (start, end)
            for symbol, message in walk_many(windows, limit=limit):
                lane = lanes[symbol]
                bag = skip.get(symbol)
                if bag is not None:
                    key = _print_key(message)
                    if bag.get(key, 0) > 0:
                        bag[key] -= 1
                        continue
                last_recv = message.recv_ms
                path, fresh = advance(lane["tape"], lane["walker"], message, symbol)
                lane["seen"] += 1
                if lane["before"] is not None and lane["seen"] % STREAM_EVERY == 0:
                    _flush_speak(net, pending_speak)
                    if open_loss is not None:
                        _finite(float(open_loss), net, step, "stream")
                        pending = _checkpoint(saver, pending, step, net, opt, _kept_of(lanes), message.recv_ms, epoch, best, wait, _seen_of(lanes), _hold_lanes(lanes))
                    open_loss = stream_step(net, opt, lane["before"], message, lane["tape"], device, lane.get("stream_prev"))
                    lane["stream_prev"] = lane["before"]
                    step += 1
                    lane["before"] = None
                if (lane["seen"] + 1) % STREAM_EVERY == 0:
                    lane["before"] = to_device(attach(look(lane["tape"], message.recv_ms, lane["pool"].names), lane.get("memory")), device)
                if path:
                    stamp = message.recv_ms
                    lane["marks"].append(stamp)
                    cutoff = stamp - KEEP_MS
                    lane["marks"] = [mark for mark in lane["marks"] if mark >= cutoff]
                    lane["sights"] = {mark: sight for mark, sight in lane["sights"].items() if mark >= cutoff}
                    pending_speak.append((lane, stamp))
                    if len(pending_speak) >= BATCH:
                        _flush_speak(net, pending_speak)
                for turn in fresh:
                    _flush_speak(net, pending_speak)
                    samples, lane["pool"], note = close_turn(net, lane, path, turn, device)
                    note["memory_norm"] = lane.get("memory_norm")
                    log.write("turn", where="train", epoch=epoch, step=step, symbol=symbol, stamp=note["stamp"], **_turn_fields(note))
                    _count(tally, note)
                    batch.extend(samples)
                    named_n += 1
                    if note["hit"]:
                        hits += 1
                    while len(batch) >= BATCH:
                        _flush_speak(net, pending_speak)
                        if open_loss is not None:
                            _finite(float(open_loss), net, step, "stream")
                            pending = _checkpoint(saver, pending, step, net, opt, _kept_of(lanes), message.recv_ms, epoch, best, wait, _seen_of(lanes), _hold_lanes(lanes))
                            open_loss = None
                        step = _name_print(net, opt, batch[:BATCH], device, step, epoch, hits, named_n, lanes, tally)
                        batch = batch[BATCH:]
            _flush_speak(net, pending_speak)
            if open_loss is not None:
                _finite(float(open_loss), net, step, "stream")
                pending = _checkpoint(saver, pending, step, net, opt, _kept_of(lanes), last_recv, epoch, best, wait, _seen_of(lanes), _hold_lanes(lanes))
            if batch:
                step = _name_print(net, opt, batch, device, step, epoch, hits, named_n, lanes, tally)
            kept = _kept_of(lanes)
            resume_recv = None
            val = validate(net, kept, device, limit, epoch)
            log.write("val", epoch=epoch, loss=val["loss"], turns=val["turns"], named=val["named"], side=val["side"], hit=val["hit"])
            if best is None or val["loss"] < best:
                best = val["loss"]
                wait = 0
            else:
                wait += 1
            save(step, pack(step, net, opt, kept, last_recv, epoch + 1, best, wait, {}, {}))
            if wait >= PATIENCE:
                log.write("stop", epoch=epoch, wait=wait)
                break
        if pending is not None:
            pending.result()
    finally:
        saver.shutdown(wait=True)
    elapsed = time.perf_counter() - started
    log.write("done", steps=step, elapsed=round(elapsed, 1))
    return KEEP / "latest"


def _lanes(kept: dict, held: dict | None = None) -> dict[int, dict]:
    lanes = {}
    for symbol in CHAMPIONS:
        row = None if not held else held.get(symbol) or held.get(str(symbol))
        pool = as_pool(kept.get(symbol) if symbol in kept else kept.get(str(symbol)))
        if row:
            walker = Walk()
            walker.restore(tuple(row["walker"]))
            lanes[symbol] = {
                "tape": Tape.restore(row["tape"]),
                "walker": walker,
                "pool": pool,
                "seen": int(row.get("seen") or 0),
                "before": None,
                "names": list(row.get("names") or ()),
                "marks": list(row.get("marks") or ()),
                "sights": {},
                "memory": load(row.get("memory"), torch.device("cuda")),
                "stream_prev": None,
                "prevs": {},
            }
        else:
            lanes[symbol] = {"tape": Tape(), "walker": Walk(), "pool": pool, "seen": 0, "before": None, "names": [], "marks": [], "sights": {}, "memory": None, "stream_prev": None, "prevs": {}}
    return lanes


def _hold_lanes(lanes: dict[int, dict]) -> dict[int, dict]:
    return {
        symbol: {
            "tape": lane["tape"].hold(),
            "walker": lane["walker"].snapshot(),
            "seen": int(lane["seen"]),
            "names": list(lane.get("names") or ()),
            "marks": list(lane.get("marks") or ()),
            "memory": dump(lane.get("memory")),
        }
        for symbol, lane in lanes.items()
    }


def _print_key(message) -> tuple:
    return (message.stream, message.recv_ms, message.value, message.side, message.size, message.columns)


def _tape_bag(tape: Tape) -> dict[tuple, int]:
    bag: dict[tuple, int] = {}
    for message in tape.messages:
        key = _print_key(message)
        bag[key] = bag.get(key, 0) + 1
    return bag


def _kept_of(lanes: dict[int, dict]) -> dict:
    return {symbol: lane["pool"] for symbol, lane in lanes.items()}


def _kept_n(lanes: dict[int, dict]) -> int:
    return sum(len(lane["pool"].names) for lane in lanes.values())


def _seen_of(lanes: dict[int, dict]) -> dict[int, int]:
    return {symbol: int(lane["seen"]) for symbol, lane in lanes.items()}


def _finite(loss: float, net, step: int, kind: str) -> None:
    if not math.isfinite(loss) or not all(torch.isfinite(parameter).all() for parameter in net.parameters()):
        raise RuntimeError(f"{kind} step {step} is not finite")


def train_windows(symbol: int) -> list[tuple[int, int]]:
    """Train up to the validation tail. The proof piece stays out."""
    end = FARM_END - VAL_MS
    if symbol == PROOF_SYMBOL:
        start = FARM_START + PROOF_MS
    else:
        start = FARM_START
    if start >= end:
        return []
    return [(start, end)]


def val_window() -> tuple[int, int]:
    return (FARM_END - VAL_MS, FARM_END)


def _trained_memory(net, sight, prev, device):
    """Incoming state of this stamp. The previous stamp writes it with gradient."""
    if prev is None:
        return None if sight.memory is None else sight.memory.to(device)
    moved = to_device(prev, device)
    hidden, state = net.encode(moved, None)
    return net.memory.write(hidden[:, -1], state)


def stream_step(net, opt, sight, message, tape: Tape, device, prev=None):
    """Predict the print that just arrived. The sight stays closed before it."""
    target_id = torch.tensor([STREAM_ID.get(message.stream, len(STREAM_ID))], dtype=torch.long, device=device)
    heard = float(tape.heard(-1, None)[0])
    size = 0.0 if message.size is None else float(message.size)
    dt = max(message.recv_ms - sight.t, 0)
    mid = float(heard_mid(tape, message.recv_ms, [message.recv_ms])[0])
    target_event = torch.tensor(
        [[float(np.log1p(dt)), heard, float(np.log1p(max(size, 0.0))), float(SIDE.get(message.side, 0.0)), mid]],
        dtype=torch.float32,
        device=device,
    )
    opt.zero_grad(set_to_none=True)
    with mixed():
        memory = _trained_memory(net, sight, prev, device)
        held = attach(sight, memory)
        stream_logits, event = net.ahead(held)
        loss = torch.nn.functional.cross_entropy(stream_logits.float(), target_id) + torch.nn.functional.mse_loss(event.float(), target_event)
    return _backward(net, opt, loss)


def close_turn(net, lane, path, turn, device) -> tuple[list[dict], object, dict]:
    """One confirmed turn. Judge the open name. Teach every living stamp. The pool admits after the paired gate."""
    tape = lane["tape"]
    pending = standing(lane.get("names"), turn)
    stamp = _judge_stamp(lane, turn)
    held_sight = None if stamp is None else (lane.get("sights") or {}).get(stamp)
    stamp_memory = None if held_sight is None else held_sight.memory
    settled = settle(net, tape, stamp, lane["pool"], path, turn, stamp_memory) if stamp is not None else {"kept": lane["pool"], "kept_now": None, "reading": None, "sight": None, "first": None}
    note = judge(path, turn, pending, tape)
    note["kept_now"] = settled["kept_now"]
    if note["reading"] is None:
        note["reading"] = settled["reading"]
    high = sell(turn)
    samples = []
    for index, mark in enumerate(lane.get("marks") or ()):
        in_window = held(turn, mark)
        if not in_window and index % STREAM_EVERY:
            continue
        sight = (lane.get("sights") or {}).get(mark)
        if sight is None:
            sight = attach(look(tape, mark, settled["kept"].names), stamp_memory if mark == stamp else None)
        prev = (lane.get("prevs") or {}).get(mark)
        if in_window and sight.scale is not None:
            samples.append(_sample(sight, ACTS.index("name"), quote(high, turn.price, sight.scale), None, prev))
        else:
            samples.append(_sample(sight, ACTS.index("sit"), None, None, prev))
    if settled["kept_now"] and settled["first"] is not None:
        samples.append(_sample(settled["first"], ACTS.index("ask"), None, settled["kept_now"], (lane.get("prevs") or {}).get(stamp)))
    lane["names"] = carry(lane.get("names"), turn)
    lane["marks"] = carry(lane.get("marks"), turn)
    kept_marks = set(lane["marks"])
    lane["sights"] = {stamp: sight for stamp, sight in (lane.get("sights") or {}).items() if stamp in kept_marks}
    lane["prevs"] = {stamp: sight for stamp, sight in (lane.get("prevs") or {}).items() if stamp in kept_marks}
    return samples, settled["kept"], note


def _judge_stamp(lane, turn) -> int | None:
    pending = standing(lane.get("names"), turn)
    if pending is not None:
        return int(pending["stamp"])
    marks = [mark for mark in lane.get("marks") or () if held(turn, mark)]
    return marks[-1] if marks else None


def _hold_pending(pending):
    if not pending:
        return None
    pair = pending.get("pair")
    return {
        "stamp": int(pending["stamp"]),
        "chose": pending.get("chose"),
        "action": pending.get("action"),
        "pair": None if pair is None else (float(pair[0]), float(pair[1])),
        "reading": pending.get("reading"),
        "book": pending.get("book") if pending.get("sight") is None else pending["sight"].book,
        "scale": pending.get("scale") if pending.get("sight") is None else pending["sight"].scale,
    }


def _sample(sight, act: int, target, kept_name: str | None, prev=None) -> dict:
    return {
        "sight": sight,
        "prev": prev,
        "act": act,
        "target": target,
        "book": sight.book,
        "scale": sight.scale,
        "kept_name": kept_name,
    }


def name_step(net, opt, batch: list[dict], device):
    """One batch of at most BATCH full sights. Action, price, and a kept reading if one exists."""
    if len(batch) > BATCH:
        raise RuntimeError("a name step takes at most BATCH sights")
    sights = []
    for item in batch:
        memory = _trained_memory(net, item["sight"], item.get("prev"), device)
        sights.append(to_device(attach(item["sight"], memory), device))
    packed = collate(sights, device)
    want_act = torch.tensor([item["act"] for item in batch], dtype=torch.long, device=device)
    opt.zero_grad(set_to_none=True)
    with mixed():
        _logits, heads, prices = net(packed)
        loss = torch.nn.functional.cross_entropy(heads.float(), want_act)
        price_rows = []
        want_rows = []
        for index, item in enumerate(batch):
            if item["target"] is None or item["book"] is None or item["scale"] is None or item["scale"] <= 0:
                continue
            price_rows.append(prices[index].float())
            want_rows.append(
                torch.tensor(
                    [(item["target"][0] - item["book"]) / item["scale"], (item["target"][1] - item["book"]) / item["scale"]],
                    device=device,
                )
            )
        if price_rows:
            loss = loss + torch.nn.functional.huber_loss(torch.stack(price_rows), torch.stack(want_rows), delta=HUBER_DELTA)
        kept_rows = [item for item in batch if item["kept_name"]]
        if kept_rows:
            gram = packed.task.new_zeros(())
            for item, sight in zip(batch, sights):
                if item["kept_name"]:
                    gram = gram + teach(net, sight, item["kept_name"], device)
            loss = loss + gram / len(kept_rows)
    return _backward(net, opt, loss)


def validate(net, kept: dict, device, limit: int | None, epoch: int = 0) -> dict:
    """Naming loss on the closed validation tail. No step. No tool loop."""
    net.eval()
    total = 0.0
    n = 0
    named = 0
    side_ok = 0
    hits = 0
    window = val_window()
    lanes = _lanes(kept)
    windows = {symbol: window for symbol in CHAMPIONS}
    pending_speak: list[tuple] = []
    with torch.no_grad():
        for symbol, message in walk_many(windows, limit=limit):
            lane = lanes[symbol]
            path, fresh = advance(lane["tape"], lane["walker"], message, symbol)
            if path:
                pending_speak.append((lane, message.recv_ms))
                if len(pending_speak) >= BATCH:
                    _flush_speak(net, pending_speak)
            for turn in fresh:
                _flush_speak(net, pending_speak)
                note = judge(path, turn, standing(lane.get("names"), turn), lane["tape"])
                lane["names"] = carry(lane.get("names"), turn)
                stamp = note["stamp"]
                sight = None if stamp is None else (lane.get("sights") or {}).get(stamp) or attach(look(lane["tape"], stamp, lane["pool"].names), lane.get("memory"))
                lane["sights"] = {mark: held for mark, held in (lane.get("sights") or {}).items() if mark >= turn.at}
                want_act = ACTS.index("name") if note["nameable"] else ACTS.index("sit")
                if sight is not None:
                    moved = to_device(sight, device)
                    with mixed():
                        _logits, heads, prices = net(moved)
                    loss = torch.nn.functional.cross_entropy(heads.float(), torch.tensor([want_act], device=device))
                    target = None if sight.scale is None else quote(sell(turn), turn.price, sight.scale)
                    if target is not None and sight.book is not None and sight.scale and sight.scale > 0:
                        want = torch.tensor(
                            [[(target[0] - sight.book) / sight.scale, (target[1] - sight.book) / sight.scale]],
                            device=device,
                        )
                        loss = loss + torch.nn.functional.huber_loss(prices.float(), want, delta=HUBER_DELTA)
                    total += float(loss)
                    n += 1
                pair = None if note["entry"] is None else (note["entry"], note["stop"])
                if pair is not None:
                    named += 1
                    if note["side"]:
                        side_ok += 1
                    if note["hit"]:
                        hits += 1
                log.write(
                    "turn",
                    where="val",
                    epoch=epoch,
                    symbol=symbol,
                    stamp=stamp,
                    chose=note["chose"],
                    reading=note["reading"],
                    kept_now=None,
                    action=note["action"],
                    entry=note["entry"],
                    stop=note["stop"],
                    book=note["book"],
                    scale=note["scale"],
                    nameable=note["nameable"],
                    hit=note["hit"],
                    side=note["side"],
                    rest=note["rest"],
                    memory_norm=lane.get("memory_norm"),
                )
        _flush_speak(net, pending_speak)
    net.train()
    return {"loss": 0.0 if n == 0 else total / n, "turns": n, "named": named, "side": side_ok, "hit": hits}


def _flush_speak(net, pending: list[tuple]) -> None:
    """Name a full living batch on the GPU. One host read after the forward."""
    if not pending:
        return
    spoken = speak_many(net, [(lane["tape"], stamp, lane["pool"], lane.get("memory")) for lane, stamp in pending])
    for (lane, stamp), row in zip(pending, spoken):
        lane.setdefault("sights", {})[stamp] = row["sight"]
        lane.setdefault("prevs", {})[stamp] = lane.get("last_sight")
        lane["last_sight"] = row["sight"]
        lane["memory"] = row["memory"]
        lane["memory_norm"] = norm(row["memory"])
        if row["pair"] is not None:
            lane["names"].append(_hold_pending(row))
            cutoff = stamp - KEEP_MS
            lane["names"] = [item for item in lane["names"] if item["stamp"] >= cutoff]
    pending.clear()


def _name_print(net, opt, batch, device, step, epoch, hits, named_n, lanes, tally) -> int:
    loss = float(name_step(net, opt, batch, device))
    _finite(loss, net, step + 1, "name")
    step += 1
    log.write(
        "name",
        epoch=epoch,
        step=step,
        loss=loss,
        sit=tally["sit"],
        ask=tally["ask"],
        name=tally["name"],
        named=tally["named"],
        side=tally["side"],
        hit=hits,
        turns=named_n,
        kept=_kept_n(lanes),
    )
    return step


def _tally() -> dict[str, int]:
    return {"sit": 0, "ask": 0, "name": 0, "named": 0, "side": 0}


def _count(tally: dict[str, int], note: dict) -> None:
    if note["chose"] in tally:
        tally[note["chose"]] += 1
    if note["entry"] is not None:
        tally["named"] += 1
        if note["side"]:
            tally["side"] += 1


def _turn_fields(note: dict) -> dict:
    return {
        "chose": note["chose"],
        "reading": note["reading"],
        "kept_now": note["kept_now"],
        "action": note["action"],
        "entry": note["entry"],
        "stop": note["stop"],
        "book": note["book"],
        "scale": note["scale"],
        "nameable": note["nameable"],
        "hit": note["hit"],
        "side": note["side"],
        "rest": note["rest"],
        "high": note["high"],
        "model_sell": note["model_sell"],
        "window_n": note["window_n"],
        "window_ms": note["window_ms"],
        "path_n": note["path_n"],
        "path_first": note["path_first"],
        "path_last": note["path_last"],
        "drift": note["drift"],
        "heading": note["heading"],
        "last_side": note["last_side"],
        "mid_drift": note["mid_drift"],
        "memory_norm": note.get("memory_norm"),
    }


def _backward(net, opt, loss):
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
    opt.step()
    return loss.detach()


def _checkpoint(saver, pending, step, net, opt, kept, recv, epoch, best, wait, seen, lanes):
    if step % SAVE_EVERY != 0:
        return pending
    if pending is not None:
        pending.result()
    return saver.submit(save, step, pack(step, net, opt, kept, recv, epoch, best, wait, seen, lanes))


if __name__ == "__main__":
    train()

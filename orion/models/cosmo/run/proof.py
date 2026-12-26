"""Die feste Beweisstunde. Dieselbe Sicht, derselbe Zug, derselbe Richter."""

from __future__ import annotations

import torch

from orion.models.cosmo.config import DEVICE, FARM_START, PROOF_MS, PROOF_SYMBOL, bind
from orion.models.cosmo.farm.stream import walk
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.memory import norm
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.run.ckpt import KEEP, load_latest
from orion.models.cosmo.run import log
from orion.models.cosmo.task.turn import Walk, advance
from orion.models.cosmo.voyager.name import carry, judge, speak, standing
from orion.models.cosmo.voyager.search import as_pool


def proof(symbol: int = PROOF_SYMBOL, start: int = FARM_START, span: int = PROOF_MS) -> dict:
    """Name on the living clock. Write base only when the side leaves chance and hits rise."""
    if DEVICE != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("proof needs CUDA")
    bind()
    tape = Tape()
    walker = Walk()
    net = Net().to(torch.device("cuda"))
    payload = load_latest()
    kept = as_pool(())
    if payload is not None:
        net.load_state_dict(payload["net"])
        held_kept = payload.get("kept") or {}
        if not isinstance(held_kept, dict):
            raise RuntimeError("checkpoint kept is not per symbol")
        kept = as_pool(held_kept.get(symbol) or ())
    net.eval()
    path: list[tuple[int, float]] = []
    names = []
    memory = None
    named = 0
    hits = 0
    sides = 0
    side_ok = 0
    window = (start, start + span)
    for _chunk, rows in walk(symbol, window=window):
        for message in rows:
            path, fresh = advance(tape, walker, message, symbol)
            if path:
                spoken = speak(net, tape, message.recv_ms, kept, memory)
                memory = spoken["memory"]
                if spoken["pair"] is not None:
                    names.append(spoken)
            for turn in fresh:
                note = judge(path, turn, standing(names, turn), tape)
                names = carry(names, turn)
                pair = None if note["entry"] is None else (note["entry"], note["stop"])
                log.write(
                    "turn",
                    where="proof",
                    symbol=symbol,
                    stamp=note["stamp"],
                    chose=note["chose"],
                    reading=note["reading"],
                    kept_now=note["kept_now"],
                    action=note["action"],
                    entry=note["entry"],
                    stop=note["stop"],
                    hit=note["hit"],
                    side=note["side"],
                    high=note["high"],
                    model_sell=note["model_sell"],
                    window_n=note["window_n"],
                    window_ms=note["window_ms"],
                    path_n=note["path_n"],
                    drift=note["drift"],
                    heading=note["heading"],
                    last_side=note["last_side"],
                    mid_drift=note["mid_drift"],
                    memory_norm=norm(memory),
                )
                if pair is None:
                    continue
                named += 1
                sides += 1
                if note["side"]:
                    side_ok += 1
                if note["hit"]:
                    hits += 1
    side_rate = None if sides == 0 else side_ok / sides
    report = {"named": named, "hits": hits, "sides": sides, "side_rate": side_rate, "base": False}
    if side_rate is not None and side_rate > 0.5 and hits > 0:
        KEEP.mkdir(parents=True, exist_ok=True)
        torch.save({"net": net.state_dict(), "kept": kept.dump(), "symbol": symbol}, KEEP / "base.pt")
        report["base"] = True
    log.write("proof", named=named, hits=hits, sides=sides, side_rate=side_rate, base=report["base"])
    return report


if __name__ == "__main__":
    print(proof())

"""Live startet erst nach base. Dieselbe Schleife, Zukunft zu."""

from __future__ import annotations

import torch

from orion.models.cosmo.config import CHAMPIONS, DEVICE, bind
from orion.models.cosmo.farm.stream import walk
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.net.net import Net
from orion.models.cosmo.run.ckpt import KEEP
from orion.models.cosmo.run import log
from orion.models.cosmo.task.turn import Walk, advance
from orion.models.cosmo.voyager.name import carry, settle, speak, standing
from orion.models.cosmo.voyager.search import as_pool


def live(symbol: int = CHAMPIONS[0]) -> None:
    if DEVICE != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("live needs CUDA")
    bind()
    base = KEEP / "base.pt"
    if not base.is_file():
        raise FileNotFoundError("live starts after proof writes base")
    packed = torch.load(base, map_location="cpu", weights_only=True)
    net = Net().to(torch.device("cuda"))
    net.load_state_dict(packed["net"])
    net.eval()
    kept = as_pool(packed.get("kept") or ())
    tape = Tape()
    walker = Walk()
    path: list[tuple[int, float]] = []
    names = []
    memory = None
    for _chunk, rows in walk(symbol):
        for message in rows:
            path, fresh = advance(tape, walker, message, symbol)
            if not path:
                continue
            stamp = message.recv_ms
            spoken = speak(net, tape, stamp, kept, memory)
            memory = spoken["memory"]
            pair = spoken["pair"]
            if pair is not None:
                names.append(spoken)
            log.write(
                "turn",
                where="live",
                symbol=symbol,
                stamp=stamp,
                chose=spoken["chose"],
                reading=spoken["reading"],
                kept_now=spoken["kept_now"],
                action=spoken["action"],
                entry=None if pair is None else pair[0],
                stop=None if pair is None else pair[1],
            )
            for turn in fresh:
                stood = standing(names, turn)
                named_at = stamp if stood is None else int(stood["stamp"])
                stamp_memory = None if stood is None else stood.get("memory")
                kept = settle(net, tape, named_at, kept, path, turn, stamp_memory)["kept"]
                names = carry(names, turn)


if __name__ == "__main__":
    live()

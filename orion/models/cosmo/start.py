"""Der Start. Der erste schreibt die Spur. Der zweite hängt die Runde an."""

from __future__ import annotations

from pathlib import Path

from orion.models.cosmo.forecast import Forecast
from orion.models.cosmo.grammar import Term
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.hound.fit import fit
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.islands import Islands
from orion.models.cosmo.looks import Looks
from orion.models.cosmo.path import read
from orion.models.cosmo.round import play
from orion.models.cosmo.trace.block import Block
from orion.models.cosmo.trace.first import write
from orion.models.cosmo.trace.store import append


def first(
    folder: Path,
    symbol: int,
    hours: Hours,
    out: Path,
    tick: float = 1.0,
    hold_ms: int = 200,
    steps: int = 800,
    lr: float = 0.05,
    entry: Term | None = None,
    stop: Term | None = None,
    exit: Term | None = None,
) -> list[Block]:
    """Write the trail, including an empty rest. The step count is the value used, not a measurement."""
    blocks = write(read(folder, symbol), hours, hold_ms=hold_ms, tick=tick, steps=steps, lr=lr, entry=entry, stop=stop, exit=exit)
    append(out, blocks, _used("first", hours, hold_ms=hold_ms, tick=tick, line_steps=steps, line_lr=lr))
    return blocks


def second(
    trail: list[Block],
    rows,
    hours: Hours,
    islands: Islands,
    book: Looks,
    usual: dict[int, float],
    soldier: Forecast,
    repeats: list[float],
    out: Path,
    post=None,
    url: str | None = None,
    model: str | None = None,
    beam: int = 4,
    width: int = 32,
    layers: int = 2,
    heads: int = 4,
    steps: int = 1,
    lr: float = 1e-3,
) -> list[Block]:
    """One pass. The mouth is the searcher. The recorded values are the ones this pass used."""
    soldier.eval()
    net = fit(Net(width, layers, heads), trail, steps=steps, lr=lr)
    def score(prefix, net=net, trail=trail):
        return [float(item) for item in net.logits(trail, prefix).detach()]
    done = play(trail, rows, hours, score, islands, book, usual, post=post, url=url, model=model, soldier=soldier, repeats=repeats, beam=beam)
    fresh = done[len(trail):]
    if fresh:
        append(out, fresh, _used("second", hours, beam=beam, width=width, layers=layers, heads=heads, fit_steps=steps, fit_lr=lr, repeats=list(repeats), curve="1+abs(residual)", window="all"))
    return done


def _used(kind: str, hours: Hours, **values) -> dict:
    body = {
        "kind": kind,
        "front": list(hours.front),
        "back": list(hours.back),
        "back_hours": [list(item) for item in hours.backs()],
        "middle": list(hours.middle),
        "last": list(hours.last),
        "width": None,
        "layers": None,
        "heads": None,
        "fit_steps": None,
        "fit_lr": None,
        "line_steps": None,
        "line_lr": None,
        "curve": None,
        "beam": None,
        "repeats": None,
        "window": None,
        "q": None,
        "hold_ms": None,
        "tick": None,
    }
    body.update(values)
    return body

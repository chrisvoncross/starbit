"""Read both stores and return a spec. The next candle is not an argument."""

from __future__ import annotations

from dataclasses import dataclass

from orion.models.nova.store import Round

SHORT = 32
LONG = 128
COLUMNS = ("log_return", "vwap", "trade_count")
KINDS = ("ratio", "price", "count")


@dataclass(frozen=True)
class Spec:
    columns: tuple[str, ...]
    kinds: tuple[str, ...]
    window: int
    span: int
    coder: str


def named(window: int, coder: str, span: int = 16) -> Spec:
    if coder not in ("short", "state"):
        raise ValueError("the coder is the short map or the long state")
    if int(window) < 1 or int(span) < 1:
        raise ValueError("the window and the span are positive")
    return Spec(COLUMNS, KINDS, int(window), int(span), coder)


def free() -> Spec:
    """Both stores empty. The spec is the short one from the first two steps."""

    return named(SHORT, "short")


def derive(kept: tuple[Round, ...] | list[Round], rejected: tuple[Round, ...] | list[Round]) -> Spec:
    """The worst steer neighborhood names the next window. A tie stays short."""

    rounds = tuple(kept) + tuple(rejected)
    if not rounds:
        return free()
    worst_error = None
    owner = None
    for item in rounds:
        for hood in item.neighborhoods:
            if worst_error is None or hood.error > worst_error:
                worst_error = hood.error
                owner = item
    if owner is None or worst_error is None:
        return free()
    spec = owner.spec
    window, coder = (LONG, "state") if worst_error > float(owner.steer_base) else (SHORT, "short")
    return Spec(spec.columns, spec.kinds, window, spec.span, coder)

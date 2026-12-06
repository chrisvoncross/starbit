"""A reversal the tape confirms after the fact.

A high is the highest print of an upswing. The counter-move starts at the first
later print that is strictly lower. It holds when ``hold_ms`` pass without a
new high. A low is the mirror. The first confirmed side opens the alternation.
A swing still open at the end of the tape is not a reversal.

The extreme time is the print. Confirmation is ``hold_ms`` later. Nothing here
is a fold width.
"""

from __future__ import annotations

import numpy as np


class ReversalError(ValueError):
    """The hold is not a duration, or the tape is not one price per time."""


def hold(hold_ms: int) -> int:
    if isinstance(hold_ms, bool) or not isinstance(hold_ms, (int, np.integer)) or hold_ms < 1:
        raise ReversalError(f"hold_ms must be a whole number of milliseconds, one or more, got {hold_ms!r}")
    return int(hold_ms)


def reversals(recv, ticks, hold_ms: int):
    """Extremes whose counter-move holds at least ``hold_ms``.

    Returns ``ms``, ``tick``, ``side`` with side ``1`` for a high and ``-1`` for a low.
    """

    duration = hold(hold_ms)
    recv = np.asarray(recv, dtype=np.int64)
    ticks = np.asarray(ticks)
    if recv.ndim != 1 or recv.shape != ticks.shape:
        raise ReversalError("recv and ticks must be one row of the same length")
    if recv.size and np.any(np.diff(recv) < 0):
        raise ReversalError("the tape is not ordered by time")
    ms: list[int] = []
    price: list[int] = []
    side: list[int] = []
    n = int(recv.size)
    if n < 2:
        return _arrays(ms, price, side)
    ext = 0
    mode = 0
    i = 1
    while i < n:
        if mode == 0:
            if ticks[i] > ticks[ext]:
                mode = 1
                ext = i
            elif ticks[i] < ticks[ext]:
                mode = -1
                ext = i
            i += 1
            continue
        high = mode == 1
        if high and ticks[i] > ticks[ext] or not high and ticks[i] < ticks[ext]:
            ext = i
            i += 1
            continue
        against = ticks[i] < ticks[ext] if high else ticks[i] > ticks[ext]
        if not against:
            i += 1
            continue
        deadline = int(recv[i]) + duration
        j = i
        broke = False
        while j < n and int(recv[j]) < deadline:
            if high and ticks[j] > ticks[ext] or not high and ticks[j] < ticks[ext]:
                ext = int(j)
                i = int(j) + 1
                broke = True
                break
            j += 1
        if broke:
            continue
        if j >= n:
            break
        ms.append(int(recv[ext]))
        price.append(int(ticks[ext]))
        side.append(1 if high else -1)
        mode = -1 if high else 1
        ext = int(j)
        i = int(j) + 1
    return _arrays(ms, price, side)


def _arrays(ms, price, side):
    return (
        np.asarray(ms, dtype=np.int64),
        np.asarray(price, dtype=np.int64),
        np.asarray(side, dtype=np.int8),
    )

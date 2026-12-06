"""Early means the lead still fits.

A decision is early when the extreme is at least ``lead_ms`` ahead. That is
the whole test. No estimator is fitted and no classifier decides when to stop.
The gate is part of the label. It is not a row filter: a decision that comes
too late stays a row and is negative.
"""

from __future__ import annotations

import numpy as np


class EarlyError(ValueError):
    """The lead is not a whole number of milliseconds, zero or more."""


def lead(lead_ms: int) -> int:
    if isinstance(lead_ms, bool) or not isinstance(lead_ms, (int, np.integer)) or lead_ms < 0:
        raise EarlyError(f"lead_ms must be a whole number of milliseconds, zero or more, got {lead_ms!r}")
    return int(lead_ms)


def early(remain_ms, lead_ms: int):
    """``remain_ms >= lead_ms``, for one decision or an array of them."""

    return np.asarray(remain_ms) >= lead(lead_ms)

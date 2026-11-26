"""Read the panel and write the two relational medians.

A panel with `group` holds several closes. Each close gets its own context,
so the sampler never sees a candle after that close. It then writes q250,
q500 and q750 per row and saves after every close.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.kumoverse.relational.read import quantiles

LEVELS = (249, 499, 749)

source = dict(np.load(sys.argv[1]))
dest = Path(sys.argv[2])
if "group" not in source:
    np.savez(dest, high=quantiles(source, "high"), low=quantiles(source, "low"))
    raise SystemExit(0)

groups = source["group"]
count = groups.shape[0]
partial = dest.with_name(dest.stem + ".partial.npz")
high = np.full((count, len(LEVELS)), np.nan)
low = np.full((count, len(LEVELS)), np.nan)
done = -1
if partial.exists():
    saved = np.load(partial)
    if saved["high"].shape == high.shape:
        high, low, done = saved["high"], saved["low"], int(saved["done"])
        print(f"relational resume after close {done + 1}", flush=True)
for group in np.unique(groups):
    if group <= done:
        continue
    rows = groups == group
    part = {key: value[rows] if value.ndim and value.shape[0] == count else value for key, value in source.items()}
    high[rows] = quantiles(part, "high", LEVELS)
    low[rows] = quantiles(part, "low", LEVELS)
    np.savez(partial, high=high, low=low, done=np.int32(group))
    print(f"relational close {group + 1}/{np.unique(groups).shape[0]} done", flush=True)
np.savez(dest, high=high, low=low, levels=np.asarray(LEVELS))

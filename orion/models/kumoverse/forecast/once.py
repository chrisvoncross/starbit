"""Read the panel and write the first close step. Its sdk is not the anomaly sdk."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.kumoverse.forecast.read import steps

source = np.load(sys.argv[1])
out = steps(source["close"], source["tick"], source["symbol"])
np.savez(Path(sys.argv[2]), step=out)

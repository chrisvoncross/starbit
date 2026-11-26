"""Read the panel and write the last-step error. Its sdk is not the forecast sdk."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.kumoverse.anomaly.read import errors

source = np.load(sys.argv[1])
dest = Path(sys.argv[2])
out = errors(source["anomaly_close"], source["symbol"], dest.with_name(dest.stem + ".partial.npz"))
np.savez(dest, mae=out)

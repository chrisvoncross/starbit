"""The order file and the one pass that runs it.

The pass forks one process per CPU. BLAS gets one thread per process, so the
processes do not fight over the same cores. The setting is made here, because
this is the first module of the pass to load and numpy reads it once, when it
loads. A caller that imported numpy earlier sets it itself.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from polaris.order.file import FIELDS, Order, OrderError, check, load  # noqa: E402

__all__ = ["FIELDS", "Order", "OrderError", "check", "load"]

"""Step 4: one stream of one window, sorted stably by ``symbol_id``, then ``recv_ms``.

Rows with the same key keep the order of the plan. ``ts``, ``cts`` and the
version are not keys. No row is dropped and none is folded. Streams are not
merged. There is no ``t`` here. The sort holds the stream in memory.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc

KEYS = ("symbol_id", "recv_ms")


class OrderError(ValueError):
    """The stream has no key column, or a key is missing in a row."""


def order(stream: pa.Table) -> pa.Table:
    """The same rows, ordered by the keys. ``sort_indices`` is stable (PyArrow 26.0.1)."""

    for key in KEYS:
        if key not in stream.schema.names:
            raise OrderError(f"the stream has no column {key}")
        if stream[key].null_count:
            raise OrderError(f"{key} is missing in {stream[key].null_count} rows")
    indices = pc.sort_indices(stream, sort_keys=[(key, "ascending") for key in KEYS])
    return stream.take(indices)

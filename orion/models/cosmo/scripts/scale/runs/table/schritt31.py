"""Step 31: the seven one-number failures as five channels. Full farm, same reader.

Width is 256 times the smallest positive gap already printed. Nothing else is installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from orion.models.cosmo.hound.clock import WIDE
from orion.models.cosmo.scripts.scale.runs.table.schritt30 import (
    _check,
    _clocks,
    _depth,
    _four,
    _numbers,
    _prices,
    CLOCKS,
)
from orion.models.cosmo.scripts.scale.runs.table.schritt29 import BEGIN, END, _s3, _small
from orion.orchestration.run import _env

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt31.txt"


def main() -> None:
    _check()
    _env(Path("/workspace/starbit/.env"))
    s3 = _s3()
    lines = [
        "step 31 symbol 187 wide five channels",
        f"begin {BEGIN} end {END} hours {(END - BEGIN) / 3_600_000:.3f}",
    ]
    series = _small(s3, lines)
    lines.extend(_clocks(series, CLOCKS[:6]))
    lines.extend(_four(series))
    lines.extend(
        _four(
            series,
            WIDE,
            "wide rows, width from every value up to the cut, five channels",
        )
    )
    lines.extend(_numbers(series, WIDE))
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("small tables scored", flush=True)
    depth, extra = _depth(s3)
    lines.extend(extra)
    lines.extend(_clocks(depth, ("depth_ts_ns", "depth_cts_ns")))
    lines.extend(_prices(depth))
    lines.extend(_numbers(depth, WIDE))
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

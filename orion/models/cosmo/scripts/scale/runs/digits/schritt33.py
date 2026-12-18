"""Step 33: clocks with a fixed origin at 0. Local roundtrip, nothing installed.

Three mid digits are what the gaze uses. Four and five are counted here only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from orion.models.cosmo.hound.clock import MIDS, WIDTH, channels
from orion.models.cosmo.scripts.scale.runs.digits.schritt17 import _legal
from orion.models.cosmo.scripts.scale.runs.table.schritt29 import BEGIN, END

HERE = Path(__file__).resolve().parent
OUT = HERE / "schritt33.txt"
BASE = 64
HALF = 32
FINE = 0.015625


def main() -> None:
    width = int(WIDTH)
    stamps = _stamps(width)
    lines = [
        "step 33 clocks origin 0, local roundtrip",
        f"width {width} production mids {MIDS}",
        f"band ns {BEGIN * 1_000_000} .. {(END - 1) * 1_000_000}",
    ]
    if MIDS != 3:
        raise SystemExit(f"production MIDS moved {MIDS}")
    for raw in stamps:
        got = channels(float(raw), 0.0, float(width))
        mine, _index, _folded = _split(raw, 0, width, 3)
        if not np.allclose(got, mine):
            raise SystemExit(f"three mids differ from channels {raw} {got} {mine}")
    lines.append(f"matches channels on {len(stamps)} stamps")
    for mids in (3, 4, 5):
        limit = 32 * BASE**mids
        lines.append(f"mids {mids} limit {limit}")
        for raw in stamps:
            parts, index, folded = _split(raw, 0, width, mids)
            back = _join(parts, 0, width)
            floated = _join_float(parts, width)
            legal = bool(_legal(np.array([float(raw)]), np.array([floated]))[0])
            peak = max(abs(part) for part in parts)
            over = int(abs(index) >= limit or peak > 2)
            again, _index2, _folded2 = _split(raw, 0, width, mids)
            if again != parts:
                raise SystemExit(f"repeat differed {raw} {mids}")
            lines.append(
                f"  raw {raw} index {index} over {over} peak {peak:.6g} "
                f"int_ok {int(back == raw)} legal {int(legal)} float_ns {abs(floated - raw):.4g}"
            )
    step = _fine_step(width // 2, width)
    lines.append(f"fine step 1 ms {step:.6g} ok {int(abs(step - FINE) < 1e-12)}")
    real = _real_stamp()
    if real is None:
        lines.append("real ts_ns none")
        real_raw = None
    else:
        real_raw = int(round(real))
        lines.append(f"real ts_ns {real_raw}")
        for mids in (3, 4, 5):
            limit = 32 * BASE**mids
            parts, index, _folded = _split(real_raw, 0, width, mids)
            peak = max(abs(part) for part in parts)
            over = int(abs(index) >= limit or peak > 2)
            lines.append(f"  real mids {mids} index {index} limit {limit} over {over} peak {peak:.6g}")
    try:
        _expect(width, real_raw)
        lines.append("bar passed")
    finally:
        text = "\n".join(lines) + "\n"
        OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


def _stamps(width: int) -> tuple[int, ...]:
    return (
        0,
        width // 2,
        width // 2 + 1_000_000,
        BEGIN * 1_000_000,
        (END - 1) * 1_000_000,
        -(BEGIN * 1_000_000),
    )


def _split(raw: int, center: int, width: int, mids: int):
    offset = raw - center
    index = (offset + width // 2) // width
    folded = offset - index * width
    if folded >= width // 2:
        index += 1
        folded -= width
    elif folded < -(width // 2):
        index -= 1
        folded += width
    fine = folded / (width / 4)
    q = index
    parts = [fine]
    for _ in range(mids):
        parts.append((q % BASE - HALF) / 16.0)
        q = q // BASE
    parts.append(q / 16.0)
    return tuple(parts), index, folded


def _join(parts: tuple[float, ...], center: int, width: int) -> int:
    mids = parts[1:-1]
    index = int(round(parts[-1] * 16.0)) * BASE ** len(mids)
    for place, mid in enumerate(mids):
        index += (int(round(float(mid) * 16.0)) + HALF) * BASE**place
    folded = int(round(float(parts[0]) * (width / 4)))
    return center + index * width + folded


def _join_float(parts: tuple[float, ...], width: int) -> float:
    """Same arithmetic as ``clock.restore``: the sum is float64."""
    mids = parts[1:-1]
    index = int(round(parts[-1] * 16.0)) * BASE ** len(mids)
    for place, mid in enumerate(mids):
        index += (int(round(float(mid) * 16.0)) + HALF) * BASE**place
    return float(index) * float(width) + float(parts[0]) * (float(width) / 4.0)


def _fine_step(raw: int, width: int) -> float:
    left, _index, _folded = _split(raw, 0, width, 5)
    right, _index, _folded = _split(raw + 1_000_000, 0, width, 5)
    return right[0] - left[0]


def _expect(width: int, real: int | None) -> None:
    edges = [BEGIN * 1_000_000, (END - 1) * 1_000_000]
    if real is not None:
        edges.append(real)
    for raw in edges:
        for mids in (3, 4):
            _expect_over(raw, width, mids)
        _expect_one(raw, width, "stamp")
    if abs(_fine_step(width // 2, width) - FINE) >= 1e-12:
        raise SystemExit("fine step is not 0.015625")


def _expect_over(raw: int, width: int, mids: int) -> None:
    parts, index, _folded = _split(raw, 0, width, mids)
    limit = 32 * BASE**mids
    peak = max(abs(part) for part in parts)
    if abs(index) < limit and peak <= 2:
        raise SystemExit(f"expected overflow mids {mids} raw {raw} index {index}")


def _expect_one(raw: int, width: int, label: str) -> None:
    parts, index, _folded = _split(raw, 0, width, 5)
    limit = 32 * BASE**5
    back = _join(parts, 0, width)
    floated = _join_float(parts, width)
    peak = max(abs(part) for part in parts)
    legal = bool(_legal(np.array([float(raw)]), np.array([floated]))[0])
    if back != raw or not legal or abs(index) >= limit or peak > 2:
        raise SystemExit(f"{label} failed raw {raw} index {index} back {back} peak {peak} legal {legal}")


def _real_stamp() -> float | None:
    from orion.models.cosmo.scripts.scale.runs.table.schritt29 import _object, _paths, _s3
    from orion.orchestration.run import _env

    _env(Path("/workspace/starbit/.env"))
    s3 = _s3()
    paths = _paths(s3, "ticker")
    if not paths:
        return None
    picks = sorted({0, len(paths) // 5, len(paths) // 2, 4 * len(paths) // 5, len(paths) - 1})
    for pick in picks:
        recv, cols = _object(s3, paths[pick], ["symbol_id", "recv_ms", "ts_ns"])
        if recv.size == 0:
            continue
        values = cols["ts_ns"]
        good = np.isfinite(values)
        if np.any(good):
            return float(values[good][0])
    return None


if __name__ == "__main__":
    sys.path.insert(0, "/usr/local/lib/python3.12/dist-packages")
    sys.path.insert(0, "/usr/lib/python3.12/site-packages")
    main()

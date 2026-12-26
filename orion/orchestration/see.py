"""Proof that every farm value arrives in receive order and reaches the look.

The net may ignore a token. This log only shows that the value was there,
in order, across chunk borders. An empty series stays a mask. A failed
proof stops the run.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from orion.ingress.helios.catalog import RANK, WAREHOUSE, chunks
from orion.models.cosmo.grammar import column_token
from orion.models.cosmo.hound.look import seal
from orion.models.cosmo.path import LEAF
from orion.models.cosmo.tape import Tape
from orion.orchestration.run import SYMBOL, _env, read

_BOOK = {"depth", "depth_top", "depth_step"}


class SeeError(ValueError):
    """The walk missed a field or receive order."""


def arrived(message) -> list[str]:
    """Look keys this message must reach. Side is a name, not a look."""
    found = []
    if message.value is not None:
        found.append("value")
    if message.size is not None:
        found.append("size")
    if message.side:
        found.append("side")
    found.extend(name for name, _value in message.columns)
    return found


def empty_streams(counts: dict[str, int]) -> list[str]:
    """RANK tables with no row. Empty stays a mask and is counted."""
    return [name for name in RANK if counts.get(LEAF[name], 0) == 0]


def missing_look(tape, message, serial: int | None = None) -> list[str]:
    """Fields on this message that the sealed look did not take."""
    if serial is None:
        serial = tape._seq
    missing = []
    for name in arrived(message):
        key = _look_key(message.stream, name)
        if key is None:
            continue
        if isinstance(key, tuple):
            if not any(_took(tape, serial, item) for item in key):
                missing.append(f"{message.stream}.{name}")
        elif not _took(tape, serial, key):
            missing.append(f"{message.stream}.{name}")
    return missing


def see(
    symbol: int = SYMBOL,
    limit: int | None = None,
    log=print,
    root: str = WAREHOUSE,
    window: tuple[int, int] | None = None,
) -> dict:
    """Walk the farm through ``run.read``. ``limit`` None is the whole catalog.

    This proof is its own command. Training does not wait for it.
    """

    tape = Tape()
    fields: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    last_recv = None
    last_chunk_end = None
    backward = 0
    cross = 0
    rows_n = 0
    chunk_ids = []
    for chunk_id, rows in read(window, symbol, root=root, limit=limit):
        chunk_ids.append(chunk_id)
        if not rows:
            log(f"see chunk={chunk_id} rows=0")
            continue
        first, end = rows[0].recv_ms, rows[-1].recv_ms
        if last_chunk_end is not None and first < last_chunk_end:
            cross += 1
        last_chunk_end = end
        log(f"see chunk={chunk_id} rows={len(rows)} recv={first}..{end}")
        for message in rows:
            rows_n += 1
            if last_recv is not None and message.recv_ms < last_recv:
                backward += 1
            last_recv = message.recv_ms
            counts[message.stream] += 1
            for name in arrived(message):
                fields[message.stream].add(name)
            tape.append(message)
    line = last_recv if last_recv is not None else 0
    seal(tape, line)
    heard = set(tape.sealed)
    missing = []
    for stream, names in fields.items():
        for name in sorted(names):
            key = _look_key(stream, name)
            if key is None:
                continue
            if isinstance(key, tuple):
                if not any(item in heard for item in key):
                    missing.append(f"{stream}.{name}")
            elif key not in heard:
                missing.append(f"{stream}.{name}")
    report = {
        "chunks": chunk_ids,
        "rows": rows_n,
        "backward": backward,
        "cross_chunk_back": cross,
        "streams": {name: counts[LEAF[name]] for name in RANK},
        "fields": {stream: sorted(names) for stream, names in fields.items()},
        "look_keys": sorted(heard),
        "missing_look": missing,
        "gapless": backward == 0 and cross == 0,
        "empty_streams": empty_streams(counts),
        "all_streams": empty_streams(counts) == [],
        "all_values_seen": missing == [],
    }
    log(
        "see done rows={rows} backward={backward} cross={cross_chunk_back} "
        "gapless={gapless} empty={empty_streams} "
        "values={all_values_seen} missing={missing_look}".format(**report)
    )
    for name in RANK:
        log(f"see stream={name} rows={report['streams'][name]} fields={report['fields'].get(LEAF[name], [])}")
    if rows_n == 0 or not report["gapless"] or not report["all_values_seen"]:
        raise SeeError(
            "see failed rows={rows} gapless={gapless} "
            "values={all_values_seen} missing={missing_look}".format(**report)
        )
    return report


def _took(tape, serial: int, key: str) -> bool:
    if key not in tape.sealed:
        return False
    return serial in tape.serials.get(key, ())


def _look_key(stream: str, name: str):
    if name == "side":
        return None
    if name == "value":
        if stream in _BOOK:
            return (f"{stream}_bid", f"{stream}_ask")
        return stream
    if name == "size":
        if stream == "deal":
            return "deal_size"
        if stream in _BOOK:
            return (f"{stream}_bid_size", f"{stream}_ask_size")
        return f"{stream}_size"
    return column_token(stream, name)


def main() -> None:
    _env(Path("/workspace/starbit/.env"))
    catalog = chunks()
    print(f"see catalog={len(catalog)} first={catalog[0]['through_recv_ms']} last={catalog[-1]['through_recv_ms']}", flush=True)
    see()


if __name__ == "__main__":
    main()

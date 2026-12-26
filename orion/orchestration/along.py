"""The caller of the walk. One net, one step memory, for the whole window.

Pretrain uses the same stream and the same clock as live. Naming reads the tape up to that stamp. Live starts from the accepted ``base.pt``. A message is appended.
The tape keeps every print. After a turn is confirmed the
turn leaves go on the tape. The hound sees the normalized look at the confirmed
line, asks, sits, or names. Naming chooses a path stamp at least 200 ms before
the extreme. Every heard number enters the net through the same
learned map. Answers stay those asked at or before that stamp.
The entry is read at that stamp.
The stop hears that number and may name ``entry``. Pretrain then
teaches those two closed task sentences. The coming extreme stays a teacher label.
The hit rule grades those two at the naming stamp. Entry and stop each keep their own
rest. A name is a trade only when both prices read and the stop sits on the correct
side. Otherwise the name is a failed name. On a nameable turn silence is legal
after a naming stamp is chosen. A turn without a naming stamp may sit
at once. The lasting trail keeps the walk and the grade. The winning
pair stays off that trail. Learn hours take the teacher step. Middle hours keep
the quote. Last hours choose nothing. Each teacher step writes the resume file.

The log is one JSON line per event: start, heartbeat, every turn, every step,
checkpoint. The spoken walk stays in the line so the run shows
what the net actually named. One net learns the mixed champion symbols.
Each symbol keeps its own tape, trail, and turn.
"""

from __future__ import annotations

import heapq
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Iterator

import torch

from orion.models.cosmo.config import BEAT_ROWS, BEAT_S, CHAMPIONS, FARM_END, FARM_START, GROUP, HOUR_MS, LEAD_MS, LR, PRETRAIN_MS, SLOTS, TICK, TRAIL
from orion.models.cosmo.hours import Hours
from orion.models.cosmo.hound.fit import Anchor, reference, teach
from orion.models.cosmo.hound.keep import KEEP, load_model, save
from orion.models.cosmo.hound.look import seal
from orion.models.cosmo.hound.net import Net
from orion.models.cosmo.hound.hunt import hunt, name_pair, naming, window
from orion.models.cosmo.interpret import Message
from orion.models.cosmo.mark import entry_rest, hit, ordered, rest, sell, sit_rest, stop_rest
from orion.models.cosmo.tape import Tape
from orion.models.cosmo.trace.block import Block, SpanNote
from orion.models.cosmo.turn import Walk, past
from orion.orchestration.run import _env, run
from orion.orchestration.see import SeeError, empty_streams, missing_look

LOG = Path(__file__).resolve().parents[1] / "runs" / "hound" / "events.jsonl"
PRELOG = Path(__file__).resolve().parents[1] / "runs" / "hound" / "pretrain.jsonl"


@dataclass(frozen=True)
class Ride:
    rows: int
    turns: int
    steps: int
    hits: int
    quiet: int
    said: str
    quote_turns: int = 0
    quote_hits: int = 0


@dataclass
class _Book:
    """One symbol. The tape, the turn, the path, and the trail stay here."""

    symbol: int
    tape: Tape = field(default_factory=Tape)
    walk: Walk = field(default_factory=Walk)
    path: list[tuple[int, float]] = field(default_factory=list)
    context: list[Block] = field(default_factory=list)
    pending: list = field(default_factory=list)
    streams: dict[str, int] = field(default_factory=dict)
    last: float | None = None
    seen: int = 0
    clock: int | None = None
    turns_n: int = 0
    backward: int = 0
    last_recv: int | None = None
    held: list[tuple[Message, int]] = field(default_factory=list)


class Watch:
    """Append one JSON event, flush, and print a short line."""

    def __init__(self, path: Path = LOG) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, row: dict) -> None:
        event = dict(row)
        event.setdefault("time", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        line = json.dumps(event, ensure_ascii=True, default=str)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
        print(_brief(event), flush=True)


def along(window: tuple[int, int] | None = None, symbol: int = 187, hold_ms: int = LEAD_MS, tick: float = TICK, lr: float = LR, log=None, keep=KEEP) -> Ride:
    """Read ``window`` through the live walk. ``None`` is the whole farm."""
    return _follow(run(window, symbol), symbol, hold_ms, tick, lr, log, keep, live_hours())


def live_hours() -> Hours:
    """The declared farm cuts. Learn, then the quote, then the last hours."""
    start, end = FARM_START, FARM_END
    span = end - start
    front = start + span * 40 // 100
    back = start + span * 70 // 100
    middle = start + span * 85 // 100
    return Hours((start, front), (front, back), (back, middle), (middle, end + 1))


def together(window: tuple[int, int] | None = None, symbols: tuple[int, ...] = CHAMPIONS) -> Iterator[Message]:
    """One reader per symbol. Messages leave in receive time, then symbol."""
    return _merge({symbol: run(window, symbol) for symbol in symbols})


def _merge(streams: dict[int, Iterator[Message]]) -> Iterator[Message]:
    heap: list[tuple[int, int, int, Message, Iterator[Message]]] = []
    seq = 0
    for symbol, rows in streams.items():
        message = next(rows, None)
        if message is None:
            continue
        heapq.heappush(heap, (message.recv_ms, symbol, seq, message, rows))
        seq += 1
    while heap:
        _recv, symbol, _seq, message, rows = heapq.heappop(heap)
        yield message
        nxt = next(rows, None)
        if nxt is None:
            continue
        heapq.heappush(heap, (nxt.recv_ms, symbol, seq, nxt, rows))
        seq += 1


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _follow(rows, symbol: int | None, hold_ms: int, tick: float, lr: float, log, keep=None, hours: Hours | None = None, start: Path | None = None, save_as: str = "last", open_tape: bool = False, greedy: bool = True, hunt_walk: bool = True) -> Ride:
    # A few tens of thousands of weights. Extra threads spend the step on the launch.
    torch.set_num_threads(1)
    device = _device()
    net = Net().to(device)
    net.fit_vocab()
    device = next(net.parameters()).device
    if start is not None:
        load_model(start, net)
        net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    anchor = Anchor(reference(net))
    restored = None
    books: dict[int, _Book] = {}
    rows_n = 0
    steps = 0 if restored is None else restored["steps"]
    hits = 0 if restored is None else restored["hits"]
    quiet = 0 if restored is None else restored["quiet"]
    quote_turns = 0
    quote_hits = 0
    said = ""
    started = time.monotonic()
    beat_at = started
    beat_rows = 0
    _note(log, {
        "event": "follow_start",
        "symbol": symbol,
        "device": str(device),
        "group": GROUP,
        "hold_ms": hold_ms,
        "tick": tick,
        "lr": lr,
        "restored": restored is not None,
        "steps": steps,
        "hits": hits,
        "quiet": quiet,
        "keep": None if keep is None else str(keep),
    })

    def _pulse(force: bool = False) -> None:
        nonlocal beat_at, beat_rows
        now = time.monotonic()
        if not force and (now - beat_at) < BEAT_S and (rows_n - beat_rows) < BEAT_ROWS:
            return
        elapsed = max(now - started, 1e-9)
        streams: dict[str, int] = {}
        clock = None
        turns_n = 0
        pending_n = 0
        backward = 0
        tape_mids = 0
        path_n = 0
        for book in books.values():
            turns_n += book.turns_n
            pending_n += len(book.pending)
            backward += book.backward
            tape_mids += len(book.tape._mid_at)
            path_n += len(book.path)
            if book.clock is not None and (clock is None or book.clock > clock):
                clock = book.clock
            for name, count in book.streams.items():
                streams[name] = streams.get(name, 0) + count
        _note(log, {
            "event": "beat",
            "symbol": symbol,
            "symbols": sorted(books),
            "rows": rows_n,
            "recv_ms": clock,
            "turns": turns_n,
            "pending": pending_n,
            "steps": steps,
            "hits": hits,
            "quiet": quiet,
            "quote_turns": quote_turns,
            "quote_hits": quote_hits,
            "backward": backward,
            "streams": dict(streams),
            "empty_streams": empty_streams(streams),
            "tape_mids": tape_mids,
            "path": path_n,
            "rows_s": round(rows_n / elapsed, 3),
            "elapsed_s": round(elapsed, 1),
            "rss_mb": _rss_mb(),
        })
        beat_at = now
        beat_rows = rows_n

    def _score(book: _Book, turn) -> None:
        nonlocal steps, hits, quiet, said, quote_turns, quote_hits
        before = steps
        steps, hits, quiet, book.context, spoken, report = _learn(
            net, opt, anchor, book.tape, book.path, turn, book.context, hold_ms, tick, steps, hits, quiet, hours, greedy, hunt_walk
        )
        if report.get("role") == "middle":
            quote_turns += 1
            if (report.get("hit_n") or 0) > 0:
                quote_hits += 1
        moved = steps != before
        said = spoken or said
        row = {
            "event": "step" if moved else "quiet",
            "symbol": book.symbol,
            "rows": rows_n,
            "recv_ms": book.clock,
            "turn_at": turn.at,
            "turn_confirmed": turn.confirmed,
            "origin_at": turn.origin_at,
            "origin": turn.origin,
            "price": turn.price,
            "steps": steps,
            "hits": hits,
            "quiet": quiet,
            "said": spoken,
            **report,
        }
        if moved and keep is not None:
            save(keep, net, opt, anchor, steps, hits, quiet, save_as)
            row["saved"] = str(Path(keep) / f"{save_as}.pt")
        _note(log, row)
        _pulse(True)

    def _flush(book: _Book, force: bool) -> None:
        # The sentence reads up to the line. The question waits until every stream has passed it.
        still = []
        for turn in book.pending:
            if force or (book.clock is not None and book.clock > turn.at - hold_ms):
                _score(book, turn)
            else:
                still.append(turn)
        book.pending[:] = still

    def _bound(book: _Book) -> None:
        if book.clock is None:
            return
        seal(book.tape, book.clock)

    def _check(book: _Book) -> None:
        if book.clock is None or not book.held:
            return
        seal(book.tape, book.clock)
        for message, serial in book.held:
            lost = missing_look(book.tape, message, serial)
            if lost:
                raise SeeError(f"look missed {lost} at recv_ms={message.recv_ms}")
        book.held.clear()

    def _ready(book: _Book) -> bool:
        return book.clock is not None and any(book.clock > turn.at - hold_ms for turn in book.pending)

    def _take(book: _Book, message: Message) -> None:
        book.tape.append(message)
        serial = book.tape._seq
        book.streams[message.stream] = book.streams.get(message.stream, 0) + 1
        if book.last_recv is not None and message.recv_ms < book.last_recv:
            book.backward += 1
        book.last_recv = message.recv_ms
        if book.clock is None or message.recv_ms > book.clock:
            book.clock = message.recv_ms
        while book.seen < len(book.tape._mid_at):
            stamp = book.tape._mid_at[book.seen]
            mid = book.tape._mid[book.seen]
            book.seen += 1
            if mid == book.last:
                continue
            book.path.append((stamp, mid))
            book.last = mid
        before = len(book.walk.turns)
        if book.tape.symbol is not None:
            book.walk.extend(book.path, book.symbol, hold_ms, tick)
        book.pending.extend(book.walk.turns[before:])
        book.turns_n += len(book.walk.turns) - before
        book.held.append((message, serial))
        if _ready(book):
            seal(book.tape, book.clock)
            _check(book)
            _flush(book, False)
            _bound(book)
            return
        if len(book.held) >= BEAT_ROWS:
            seal(book.tape, book.clock)
            _check(book)
            _bound(book)
            return

    def _close(book: _Book) -> None:
        if book.tape.symbol is None:
            return
        before = len(book.walk.turns)
        book.walk.extend(book.path, book.symbol, hold_ms, tick, closed=True)
        book.pending.extend(book.walk.turns[before:])
        book.turns_n += len(book.walk.turns) - before
        seal(book.tape, book.clock)
        _check(book)
        _flush(book, True)
        _bound(book)

    for message in _ahead(rows):
        book = books.get(message.symbol)
        if book is None:
            book = _Book(message.symbol)
            book.tape.open = open_tape
            books[message.symbol] = book
        rows_n += 1
        _take(book, message)
        _pulse()
    for book in books.values():
        _close(book)
    turns_n = sum(book.turns_n for book in books.values())
    streams: dict[str, int] = {}
    backward = 0
    for book in books.values():
        backward += book.backward
        for name, count in book.streams.items():
            streams[name] = streams.get(name, 0) + count
    ride = Ride(rows_n, turns_n, steps, hits, quiet, said, quote_turns, quote_hits)
    _pulse(True)
    _note(log, {
        "event": "follow_done",
        "symbol": symbol,
        "symbols": sorted(books),
        "rows": ride.rows,
        "turns": ride.turns,
        "steps": ride.steps,
        "hits": ride.hits,
        "quiet": ride.quiet,
        "quote_turns": ride.quote_turns,
        "quote_hits": ride.quote_hits,
        "said": ride.said,
        "backward": backward,
        "streams": dict(streams),
        "empty_streams": empty_streams(streams),
        "elapsed_s": round(time.monotonic() - started, 1),
        "rss_mb": _rss_mb(),
    })
    return ride


def _learn(net, opt, anchor, tape, path, turn, context, hold_ms, tick, steps, hits, quiet, hours=None, greedy: bool = True, hunt_walk: bool = True):
    del greedy
    for message in past([turn], turn.confirmed, tick):
        tape.append(message)
    if hunt_walk:
        graded, example, walks = _graded(net, context, tape, path, turn, hold_ms, tick)
    else:
        graded, example, walks = _shown(net, context, tape, path, turn, hold_ms, tick)
    trail = _trim(context + _kept(graded, walks))
    report = _report(graded, len(trail))
    report.update(_side_report(graded, turn))
    report["look_keys"] = len(tape.rows)
    role = _role(hours, turn)
    report["role"] = role
    hit_n = sum(item[2].endswith(" hit") for item in graded)
    hits += hit_n
    taught = False
    if role == "learn":
        taught = _teach_task(net, opt, anchor, tape, path, turn, context, hold_ms, tick)
    report["taught"] = taught
    report["moved"] = taught
    if not taught:
        tape._sight = {}
        return steps, hits, quiet + 1, trail, example, report
    if graded:
        best = max(graded, key=lambda item: item[1])
        report["best"] = best[2]
        example = best[2]
    tape._sight = {}
    return steps + 1, hits, quiet, trail, example, report


def _teach_task(net, opt, anchor, tape, path, turn, context, hold_ms, tick) -> bool:
    """Teach side and coming extreme from the closed stamp. Both stay labels."""
    last = turn.at - hold_ms
    stamps = naming(window(path, turn.origin_at, turn.confirmed), turn.origin_at, last)
    if not stamps:
        return False
    stamp = stamps[-1]
    high = sell(turn)
    if not teach(net, opt, context, tape, stamp, high, tick, hold_ms, turn.origin_at, turn.price, turn.scale, path):
        return False
    anchor.net.load_state_dict(net.state_dict())
    return True


def _role(hours: Hours | None, turn) -> str:
    """Learn hours take the step. Middle hours keep the quote. Last hours choose nothing."""
    if hours is None:
        return "learn"
    role = hours.role(turn.confirmed)
    if role in ("front", "back") or (role is None and turn.confirmed < hours.front[0]):
        return "learn"
    if role == "middle":
        return "middle"
    return "last"


def _trim(trail: list[Block]) -> list[Block]:
    if len(trail) <= TRAIL:
        return trail
    return trail[-TRAIL:]


def _shown(net, context, tape, path, turn, hold_ms: int, tick: float = TICK):
    """Closed pretrain. Read the two prices at the last legal naming stamp."""
    last = turn.at - hold_ms
    stamps = window(path, turn.origin_at, turn.confirmed)
    names = naming(stamps, turn.origin_at, last)
    if not names:
        quiet = -sit_rest(turn.origin_at, turn.at, hold_ms)
        return [((), quiet, "sit", quiet, quiet)], "sit", [([], None, [])]
    stamp = names[-1]
    with torch.no_grad():
        pair = name_pair(net, context, tape, path, stamp, tick, hold_ms, turn.origin_at)
        if pair is None:
            return [((), -3.0, "short", -3.0, -3.0)], "short", [([], stamp, [])]
        entry, stop = pair
    prices = [entry, stop]
    flag, gap, entry_gap, stop_gap = _judge(tape, path, turn, tuple(prices), stamp, hold_ms, tick)
    sentences = tuple(prices)
    if flag is None:
        said = _chain(prices, "failed")
        return [(sentences, -gap, said, -entry_gap, -stop_gap)], said, [([], stamp, [])]
    said = _chain(prices, "hit" if flag else "miss")
    return [(sentences, -gap, said, -entry_gap, -stop_gap)], said, [([], stamp, [])]


def _graded(net, context, tape, path, turn, hold_ms: int, tick: float = TICK, greedy: bool = True):
    """One walk. The pair rest ranks the name. Entry and stop keep their own rest."""
    del greedy
    graded = []
    example = ""
    last = turn.at - hold_ms
    with torch.no_grad():
        drawn = hunt(net, context, tape, path, turn.origin_at, last, turn.confirmed, GROUP, tick, hold_ms)
    walks = []
    for asked, prices, named_at, steps in drawn:
        walks.append((asked, named_at, steps))
        if prices is None:
            example = "short"
            graded.append(((), -3.0, example, -3.0, -3.0))
            continue
        if prices == []:
            example = "sit"
            quiet = -sit_rest(turn.origin_at, turn.at, hold_ms)
            graded.append(((), quiet, example, quiet, quiet))
            continue
        flag, gap, entry_gap, stop_gap = _judge(tape, path, turn, tuple(prices), named_at, hold_ms, tick)
        sentences = tuple(prices)
        if flag is None:
            example = _chain(prices, "failed")
            graded.append((sentences, -gap, example, -entry_gap, -stop_gap))
            continue
        said = _chain(prices, "hit" if flag else "miss")
        graded.append((sentences, -gap, said, -entry_gap, -stop_gap))
    return graded, example, walks


def _chain(prices, mark: str) -> str:
    body = " ".join(str(price) for price in prices)
    return f"{body} {mark}".strip()


def _grade(item) -> Block:
    """The rest of the best draw. The named pair stays off the lasting trail."""
    score = item[1]
    return Block((), "learn", None, (), (), (SpanNote((), score, -score),), None, False, None, None, None, None)


def _kept(graded, walks) -> list[Block]:
    """The lasting trail keeps the best walk and the grade."""
    if not graded:
        return []
    best = max(range(len(graded)), key=lambda index: graded[index][1])
    asked, _named_at, _steps = walks[best]
    return list(asked) + [_grade(graded[best])]


def _judge(tape, path, turn, proposal, named_at: int | None, hold_ms: int, tick: float = TICK) -> tuple[bool | None, float, float, float]:
    """The hit rule and the three rests. Entry and stop are read at the naming stamp."""
    if named_at is None or len(proposal) != SLOTS:
        return None, 3.0, 3.0, 3.0
    entry, stop = proposal
    high = sell(turn)
    asked = float(entry)
    protected = float(stop)
    if not ordered(asked, protected, high):
        return None, 3.0, 3.0, 3.0
    gap = rest(path, named_at, asked, protected, turn.at, turn.confirmed, high, hold_ms, turn.origin_at, tick)
    entry_gap = entry_rest(path, named_at, asked, turn.at, high, turn.origin_at, tick)
    stop_gap = stop_rest(path, named_at, asked, protected, turn.at, high, turn.origin_at, tick)
    return hit(path, named_at, asked, protected, turn.at, turn.confirmed, high, hold_ms, turn.origin_at, tick), gap, entry_gap, stop_gap


def _ahead(rows):
    """The next message is fetched while the current one is in the step."""
    box: Queue = Queue(maxsize=1)

    def pump() -> None:
        try:
            for item in rows:
                box.put(item)
            box.put(None)
        except BaseException as exc:
            box.put(exc)

    Thread(target=pump, daemon=True).start()
    while True:
        item = box.get()
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        yield item


def _report(graded, trail_n: int) -> dict:
    marks = {"hit": 0, "miss": 0, "short": 0, "failed": 0}
    draws = []
    rewards = []
    for item in graded:
        reward, said = item[1], item[2]
        rewards.append(reward)
        draws.append(said)
        mark = said.rsplit(" ", 1)[-1] if said else ""
        if mark in marks:
            marks[mark] += 1
    mean = sum(rewards) / len(rewards) if rewards else 0.0
    spread = (sum((reward - mean) ** 2 for reward in rewards) / len(rewards)) ** 0.5 if rewards else 0.0
    return {
        "group": len(graded),
        "hit_n": marks["hit"],
        "miss_n": marks["miss"],
        "short_n": marks["short"],
        "failed_n": marks["failed"],
        "sit_n": sum(item[2] == "sit" for item in graded),
        "reward_mean": round(mean, 6),
        "reward_spread": round(spread, 6),
        "draws": draws,
        "trail_n": trail_n,
        "look_keys": 0,
        "draw_hit": 0.0,
        "entry_side": 0.0,
        "stop_side": 0.0,
    }


def _side_report(graded, turn) -> dict:
    """One-draw hit rate and the two side rates. The group best stays separate."""
    high = sell(turn)
    want_stop = "above" if high else "below"
    named = 0
    hits = 0
    entry_ok = 0
    stop_ok = 0
    for item in graded:
        said = item[2]
        if said in ("sit", "short") or not said:
            continue
        named += 1
        if said.endswith(" hit"):
            hits += 1
        body = said.rsplit(" ", 1)[0]
        parts = body.split()
        if len(parts) >= 2:
            try:
                entry_px = float(parts[0])
                stop_px = float(parts[1])
            except ValueError:
                continue
            said_high = stop_px > entry_px
            if said_high == high:
                entry_ok += 1
            stop_side = "above" if said_high else "below"
            if stop_side == want_stop:
                stop_ok += 1
    return {
        "draw_hit": 0.0 if not graded else round(hits / len(graded), 6),
        "entry_side": 0.0 if not named else round(entry_ok / named, 6),
        "stop_side": 0.0 if not named else round(stop_ok / named, 6),
    }


def _note(log, row: dict) -> None:
    if log is not None:
        log(row)


def _brief(event: dict) -> str:
    kind = event.get("event", "event")
    symbol = event.get("symbol", "")
    if kind == "beat":
        return (
            f"along beat symbol={symbol} rows={event.get('rows')} recv={event.get('recv_ms')} "
            f"turns={event.get('turns')} steps={event.get('steps')} hits={event.get('hits')} "
            f"quote={event.get('quote_hits')}/{event.get('quote_turns')} "
            f"quiet={event.get('quiet')} empty={event.get('empty_streams')} "
            f"rows_s={event.get('rows_s')} rss_mb={event.get('rss_mb')}"
        )
    if kind in {"step", "quiet"}:
        return (
            f"along {kind} symbol={symbol} at={event.get('turn_at')} "
            f"hit={event.get('hit_n')} miss={event.get('miss_n')} short={event.get('short_n')} "
            f"failed={event.get('failed_n')} mean={event.get('reward_mean')} "
            f"trail={event.get('trail_n')} said={event.get('said')}"
        )
    if kind == "follow_done":
        return (
            f"along done symbol={symbol} rows={event.get('rows')} turns={event.get('turns')} "
            f"steps={event.get('steps')} hits={event.get('hits')} quiet={event.get('quiet')} "
            f"empty={event.get('empty_streams')}"
        )
    return f"along {kind} symbol={symbol} {json.dumps({k: v for k, v in event.items() if k not in {'event', 'time', 'draws'}}, ensure_ascii=True, default=str)}"


def _rss_mb() -> float:
    try:
        with open("/proc/self/statm", encoding="utf-8") as handle:
            pages = int(handle.read().split()[1])
        return round(pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024), 1)
    except (OSError, ValueError, IndexError):
        return 0.0


def pretrain(window: tuple[int, int] | None = None, symbols: tuple[int, ...] = CHAMPIONS, hold_ms: int = LEAD_MS, tick: float = TICK, lr: float = LR, log=None, keep=KEEP) -> Ride:
    """Closed tape. Teacher forcing on the two task sentences. The proof hour stays out."""
    if window is not None:
        start, stop = window
        if start < FARM_START + HOUR_MS:
            raise ValueError("the proof hour stays out of pretrain")
        return _follow(together((start, stop), symbols), None, hold_ms, tick, lr, log, keep, live_hours(), None, "pre", False, True, False)
    start = FARM_START + HOUR_MS
    opened = start + PRETRAIN_MS
    return _follow(together((start, opened), symbols), None, hold_ms, tick, lr, log, keep, live_hours(), None, "pre", False, True, False)


def main() -> None:
    """Pretrain on the same stream as live, or walk the live farm from ``base.pt``."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain", action="store_true")
    args = parser.parse_args()
    _env(Path("/workspace/starbit/.env"))
    if args.pretrain:
        held = KEEP / "pre.pt"
        if held.is_file():
            raise SystemExit("pre.pt is present; this run does not continue it")
        watch = Watch(PRELOG)
        watch({
            "event": "run_start",
            "stage": "pretrain",
            "symbols": list(CHAMPIONS),
            "n_symbols": len(CHAMPIONS),
            "device": str(_device()),
            "group": GROUP,
            "window": [FARM_START + HOUR_MS, FARM_START + HOUR_MS + PRETRAIN_MS],
            "keep": str(KEEP),
            "log": str(PRELOG),
            "pid": os.getpid(),
            "mixed": True,
        })
        try:
            ride = pretrain(None, CHAMPIONS, LEAD_MS, TICK, LR, watch, KEEP)
        except BaseException as exc:
            watch({"event": "crash", "error": f"{type(exc).__name__}: {exc}"})
            raise
        watch({
            "event": "run_done",
            "stage": "pretrain",
            "symbols": len(CHAMPIONS),
            "rows": ride.rows,
            "turns": ride.turns,
            "steps": ride.steps,
            "hits": ride.hits,
            "quiet": ride.quiet,
        })
        return
    last = KEEP / "last.pt"
    if last.is_file():
        raise SystemExit("last.pt is present; this run does not continue it")
    base = KEEP / "base.pt"
    if not base.is_file():
        raise SystemExit("base.pt is missing; this run starts from the accepted pretrain")
    watch = Watch(LOG)
    watch({
        "event": "run_start",
        "stage": "live",
        "symbols": list(CHAMPIONS),
        "n_symbols": len(CHAMPIONS),
        "device": str(_device()),
        "group": GROUP,
        "window": None,
        "keep": str(KEEP),
        "start": str(base),
        "log": str(LOG),
        "pid": os.getpid(),
        "mixed": True,
    })
    try:
        ride = _follow(together(None, CHAMPIONS), None, LEAD_MS, TICK, LR, watch, KEEP, live_hours(), base, "last", False)
    except BaseException as exc:
        watch({"event": "crash", "error": f"{type(exc).__name__}: {exc}"})
        raise
    watch({
        "event": "run_done",
        "stage": "live",
        "symbols": len(CHAMPIONS),
        "rows": ride.rows,
        "turns": ride.turns,
        "steps": ride.steps,
        "hits": ride.hits,
        "quiet": ride.quiet,
        "quote_turns": ride.quote_turns,
        "quote_hits": ride.quote_hits,
    })


if __name__ == "__main__":
    main()

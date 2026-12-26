"""Die eine GPU-Sicht. Task-Ids, gehörte Stromfolge im Lookback, gehörte behaltene Lesarten."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from orion.models.cosmo.config import CONTEXT, EVENT, LOOKBACK_MS, SEQ_LEN, STATE
from orion.models.cosmo.farm.scale import fit_last, hear
from orion.models.cosmo.farm.tape import Tape
from orion.models.cosmo.read.grammar import STREAMS, Term, parse, token_id, tokens, vocab
from orion.models.cosmo.read.interpret import at, points_at
from orion.models.cosmo.task.mark import price, scale_at, task_tokens


STREAM_ID = {name: index for index, name in enumerate(STREAMS)}
SIDE = {"": 0.0, "bid": -1.0, "ask": 1.0}
_PIN = torch.cuda.is_available()
_VOCAB = frozenset(vocab())
_SIZE_FIELD = frozenset({"size", "bid_size", "ask_size", "volume24", "hold_vol", "amount24", "contract_size", "a", "q"})
TASK = torch.tensor([token_id(name) for name in task_tokens()], dtype=torch.long)
if _PIN:
    TASK = TASK.pin_memory()


@dataclass
class Sight:
    t: int
    task: Tensor
    stream: Tensor
    event: Tensor
    kept_id: Tensor
    kept_val: Tensor
    context: Tensor
    book: float | None
    scale: float | None
    length: int
    pad: Tensor
    ready: object | None = None
    memory: Tensor | None = None


def look(tape: Tape, t: int, kept: tuple[str, ...] = ()) -> Sight:
    """Packed host tensors for the closed window. The net moves them to the device."""
    key = (t, kept, len(tape.messages), tape.seq)
    if tape._look_cache is not None and tape._look_cache[0] == key:
        return tape._look_cache[1]
    start, end = tape.pack_span(t, LOOKBACK_MS, SEQ_LEN)
    rows = tape.messages[start:end]
    n = len(rows)
    stream = torch.zeros(SEQ_LEN, dtype=torch.long)
    event = torch.zeros(SEQ_LEN, EVENT, dtype=torch.float32)
    pad = torch.ones(SEQ_LEN, dtype=torch.bool)
    if n:
        recv = np.fromiter((message.recv_ms for message in rows), dtype=np.int64, count=n)
        ids = np.fromiter((STREAM_ID.get(message.stream, len(STREAM_ID)) for message in rows), dtype=np.int64, count=n)
        heard = np.asarray(tape.heard(start, end), dtype=np.float32)
        sizes = np.fromiter((0.0 if message.size is None else float(message.size) for message in rows), dtype=np.float32, count=n)
        sides = np.fromiter((SIDE.get(message.side, 0.0) for message in rows), dtype=np.float32, count=n)
        packed = np.empty((n, EVENT), dtype=np.float32)
        packed[:, 0] = np.log1p(np.maximum(t - recv, 0)).astype(np.float32)
        packed[:, 1] = heard
        packed[:, 2] = np.log1p(np.maximum(sizes, 0.0))
        packed[:, 3] = sides
        packed[:, 4] = heard_mid(tape, t, recv)
        stream[:n] = torch.from_numpy(ids)
        event[:n] = torch.from_numpy(packed)
        pad[:n] = False
    if _PIN:
        stream = stream.pin_memory()
        event = event.pin_memory()
        pad = pad.pin_memory()
    task = TASK
    kept_ids = []
    kept_vals = []
    for name in kept:
        sentence = parse(name)
        number = at(sentence, tape, t)
        if number is None or not np.isfinite(number):
            continue
        heard = _heard_kept(sentence, float(number), tape, t)
        if not np.isfinite(heard):
            continue
        written = [token for token in tokens(sentence) if token in _VOCAB]
        if not written:
            continue
        for index, token in enumerate(written):
            kept_ids.append(token_id(token))
            kept_vals.append(heard if index == len(written) - 1 else 0.0)
    kept_id = torch.tensor(kept_ids, dtype=torch.long) if kept_ids else torch.zeros(0, dtype=torch.long)
    kept_val = torch.tensor(kept_vals, dtype=torch.float32) if kept_vals else torch.zeros(0, dtype=torch.float32)
    if _PIN:
        kept_id = kept_id.pin_memory()
        kept_val = kept_val.pin_memory()
    got = tape.mid_at(t)
    book = None if got is None else float(got[1])
    scale = scale_at(tape, t)
    context = torch.tensor(heard_context(tape, t), dtype=torch.float32)
    if _PIN:
        context = context.pin_memory()
    length = int(task.numel() + SEQ_LEN + CONTEXT + kept_id.numel())
    sight = Sight(t, task, stream, event, kept_id, kept_val, context, book, scale, length, pad)
    tape._look_cache = (key, sight)
    return sight


def heard_context(tape: Tape, t: int) -> list[float]:
    """Slow context of the visible lookback path. The coming extreme stays out."""
    from orion.models.cosmo.task.turn import heading

    out = [0.0] * CONTEXT
    out[0] = float(heading(tape, t))
    turn = at(parse("turn"), tape, t)
    origin = at(parse("origin"), tape, t)
    fitted = tape.path_fit(t)
    if turn is not None and origin is not None and turn != origin:
        out[1] = 1.0 if turn > origin else -1.0
    if fitted is None:
        return out
    loc, scale, first, last = fitted
    if turn is not None:
        out[2] = hear(float(turn), loc, scale)
    if origin is not None:
        out[3] = hear(float(origin), loc, scale)
    out[4] = hear(float(last - first), 0.0, scale if scale > 0.0 else 1.0)
    return out


def visible_move(tape: Tape, t: int) -> dict:
    """The path the sight can see at ``t``. The coming extreme stays out."""
    start, end = tape.pack_span(t, LOOKBACK_MS, SEQ_LEN)
    n = max(0, end - start)
    span_ms = 0 if n == 0 else int(tape.messages[end - 1].recv_ms - tape.messages[start].recv_ms)
    stamps, values, _heard = tape.path_view(t)
    if n and stamps.size:
        t0 = int(tape.messages[start].recv_ms)
        keep = stamps >= t0
        stamps = stamps[keep]
        values = values[keep]
    first = None if values.size == 0 else float(values[0])
    last = None if values.size == 0 else float(values[-1])
    context = heard_context(tape, t)
    return {
        "window_n": n,
        "window_ms": span_ms,
        "path_n": int(values.size),
        "path_first": first,
        "path_last": last,
        "drift": None if first is None or last is None else last - first,
        "heading": context[0],
        "last_side": context[1],
        "mid_drift": context[4],
    }


def heard_mid(tape: Tape, t: int, stamps) -> np.ndarray:
    """The walker mid, heard on the path up to ``t``. Later points stay out."""
    query = np.asarray(stamps, dtype=np.int64)
    out = np.zeros(query.shape, dtype=np.float32)
    times, heard = tape.path_heard(t)
    if times.size == 0 or query.size == 0:
        return out
    slot = np.searchsorted(times, query, side="right") - 1
    ok = slot >= 0
    out[ok] = heard[slot[ok]].astype(np.float32)
    return out


def _heard_kept(sentence: Term, number: float, tape: Tape, t: int) -> float:
    """The number the net hears for one kept reading. The reader stays raw."""
    if price(sentence):
        points = points_at(sentence, tape, t)
        if points:
            stamps = np.fromiter((stamp for stamp, _value in points), dtype=np.int64, count=len(points))
            values = np.fromiter((value for _stamp, value in points), dtype=np.float64, count=len(points))
            heard, _loc, _scale = fit_last(stamps, values)
            return float(heard)
    if _quantity(sentence):
        return float(np.log1p(max(number, 0.0)))
    return float(np.arcsinh(number))


def _quantity(sentence: Term) -> bool:
    if sentence.grip == "size":
        return True
    return sentence.grip == "leaf" and len(sentence.args) == 2 and sentence.args[1] in _SIZE_FIELD


_COPY: torch.cuda.Stream | None = None


def copy_stream() -> torch.cuda.Stream:
    """The one copy stream. Compute waits on its event."""
    global _COPY
    if _COPY is None:
        _COPY = torch.cuda.Stream()
    return _COPY


def wait(sight: Sight) -> None:
    if sight.ready is not None:
        torch.cuda.current_stream().wait_event(sight.ready)


def _share(sight: Sight) -> None:
    """Copy-stream tensors are used on the compute stream. The allocator must see both."""
    compute = torch.cuda.current_stream()
    for tensor in (sight.task, sight.stream, sight.event, sight.kept_id, sight.kept_val, sight.context, sight.pad, sight.memory):
        if tensor is not None and tensor.is_cuda:
            tensor.record_stream(compute)


def to_device(sight: Sight, device: torch.device) -> Sight:
    if sight.task.device == device and sight.stream.device == device:
        return sight
    copy = copy_stream()
    with torch.cuda.stream(copy):
        moved = Sight(
            sight.t,
            sight.task.to(device, non_blocking=True),
            sight.stream.to(device, non_blocking=True),
            sight.event.to(device, non_blocking=True),
            sight.kept_id.to(device, non_blocking=True),
            sight.kept_val.to(device, non_blocking=True),
            sight.context.to(device, non_blocking=True),
            sight.book,
            sight.scale,
            sight.length,
            sight.pad.to(device, non_blocking=True),
            None,
            None if sight.memory is None else sight.memory.to(device, non_blocking=True),
        )
    ready = torch.cuda.Event()
    ready.record(copy)
    moved.ready = ready
    _share(moved)
    return moved


def collate(sights: list[Sight], device: torch.device) -> Sight:
    """Pad a batch of sights. Task tokens stay the same."""
    batch = len(sights)
    width = SEQ_LEN
    kept = max((int(sight.kept_id.numel()) for sight in sights), default=0)
    copy = copy_stream()
    with torch.cuda.stream(copy):
        stream = torch.zeros(batch, width, dtype=torch.long, device=device)
        event = torch.zeros(batch, width, EVENT, dtype=torch.float32, device=device)
        kept_id = torch.zeros(batch, kept, dtype=torch.long, device=device)
        kept_val = torch.zeros(batch, kept, dtype=torch.float32, device=device)
        context = torch.zeros(batch, CONTEXT, dtype=torch.float32, device=device)
        pad = torch.ones(batch, width, dtype=torch.bool, device=device)
        task = sights[0].task.to(device, non_blocking=True)
        if task.dim() == 1:
            task = task.unsqueeze(0).expand(batch, -1)
        for index, sight in enumerate(sights):
            wait(sight)
            stream[index] = sight.stream.to(device, non_blocking=True)
            event[index] = sight.event.to(device, non_blocking=True)
            pad[index] = sight.pad.to(device, non_blocking=True)
            k = int(sight.kept_id.numel())
            if k:
                kept_id[index, :k] = sight.kept_id.to(device, non_blocking=True)
                kept_val[index, :k] = sight.kept_val.to(device, non_blocking=True)
            context[index] = sight.context.to(device, non_blocking=True)
        packed = Sight(sights[0].t, task, stream, event, kept_id, kept_val, context, sights[0].book, sights[0].scale, int(task.shape[-1] + width + CONTEXT + kept), pad)
        packed.memory = _batch_memory(sights, device)
    ready = torch.cuda.Event()
    ready.record(copy)
    packed.ready = ready
    _share(packed)
    return packed


def attach(sight: Sight, memory: Tensor | None) -> Sight:
    """A copy of the cached look with this stamp's carried state."""
    held = Sight(
        sight.t,
        sight.task,
        sight.stream,
        sight.event,
        sight.kept_id,
        sight.kept_val,
        sight.context,
        sight.book,
        sight.scale,
        sight.length,
        sight.pad,
        sight.ready,
        memory,
    )
    return held


def _batch_memory(sights: list[Sight], device: torch.device) -> Tensor | None:
    if all(sight.memory is None for sight in sights):
        return None
    rows = []
    for sight in sights:
        if sight.memory is None:
            rows.append(torch.zeros(STATE, dtype=torch.float32, device=device))
        else:
            held = sight.memory.to(device, non_blocking=True)
            rows.append(held[0] if held.dim() == 2 else held)
    return torch.stack(rows, dim=0)

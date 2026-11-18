"""The run hands each hour to one role. The writer reads the stores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from orion.models.nova.exam.score import baseline, keeps, learn_median, vote
from orion.models.nova.fit.scale import scale_window
from orion.models.nova.fit.stand import Stand
from orion.models.nova.hours import Cut, cut_hours
from orion.models.nova.read.label import distances
from orion.models.nova.read.window import Close, prepare


@dataclass(frozen=True)
class Result:
    learn_hours: tuple[int, ...]
    steer_hours: tuple[int, ...]
    later_hours: tuple[int, ...]
    model: float
    baseline: float
    keep: bool
    weights: tuple[np.ndarray, ...]
    learn_model: float
    learn_base: float
    steps_taken: int


def run(
    closes: list[Close],
    hours: list[int] | tuple[int, ...],
    learn: int,
    steer: int,
    kinds: tuple[str, ...],
    span: int,
    steps: int = 40,
    lr: float = 1e-2,
    seed: int = 0,
    tol: float | None = None,
) -> Result:
    """Fit on the learning hours, freeze, and score the later hours once."""

    cut = cut_hours(hours, learn, steer)
    prepared = [_checked(close, kinds) for close in closes]
    _guard(prepared, cut)
    learn_rows = [close for close in prepared if close.hour in cut.learn]
    later_rows = [close for close in prepared if close.hour in cut.later]
    if not learn_rows or not later_rows:
        raise ValueError("the fit and the exam each need a row")

    return _score(learn_rows, later_rows, cut, kinds, span, steps, lr, seed, tol)


@dataclass(frozen=True)
class Passage:
    result: Result
    fit_hours: tuple[int, ...]
    opened: tuple[str, ...]
    released: tuple[str, ...]
    steer_rows: int
    seam: np.ndarray | None
    seam_ms: int | None


@dataclass(frozen=True)
class Held:
    learn: list[Close]
    later: list[Close]
    cut: Cut
    fit_hours: tuple[int, ...]
    opened: tuple[str, ...]
    released: tuple[str, ...]
    steer_rows: int
    seam: np.ndarray | None
    seam_ms: int | None
    steer: list[Close]


def _gather(
    tokens: tuple[str, ...] | list[str],
    read,
    symbols: tuple[int, ...],
    columns: tuple[int, ...],
    kinds: tuple[str, ...],
    tick: float | dict[int, float],
    lookback: int,
    learn: int,
    steer: int,
    seed: int,
    batch: int,
) -> Held:
    from orion.ingress.feed.cursor import Feed
    from orion.ingress.read.stream import Stream

    names = tuple(str(token) for token in tokens)
    cut = cut_hours(list(range(len(names))), learn, steer)
    picked = tuple(int(column) for column in columns)
    if len(picked) != len(kinds):
        raise ValueError("kinds match the columns")
    opened: list[str] = []
    released: list[str] = []
    opener = _restrict(read, symbols, opened)
    learn_rows: list[Close] = []
    later_rows: list[Close] = []
    steer: list[Close] = []
    seam = None
    seam_ms = None
    stream = Stream(names, opener)
    original = stream.release

    def release() -> None:
        held = stream._hour
        if held is not None:
            released.append(str(held.token))
        original()

    stream.release = release
    feed = Feed(stream, lookback=lookback, batch=batch, seed=seed)
    try:
        for item in feed:
            for index in range(len(item)):
                hour = int(item.close_hour[index])
                try:
                    role = cut.role(hour)
                except KeyError:
                    continue
                close = _from_batch(item, index, picked, _tick_for(tick, int(item.symbol[index])))
                if close is None:
                    continue
                if role == "steer":
                    steer.append(close)
                    continue
                if role == "learn":
                    learn_rows.append(close)
                    when = int(item.open_time_ms[index])
                    if seam_ms is None or when > seam_ms:
                        seam_ms = when
                        seam = np.array(close.features[:, 0], copy=True)
                else:
                    later_rows.append(close)
    finally:
        feed.close()
        stream.close()
    fit_hours = tuple(sorted({int(row.hour) for row in learn_rows}))
    if set(fit_hours) & set(cut.steer) or set(fit_hours) & set(cut.later):
        raise ValueError("the fit saw an hour it must not see")
    if not steer:
        raise ValueError("the steer hour produced no row")
    return Held(
        learn_rows,
        later_rows,
        cut,
        fit_hours,
        tuple(opened),
        tuple(released),
        len(steer),
        seam,
        seam_ms,
        steer,
    )


def walk(
    tokens: tuple[str, ...] | list[str],
    read,
    symbols: tuple[int, ...],
    columns: tuple[int, ...],
    kinds: tuple[str, ...],
    span: int,
    tick: float | dict[int, float],
    lookback: int,
    learn: int,
    steer: int,
    steps: int = 40,
    lr: float = 1e-2,
    seed: int = 0,
    batch: int = 32,
    tol: float | None = None,
) -> Passage:
    """One hour file at a time. The steer hour is released and not fit."""

    held = _gather(tokens, read, symbols, columns, kinds, tick, lookback, learn, steer, seed, batch)
    result = _score(held.learn, held.later, held.cut, kinds, span, steps, lr, seed, tol)
    return Passage(result, held.fit_hours, held.opened, held.released, held.steer_rows, held.seam, held.seam_ms)


def _score(
    learn_rows: list[Close],
    later_rows: list[Close],
    cut: Cut,
    kinds: tuple[str, ...],
    span: int,
    steps: int,
    lr: float,
    seed: int,
    tol: float | None,
) -> Result:
    if not learn_rows or not later_rows:
        raise ValueError("the fit and the exam each need a row")
    learn_rows = [_checked(close, kinds) for close in learn_rows]
    later_rows = [_checked(close, kinds) for close in later_rows]
    learn_x, learn_s, learn_y, learn_symbols = _rows(learn_rows, kinds, span)
    typical = float(np.median(learn_s))
    step = lr if typical <= 1.0 else lr / typical
    stand = Stand(learn_x.shape[1], learn_x.shape[2], steps, step, seed)
    stand.fit(learn_x, learn_s, learn_y, _symbol_weight(learn_symbols), tol)
    later_x, later_s, later_y, later_symbols = _rows(later_rows, kinds, span)
    shared = sorted(set(later_symbols.tolist()) & set(int(close.symbol) for close in learn_rows))
    if not shared:
        raise ValueError("a later symbol needs learning rows before it can vote")
    keep_mask = np.isin(later_symbols, shared)
    pred = stand.predict(later_x, later_s)
    medians = learn_median(
        np.array([close.symbol for close in learn_rows], dtype=np.int64),
        learn_y,
    )
    base = baseline(later_symbols[keep_mask], later_y[keep_mask], medians)
    model = vote(later_symbols[keep_mask], later_y[keep_mask], pred[keep_mask])
    base_score = vote(later_symbols[keep_mask], later_y[keep_mask], base)
    learn_pred = stand.predict(learn_x, learn_s)
    learn_model = vote(learn_symbols, learn_y, learn_pred)
    learn_base = vote(learn_symbols, learn_y, baseline(learn_symbols, learn_y, medians))
    weights = tuple(tensor.numpy() for tensor in stand.weights())
    return Result(
        cut.learn,
        cut.steer,
        cut.later,
        model,
        base_score,
        keeps(model, base_score),
        weights,
        learn_model,
        learn_base,
        int(stand.taken),
    )


def _restrict(read, symbols: tuple[int, ...], opened: list[str]):
    wanted = np.asarray(tuple(int(symbol) for symbol in symbols), dtype=np.int64)

    def opener(token: str):
        opened.append(str(token))
        table = read(token)
        if not hasattr(table, "filter"):
            return table
        import pyarrow as pa

        from orion.ingress.read.decode import ints

        keep = np.isin(ints(table.column("symbol"), "symbol"), wanted)
        return table.filter(pa.array(keep))

    return opener


def _symbol_weight(symbols: np.ndarray) -> np.ndarray:
    names = np.asarray(symbols)
    counts = {int(symbol): int(np.sum(names == symbol)) for symbol in set(names.tolist())}
    return np.asarray([1.0 / counts[int(symbol)] for symbol in names.tolist()], dtype=np.float64)


def _tick_for(tick: float | dict[int, float], symbol: int) -> float:
    if isinstance(tick, dict):
        return float(tick[int(symbol)])
    return float(tick)


def _from_batch(batch, index: int, columns: tuple[int, ...], tick: float) -> Close | None:
    ref = float(batch.ref[index])
    high = float(batch.high[index])
    low = float(batch.low[index])
    if not np.isfinite((ref, high, low)).all() or high < low or tick <= 0.0:
        return None
    valid = np.asarray(batch.valid[index], dtype=bool)
    if not bool(valid.any()):
        return None
    features = np.asarray(batch.features[index], dtype=np.float64)[:, columns]
    if not np.isfinite(features[valid]).all():
        return None
    return Close(
        int(batch.symbol[index]),
        int(batch.close_hour[index]),
        features,
        valid,
        ref,
        float(tick),
        high,
        low,
    )


def _checked(close: Close, kinds: tuple[str, ...]) -> Close:
    features, valid = prepare(close.features, close.valid)
    if features.shape[1] != len(kinds):
        raise ValueError("kinds match the window channels")
    if close.tick <= 0.0:
        raise ValueError("the tick is positive")
    return Close(
        int(close.symbol),
        int(close.hour),
        features,
        valid,
        float(close.close),
        float(close.tick),
        float(close.next_high),
        float(close.next_low),
    )


def _guard(closes: list[Close], cut: Cut) -> None:
    known = set(cut.learn) | set(cut.steer) | set(cut.later)
    seen = {close.hour for close in closes}
    if not seen <= known:
        raise ValueError("a window names an hour outside the clock")
    if seen & set(cut.learn) != set(cut.learn) or seen & set(cut.later) != set(cut.later):
        raise ValueError("every learning hour and every later hour has a window")


def _rows(
    closes: list[Close],
    kinds: tuple[str, ...],
    span: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ordered = sorted(closes, key=lambda close: (close.hour, close.symbol))
    scaled = []
    units = []
    targets = []
    symbols = []
    for close in ordered:
        values, unit = scale_window(close.features, close.valid, close.close, close.tick, kinds, span)
        scaled.append(values)
        units.append(unit)
        targets.append(distances(close.close, close.next_high, close.next_low, close.tick))
        symbols.append(close.symbol)
    return (
        np.stack(scaled).astype(np.float32),
        np.asarray(units, dtype=np.float32),
        np.stack(targets).astype(np.float32),
        np.asarray(symbols, dtype=np.int64),
    )


SPEC = (
    ("log_return", "ratio"),
    ("vwap", "price"),
    ("trade_count", "count"),
)


def prove(
    tokens: tuple[str, ...] | list[str],
    symbols: tuple[int, ...],
    *,
    lookback: int = 32,
    span: int = 16,
    steps: int = 400,
    lr: float = 1e-2,
    seed: int = 0,
    minimum: int = 200,
    tol: float = 1e-4,
) -> Passage:
    """Three full hours. The scan predicate keeps the named symbols."""

    names = tuple(str(token) for token in tokens)
    ids = tuple(int(symbol) for symbol in symbols)
    for token in names:
        counts = _bar_counts(token, ids)
        short = {symbol: count for symbol, count in counts.items() if count < minimum}
        if short:
            raise ValueError(f"{token} is short: {short}")
    columns, kinds = _spec()
    return walk(
        names,
        lambda token: read_sealed(token, ids),
        symbols=ids,
        columns=columns,
        kinds=kinds,
        span=span,
        tick=ticks_on(names[0], ids),
        lookback=lookback,
        learn=1,
        steer=1,
        steps=steps,
        lr=lr,
        seed=seed,
        batch=64,
        tol=tol,
    )


def lage(
    tokens: tuple[str, ...] | list[str],
    symbols: tuple[int, ...],
    *,
    lookback: int = 32,
    long: int = 128,
    span: int = 16,
    steps: int = 40,
    lr: float = 1e-2,
    seed: int = 0,
    minimum: int = 200,
) -> dict:
    """The short coder and the long state, each once, beside the step-1 head."""

    names = tuple(str(token) for token in tokens)
    ids = tuple(int(symbol) for symbol in symbols)
    for token in names:
        counts = _bar_counts(token, ids)
        short = {symbol: count for symbol, count in counts.items() if count < minimum}
        if short:
            raise ValueError(f"{token} is short: {short}")
    columns, kinds = _spec()
    ticks = ticks_on(names[0], ids)
    held = _gather(
        names,
        lambda token: read_sealed(token, ids),
        ids,
        columns,
        kinds,
        ticks,
        lookback,
        1,
        1,
        seed,
        64,
    )
    head = _score(held.learn, held.later, held.cut, kinds, span, steps, lr, seed, 1e-4)
    near, _near_place = _place(held, kinds, span, steps, lr, seed, "short")
    state: Result | None = None
    state_error: str | None = None
    try:
        wide = _gather(
            names,
            lambda token: read_sealed(token, ids),
            ids,
            columns,
            kinds,
            ticks,
            long,
            1,
            1,
            seed,
            64,
        )
        state, _state_place = _place(wide, kinds, span, min(steps, 20), lr, seed, "state")
    except RuntimeError as exc:
        state_error = str(exc)
    return {"head": head, "short": near, "state": state, "state_error": state_error, "fit_hours": held.fit_hours}


def rueck(
    tokens: tuple[str, ...] | list[str],
    symbols: tuple[int, ...],
    *,
    lookback: int = 32,
    long: int = 128,
    span: int = 16,
    steps: int = 40,
    lr: float = 1e-2,
    seed: int = 0,
    minimum: int = 200,
    k: int = 4,
) -> dict:
    """Steps 1 to 3. The second round fits the spec the stores returned."""

    from orion.models.nova.write.spec import LONG, SHORT, derive, named

    if int(lookback) != SHORT or int(long) != LONG:
        raise ValueError("this writer names the short window or the long one")
    names = tuple(str(token) for token in tokens)
    ids = tuple(int(symbol) for symbol in symbols)
    for token in names:
        counts = _bar_counts(token, ids)
        short = {symbol: count for symbol, count in counts.items() if count < minimum}
        if short:
            raise ValueError(f"{token} is short: {short}")
    columns, kinds = _spec()
    ticks = ticks_on(names[0], ids)
    held = _gather(
        names,
        lambda token: read_sealed(token, ids),
        ids,
        columns,
        kinds,
        ticks,
        lookback,
        1,
        1,
        seed,
        64,
    )
    head = _score(held.learn, held.later, held.cut, kinds, span, steps, lr, seed, 1e-4)
    near, near_place = _place(held, kinds, span, steps, lr, seed, "short")
    wide: Held | None = None
    state: Result | None = None
    state_place = None
    state_error: str | None = None
    try:
        wide = _gather(
            names,
            lambda token: read_sealed(token, ids),
            ids,
            columns,
            kinds,
            ticks,
            long,
            1,
            1,
            seed,
            64,
        )
        state, state_place = _place(wide, kinds, span, min(steps, 20), lr, seed, "state")
    except RuntimeError as exc:
        state_error = str(exc)
    stores = _stores()
    _remember(stores, named(lookback, "short", span), near, near_place, held, kinds, span, seed, k)
    if state is not None and state_place is not None and wide is not None:
        _remember(stores, named(long, "state", span), state, state_place, wide, kinds, span, seed, k)
    spec = derive(stores.kept, stores.rejected)
    second: Result | None = None
    second_error: str | None = None
    second_hours: tuple[int, ...] | None = None
    if spec.window == lookback:
        target = held
    elif spec.window == long and wide is not None:
        target = wide
    elif spec.window == long:
        target = None
        second_error = state_error
    else:
        raise ValueError("this writer names the short window or the long one")
    if target is not None:
        if spec.columns != tuple(name for name, _kind in SPEC) or spec.kinds != kinds:
            raise ValueError("the spec names columns this round does not gather")
        try:
            taken = steps if spec.coder == "short" else min(steps, 20)
            second, _second_place = _place(target, spec.kinds, spec.span, taken, lr, seed, spec.coder)
            second_hours = target.fit_hours
        except RuntimeError as exc:
            second_error = str(exc)
    worst, steer_base = _worst(stores)
    return {
        "head": head,
        "short": near,
        "state": state,
        "state_error": state_error,
        "spec": spec,
        "second": second,
        "second_error": second_error,
        "fit_hours": held.fit_hours,
        "second_hours": second_hours,
        "kept": len(stores.kept),
        "rejected": len(stores.rejected),
        "worst": worst,
        "steer_base": steer_base,
    }


def follow(spec, held: Held, kinds: tuple[str, ...], span: int, steps: int, lr: float, seed: int) -> Result:
    """Fit the spec the writer returned. Later hours stay in the exam."""

    if set(held.fit_hours) & set(held.cut.later) or set(held.fit_hours) & set(held.cut.steer):
        raise ValueError("the fit saw an hour it must not see")
    if not held.learn or any(close.features.shape[0] != spec.window for close in held.learn):
        raise ValueError("the rows were gathered at another window")
    result, _fitted = _place(held, kinds, span, steps, lr, seed, spec.coder)
    return result


def _place(held: Held, kinds: tuple[str, ...], span: int, steps: int, lr: float, seed: int, kind: str):
    from orion.models.nova.fit.loss import Place

    learn = [_checked(close, kinds) for close in held.learn]
    later = [_checked(close, kinds) for close in held.later]
    learn_x, learn_s, learn_y, learn_symbols = _rows(learn, kinds, span)
    later_x, later_s, later_y, later_symbols = _rows(later, kinds, span)
    typical = float(np.median(learn_s))
    step = lr if typical <= 1.0 else lr / typical
    place = Place(learn_x.shape[1], learn_x.shape[2], steps, step, seed, kind)
    place.fit(learn_x, learn_s, learn_y, _symbol_weight(learn_symbols), 1e-4)
    medians = learn_median(learn_symbols, learn_y)
    shared = sorted(set(later_symbols.tolist()) & set(int(close.symbol) for close in learn))
    if not shared:
        raise ValueError("a later symbol needs learning rows before it can vote")
    keep_mask = np.isin(later_symbols, shared)
    pred = place.predict(later_x, later_s, later_symbols, medians)
    base = baseline(later_symbols[keep_mask], later_y[keep_mask], medians)
    model = vote(later_symbols[keep_mask], later_y[keep_mask], pred[keep_mask])
    base_score = vote(later_symbols[keep_mask], later_y[keep_mask], base)
    learn_pred = place.predict(learn_x, learn_s, learn_symbols, medians)
    learn_base = vote(learn_symbols, learn_y, baseline(learn_symbols, learn_y, medians))
    weights = tuple(tensor.numpy() for tensor in place.weights())
    result = Result(
        held.cut.learn,
        held.cut.steer,
        held.cut.later,
        model,
        base_score,
        keeps(model, base_score),
        weights,
        vote(learn_symbols, learn_y, learn_pred),
        learn_base,
        int(place.taken),
    )
    return result, place


def _stores():
    from orion.models.nova.store import Stores

    return Stores()


def _remember(stores, spec, result: Result, place, held: Held, kinds, span: int, seed: int, k: int) -> None:
    from orion.models.nova.exam.report import report
    from orion.models.nova.exam.score import pinball
    from orion.models.nova.fit.project import Project
    from orion.models.nova.proto.assign import assign
    from orion.models.nova.store import Round

    learn = [_checked(close, kinds) for close in held.learn]
    steer = [_checked(close, kinds) for close in held.steer]
    learn_x, learn_s, learn_y, learn_symbols = _rows(learn, kinds, span)
    steer_x, steer_s, steer_y, steer_symbols = _rows(steer, kinds, span)
    learn_vec = place.encode(learn_x, learn_s)
    steer_vec = place.encode(steer_x, steer_s)
    bodies = assign(learn_vec, k, seed)
    medians = learn_median(learn_symbols, learn_y)
    pred = place.predict(steer_x, steer_s, steer_symbols, medians)
    base = baseline(steer_symbols, steer_y, medians)
    message = report(bodies.predict(steer_vec), steer_y, pred, place.gate.open(steer_vec))
    project = Project(learn_vec.shape[1], bodies.k, seed)
    project.fit(learn_vec, bodies.ids)
    stores.add(
        Round(
            spec,
            result.model,
            result.baseline,
            result.keep,
            pinball(steer_y, base),
            message.neighborhoods,
            result.weights,
            project.vector(steer_vec),
            message.opened,
        )
    )


def _worst(stores) -> tuple[float | None, float | None]:
    worst = None
    base = None
    for item in tuple(stores.kept) + tuple(stores.rejected):
        for hood in item.neighborhoods:
            if worst is None or hood.error > worst:
                worst = hood.error
                base = item.steer_base
    return worst, base


def read_sealed(token: str, symbols: tuple[int, ...]):
    from orion.ingress.read.frame import read_hour

    return read_hour(_uri(token), symbols=symbols)


def ticks_on(token: str, symbols: tuple[int, ...]) -> dict[int, float]:
    from orion.ingress.read.exclude import TickRule

    rule = TickRule()
    rule.add_hour(read_sealed(token, symbols))
    state = rule.snapshot()
    ticks = {}
    for symbol in symbols:
        if int(symbol) in rule.excluded:
            raise ValueError(f"symbol {symbol} is outside the tick rule")
        grid = int(state.ticks.get(int(symbol), 0))
        if grid <= 0:
            raise ValueError(f"symbol {symbol} has no tick")
        ticks[int(symbol)] = grid / 1_000_000_000_000
    return ticks


def _spec() -> tuple[tuple[int, ...], tuple[str, ...]]:
    from orion.ingress.read.lanes import FEATURE_COLUMNS

    columns = tuple(FEATURE_COLUMNS.index(name) for name, _kind in SPEC)
    kinds = tuple(kind for _name, kind in SPEC)
    return columns, kinds


def _uri(token: str) -> str:
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    table = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return table["tool"]["orion"]["data"]["features"].format(hour=token)


def _bar_counts(token: str, symbols: tuple[int, ...]) -> dict[int, int]:
    from orion.ingress.read.lake import open_lance

    dataset = open_lance(_uri(token))
    ids = ", ".join(str(int(symbol)) for symbol in symbols)
    table = dataset.to_table(columns=["symbol"], filter=f"symbol IN ({ids})")
    values = np.asarray(table.column("symbol").to_numpy())
    return {int(symbol): int(np.sum(values == symbol)) for symbol in symbols}

"""Kumo Relational on NVIDIA's sampler. The history stays in CPU memory.

The order follows benchmark/relational/relarena/kumo_relational.py in the mirror:
RelationalData on CPU, a time-aware sampler, fit on the sampled context,
predict in query batches, fp16 autocast. FAST is the published default
context of 1 000 labeled examples, the ceiling is 10 000.
"""

from __future__ import annotations

import numpy as np
import torch

from orion.models.kumoverse.tabular.read import Q500, seed_cache

FAST_CONTEXT = 1_000
CONTEXT_CAP = 10_000
NUM_NEIGHBORS = [32, 32]
LAGS = 20
QUERY_BATCH = 1_000


def anchor_count(symbols: int) -> int:
    """Most recent labeled closes per symbol inside the FAST budget."""

    return max(1, min(FAST_CONTEXT, CONTEXT_CAP) // max(symbols, 1))


def quantiles(panel: dict[str, np.ndarray], target: str, levels: tuple[int, ...] | None = None) -> np.ndarray:
    """q500 for each query row. With levels, one column per quantile index, 0 to 998."""

    import sdm
    from sdm.models import KumoRelational

    seed_cache()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = np.asarray(panel[f"context_{target}"], dtype=np.float64)
    symbols = np.asarray(panel["symbol"], dtype=np.int64)
    times = np.asarray(panel["time"], dtype=np.int64)
    count, depth = labels.shape
    anchors = anchor_count(count)

    sampler = _sampler(sdm, panel)
    context = _task_table(sdm, symbols, times, labels, anchors)
    query = _task_table(sdm, symbols, times, labels, None)
    link = {"task_columns": ["symbol", "bar"], "table": "candles", "table_columns": ["symbol", "bar"]}
    print(
        f"relational {target} examples {context.size(0)} budget {FAST_CONTEXT} cap {CONTEXT_CAP} "
        f"anchors {anchors} num_neighbors {NUM_NEIGHBORS} lags {LAGS} queries {count} "
        f"sampler {type(sampler._sampler).__name__}",
        flush=True,
    )

    context, related = sampler(context, task_link=link, num_neighbors=NUM_NEIGHBORS, task_time_column="at").to(device)
    print(f"relational {target} sampled {_rows(related)}", flush=True)
    model = KumoRelational(task="regression", device=device)
    model.eval()
    generator = torch.Generator(device).manual_seed(0)
    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    with torch.amp.autocast(device.type, torch.float16):
        model.fit(
            x=context.drop_columns("y"),
            y=context["y"],
            related_tables=related,
            num_estimators=1,
            generator=generator,
        )
    print(f"relational {target} fit peak {_peak(device)}", flush=True)

    outs = []
    for batch in query.split(QUERY_BATCH, dim=-2):
        batch, related = sampler(batch, task_link=link, num_neighbors=NUM_NEIGHBORS, task_time_column="at").to(device)
        with torch.amp.autocast(device.type, torch.float16):
            outs.append(model.predict(batch, related))
    out = torch.cat(outs, dim=-2)
    print(f"relational {target} predict peak {_peak(device)}", flush=True)
    picks = list(levels) if levels else [Q500]
    columns = [
        out[f"q{pick + 1:03d}"].numerical.reshape(-1) if f"q{pick + 1:03d}" in out.column_names else out.numerical[..., pick].reshape(-1)
        for pick in picks
    ]
    values = torch.stack(columns, dim=-1).float().cpu().numpy().astype(np.float64)
    return values if levels else values[:, 0]


def _sampler(sdm, panel: dict[str, np.ndarray]):
    symbols = np.asarray(panel["symbol"], dtype=np.int64)
    times = np.asarray(panel["time"], dtype=np.int64)
    features = np.concatenate(
        [np.asarray(panel["context_x"], dtype=np.float32), np.asarray(panel["query_x"], dtype=np.float32)[:, None, :]],
        axis=1,
    )
    count, depth, width = features.shape
    flat = features.reshape(count * depth, width)
    flat[~np.isfinite(flat)] = np.nan
    owner = np.repeat(symbols, depth)
    bar = times.reshape(-1)
    columns = {"symbol": owner, "bar": bar, "at": bar.astype("datetime64[ms]")}
    stypes = {"symbol": "id", "bar": "id", "at": "datetime"}
    for column in range(width):
        columns[f"c{column}"] = flat[:, column]
        stypes[f"c{column}"] = "numerical"
    candles = sdm.TableTensor.from_columns(columns, stypes=stypes)
    names = sdm.TableTensor.from_columns({"symbol": symbols}, stypes={"symbol": "id"})
    closes = np.unique(bar)
    closes = sdm.TableTensor.from_columns({"bar": closes}, stypes={"bar": "id"})
    data = sdm.RelationalData(
        {"symbols": names, "closes": closes, "candles": candles},
        [
            {"left_table": "candles", "left_column": "symbol", "right_table": "symbols", "right_column": "symbol"},
            {"left_table": "candles", "left_column": "bar", "right_table": "closes", "right_column": "bar"},
        ],
    )
    return data.sampler(time_columns={"candles": "at"})


def _task_table(sdm, symbols, times, labels, anchors):
    count, depth = labels.shape
    rows_symbol: list[int] = []
    rows_bar: list[int] = []
    rows_lags: list[np.ndarray] = []
    rows_y: list[float] = []
    for index in range(count):
        if anchors is None:
            positions = [depth]
        else:
            finite = [p for p in range(depth - 1, -1, -1) if np.isfinite(labels[index, p])]
            positions = sorted(finite[:anchors])
        for position in positions:
            lags = np.full(LAGS, np.nan)
            for lag in range(1, LAGS + 1):
                if position - lag >= 0:
                    lags[lag - 1] = labels[index, position - lag]
            rows_symbol.append(int(symbols[index]))
            rows_bar.append(int(times[index, position]))
            rows_lags.append(lags)
            if anchors is not None:
                rows_y.append(float(labels[index, position]))
    bar = np.asarray(rows_bar, dtype=np.int64)
    lag_matrix = np.stack(rows_lags)
    columns = {"symbol": np.asarray(rows_symbol, dtype=np.int64), "bar": bar, "at": bar.astype("datetime64[ms]")}
    stypes = {"symbol": "id", "bar": "id", "at": "datetime"}
    for lag in range(LAGS):
        columns[f"lag{lag + 1}"] = lag_matrix[:, lag]
        stypes[f"lag{lag + 1}"] = "numerical"
    if anchors is not None:
        columns["y"] = np.asarray(rows_y, dtype=np.float64)
        stypes["y"] = "numerical"
    return sdm.TableTensor.from_columns(columns, stypes=stypes)


def _rows(related) -> str:
    return " ".join(f"{name}={table.size(-2)}" for name, table in related.tables.items())


def _peak(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    return f"{torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"

"""Published weights over many closes. The rows feed the audits and later stack/.

Ten decision hours, four closes each, the same 32 symbols. Every row is one
close and one symbol with its label. Tabular, Forecast and Anomaly read all
rows in one pass each. Relational fits once per close. Nothing is trained and
no checkpoint is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from orion.models.kumoverse.head.join import pinball
from orion.models.kumoverse.run.first import _spawn
from orion.models.kumoverse.run.panel import build_closes, hours
from orion.models.kumoverse.tabular.read import quantiles

OUT = Path("/var/kumoverse-run/rows")
DECISION_HOURS = 10
HISTORY_HOURS = 4
PER_HOUR = 4
SYMBOLS = 32
LEVELS = (249, 499, 749)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "panel.npz").exists():
        panel = dict(np.load(OUT / "panel.npz"))
        print(f"panel reused rows {panel['symbol'].shape[0]}", flush=True)
    else:
        tokens = hours()
        decisions = tokens[-DECISION_HOURS:]
        history = tokens[-DECISION_HOURS - HISTORY_HOURS : -DECISION_HOURS]
        print(f"history {history[0]} .. {history[-1]} decisions {decisions[0]} .. {decisions[-1]}", flush=True)
        panel = build_closes(history, decisions, PER_HOUR, SYMBOLS)
        np.savez(OUT / "panel.npz", **panel)
    count = int(panel["symbol"].shape[0])
    print(f"rows {count} closes {np.unique(panel['group']).shape[0]}", flush=True)

    if not _ready(OUT / "tabular.npz", count):
        high = quantiles(panel["context_x"], panel["context_high"], panel["query_x"], "tabular high", LEVELS)
        low = quantiles(panel["context_x"], panel["context_low"], panel["query_x"], "tabular low", LEVELS)
        np.savez(OUT / "tabular.npz", high=high, low=low, levels=np.asarray(LEVELS))
    print("tabular done", flush=True)
    for name in ("forecast", "anomaly", "relational"):
        if not _ready(OUT / f"{name}.npz", count):
            _spawn(name, OUT)
        print(f"{name} done", flush=True)

    audit = _audit(panel)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


def _ready(path: Path, count: int) -> bool:
    if not path.exists():
        return False
    saved = np.load(path)
    return saved[saved.files[0]].shape[0] == count


def _audit(panel: dict[str, np.ndarray]) -> dict:
    symbols = panel["symbol"]
    groups = panel["group"]
    label_high = panel["label_high"].astype(np.float64)
    label_low = panel["label_low"].astype(np.float64)
    base_high = pinball(label_high, np.nanmedian(panel["context_high"], axis=1))
    base_low = pinball(label_low, np.nanmedian(panel["context_low"], axis=1))
    out: dict = {"rows": int(symbols.shape[0]), "closes": int(np.unique(groups).shape[0]), "symbols": int(np.unique(symbols).shape[0])}
    out["baseline"] = {"high": float(base_high.mean()), "low": float(base_low.mean())}

    for name in ("tabular", "relational"):
        saved = np.load(OUT / f"{name}.npz")
        mid = LEVELS.index(499)
        high = saved["high"][:, mid]
        low = saved["low"][:, mid]
        score_high = pinball(label_high, high)
        score_low = pinball(label_low, low)
        per_symbol_under = 0
        for symbol in np.unique(symbols):
            rows = symbols == symbol
            per_symbol_under += int(
                score_high[rows].mean() < base_high[rows].mean() and score_low[rows].mean() < base_low[rows].mean()
            )
        close_under = sum(
            int(score_high[groups == g].mean() + score_low[groups == g].mean() < base_high[groups == g].mean() + base_low[groups == g].mean())
            for g in np.unique(groups)
        )
        wild = np.flatnonzero((np.abs(saved["high"][:, mid]) > 20) | (np.abs(saved["low"][:, mid]) > 20))
        out[name] = {
            "pinball_high": float(score_high.mean()),
            "pinball_low": float(score_low.mean()),
            "symbols_under_both": f"{per_symbol_under}/{np.unique(symbols).shape[0]}",
            "closes_under_sum": f"{close_under}/{np.unique(groups).shape[0]}",
            "width_high_median": float(np.median(saved["high"][:, -1] - saved["high"][:, 0])),
            "width_low_median": float(np.median(saved["low"][:, -1] - saved["low"][:, 0])),
            "rows_over_20_ticks": [
                {"symbol": int(symbols[i]), "close": int(groups[i]), "high": float(saved["high"][i, mid]), "low": float(saved["low"][i, mid]),
                 "label_high": float(label_high[i]), "label_low": float(label_low[i])}
                for i in wild[:10]
            ],
        }

    step = np.load(OUT / "forecast.npz")["step"]
    move = panel["label_step"].astype(np.float64)
    live = (move != 0) & (step != 0) & np.isfinite(step)
    out["forecast"] = {
        "direction_hit": float(np.mean(np.sign(step[live]) == np.sign(move[live]))),
        "rows_with_move": int(live.sum()),
        "spearman_step_move": float(spearmanr(step, move, nan_policy="omit").correlation),
        "spearman_step_high_minus_low": float(spearmanr(step, label_high - label_low, nan_policy="omit").correlation),
        "step_median": float(np.nanmedian(step)),
        "step_abs_p99": float(np.nanpercentile(np.abs(step), 99)),
    }

    mae = np.load(OUT / "anomaly.npz")["mae"]
    spread = label_high + label_low
    recent = np.nanmean(panel["context_high"][:, -20:] + panel["context_low"][:, -20:], axis=1)
    within_mae, within_recent = [], []
    for symbol in np.unique(symbols):
        rows = symbols == symbol
        if rows.sum() >= 8:
            within_mae.append(spearmanr(mae[rows], spread[rows]).correlation)
            within_recent.append(spearmanr(recent[rows], spread[rows]).correlation)
    out["anomaly"] = {
        "spearman_mae_next_range": float(spearmanr(mae, spread).correlation),
        "spearman_recent_range_next_range": float(spearmanr(recent, spread).correlation),
        "within_symbol_mae_mean": float(np.nanmean(within_mae)),
        "within_symbol_recent_mean": float(np.nanmean(within_recent)),
    }
    return out


if __name__ == "__main__":
    main()

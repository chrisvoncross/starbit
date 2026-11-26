"""Published weights, one decision close, one later hour read once.

The bugfix cut keeps the 512-bar window and takes the first symbols by id.
It does not replace the full panel.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from orion.models.kumoverse.head.join import medians, pinball
from orion.models.kumoverse.run.panel import build, choose, hours
from orion.models.kumoverse.tabular.read import quantiles

OUT = Path("/var/kumoverse-run/slice32")
REPO = Path(__file__).resolve().parents[4]
SLICE = 32


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    history, decision, later = choose(hours())
    print(f"history {history[0]} .. {history[-1]} decision {decision} later {later}", flush=True)
    previous = np.load(OUT / "panel.npz") if (OUT / "panel.npz").exists() else None
    panel = _slice(build(history, decision, later))
    same = (
        previous is not None
        and "decision" in previous
        and str(previous["decision"]) == decision
        and np.array_equal(previous["symbol"], panel["symbol"])
    )
    if not same and previous is not None:
        print("panel changed, recompute", flush=True)
    np.savez(OUT / "panel.npz", **panel)
    count = int(panel["symbol"].shape[0])
    print(f"symbols {count}", flush=True)

    saved = _matched(OUT / "tabular.npz", "high", count) if same else None
    if saved is None:
        high = quantiles(panel["context_x"], panel["context_high"], panel["query_x"], name="tabular high")
        low = quantiles(panel["context_x"], panel["context_low"], panel["query_x"], name="tabular low")
        np.savez(OUT / "tabular.npz", high=high, low=low)
        print("tabular done", flush=True)
    else:
        high, low = saved["high"], saved["low"]
        print("tabular reused", flush=True)
    _print_score(panel, high, low, decision, later)

    for name in ("forecast", "anomaly", "relational"):
        if not same or _matched(OUT / f"{name}.npz", _key(name), count) is None:
            _spawn(name)
            print(f"{name} done", flush=True)

    forecast = np.load(OUT / "forecast.npz")["step"]
    anomaly = np.load(OUT / "anomaly.npz")["mae"]
    relational = np.load(OUT / "relational.npz")
    score = _score(panel, high, low, decision, later)
    score.update(
        {
            "forecast_mean_step": float(np.nanmean(forecast)),
            "forecast_median_step": float(np.nanmedian(forecast)),
            "anomaly_mean_mae": float(np.nanmean(anomaly)),
            "anomaly_median_mae": float(np.nanmedian(anomaly)),
            "relational_high": float(np.nanmean(relational["high"])),
            "relational_low": float(np.nanmean(relational["low"])),
        }
    )
    (OUT / "first.json").write_text(json.dumps(score, indent=2) + "\n")
    print(json.dumps(score, indent=2), flush=True)


def _slice(panel: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    order = np.argsort(panel["symbol"], kind="stable")
    eligible = int(order.shape[0])
    order = order[:SLICE]
    cut = {key: value[order] if value.ndim else value for key, value in panel.items()}
    ids = " ".join(str(int(symbol)) for symbol in cut["symbol"])
    print(f"slice {int(cut['symbol'].shape[0])} of {eligible}", flush=True)
    print(f"slice symbols {ids}", flush=True)
    return cut


def _matched(path: Path, key: str, count: int):
    if not path.exists():
        return None
    saved = np.load(path)
    if saved[key].shape[0] != count:
        print(f"{path.name} has {saved[key].shape[0]}, panel has {count}", flush=True)
        return None
    return saved


def _key(name: str) -> str:
    if name == "forecast":
        return "step"
    if name == "anomaly":
        return "mae"
    return "high"


def _print_score(panel: dict[str, np.ndarray], high: np.ndarray, low: np.ndarray, decision: str, later: str) -> None:
    score = _score(panel, high, low, decision, later)
    print(
        "tabular pinball "
        f"high {score['pinball_high']:.4f} base {score['baseline_high']:.4f} "
        f"low {score['pinball_low']:.4f} base {score['baseline_low']:.4f} "
        f"under_both {score['symbols_under_both']}/{score['symbols']}",
        flush=True,
    )


def _score(
    panel: dict[str, np.ndarray],
    high: np.ndarray,
    low: np.ndarray,
    decision: str,
    later: str,
) -> dict[str, float | int | str]:
    guess_high, guess_low = medians(high, low)
    base_high = np.nanmedian(panel["context_high"], axis=1)
    base_low = np.nanmedian(panel["context_low"], axis=1)
    score_high = pinball(panel["label_high"], guess_high)
    score_low = pinball(panel["label_low"], guess_low)
    base_score_high = pinball(panel["label_high"], base_high)
    base_score_low = pinball(panel["label_low"], base_low)
    under = (score_high < base_score_high) & (score_low < base_score_low)
    return {
        "decision": decision,
        "later": later,
        "symbols": int(panel["symbol"].shape[0]),
        "pinball_high": float(score_high.mean()),
        "pinball_low": float(score_low.mean()),
        "baseline_high": float(base_score_high.mean()),
        "baseline_low": float(base_score_low.mean()),
        "symbols_under_both": int(under.sum()),
    }


def _spawn(name: str, out: Path = OUT) -> None:
    script = REPO / "orion" / "models" / "kumoverse" / name / "once.py"
    env = dict(**os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(REPO),
            str(REPO / "orion/models/kumoverse/mirrors/structured-data-models"),
            env.get("PYTHONPATH", ""),
        ]
    )
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HUB_CACHE"] = "/var/hf-cache/hub"
    done = subprocess.run(
        [sys.executable, str(script), str(out / "panel.npz"), str(out / f"{name}.npz")],
        check=False,
        env=env,
    )
    if done.returncode != 0:
        raise RuntimeError(f"{name} exited {done.returncode}")


if __name__ == "__main__":
    main()

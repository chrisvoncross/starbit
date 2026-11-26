"""The first step of the close, from the published 512-step head."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIRROR = Path(__file__).resolve().parents[1] / "mirrors" / "Kumo-TS" / "Kumo-Forecast"
WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "published" / "forecast"


def steps(closes: np.ndarray, ticks: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    import types

    stub = types.ModuleType("datasetsforecast.long_horizon")
    stub.LongHorizon = type("LongHorizon", (), {})
    package = types.ModuleType("datasetsforecast")
    package.long_horizon = stub
    sys.modules["datasetsforecast"] = package
    sys.modules["datasetsforecast.long_horizon"] = stub
    sys.path.insert(0, str(MIRROR))
    from sdk.forecasting import ForecastingConfig, perform_forecasting

    config = ForecastingConfig(
        timestamp_column="timestamp",
        target_column="close",
        standardizer_pkl=str(WEIGHTS / "standardizer.pkl"),
        ckpt=str(WEIGHTS / "run8_best_model_cr.pt"),
        seq_len=512,
        forecast_horizon=1,
        model_horizon=72,
        local_files_only=True,
        use_cross_channel=True,
    )
    out = np.empty(closes.shape[0], dtype=np.float64)
    for index in range(closes.shape[0]):
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=512, freq="15s"),
                "close": np.asarray(closes[index], dtype=np.float64),
            }
        )
        pred = perform_forecasting(frame, config=config)
        column = "close_forecast" if "close_forecast" in pred.columns else pred.columns[-1]
        price = float(pred[column].iloc[-1]) - float(closes[index, -1])
        out[index] = price * 1e12 / float(ticks[index])
        print(
            f"forecast {index + 1}/{closes.shape[0]} symbol {int(symbols[index])} step_ticks {out[index]:.6g}",
            flush=True,
        )
    return out

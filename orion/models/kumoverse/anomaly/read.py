"""Reconstruction error of the last close. The model is loaded once.

Each symbol is preprocessed on its own by the SDK's InferenceData, as one
window of 100. The windows of all symbols are stacked and run in batches of
INFERENCE_BATCH_SIZE through get_dataloader_from_windows, the path the SDK's
multi-GPU inference takes. evaluate treats every window alone. Each window
gets the same seed, so its error does not depend on its batch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIRROR = Path(__file__).resolve().parents[1] / "mirrors" / "Kumo-TS" / "Kumo-Anomaly"
WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "published" / "anomaly"
NSAMPLE = 15
DPM_STEPS = 20
SEED = 42


def errors(closes: np.ndarray, symbols: np.ndarray, partial: Path) -> np.ndarray:
    """Last-step MAE per symbol. Writes the partial file after every batch."""

    model, window, batch, run = _load()
    count = closes.shape[0]
    out = np.full(count, np.nan, dtype=np.float64)
    start = 0
    if partial.exists():
        saved = np.load(partial)
        if saved["mae"].shape[0] == count:
            out[:] = saved["mae"]
            start = int(saved["done"])
            print(f"anomaly resume {start}/{count}", flush=True)
    for begin in range(start, count, batch):
        end = min(begin + batch, count)
        windows, mask = zip(*(window(closes[index]) for index in range(begin, end)))
        out[begin:end] = run(np.stack(windows), mask[0])
        np.savez(partial, mae=out, done=np.int32(end))
        print(
            f"anomaly {end}/{count} symbols {int(symbols[begin])}..{int(symbols[end - 1])} "
            f"mae median {np.nanmedian(out[begin:end]):.6g}",
            flush=True,
        )
    return out


def _load():
    sys.path.insert(0, str(MIRROR))
    import torch
    from models.main_model import TSDiffuser_Generic
    from sdk.inference_ad import (
        DEFAULT_FEATURE_EMBEDDING_MODE,
        DEVICE,
        INFERENCE_BATCH_SIZE,
        InferenceData,
        _get_checkpoint_preprocessing,
        _get_finetune_window_settings,
        _resolve_model_paths,
        evaluate_ad_tesseract2,
        get_dataloader_from_windows,
        load_config,
        set_seed,
    )

    set_seed(SEED)
    print("anomaly load", flush=True)
    resolved_model, resolved_config = _resolve_model_paths(
        str(WEIGHTS / "final_model.pth"),
        str(WEIGHTS / "curriculum_medium.yaml"),
    )
    checkpoint = torch.load(resolved_model, map_location="cpu", weights_only=False)
    if _get_checkpoint_preprocessing(checkpoint) is not None:
        raise RuntimeError("checkpoint carries fitted preprocessing, the stacked path does not replay it")
    config = checkpoint.get("config", None) or load_config(resolved_config)
    target_dim = config["model"].get("target_dim", 40)
    scale_factor = config.get("dataset", {}).get("scale_factor", 1.0)
    window_length, split = _get_finetune_window_settings({}, checkpoint, config)

    def window(closes: np.ndarray):
        frame = pd.DataFrame({"close": np.asarray(closes, dtype=np.float64)})
        if len(frame) != window_length:
            raise ValueError(f"expected {window_length} closes, got {len(frame)}")
        data = InferenceData(
            frame,
            target_dim,
            window_length=window_length,
            split=split,
            scale_factor=scale_factor,
        )
        return data.data[:window_length].numpy(), data.valid_feature_mask

    probe = InferenceData(
        pd.DataFrame({"close": np.zeros(window_length)}),
        target_dim,
        window_length=window_length,
        split=split,
        scale_factor=scale_factor,
    )
    model = TSDiffuser_Generic(
        config,
        device=DEVICE,
        target_dim=target_dim,
        ratio=0.7,
        feature_embedding_mode=DEFAULT_FEATURE_EMBEDDING_MODE,
        num_active_features=int(probe.valid_feature_mask.sum()),
    )
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model = model.to(DEVICE)
    model.eval()
    print(
        f"anomaly loaded window {window_length} split {split} target_dim {target_dim} "
        f"batch {INFERENCE_BATCH_SIZE} nsample {NSAMPLE} dpm_steps {DPM_STEPS}",
        flush=True,
    )

    def run(windows: np.ndarray, mask: np.ndarray) -> np.ndarray:
        loader1, loader2 = get_dataloader_from_windows(windows, batch_size=INFERENCE_BATCH_SIZE, split=split)
        result = evaluate_ad_tesseract2(
            model,
            loader1,
            loader2,
            nsample=NSAMPLE,
            dpm_steps=DPM_STEPS,
            window_seeds=[SEED] * windows.shape[0],
            valid_feature_mask=mask,
        )
        residual = np.asarray(result["residual"], dtype=np.float64)
        return residual.reshape(windows.shape[0], window_length)[:, -1]

    return model, window, INFERENCE_BATCH_SIZE, run

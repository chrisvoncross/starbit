"""Two in-context passes on the published regressor. The readout is q500."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
Q500 = 499


def seed_cache() -> None:
    """Point the Hub cache at the published copies and stay offline."""

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_CACHE"] = "/var/hf-cache/hub"
    pairs = (
        ("nvidia/Kumo-Tabular", "3c3e10bbdb590ace29e7026847f92db3c603096d", "v1.0.1", ROOT / "weights" / "published" / "tabular"),
        ("nvidia/Kumo-Relational", "2bd603d3d8f25f67a7aaa8579908595e20567e22", "v1.0.1", ROOT / "weights" / "published" / "relational"),
    )
    for repo, commit, revision, source in pairs:
        folder = Path("/var/hf-cache/hub") / f"models--{repo.replace('/', '--')}"
        snapshot = folder / "snapshots" / commit
        snapshot.mkdir(parents=True, exist_ok=True)
        origin = source.resolve()
        for path in origin.rglob("*"):
            if not path.is_file() or ".cache" in path.parts:
                continue
            dest = snapshot / path.relative_to(origin)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.symlink_to(path)
        refs = folder / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / revision).write_text(commit)


def quantiles(
    context_x: np.ndarray,
    context_y: np.ndarray,
    query_x: np.ndarray,
    name: str = "tabular",
    levels: tuple[int, ...] | None = None,
) -> np.ndarray:
    """q500 for each query row. One target. Context rows stay in time order.

    With levels, one column per quantile index, 0 to 998.
    """

    import sdm
    from sdm.models import KumoTabular

    seed_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = KumoTabular(task="regression", size="large", device=device)
    model.eval()
    names = [f"c{i}" for i in range(context_x.shape[-1])]
    picks = list(levels) if levels else [Q500]
    out = np.empty((query_x.shape[0], len(picks)), dtype=np.float64)
    for index in range(query_x.shape[0]):
        y = np.asarray(context_y[index], dtype=np.float64)
        keep = np.isfinite(y)
        x = np.asarray(context_x[index][keep], dtype=np.float32)
        x[~np.isfinite(x)] = np.nan
        query = np.asarray(query_x[index], dtype=np.float32)
        query[~np.isfinite(query)] = np.nan
        columns = {name: x[:, col] for col, name in enumerate(names)}
        columns["y"] = y[keep]
        stypes = {name: "numerical" for name in columns}
        table = sdm.TableTensor.from_columns(columns, stypes=stypes, device=device)
        query_table = sdm.TableTensor.from_columns(
            {name: query[col : col + 1] for col, name in enumerate(names)},
            stypes={name: "numerical" for name in names},
            device=device,
        )
        pred = model(
            x_context=table.drop_columns("y"),
            y_context=table[:, "y"],
            x_query=query_table,
            num_estimators=1,
        )
        out[index] = pred.numerical[0, picks].detach().float().cpu().numpy()
        shown = picks.index(Q500) if Q500 in picks else 0
        print(f"{name} {index + 1}/{query_x.shape[0]} q{picks[shown] + 1:03d} {out[index, shown]:.6g}", flush=True)
    return out if levels else out[:, 0]

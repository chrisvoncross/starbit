"""Die eine Stelle für Cosmo-Zahlen und die Farmquelle. Jedes Modul liest hier. Eine zweite Zahl derselben Sache entsteht nicht."""

from __future__ import annotations

import os
from pathlib import Path

# Aufgabe und Richter. LEAD_MS ist die späteste Frist vor dem Extrem, nicht der Nennstempel.
# Der lebende Stempel ist recv_ms. Der Halt endet auf dieser Uhr, auch wenn der Mid steht.
LEAD_MS = 200
SLOTS = 2
DEPTH = 4
TRAIL = 64
# TimeClaw: at least two distinct readable readings, even when the net is silent.
# CANDIDATES is that floor. Search keeps mutations and combinations of the open seeds.
# DEPTH is the one sentence depth for grammar, net and search.
# TimeEvo: paired gate, net repair at least three.
# VolSDEFactor pool capacity 20. Starts, unmeasured on this farm.
CANDIDATES = 2
SEEK_TURNS = 3
POOL = 20

# Band und Look. Das Band hält KEEP_MS. Look und Skala lesen LOOKBACK_MS.
# Anhängen schreibt Hear fort: Spalten, Fenstersummen, gehörter Pfad. Die Historie wird dabei nicht neu gelesen.
LOOKBACK_MS = 300_000
REL = 1e-5
KAPPA = 10.0
BOOKS = ("depth", "depth_top", "depth_step")

# Farm. Katalog und Chunks liest stream.py über orion/ingress/helios.
# Die Quelle steht hier. Die Werte kommen aus der Umgebung nach load_env().
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
ENV_ENDPOINT = "R2_ENDPOINT"
ENV_ACCESS_KEY = "R2_ACCESS_KEY_ID"
ENV_SECRET_KEY = "R2_SECRET_ACCESS_KEY"
FARM_BUCKET = "hekios"
WAREHOUSE = f"s3://{FARM_BUCKET}/warehouse"
# STITCH_MS hält den kurzen Chunk-Überlapp. MEASURED_MS ist die größte gemessene Rückwärtszeit.
STITCH_MS = 60_000
KEEP_MS = LOOKBACK_MS + STITCH_MS
MEASURED_MS = {
    "depth": 5_974,
    "deal": 0,
    "ticker": 0,
    "fair_price": 0,
    "index_price": 0,
    "funding": 0,
    "contract": 0,
    "kline": 0,
    "depth_top": 0,
    "depth_step": 0,
}
FARM_START = 1797686221731
FARM_END = 1797925163457
HOUR_MS = 3_600_000
PROOF_MS = 600_000
PROOF_SYMBOL = 187
CHAMPIONS = (
    187, 805, 925, 992, 1133, 141, 307, 806, 980,
    247, 1151, 11, 1138, 183, 216, 458, 1057, 1156, 32, 233, 52, 1056, 38, 906, 179, 650,
)

# Netz. Grober Start etwa 1_000_000 Parameter, ungemessen.
# SEQ_LEN ist die längste Sichtfolge, die das Netz in einem Zug liest.
PARAMS = 1_000_000
WIDTH = 128
LAYERS = 5
HEADS = 8
SEQ_LEN = 2048
EVENT = 5
# Slow lookback context: open heading, last confirmed side, heard turn, heard origin, mid drift.
CONTEXT = 5
# Carried memory. STATE is the width. MEMORY_STEPS is the write count of one stamp.
STATE = WIDTH
MEMORY_STEPS = 1
LR = 5e-5
WEIGHT_DECAY = 0.01
CLIP = 1.0
HUBER_DELTA = 1.0
DEVICE = "cuda"
AMP = True
AMP_DTYPE = "bfloat16"

# Training. Offline Multi-Epoch. Ein GPU-Schritt nimmt höchstens BATCH volle Sichten.
EPOCHS = 10
BATCH = 32
STREAM_EVERY = 32
PATIENCE = 2
VAL_MS = HOUR_MS

# Checkpoint. Voller Trainingsstand. latest zeigt auf den letzten fertigen Schritt.
KEEP_LAST = 3
SAVE_EVERY = 8

# Ein Prozess. Torch rechnet auf der GPU. Arrow und der Farm-Pool lesen die Champions.
TORCH_THREADS = 1
TORCH_INTEROP = 1
FARM_WORKERS = len(CHAMPIONS)
ARROW_CPU = FARM_WORKERS
ARROW_IO = 8

_BOUND = False


def bind() -> None:
    """Bind every native pool to this one process. Call before Farm and Torch work."""
    global _BOUND
    if _BOUND:
        return
    os.environ["OMP_NUM_THREADS"] = str(TORCH_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(TORCH_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(TORCH_THREADS)
    os.environ["NUMEXPR_NUM_THREADS"] = str(TORCH_THREADS)
    import pyarrow as pa
    import torch

    torch.set_num_threads(TORCH_THREADS)
    try:
        torch.set_num_interop_threads(TORCH_INTEROP)
    except RuntimeError:
        pass
    pa.set_cpu_count(ARROW_CPU)
    pa.set_io_thread_count(ARROW_IO)
    _BOUND = True


def load_env(path: Path = ENV_FILE) -> None:
    """Fill missing environment names from the env file. Existing values stay."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        row = line.strip()
        if not row or row.startswith("#") or "=" not in row:
            continue
        key, value = row.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def farm_ready() -> str:
    """Load the farm env and return the one warehouse. Helios reads the same names."""
    bind()
    load_env()
    missing = [name for name in (ENV_ENDPOINT, ENV_ACCESS_KEY, ENV_SECRET_KEY) if not os.environ.get(name)]
    if missing:
        raise ValueError("farm env is missing " + ", ".join(missing))
    return WAREHOUSE

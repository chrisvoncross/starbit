"""Our Anomaly adapter. Its environment is not the Forecast environment."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "weights" / "published" / "anomaly"
TRAINED = ROOT / "weights" / "trained" / "anomaly"
MIRROR = ROOT / "mirrors" / "Kumo-TS" / "Kumo-Anomaly"

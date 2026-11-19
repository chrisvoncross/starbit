"""Our Forecast adapter. Its environment is not the Anomaly environment."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "weights" / "published" / "forecast"
TRAINED = ROOT / "weights" / "trained" / "forecast"
MIRROR = ROOT / "mirrors" / "Kumo-TS" / "Kumo-Forecast"

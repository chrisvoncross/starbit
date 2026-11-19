"""Our Tabular adapter. The NVIDIA tree stays untouched."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "weights" / "published" / "tabular"
TRAINED = ROOT / "weights" / "trained" / "tabular"
MIRROR = ROOT / "mirrors" / "structured-data-models"

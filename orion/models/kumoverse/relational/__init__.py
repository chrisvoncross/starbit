"""Our Relational adapter. Same mirror as Tabular, different weights."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = ROOT / "weights" / "published" / "relational"
TRAINED = ROOT / "weights" / "trained" / "relational"
MIRROR = ROOT / "mirrors" / "structured-data-models"

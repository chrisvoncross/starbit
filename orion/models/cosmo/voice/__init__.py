"""Der Kreativkopf. Er liest nur einen Wunsch und schreibt einen Kandidaten."""

from orion.models.cosmo.voice.ask import propose
from orion.models.cosmo.voice.read import text

__all__ = ["propose", "text"]

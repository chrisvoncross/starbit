"""Ein Block. Neun Felder, kein Tensor. Ein leeres Feld trägt keine Null."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpanNote:
    lage: tuple[tuple[str, float], ...]
    score: float | None
    residual: float | None


@dataclass(frozen=True)
class Block:
    lage: tuple[tuple[str, float], ...]
    origin: str
    island: int | None
    parents: tuple[str, ...]
    sentence: tuple[str, ...]
    spans: tuple[SpanNote, ...]
    verdict: str | None
    ask: bool
    killed: str | None
    legal: float | None
    killed_logit: float | None
    gap: float | None

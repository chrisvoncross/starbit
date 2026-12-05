"""Der Wunsch. Nur ein Block mit ``ask``, dazu die toten Blöcke."""

from __future__ import annotations

from orion.models.cosmo.trace.block import Block


def text(block: Block, trail: list[Block]) -> str:
    if not block.ask:
        raise ValueError("the model is called on an ask")
    dead = [item for item in trail if item.verdict == "dead"]
    lines = [
        "sentence <sentence>",
        "or",
        "body <name>",
        "def body(series):",
        "    return a number or None",
        f"discarded {' '.join(block.sentence)}",
        f"residual {block.spans[-1].residual if block.spans else None}",
        f"killed {block.killed}",
        f"legal {block.legal}",
        f"killed_logit {block.killed_logit}",
        f"gap {block.gap}",
        "dead",
    ]
    for item in dead:
        residual = item.spans[-1].residual if item.spans else None
        lines.append(f"{' '.join(item.sentence)} {residual}")
    return "\n".join(lines)

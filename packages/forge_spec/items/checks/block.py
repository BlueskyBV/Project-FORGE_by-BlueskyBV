"""What the spec checks read of a block: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Item
from forge_spec.items.checks._common import box_rounding_limit, box_rounds_whole
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.placement import Layout


class Block(SpecCheckKind):
    key = "block"

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        return box_rounding_limit(target, which)


    def rounds_whole(self, target: Item, which: str, bevel: bool, layout: Layout) -> bool:
        return box_rounds_whole(which, bevel)


ENTRY = Block()

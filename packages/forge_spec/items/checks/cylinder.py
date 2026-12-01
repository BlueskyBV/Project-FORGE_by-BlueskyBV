"""What the spec checks read of a cylinder: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Item
from forge_spec.items.checks._common import (
    rod_rounding_limit,
    rod_rounds_whole,
    size_of,
)
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.placement import Layout


class Cylinder(SpecCheckKind):
    key = "cylinder"

    threadable = True

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        return rod_rounding_limit(target, which)


    def rounds_whole(self, target: Item, which: str, bevel: bool, layout: Layout) -> bool:
        diameter = size_of(target, "diameter")
        return rod_rounds_whole(None if diameter is None else diameter / 2,
                                size_of(target, "length") or size_of(target, "height"), which)  # fmt: skip


    def joint_whole(self, target: Item, bevel: bool) -> bool:
        """Not where its straight round side would go whole (OpenCascade makes no rounding there)."""
        return False


ENTRY = Cylinder()

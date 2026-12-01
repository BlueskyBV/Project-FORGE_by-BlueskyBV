"""What the spec checks read of a cone: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Item
from forge_spec.items.checks._common import rod_rounds_whole, size_of
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.placement import Layout


class Cone(SpecCheckKind):
    key = "cone"

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        def s(name: str) -> float | None:
            return size_of(target, name)

        base, top, length = s("base_diameter"), s("top_diameter"), s("length")
        if base is None or top is None or length is None:
            return None
        return {"top": min(top / 2, length), "bottom": min(base / 2, length),
                "both": min(top / 2, base / 2, length / 2)}.get(which)  # fmt: skip

    def rounds_whole(self, target: Item, which: str, bevel: bool, layout: Layout) -> bool:
        base, top = size_of(target, "base_diameter"), size_of(target, "top_diameter")
        if base is None or top is None:
            return False
        radius = {"top": top / 2, "bottom": base / 2, "both": min(top, base) / 2}.get(which)
        return rod_rounds_whole(radius, size_of(target, "length"), which)

    def creased_foot(self, item: Item) -> float | None:
        base, top = size_of(item, "base_diameter"), size_of(item, "top_diameter")
        if base is None or top is None or abs(base - top) <= 1e-9:
            return None
        return base / 2


ENTRY = Cone()

"""What the spec checks read of a cone: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Item
from forge_spec.items.checks._common import rod_rounds_whole, size_of
from forge_spec.items.checks._outlines import cone_section, turned_limit, turned_runs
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
        return max(base, top, length) if which in ("top", "bottom", "both") else None

    def bevel_limit(self, target: Item, which: str, bevel: bool, layout: Layout) -> float | None:
        """As its half outline's rims leave some of its ends and its side: its side leaning, a round touches its end and
        its side further back at a sharp rim than its radius, and nearer at a blunt one."""
        return turned_limit(cone_section(target), which, bevel)

    def runs_along(self, target: Item, which: str, size: float, bevel: bool) -> list[tuple[object, str, float, float]]:
        return turned_runs(cone_section(target), which, size, bevel)

    def rounds_whole(self, target: Item, which: str, bevel: bool, layout: Layout) -> bool:
        base, top = size_of(target, "base_diameter"), size_of(target, "top_diameter")
        if base is None or top is None or (not bevel and base != top):  # as big as fits, its round isn't its end's radius
            return False
        radius = {"top": top / 2, "bottom": base / 2, "both": min(top, base) / 2}.get(which)
        return rod_rounds_whole(radius, size_of(target, "length"), which)

    def creased_foot(self, item: Item) -> float | None:
        base, top = size_of(item, "base_diameter"), size_of(item, "top_diameter")
        if base is None or top is None or abs(base - top) <= 1e-9:
            return None
        return base / 2


ENTRY = Cone()

"""What the spec checks read of a tab: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Choice, Item
from forge_spec.items.checks._common import box_rounds_whole, size_of
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.placement import Layout


class Tab(SpecCheckKind):
    key = "tab"

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        def s(name: str) -> float | None:
            return size_of(target, name)

        width, thickness, length = s("width"), s("thickness"), s("length")
        if width is None or thickness is None or length is None:
            return None
        return {
            "vertical": min(width, thickness) / 2,
            "top": min(thickness / 2, width / 2, length),
        }.get(which)


    def rounds_whole(self, target: Item, which: str, bevel: bool, layout: Layout) -> bool:
        return box_rounds_whole(which, bevel)


    def edges_missing(self, target: Item, which: str, layout: Layout) -> tuple[str, str] | None:
        end = target.get("end")
        if isinstance(end, Choice) and end.value == "round" and which in ("vertical", "top"):
            # Its vertical edges run on smoothly into its top's half-circles (tab.md, "Edges"): a rounding of either
            # runs on round the rest, which the spec doesn't ask (forge_plan's _round_tab_edges).
            return "unable", (f"{target.id} is round-ended: its vertical edges run on smoothly into the half-circles "
                              "round its top, and Forge doesn't round some of them without the rest yet")  # fmt: skip
        return super().edges_missing(target, which, layout)

    def straight_side(self, item: Item) -> float | None:
        """Round-ended, up to where its half-circle starts: a fuzz's tab half as long as it is wide, its joint
        bevelled where its side was already turning over (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth
        part)."""
        end, width, length = item.get("end"), size_of(item, "width"), size_of(item, "length")
        if not isinstance(end, Choice) or end.value != "round" or width is None or length is None:
            return None
        return max(length - width / 2, 0.0)

    def joint_whole(self, target: Item, bevel: bool) -> bool:
        """Rounded, not bevelled (a bevel taking all of its side is made unlike its definition)."""
        return not bevel


ENTRY = Tab()

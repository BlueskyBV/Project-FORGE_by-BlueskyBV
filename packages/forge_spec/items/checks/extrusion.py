"""What the spec checks read of an extrusion: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from forge_spec.draft import Item, Profile
from forge_spec.items.checks._common import size_of
from forge_spec.items.checks._outlines import extrusion_limit, outline_of
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.outline import Shape, corners
from forge_spec.placement import Layout


class Extrusion(SpecCheckKind):
    key = "extrusion"

    def edges_missing(
        self, target: Item, which: str, layout: Layout
    ) -> tuple[str, str] | None:
        profile = target.get("profile")
        shape = Shape.of_profile(profile) if isinstance(profile, Profile) else None
        if shape is not None and which == "vertical" and not corners(shape):
            return "fault", (f"{target.id}'s outline runs on smoothly all round, with no corners: "
                             "it has no edges along its length to round")  # fmt: skip
        return super().edges_missing(target, which, layout)

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        """Not settled the same for a rounding and a bevel: no more than its length or its outline's breadth at the
        most (:meth:`bevel_limit` says)."""
        shape, length = outline_of(target), size_of(target, "length")
        if shape is None or length is None:
            return None
        (lo1, lo2), (hi1, hi2) = shape.box()
        return max(length, hi1 - lo1, hi2 - lo2)

    def bevel_limit(self, target: Item, which: str, bevel: bool, layout: Layout) -> float | None:
        return extrusion_limit(target, which, bevel, layout)


ENTRY = Extrusion()

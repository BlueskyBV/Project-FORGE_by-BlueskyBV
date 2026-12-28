"""What the spec checks read of a hole: its entry in the ``checks`` registry (its branches moved from ``checks.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math

from forge_numeric import scalar as fs

from forge_spec.draft import Counterbore, Countersink, Item, PartSpec
from forge_spec.items.checks._common import Collect, cut_rounding_limit
from forge_spec.items.checks.protocol import SpecCheckKind
from forge_spec.placement import Layout, mm
from forge_spec.problems import pointer


#: The least a counterbore or a countersink is wider than its hole, all round (mm): the cone of one 0.005 mm wider was
#: 0.003 mm deep, and its angle asked a mesh of two million triangles (a fuzz's).
LEAST_STEP = 0.01


class Hole(SpecCheckKind):
    key = "hole"

    def physical(
        self, spec: PartSpec, item: Item, at: str, layout: Layout, c: Collect
    ) -> None:
        d = layout.diameters.get(item.id)
        for extra in ("counterbore", "countersink"):
            recess = item.get(extra)
            if (
                isinstance(recess, (Counterbore, Countersink))
                and d is not None
                and mm(recess.diameter) <= d
            ):
                c.problem("question", at + pointer(extra),
                          f"a {extra} {mm(recess.diameter):g} mm across is no wider than its {d:g} mm hole",
                          recess.diameter, item.get("diameter"))  # fmt: skip
            elif isinstance(recess, (Counterbore, Countersink)) and d is not None \
                    and mm(recess.diameter) - d < 2 * LEAST_STEP - 1e-9:  # fmt: skip
                c.problem("question", at + pointer(extra),
                          f"a {extra} {mm(recess.diameter):g} mm across is {(mm(recess.diameter) - d) / 2:.3g} mm wider "
                          f"than its {d:g} mm hole all round, too little to make or to measure (at least "
                          f"{LEAST_STEP:g} mm): should it be wider, or the hole plain?",
                          recess.diameter, item.get("diameter"))  # fmt: skip

    def rounding_limit(self, target: Item, which: str, layout: Layout) -> float | None:
        """Its depth, as a cut's (:func:`cut_rounding_limit`); its rim's (its ``top`` edges) with a counterbore, the
        counterbore's: its wall is no higher (a fuzz's hole counterbored 0.67 mm deep in a rod's end, its rim rounded
        0.73 mm: OpenCascade made no fillet; V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-third part)."""
        return cut_rounding_limit(target, layout, rim=which == "top")

    def edges_missing(self, target: Item, which: str, layout: Layout) -> tuple[str, str] | None:
        if target.get("tilt") is not None:
            return "unable", (f"{target.id} leans, so its rim is an ellipse whose angle to the face changes all round it: "
                              "Forge doesn't round or bevel it yet")  # fmt: skip
        return super().edges_missing(target, which, layout)

    def bevel_limit(self, target: Item, which: str, bevel: bool, layout: Layout) -> float | None:
        """Its rim with a countersink: a bevel no wider than the countersink's cone's slant, from its mouth to the
        hole's bore, and a rounding whose round is set back no further along it, ``r tan(b / 2)`` for a cone ``b`` off
        the face (a bevel of 1.3 mm of a slant of 1.21: OpenCascade made none)."""
        sink = target.get("countersink")
        d = layout.diameters.get(target.id)
        if which != "top" or not isinstance(sink, Countersink) or d is None:
            return None
        wide, angle = mm(sink.diameter), sink.angle.made_in("deg")
        off = math.radians(90.0 - angle / 2)  # the cone's side off the face
        slant = (wide - d) / 2 / fs.cos(off)
        return slant if bevel else slant / fs.tan(off / 2)


ENTRY = Hole()

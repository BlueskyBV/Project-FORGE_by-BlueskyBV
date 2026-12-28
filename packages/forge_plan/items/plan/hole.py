"""What the planner writes for a hole: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
hole's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs
from forge_spec.draft import Counterbore, Countersink, Item
from forge_spec.geometry import BallFace, ConeFace, Face, FlatFace, SideFace, disc
from forge_spec.placement import Instance, cut_depth

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import _mm
from forge_plan.items.plan._families import CutPlan
from forge_plan.items.plan._tools import (
    _bounds_of_cylinder,
    _cut_depth,
    _id,
    _start,
    _through,
)
from forge_plan.write import Box, Chain, Ref, add, box_round, neg

if TYPE_CHECKING:
    from forge_spec.geometry import Part
    from forge_spec.placement import Instance

    from forge_plan.tools import Context
    from forge_plan.write import Chain

Vec = tuple[float, float, float]


def _widest(ctx: Context, item: Item) -> tuple[float, float]:
    """A hole's radius, and its widest radius (its counterbore's or countersink's, if wider)."""
    diameter = ctx.layout.diameters.get(item.id)
    if diameter is None:
        raise PlanError("its diameter wasn't resolved", item=item.id)
    radius = widest = diameter / 2
    counterbore, countersink = item.get("counterbore"), item.get("countersink")
    if isinstance(counterbore, Counterbore):
        widest = max(widest, counterbore.diameter.made_in("mm") / 2)
    if isinstance(countersink, Countersink):
        widest = max(widest, countersink.diameter.made_in("mm") / 2)
    return radius, widest


def _hole(chain: Chain, ctx: Context, item: Item, copy: Instance, face: Face,
          mouth: float, far: float) -> list[str]:  # fmt: skip
    k, w = copy.index, copy.origin
    d = neg(copy.normal)
    diameter = ctx.layout.diameters.get(item.id)
    if diameter is None:
        raise PlanError("its diameter wasn't resolved", item=item.id)
    radius = diameter / 2
    start = _start(face)
    if isinstance(face, (SideFace, BallFace, ConeFace)):
        found = cut_depth(item, copy, ctx.layout)  # through the next face, as the preview found it (2b's third step)
        if found is None and copy.depth is not None:  # right through a dome, as the solver found it (revision 28)
            found = copy.depth
        depth = (
            found if found is not None
            else face.most_material_under((disc(radius),)) if _through(item) else _mm(item, "depth")
        )  # fmt: skip
    else:
        depth = _cut_depth(item, face, (disc(radius),), copy)
    pieces: list[str] = []
    begin = start - mouth
    bore = chain.cylinder(_id(item.id, k, "bore"), add(w, d, begin), d, diameter, depth + far - begin,
                          item=item.id)  # fmt: skip
    pieces.append(bore)
    chain.name(item.id, k, "wall", Ref(bore, "lateral"))
    chain.name(item.id, k, "floor", Ref(bore, "top"))
    lo, hi = _bounds_of_cylinder(add(w, d, start), d, radius, depth - start)
    counterbore, countersink = item.get("counterbore"), item.get("countersink")
    if isinstance(counterbore, Counterbore):
        wide = counterbore.diameter.made_in("mm")
        deep = counterbore.depth.made_in("mm")
        step = chain.cylinder(_id(item.id, k, "counterbore"), add(w, d, begin), d, wide, deep - begin,
                              item=item.id)  # fmt: skip
        pieces.append(step)
        chain.name(item.id, k, "counterbore_wall", Ref(step, "lateral"))
        chain.name(item.id, k, "counterbore_floor", Ref(step, "top"))
        lo, hi = box_round(
            [lo, hi, *_bounds_of_cylinder(add(w, d, start), d, wide / 2, deep - start)]
        )
    if isinstance(countersink, Countersink):
        wide = countersink.diameter.made_in("mm")
        angle = countersink.angle.made_in("deg")
        deep = (wide - diameter) / 2 / fs.tan(math.radians(angle) / 2)
        cone = chain.cone(
            _id(item.id, k, "countersink"), w, d, wide, diameter, deep, item=item.id
        )
        pieces.append(cone)
        chain.name(item.id, k, "countersink", Ref(cone, "lateral"))
        lo, hi = box_round([lo, hi, *_bounds_of_cylinder(w, d, wide / 2, deep)])
        if (
            start < 0.0
        ):  # inside a bore: no lip of the wall left in front of it (hole.md)
            front = chain.cylinder(_id(item.id, k, "countersink_front"), add(w, d, start), d, wide,
                                   -start, item=item.id)  # fmt: skip
            pieces.append(front)
        elif mouth:  # carried: the countersink's mouth runs on into the air as wide
            air = chain.cylinder(_id(item.id, k, "countersink_air"), add(w, d, -mouth), d, wide, mouth,
                                 item=item.id)  # fmt: skip
            pieces.append(air)
    chain.cut_box(Box(lo, hi, item.id, k))
    return pieces


class Hole(CutPlan):
    key = "hole"

    goes_round_side = True

    def cut_tool(self, chain: Chain, ctx: Context, item: Item, copy: Instance, face: Face,
                 mouth: float, far: float) -> list[str]:  # fmt: skip
        return _hole(chain, ctx, item, copy, face, mouth, far)

    def round_mouth(self, ctx: Context, item: Item, copy: Instance) -> tuple[float, tuple[float, float], float] | None:
        radius, widest = _widest(ctx, item)
        counterbore, countersink = item.get("counterbore"), item.get("countersink")
        if isinstance(countersink, Countersink):
            s, c = fs.sincos(math.radians(countersink.angle.made_in("deg")) / 2)
            return widest, (-s, -c), (widest - radius) / s
        if isinstance(counterbore, Counterbore):
            return widest, (0.0, -1.0), counterbore.depth.made_in("mm")
        depth = cut_depth(item, copy, ctx.layout)
        return radius, (0.0, -1.0), depth if depth is not None else math.inf

    def into_round_side(self, ctx: Context, item: Item) -> bool:
        for copy in ctx.layout.instances.get(item.id, []):
            face = ctx.face(copy)
            if (isinstance(face, SideFace) and face.outward) or isinstance(face, (BallFace, ConeFace)):
                return True
        return False

    def turned_by(self, ctx: Context, item: Item) -> tuple[float, float]:
        """An eighth of a turn from a round side, a bore or a cone's side (5.7): its definition's bore touches the side
        along the line through its point straight along it, and its end circles' vertex, which OpenCascade puts round
        the side from a frame axis, lands on that line a quarter turn on (generated part 0: of 60 holes across rods
        and 60 out of bores, OpenCascade's subtract warned of 4 and 2 turned a quarter, of none turned an eighth), and
        from a ball's surface (a round pocket there, made upright and moved, its seam as OpenCascade puts it, held a
        quarter turn on 1.05e-4 mm loosely: revision 28, step 4's forty-fourth part); a quarter turn elsewhere
        (generated part 2231's, from a post's far face, builds so alone)."""
        if any(isinstance(ctx.face(copy), (SideFace, ConeFace, BallFace)) for copy in ctx.layout.instances.get(item.id, [])):
            half = math.sqrt(0.5)
            return half, half
        return 0.0, 1.0

    def widest(self, ctx: Context, item: Item) -> tuple[float, float]:
        return _widest(ctx, item)

    def air_outline(
        self, ctx: Context, item: Item, face: FlatFace
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[Part, ...]]:
        radius, widest = _widest(ctx, item)
        return (widest, widest), (radius, radius), (disc(radius),)

    def pieces(self, cut: Item) -> int:
        return 1


ENTRY = Hole()

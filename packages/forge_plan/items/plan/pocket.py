"""What the planner writes for a pocket: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
pocket's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from forge_spec.draft import Item
from forge_spec.geometry import (
    BallFace,
    ConeFace,
    Face,
    FlatFace,
    Part,
    SideFace,
    disc,
    rounded_rect,
)
from forge_spec.items.solve import SOLVE
from forge_spec.outline import Shape
from forge_spec.placement import Instance, Layout, cut_depth
from forge_spec.schema import DIRECTIONS

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import _choice, _mm
from forge_plan.items.plan._families import CutPlan
from forge_plan.items.plan._tools import (
    _cut_depth,
    _extrude_into,
    _footprint_box,
    _id,
    _mm_or,
    _span_box,
    curved_cut,
    curved_plane,
    turned_on,
)
from forge_plan.write import (
    DATUMS,
    PLANE_AXES,
    Box,
    Chain,
    Ref,
    add,
    axis_of,
    length,
    neg,
    role_of,
    unit,
)

if TYPE_CHECKING:
    from forge_spec.geometry import Part
    from forge_spec.placement import Instance

    from forge_plan.tools import Context
    from forge_plan.write import Chain

Vec = tuple[float, float, float]


def _pocket(
    chain: Chain, item: Item, copy: Instance, face: FlatFace, mouth: float, far: float
) -> str:
    k, w = copy.index, copy.origin
    if _choice(item, "shape") == "circle":
        d = _mm(item, "diameter")
        parts: tuple[Part, ...] = (disc(d / 2),)
        depth = _cut_depth(item, face, parts, copy)
        if chain.turning is not None:  # as a hole is, a cylinder with its seam elsewhere (5.7)
            into = neg(unit(face.normal))
            tool = chain.cylinder(_id(item.id, k, "cut"), add(w, into, -mouth), into, d, mouth + depth + far, item=item.id)
            chain.name(item.id, k, "wall", Ref(tool, "lateral"))
            chain.name(item.id, k, "bottom", Ref(tool, "top"))
        else:
            tool, _, floor = _extrude_into(chain, item, k, face, w, depth, "profile_circle",
                                           {"diameter": length(d)}, mouth, far)  # fmt: skip
            chain.name(item.id, k, "wall", Ref(tool, "side"))
            chain.name(item.id, k, "bottom", Ref(tool, floor))
        chain.cut_box(Box(*_footprint_box(face, w, (d / 2, d / 2), depth), item.id, k))
        return tool
    long, wide = _mm(item, "length"), _mm(item, "width")
    r = _mm_or(item, "corner_radius", 0.0)
    parts = rounded_rect(long / 2, wide / 2, r)
    depth = _cut_depth(item, face, parts, copy)
    a1, a2 = face.axes
    box = Box(*_footprint_box(face, w, (long / 2, wide / 2), depth), item.id, k)
    chain.cut_box(box)
    if r <= 0.0:
        carried = _span_box(
            w, neg(unit(face.normal)), -mouth, depth + far, {a1: long / 2, a2: wide / 2}
        )
        tool = chain.box(_id(item.id, k, "cut"), *carried, item=item.id)
        inward = neg(unit(face.normal))
        floor = next(n for n in DIRECTIONS if unit(n) == inward)
        walls = [n for n in DIRECTIONS if n[1] in (a1, a2)]
        chain.name(item.id, k, "wall", *(Ref(tool, role_of(n)) for n in walls))
        chain.name(item.id, k, "bottom", Ref(tool, role_of(floor)))
        return tool
    short = min(long, wide) / 2
    if (
        r >= long / 2 - 1e-9 and r >= wide / 2 - 1e-9
    ):  # rounded all across both ways: a circle
        op, params = "profile_circle", {"diameter": length(long)}
    elif r >= short - 1e-9:  # rounded all across its width: a stadium along its length
        op, params = "profile_slot", {
            "length": length(max(long, wide)), "width": length(min(long, wide)),
            "rotation": {"magnitude": 0.0 if long >= wide else 90.0, "unit": "deg"}}  # fmt: skip
    else:
        op, params = "profile_rectangle", {"width": length(long), "height": length(wide),
                                           "corner_radius": length(r)}  # fmt: skip
    tool, _, floor = _extrude_into(
        chain, item, k, face, w, depth, op, params, mouth, far
    )
    chain.name(item.id, k, "wall", Ref(tool, "side"))
    chain.name(item.id, k, "bottom", Ref(tool, floor))
    return tool


def _round_pocket(chain: Chain, item: Item, copy: Instance, face: SideFace, mouth: float, far: float,
                  layout: Layout) -> str:  # fmt: skip
    """A pocket round a side (pocket.md, "Round a side"): its outline on the plane touching the side along the line
    through its point, its length round the side and its width along its axis, or a circle, or a hexagon's or its own
    outline (its first axis round the side), in square to that plane
    (:func:`~forge_plan.items.plan.slot.round_floored`)."""
    from forge_plan.items.plan.slot import keyway_frame, round_depth, round_floored

    own = SOLVE[item.kind].shape(item, layout, (face.reference[0], face.axis))
    if own is not None:  # a hexagon, or one of its own outline (revision 28, step 4)
        (l1, l2), (h1, h2) = own.box()
        reach = (max(-l1, h1), max(-l2, h2))
        return round_floored(chain, item, copy, face, round_depth(item, copy, face, reach[0]), "", {}, reach, mouth,
                             far, "bottom", own)  # fmt: skip
    halves = ENTRY.round_halves(item, face.axis)
    depth = round_depth(item, copy, face, halves[0])
    if _choice(item, "shape") == "circle":
        op, params = "profile_circle", {"diameter": length(2 * halves[0])}
    else:
        out, _, _ = keyway_frame(face, copy)
        along_first = PLANE_AXES[DATUMS[axis_of(out)][0]][0] == face.axis  # its width along the side's axis
        long, wide = 2 * halves[0], 2 * halves[1]
        size = (wide, long) if along_first else (long, wide)
        r = _mm_or(item, "corner_radius", 0.0)
        params = {"width": length(size[0]), "height": length(size[1])}
        if r >= min(halves) - 1e-9 and r > 0.0:  # rounded all across both ways, or across its narrower: as on a face
            if abs(halves[0] - halves[1]) <= 1e-9:
                op, params = "profile_circle", {"diameter": length(long)}
            else:
                op, params = "profile_slot", {"length": length(max(size)), "width": length(min(size)),
                                              "rotation": {"magnitude": 0.0 if size[0] >= size[1] else 90.0, "unit": "deg"}}  # fmt: skip
        elif r > 0.0:
            op, params = "profile_rectangle", {**params, "corner_radius": length(r)}
        else:
            op = "profile_rectangle"
    return round_floored(chain, item, copy, face, depth, op, params, halves, mouth, far, "bottom")


def _ball_pocket(chain: Chain, item: Item, copy: Instance, face: BallFace | ConeFace, mouth: float, far: float,
                 layout: Layout) -> str:  # fmt: skip
    """A pocket on a ball's or a dome's surface (pocket.md, "On a ball's surface"; revision 28, step 4's twenty-third
    part), as at the ball's pole: its outline on the plane touching the ball there, its length round the pole and its
    width along its meridian (the copy's axes; a hexagon's or its own outline's first axis round the pole), drawn on the
    standard plane there and cut in square to it as a turned outline is (:func:`curved_cut`), then moved with it. Right
    through, as deep as the solver found it, or across a free ball on its axis. On a cone's side so too (its
    twenty-fourth part), as at the frame axis at or below its angle, on the plane square to the radius there, its
    length round the cone and its width along its axis, then leaned with the slope and turned round it."""
    from forge_spec.outline import Shape

    if _choice(item, "shape") == "circle":
        # As a hole is: a cylinder, its seam turned off the plane of its meridian (Chain.cylinder). Drawn as a circle
        # on the plane, its seam there would run, moved, through where it comes out of a dome's flat face (generated
        # part 196: OpenCascade left a shell open).
        plane = curved_plane(copy, face)
        r = _mm(item, "diameter") / 2
        k, w, d = copy.index, copy.origin, neg(unit(plane.normal))
        depth = _cut_depth(item, plane, (disc(r),), copy)
        tool = chain.cylinder(_id(item.id, k, "cut"), add(w, d, -mouth), d, 2 * r, mouth + depth + far, item=item.id)
        chain.name(item.id, k, "wall", Ref(tool, "lateral"))
        chain.name(item.id, k, "bottom", Ref(tool, "top"))
        chain.cut_box(Box(*_footprint_box(plane, w, (r, r), depth), item.id, k))
        return tool
    assert copy.face_axes is not None
    own = SOLVE[item.kind].shape(item, layout, copy.face_axes)
    if own is None:
        h1, h2 = _mm(item, "length") / 2, _mm(item, "width") / 2
        r = min(_mm_or(item, "corner_radius", 0.0), h1, h2)
        own = Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r))
    return curved_cut(chain, item, copy, face, own, mouth, far, "bottom")


class Pocket(CutPlan):
    key = "pocket"

    floored = True

    def round_mouth(self, ctx: Context, item: Item, copy: Instance) -> tuple[float, tuple[float, float], float] | None:
        if _choice(item, "shape") != "circle":
            return None
        depth = cut_depth(item, copy, ctx.layout)
        return _mm(item, "diameter") / 2, (0.0, -1.0), depth if depth is not None else math.inf
    def sharp_mouth(self, ctx: Context, item: Item, copy: Instance) -> tuple[Shape, float] | None:
        face = ctx.face(copy)
        if not isinstance(face, FlatFace) or _choice(item, "shape") == "circle" or _mm_or(item, "corner_radius", 0.0) > 0.0:
            return None
        depth = cut_depth(item, copy, ctx.layout)
        mouth = turned_on(ctx.layout, item, face)
        if mouth is None:
            mouth = Shape.rect((0.0, 0.0), (_mm(item, "length") / 2, _mm(item, "width") / 2))
        return mouth, depth if depth is not None else math.inf

    floor_name = "bottom"
    flat_round = True

    def cut_tool(self, chain: Chain, ctx: Context, item: Item, copy: Instance, face: Face,
                 mouth: float, far: float) -> list[str]:  # fmt: skip
        if isinstance(face, SideFace):
            return [_round_pocket(chain, item, copy, face, mouth, far, ctx.layout)]
        if isinstance(face, (BallFace, ConeFace)):  # on a ball's surface, as at its pole, into the plane touching it
            # there; on a cone's side, as at the frame axis, into the plane square to the radius there
            return [_ball_pocket(chain, item, copy, face, mouth, far, ctx.layout)]
        if not isinstance(face, FlatFace):
            raise PlanError(f"a {item.kind} goes into flat faces, round sides and balls' surfaces only", item=item.id)
        return [_pocket(chain, item, copy, face, mouth, far)]

    def turned_by(self, ctx: Context, item: Item) -> tuple[float, float]:
        """Cut into a round side, a ball or a cone, an eighth of a turn, as a hole there is (5.7): a fuzz's round
        pocket on each of four balls round a tube, made upright and moved, its seam where OpenCascade puts it, left
        one held 1.05e-4 mm loosely; a quarter turn, two others (V2-stage4b-0c.md 3.5, revision 28, step 4's
        forty-fourth part). A quarter turn elsewhere."""
        if any(copy.host is not None and isinstance(ctx.face(copy), (SideFace, BallFace, ConeFace))
               for copy in ctx.layout.instances.get(item.id, [])):  # fmt: skip
            half = math.sqrt(0.5)
            return half, half
        return 0.0, 1.0

    def into_round_side(self, ctx: Context, item: Item) -> bool:
        """Its definition's tool touches the side along the line through its point: carried first (5.2)."""
        return any(isinstance(face := ctx.face(copy), SideFace) and face.outward
                   for copy in ctx.layout.instances.get(item.id, []))  # fmt: skip

    def round_halves(self, item: Item, axis: str) -> tuple[float, float]:
        """Its length round the side and its width along its axis, halved; a round one's radius; a hexagon's or one of
        its own outline's, the box round it about its point."""
        if _choice(item, "shape") == "circle":
            r = _mm(item, "diameter") / 2
            return r, r
        if _choice(item, "shape") in ("hexagon", "profile"):
            own = SOLVE[item.kind].shape(item, Layout(), ("", axis))  # its own outline alone: nothing placed
            assert own is not None
            (l1, l2), (h1, h2) = own.box()
            return max(-l1, h1), max(-l2, h2)
        return _mm(item, "length") / 2, _mm(item, "width") / 2

    def outline_of(
        self, item: Item, face: FlatFace
    ) -> tuple[tuple[float, float], tuple[Part, ...]]:
        if _choice(item, "shape") == "circle":
            r = _mm(item, "diameter") / 2
            return (r, r), (disc(r),)
        long, wide = _mm(item, "length"), _mm(item, "width")
        return (long / 2, wide / 2), rounded_rect(
            long / 2, wide / 2, _mm_or(item, "corner_radius", 0.0)
        )

    def pieces(self, cut: Item) -> int:
        if _choice(cut, "shape") == "circle":
            return 1
        return super().pieces(cut)


ENTRY = Pocket()

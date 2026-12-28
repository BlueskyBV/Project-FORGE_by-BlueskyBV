"""What the planner writes for a slot: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
slot's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs
from forge_spec.draft import Item
from forge_spec.ends import ThroughAll, end_of
from forge_spec.frames import Rigid
from forge_spec.geometry import (
    BallFace,
    ConeFace,
    Face,
    FlatFace,
    SideFace,
    disc,
    rect,
    slot_outline,
)
from forge_spec.outline import Line, Shape
from forge_spec.placement import Instance, cut_depth

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import _choice, _mm, _runs
from forge_plan.items.plan._families import CutPlan
from forge_plan.items.plan._tools import (
    _cut_depth,
    _extrude_along,
    _extrude_into,
    _footprint_box,
    _id,
    curved_cut,
    turned_on,
)
from forge_plan.write import (
    DATUMS,
    PLANE_AXES,
    Box,
    Chain,
    Ref,
    add,
    along,
    axis_of,
    box_round,
    length,
    neg,
    num,
    unit,
)

if TYPE_CHECKING:
    from forge_spec.geometry import Part
    from forge_spec.placement import Instance

    from forge_plan.tools import Context
    from forge_plan.write import Chain

Vec = tuple[float, float, float]


def _slot(
    chain: Chain, item: Item, copy: Instance, face: FlatFace, mouth: float, far: float
) -> str:
    k, w = copy.index, copy.origin
    long, wide = _mm(item, "length"), _mm(item, "width")
    first = _runs(item, "along", face.axes) == face.axes[0]
    round_ends = _choice(item, "ends") == "round"
    _, parts = ENTRY.outline_of(item, face)
    depth = _cut_depth(item, face, parts, copy)
    if round_ends:
        op, params = "profile_slot", {"length": length(long), "width": length(wide),
                                      "rotation": {"magnitude": 0.0 if first else 90.0, "unit": "deg"}}  # fmt: skip
    else:
        size = (long, wide) if first else (wide, long)
        op, params = (
            "profile_rectangle",
            {"width": length(size[0]), "height": length(size[1])},
        )
    tool, _, floor = _extrude_into(
        chain, item, k, face, w, depth, op, params, mouth, far
    )
    chain.name(item.id, k, "wall", Ref(tool, "side"))
    chain.name(item.id, k, "floor", Ref(tool, floor))
    halves = (long / 2, wide / 2) if first else (wide / 2, long / 2)
    chain.cut_box(Box(*_footprint_box(face, w, halves, depth), item.id, k))
    return tool


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def keyway_frame(face: SideFace, copy: Instance) -> tuple[Vec, Vec, Rigid]:
    """A keyway made upright (slot.md, "Round a side"): the way out at the quarter turn round the side at or below its
    own (a frame axis's), its point turned back there, and the turn about the side's axis that takes it to its own."""
    frame = face.frame
    u, v, a = frame.u, frame.v, frame.n
    r = copy.normal
    c, s = _dot(r, u), _dot(r, v)
    k = 0 if c > 0 and s >= 0 else 1 if c <= 0 and s > 0 else 2 if c < 0 and s <= 0 else 3
    quarter = (u, v, neg(u), neg(v))[k]
    dc, ds = _dot(r, quarter), _dot(r, _cross(a, quarter))
    size = fs.hypot(dc, ds)
    dc, ds = dc / size, ds / size
    back = Rigid.turn_about(frame.origin, a, dc, -ds)
    return quarter, back.point(copy.origin), Rigid.turn_about(frame.origin, a, dc, ds)


def round_floored(chain: Chain, item: Item, copy: Instance, face: SideFace, depth: float, op: str,
                  params: Mapping[str, object], halves: tuple[float, float], mouth: float, far: float,
                  floor_name: str, shape: Shape | None = None) -> str:  # fmt: skip
    """A flat-floored cut round a side, a keyway or a pocket (slot.md, pocket.md, "Round a side"): its outline (``op``,
    ``params``, about its point on the plane it is drawn on, upright; or ``shape``, its own, its first axis round the
    side the way the side's frame's ``u`` goes there and its second along its axis) on the plane touching the side
    along the line through its point, ``halves`` its half sizes round the side and along its axis (the box round it),
    in square to that plane to ``depth``. Made upright, as at the quarter turn round the side at or below it (its way
    out a frame axis's), then turned with the side about its axis by the rest; its walls named ``wall``, its floor
    ``floor_name``."""
    k = copy.index
    out, w, turn = keyway_frame(face, copy)
    axes = PLANE_AXES[DATUMS[axis_of(out)][0]]
    i = next(j for j in range(3) if abs(out[j]) > 0.5)
    # Out of a bore (an inside keyway: revision 28, step 4), from the bore's axis, through its air, as a hole from
    # inside is: past where its outline leaves the bore's surface either side.
    begins = 0.0 if face.outward else face.radius
    normal_ = ("+" if out[i] > 0 else "-") + "xyz"[i]
    if shape is None:
        made, _, floor = _extrude_along(chain, item, k, normal_, axes, w, depth, op, params, mouth + begins, far)
    else:
        made, floor = _outline_along(chain, item, k, normal_, axes, w, depth, shape, face.frame.n, mouth + begins, far)
    chain.name(item.id, k, "wall", Ref(made, "side"))
    chain.name(item.id, k, floor_name, Ref(made, floor))
    along_axis = face.frame.n
    across = _cross(along_axis, out)
    corners = [turn.point(add(add(add(w, across, sc * halves[0]), along_axis, sa * halves[1]), out, -t))
               for sa in (-1.0, 1.0) for sc in (-1.0, 1.0) for t in (-begins, depth)]  # fmt: skip
    chain.cut_box(Box(*box_round(corners), item.id, k))
    if turn.is_identity:
        return made
    from forge_plan.moved import transform_params

    return chain.step(f"{made}.about", "transform", transform_params(turn), item=item.id, inputs=(made,))


def _outline_along(chain: Chain, item: Item, k: int, normal_: str, axes: tuple[str, str], w: Vec, depth: float,
                   shape: Shape, along_axis: Vec, mouth: float, far: float) -> tuple[str, str]:  # fmt: skip
    """As :func:`~forge_plan.items.plan._tools._extrude_along`, its outline ``shape`` its own: on the plane through
    ``w`` square to ``normal_``, its first axis round the side (``along_axis`` across the way out) and its second along
    ``along_axis``, each a frame axis's way as made upright, written along the plane's ``axes``; the made tool and its
    floor's name."""
    normal = unit(normal_)
    axis = axis_of(normal)
    plane = chain.datum(_id(item.id, k, "plane"), axis, along(add(w, normal, mouth), axis), item=item.id)
    round_way = _cross(along_axis, normal)
    e1, e2 = unit("+" + axes[0]), unit("+" + axes[1])
    # Each way of the outline along the plane's axes: a frame axis's, so each coordinate is one of the outline's, or its
    # negative.
    m = ((_dot(round_way, e1), _dot(along_axis, e1)), (_dot(round_way, e2), _dot(along_axis, e2)))
    ou, ov = along(w, axes[0]), along(w, axes[1])

    def at(p: tuple[float, float]) -> list[float]:
        return [num(ou + m[0][0] * p[0] + m[0][1] * p[1]), num(ov + m[1][0] * p[0] + m[1][1] * p[1])]

    first = at(shape.pieces[0].ends()[0])
    rows = [first]
    for n, q in enumerate(shape.pieces):
        end = first if n == len(shape.pieces) - 1 else at(q.ends()[1])
        rows.append(end if isinstance(q, Line) else [*end, *at(q.at(0.5))])
    profile = chain.profile(_id(item.id, k, "outline"), "profile_outline", plane,
                            {"points": {"points": rows, "unit": "mm"}}, item=item.id)  # fmt: skip
    _, datum_sign = DATUMS[axis]
    inward = -normal["xyz".index(axis)]
    mode = "normal" if inward == datum_sign else "reverse"
    tool = chain.extrude(_id(item.id, k, "cut"), profile, mouth + depth + far, mode, item=item.id)
    return tool, ("end_face" if mode == "normal" else "start_face")


def round_depth(item: Item, copy: Instance, face: SideFace, half_round: float) -> float:
    """How deep a flat-floored cut round a side goes from its point: as deep as the solver found it goes (through the
    next face, through everything or up to a face: revision 28, step 4); right through, as far as a hole as wide round
    the side would go; else its depth."""
    if copy.depth is not None:
        return copy.depth
    return face.most_material_under((disc(half_round),)) if isinstance(end_of(item), ThroughAll) else _mm(item, "depth")


def _keyway(chain: Chain, item: Item, copy: Instance, face: SideFace, mouth: float, far: float) -> str:
    """A slot round a side (slot.md, "Round a side"): its outline on the plane touching the side along the line through
    its point, its length along the side's axis (a keyway) or round it (one running round it), in square to that plane
    to its depth, or right through as far as a hole as wide round the side would go, or as deep as the solver found it
    goes (through the next face, through everything or up to a face). Made upright, as at the quarter turn round the
    side at or below it (its way out a frame axis's), then turned with the side about its axis by the rest."""
    long, wide = _mm(item, "length"), _mm(item, "width")
    out, _, _ = keyway_frame(face, copy)
    axes = PLANE_AXES[DATUMS[axis_of(out)][0]]
    halves = ENTRY.round_halves(item, face.axis)
    # Its length along the side's axis, or round it: the way round there, made upright, a frame axis.
    runs = face.axis if _choice(item, "along") == face.axis else axis_of(_cross(face.frame.n, out))
    first = runs == axes[0]
    depth = round_depth(item, copy, face, halves[0])
    if _choice(item, "ends") == "round":
        op, params = "profile_slot", {"length": length(long), "width": length(wide),
                                      "rotation": {"magnitude": 0.0 if first else 90.0, "unit": "deg"}}  # fmt: skip
    else:
        size = (long, wide) if first else (wide, long)
        op, params = "profile_rectangle", {"width": length(size[0]), "height": length(size[1])}
    return round_floored(chain, item, copy, face, depth, op, params, halves, mouth, far, "floor")


def _ball_slot(chain: Chain, item: Item, copy: Instance, face: BallFace | ConeFace, mouth: float, far: float) -> str:
    """A slot on a ball's or a dome's surface, or a cone's side (slot.md, "On a ball's surface", "On a cone's side";
    V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-seventh part), as a pocket there is: its outline on the plane
    touching it at its point, along its meridian (up its slope) where it runs along the ball's pole's axis (the cone's),
    round the pole (the cone) where along either other, its ends round or square; cut in square to that plane as at the
    ball's pole (the cone's frame axis at or below its angle), then moved with it (:func:`curved_cut`)."""
    long, wide = _mm(item, "length"), _mm(item, "width")
    runs = _choice(item, "along")
    round_first = runs is not None and runs != (face.up[1] if isinstance(face, BallFace) else face.axis)
    h1, h2 = (long / 2, wide / 2) if round_first else (wide / 2, long / 2)
    r = wide / 2 if _choice(item, "ends") == "round" else 0.0
    return curved_cut(chain, item, copy, face, Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r)), mouth, far, "floor")


class Slot(CutPlan):
    key = "slot"

    def sharp_mouth(self, ctx: Context, item: Item, copy: Instance) -> tuple[Shape, float] | None:
        face = ctx.face(copy)
        if _choice(item, "ends") == "round" or not isinstance(face, FlatFace):
            return None
        depth = cut_depth(item, copy, ctx.layout)
        halves = (_mm(item, "length") / 2, _mm(item, "width") / 2)
        mouth = turned_on(ctx.layout, item, face) or Shape.rect(
            (0.0, 0.0), halves if _runs(item, "along", face.axes) == face.axes[0] else halves[::-1])  # fmt: skip
        return mouth, depth if depth is not None else math.inf

    flat_round = True

    def cut_tool(self, chain: Chain, ctx: Context, item: Item, copy: Instance, face: Face,
                 mouth: float, far: float) -> list[str]:  # fmt: skip
        if isinstance(face, SideFace):
            return [_keyway(chain, item, copy, face, mouth, far)]
        if isinstance(face, (BallFace, ConeFace)):  # as a pocket there (revision 28, step 4's twenty-seventh part)
            return [_ball_slot(chain, item, copy, face, mouth, far)]
        if not isinstance(face, FlatFace):
            raise PlanError(f"a {item.kind} goes into flat faces, round sides, balls' surfaces and cones' sides only",
                            item=item.id)  # fmt: skip
        return [_slot(chain, item, copy, face, mouth, far)]

    def into_round_side(self, ctx: Context, item: Item) -> bool:
        """A keyway's definition's tool touches the side along the line through its point: carried first (5.2)."""
        return any(isinstance(face := ctx.face(copy), SideFace) and face.outward
                   for copy in ctx.layout.instances.get(item.id, []))  # fmt: skip

    def round_halves(self, item: Item, axis: str) -> tuple[float, float]:
        """A keyway's width round the side and its length along its axis, halved; one running round it, the other
        way (slot.md, "Round a side")."""
        if _choice(item, "along") == axis:
            return _mm(item, "width") / 2, _mm(item, "length") / 2
        return _mm(item, "length") / 2, _mm(item, "width") / 2

    def outline_of(
        self, item: Item, face: FlatFace
    ) -> tuple[tuple[float, float], tuple[Part, ...]]:
        long, wide = _mm(item, "length"), _mm(item, "width")
        first = _runs(item, "along", face.axes) == face.axes[0]
        if _choice(item, "ends") == "round":
            parts = slot_outline(long, wide, along_first=first)
        else:
            parts = (
                (rect(long / 2, wide / 2),) if first else (rect(wide / 2, long / 2),)
            )
        return ((long / 2, wide / 2) if first else (wide / 2, long / 2)), parts

    def pieces(self, cut: Item) -> int:
        return 4


ENTRY = Slot()

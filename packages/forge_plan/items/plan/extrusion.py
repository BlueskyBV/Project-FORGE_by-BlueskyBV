"""What the planner writes for an extrusion: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
extrusion's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs
from forge_spec.draft import Item
from forge_spec.edge_names import by_corners
from forge_spec.outline import (
    Arc,
    Line,
    Piece,
    Shape,
    cut_short,
    rounded_at,
    runs_on,
    setbacks,
)
from forge_spec.placement import Instance

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import (
    Queries,
    _arc_box,
    _box_of,
    _count,
    _mm,
    _profile,
    _sides,
    _tangent,
    _vec,
    _within,
    circle_where,
    rounded_corners,
)
from forge_plan.items.plan._families import BodyPlan
from forge_plan.items.plan._tools import (
    _id,
    _into_the_tool,
    outline_points,
    shape_points,
    turn_of,
    turned_on,
)
from forge_plan.write import (
    DATUMS,
    PLANE_AXES,
    Box,
    Chain,
    Done,
    Ref,
    Vec,
    add,
    along,
    axis_of,
    box_round,
    unit,
)

if TYPE_CHECKING:
    from forge_spec.placement import Instance

    from forge_plan.items.plan._edges import Queries
    from forge_plan.tools import Context
    from forge_plan.write import Chain


def _extrusion(chain: Chain, item: Item, copy: Instance, turned: Shape | None = None, behind: float = 0.0) -> str:
    """An extrusion (4.3): its outline drawn on the plane of its -end, from its point along the face's axes (``turned``,
    its outline turned in its face's plane about its point, as the solver has it: V2-stage4b-0c.md 3.5, revision 26,
    item 7), pushed ``length`` along its axis; ``behind``, from that far behind its point (standing round a side, on
    a ball or on a cone: revision 28, step 4's thirty-fourth part), its -end then none of the part's."""
    k, u = copy.index, copy.normal
    o = add(copy.origin, u, -behind)
    axis = axis_of(u)
    base, sign = DATUMS[axis]
    a1, a2 = PLANE_AXES[base]
    if copy.face_axes == (a2, a1):  # named the other way round (a pocket's floor's round a side along x)
        turned = (turned or Shape.of_profile(_profile(item))).swapped()
    elif copy.face_axes is not None and copy.face_axes != (a1, a2):
        raise PlanError(
            f"its outline lies along {copy.face_axes}, not the plane's {(a1, a2)}",
            item=item.id,
        )
    plane = chain.datum(_id(item.id, k, "plane"), axis, along(o, axis), item=item.id)
    at = (along(o, a1), along(o, a2))
    points = outline_points(_profile(item), at) if turned is None else shape_points(turned, at)
    made = [e for e in _into_the_tool(chain, item) if e.which == "vertical" or by_corners(e.which)]
    if made:  # its corners rounded (bevelled) in its outline: exactly the round (the bevel) the definition makes (5.5)
        sizes = {n: (early.size, early.bevel) for early in made for n in rounded_corners(item, early.which) or ()}
        shape = rounded_at(turned or Shape.of_profile(_profile(item)), sizes)
        if shape is None:
            raise PlanError("its outline's corners can't be rounded early so", item=item.id)
        points = shape_points(shape, at)
    outline = chain.profile(_id(item.id, k, "outline"), "profile_outline", plane,
                            {"points": {"points": points, "unit": "mm"}}, item=item.id)  # fmt: skip
    mode = "normal" if u["xyz".index(axis)] == sign else "reverse"
    tool = chain.extrude(
        _id(item.id, k, "body"), outline, behind + _mm(item, "length"), mode, item=item.id
    )
    # The extrusion's start is its low end along the datum's normal: the plane, or the far end reversed.
    near, far = (
        ("start_face", "end_face") if mode == "normal" else ("end_face", "start_face")
    )
    chain.name(item.id, k, "+end", Ref(tool, far))
    if not behind:
        chain.name(item.id, k, "-end", Ref(tool, near))
    chain.name(item.id, k, "side", Ref(tool, "side"))
    for early in made:
        chain.rounded.setdefault((item.id, k), []).append(
            Done(tool, early.bevel, early.size, frozenset({frozenset({"side"})}), (Ref(tool, "side"),), early.rounding,
                 rounded_corners(item, early.which) or frozenset()))  # fmt: skip
        chain.made_early.add((early.rounding, k))
    if behind:
        return tool
    assert copy.lo is not None and copy.hi is not None
    chain.add_box(Box(copy.lo, copy.hi, item.id, k))
    return tool


def _extrusion_edges(chain: Chain, queries: Queries, target: Item, copy: Instance,
                     which: str) -> frozenset[frozenset[str]]:  # fmt: skip
    """An extrusion's edges (extrusion.md): round each end, a line or an arc's circle for each side of its outline; along its axis, a line at each corner where two sides meet at an angle."""
    listed = by_corners(which)
    if which not in ("top", "bottom", "vertical", "all") and not listed:
        raise PlanError(f"an extrusion has no {which!r} edges", item=target.id)
    key = (target.id, copy.index)
    names = chain.names_of(target.id, copy.index)
    o, u = copy.origin, copy.normal
    # Its outline's axes: the face's it stands on, or (the first body) its -end plane's; turned in its face's plane,
    # turned so (V2-stage4b-0c.md 3.5, revision 26, item 7).
    e1, e2 = (
        unit("+" + a) for a in (copy.face_axes or PLANE_AXES[DATUMS[axis_of(u)][0]])
    )
    c, s = turn_of(target) or (1.0, 0.0)
    a1 = e1 if s == 0.0 and c == 1.0 else tuple(c * e1[i] + s * e2[i] + 0.0 for i in range(3))
    a2 = e2 if s == 0.0 and c == 1.0 else tuple(c * e2[i] - s * e1[i] + 0.0 for i in range(3))
    length = _mm(target, "length")
    sides = _sides(_profile(target))

    def world(p: tuple[float, float], height: float) -> Vec:
        return add(add(add(o, a1, p[0]), a2, p[1]), u, height)

    def turned(p: tuple[float, float]) -> tuple[float, float]:
        return (c * p[0] - s * p[1], s * p[0] + c * p[1])

    carried = key in chain.carried  # its foot carried into what it stands on: no -end (revision 28, step 4's 34th part)
    pairs: list[tuple[str, str]] = []
    corners = _rounded_corners(target, chain.rounded.get(key, []))
    for end, height in (("+end", length), ("-end", 0.0)):
        if which not in ({"+end": "top", "-end": "bottom"}[end], "all") or (carried and end == "-end"):
            continue
        pairs.append((end, "side"))
        for a, b, centre, clockwise in sides:
            if centre is None:
                start, stop = world(a, height), world(b, height)
                run = fs.dist(a, b)
                where = {"kind": "line", "axis": _vec([(stop[i] - start[i]) / run for i in range(3)]),
                         "through": _vec(start), "within": _within(*_box_of(start, stop))}  # fmt: skip
            else:
                # Its box along the face's axes, the outline turned in it as it stands (a fuzz's half-disc-ended block turned
                # 30 degrees, a slot through its round end: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-third part).
                (l1, l2), (h1, h2) = _arc_box(turned(a), turned(b), turned(centre), clockwise)
                low, high = (add(add(add(o, e1, p[0]), e2, p[1]), u, height) for p in ((l1, l2), (h1, h2)))
                where = {**circle_where(world(centre, height), u, fs.dist(a, centre)), "within": _within(*_box_of(low, high))}
            queries.add(
                names[end], names["side"], where=where, count=_count(chain, where, key)
            )
        for earlier, made in corners:  # round each corner an earlier rounding (a bevel) left (edges.md)
            if isinstance(made, Line):
                start, stop = world(made.a, height), world(made.b, height)
                run = fs.dist(made.a, made.b)
                where = {"kind": "line", "axis": _vec([(stop[i] - start[i]) / run for i in range(3)]),
                         "through": _vec(start), "within": _within(*_box_of(start, stop))}  # fmt: skip
            else:
                # Its box along the face's axes, the outline turned in it as it stands, as an arc of its own is (above).
                there = Shape((made,)).turned(c, s).pieces[0]
                lo, hi = box_round([add(add(add(o, e1, p[0]), e2, p[1]), u, height) for p in there.extremes()])
                where = {**circle_where(world(made.centre, height), u, made.radius), "within": _within(lo, hi)}
            queries.add(names[end], earlier.refs, where=where, count=_count(chain, where, key))
    if which in ("vertical", "all") or listed:
        pairs.append(("side", "side"))
        mine = rounded_corners(target, which) or frozenset()
        for k, side in enumerate(sides):
            if k not in mine:
                continue
            after = sides[(k + 1) % len(sides)]
            t_in, t_out = _tangent(side, True), _tangent(after, False)
            if t_in[0] * t_out[0] + t_in[1] * t_out[1] > 1.0 - 1e-9:
                continue  # they run on smoothly: no edge
            foot, top = world(side[1], -length if carried else 0.0), world(side[1], length)  # carried: from under it
            where = {
                "kind": "line",
                "axis": _vec(u),
                "through": _vec(foot),
                "within": _within(*_box_of(foot, top)),
            }
            queries.add(
                names["side"],
                names["side"],
                where=where,
                count=_count(chain, where, key),
            )
    return frozenset(frozenset(p) for p in pairs)


def _rounded_corners(item: Item, done: Sequence[Done]) -> list[tuple[Done, Piece]]:
    """The arc (the line) an earlier rounding (a bevel) of an extrusion's edges along its length left at each corner of
    its outline (:func:`forge_spec.outline.rounded`), with that rounding."""
    found: list[tuple[Done, Piece]] = []
    outline = Shape.of_profile(_profile(item))
    by = {n: earlier for earlier in done if frozenset({"side"}) in earlier.pairs for n in earlier.corners}
    if not by:
        return found
    left = rounded_at(outline, {n: (earlier.size, earlier.bevel) for n, earlier in by.items()})
    if left is None:
        raise PlanError("its outline's corners, rounded as they are, leave no outline", item=item.id)
    k = 0
    for n in range(len(outline.pieces)):
        k += 1  # the piece itself, what is left of it
        if n in by:
            found.append((by[n], left.pieces[k]))
            k += 1
    return found


class Extrusion(BodyPlan):
    key = "extrusion"

    outline_corners = True

    def round_corners(self, item: Item) -> bool:
        pieces = Shape.of_profile(_profile(item)).pieces
        return any(isinstance(q, Arc) or isinstance(after, Arc) for q, after in zip(pieces, (*pieces[1:], pieces[0]), strict=True)
                   if not runs_on(q, after))  # fmt: skip

    def corner_boxes(self, item: Item, copy: Instance, which: str, size: float,
                     bevel: bool) -> list[tuple[Box, Box]] | None:  # fmt: skip
        u = copy.normal
        if turn_of(item) is not None or copy.frame is not None or max(map(abs, u)) < 1.0 - 1e-12:
            return None
        outline = Shape.of_profile(_profile(item))
        a1, a2 = (unit("+" + a) for a in (copy.face_axes or PLANE_AXES[DATUMS[axis_of(u)][0]]))
        length = _mm(item, "length")

        def box(points: Sequence[tuple[float, float]], low: float, high: float) -> Box:
            lo, hi = box_round([add(add(add(copy.origin, a1, p[0]), a2, p[1]), u, h) for p in points for h in (low, high)])
            return Box(lo, hi, item.id, copy.index)

        found: list[tuple[Box, Box]] = []
        for n in sorted(rounded_corners(item, which) or ()):
            piece, after = outline.pieces[n], outline.pieces[(n + 1) % len(outline.pieces)]
            back = setbacks(piece, after, size, bevel)
            if back is None:
                return None
            cut = [*cut_short(piece, back[0], True).extremes(), *cut_short(after, back[1], False).extremes()]
            corner = piece.ends()[1]
            found.append((box(cut, 0.0, length), box([corner], 2e-9, length - 2e-9)))
        return found

    def body_tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, dome_cut: bool
    ) -> str:
        face = ctx.face(copy) if copy.host is not None else None
        return _extrusion(chain, item, copy, turned_on(ctx.layout, item, face) if face is not None else None)

    def section(self, item: Item, axes: tuple[str, str]) -> tuple[dict[str, float], float]:
        """How far its outline reaches from its point along each of ``axes`` (its outline's), either way, and its length:
        what it stands on a cone's side by (tools._on_cone; revision 28, step 4's thirty-fourth part)."""
        (l1, l2), (h1, h2) = _outline_box(item)
        return {axes[0]: max(-l1, h1), axes[1]: max(-l2, h2)}, _mm(item, "length")

    def round_side_prism(self, chain: Chain, item: Item, copy: Instance, reach: float) -> tuple[str, Vec, Vec]:
        """Standing round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fourth
        part): its outline pushed from ``reach`` behind its point out to its length, its far end its +end; and the box
        round that."""
        tool = _extrusion(chain, item, copy, behind=reach)
        u, w = copy.normal, copy.origin
        axis = axis_of(u)
        a1, a2 = PLANE_AXES[DATUMS[axis][0]]
        (l1, l2), (h1, h2) = _outline_box(item)
        lo, hi = list(w), list(w)
        for axis_name, low, high in ((a1, l1, h1), (a2, l2, h2)):
            j = "xyz".index(axis_name)
            lo[j], hi[j] = w[j] + low, w[j] + high
        j = "xyz".index(axis)
        a, b = w[j] - reach * u[j], w[j] + _mm(item, "length") * u[j]
        lo[j], hi[j] = min(a, b), max(a, b)
        return tool, (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        return _extrusion_edges(chain, queries, target, copy, which)


def _outline_box(item: Item) -> tuple[tuple[float, float], tuple[float, float]]:
    """The box round an extrusion's outline, from its point: its sides' ends and its arcs' furthest reaches."""
    profile = _profile(item)
    here = profile.start
    lows, highs = [here[0], here[1]], [here[0], here[1]]
    for seg in profile.segments:
        (a, b), (c, d) = _arc_box(here, seg.to, seg.centre, seg.clockwise) if seg.centre is not None else (
            (min(here[0], seg.to[0]), min(here[1], seg.to[1])), (max(here[0], seg.to[0]), max(here[1], seg.to[1])))
        lows = [min(lows[0], a), min(lows[1], b)]
        highs = [max(highs[0], c), max(highs[1], d)]
        here = seg.to
    return (lows[0], lows[1]), (highs[0], highs[1])


ENTRY = Extrusion()

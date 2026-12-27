"""What the planner writes for a revolution: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
revolution's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs
from forge_spec.draft import Item, Profile
from forge_spec.outline import (
    Arc,
    Line,
    Shape,
    meet,
    setbacks,
    turned_extremes,
    turned_rim_slopes,
    turned_rims,
)
from forge_spec.placement import Instance

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import Queries, _count, _profile, circle_where
from forge_plan.items.plan._families import BodyPlan
from forge_plan.items.plan._tools import (
    _bounds_of_cylinder,
    _id,
    outline_points,
)
from forge_plan.write import Box, Chain, Ref, add

if TYPE_CHECKING:
    from forge_spec.placement import Instance

    from forge_plan.items.plan._edges import Queries
    from forge_plan.tools import Context
    from forge_plan.write import Chain

Vec = tuple[float, float, float]

#: How far past where its foot, following its side from its -end's outer rim, meets a round side or a cone's side all
#: round a revolution standing there is carried (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-ninth part: as a
#: cone's, :data:`forge_plan.items.plan.cone._TAPER_PAST`).
_TAPER_PAST = 0.05


def _slope(item: Item) -> float:
    """How fast a revolution's side, leaving its -end's outer rim, narrows up its axis (0 where it leaves it square)."""
    slopes = turned_rim_slopes(Shape.of_profile(_profile(item)))
    return slopes[0][1] if slopes else 0.0


def _rim_slopes(item: Item) -> tuple[tuple[float, float], ...] | None:
    """A revolution's -end's rims and their sides' slopes there, outermost first (its bore's last), where any slopes
    (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-ninth and fortieth parts); None where all leave them square."""
    slopes = turned_rim_slopes(Shape.of_profile(_profile(item)))
    return slopes if slopes and any(k != 0.0 for _, k in slopes) else None


def _meets(base: float, k: float, radius: float) -> float | None:
    """Where a foot ``base`` in radius, following a side narrowing ``k`` up its axis for each mm, first meets a round
    side ``radius`` across its curve all round: the smaller root of ``(1 + k^2) d^2 - 2 (radius - base k) d + base^2``
    (the planner's own, as its cone's)."""
    near = radius - base * k
    disc = near * near - (1.0 + k * k) * base * base
    if near <= 0.0 or disc < 0.0:
        return None
    return (near - math.sqrt(disc)) / (1.0 + k * k)


def _revolution(chain: Chain, item: Item, copy: Instance) -> str:
    """A revolution (4.3): its half outline turned a full turn about the line along its axis through its point.

    The revolve reads the outline's first coordinate as the distance from
    the axis and its second as the height along it from the axis's point,
    whichever plane it is drawn on (stage 3, 7.2). Its flat ends are the
    revolve's ``top`` and ``base``, where the placement has them.
    """
    k = copy.index
    tool = _revolve(chain, item, copy)
    shape = Shape.of_profile(_profile(item))
    for name, role, top in (("+end", "top", True), ("-end", "base", False)):
        if (
            turned_extremes(shape, top) is not None
        ):  # revolution.md: a flat end across the axis there
            chain.name(item.id, k, name, Ref(tool, role))
    chain.name(item.id, k, "side", Ref(tool, "side"))
    assert copy.lo is not None and copy.hi is not None
    chain.add_box(Box(copy.lo, copy.hi, item.id, k))
    return tool


def _revolve(chain: Chain, item: Item, copy: Instance, profile: Profile | None = None) -> str:
    """Its half outline (or ``profile``) turned about the line along its axis through its point: the revolve's step,
    named nothing."""
    k, o, u = copy.index, copy.origin, copy.normal
    plane = chain.datum(_id(item.id, k, "plane"), "z", 0.0, item=item.id)
    points = outline_points(profile or _profile(item))
    outline = chain.profile(_id(item.id, k, "outline"), "profile_outline", plane,
                            {"points": {"points": points, "unit": "mm"}}, item=item.id)  # fmt: skip
    axis = chain.axis(_id(item.id, k, "axis"), o, u, item=item.id)
    made = chain.revolve(_id(item.id, k, "body"), outline, axis, item=item.id)
    return chain.turned_round(made, o, u, item=item.id)  # turned about its axis in a last construction (5.7)


def _carried(profile: Profile, inner: float, outer: float, reach: float,
             spread: tuple[float, float] = (0.0, 0.0)) -> Profile:  # fmt: skip
    """Its half outline with its foot carried ``reach`` below its -end (V2-stage4b-0c.md 3.5, revision 28, step 4's
    thirty-fifth part): the -end's piece, from one of its rims to the other at height 0, gone down from the first
    straight to ``-reach``, across, and up to the second, so that its sides run on down from their rims, a rod or a
    tube as wide, turned with it in one revolve (made apart, a rod's seam lies elsewhere than the revolve's, and
    OpenCascade joining their faces round it after a subtract held the part 4 root 2 mm loosely: a flange on a dome);
    its outer rim's and its inner's ``spread`` further out there, following its side and its bore (its thirty-ninth and
    fortieth parts), a straight side one line on down (two, OpenCascade cutting a spire's from a cone held it 0.127 mm
    loosely)."""
    rims = {(inner, 0.0), (outer, 0.0)}
    here = profile.start
    segments = list(profile.segments)

    def out(x: float) -> float:
        return x + spread[0] if abs(x - outer) <= 1e-9 else x + spread[1] if abs(x - inner) <= 1e-9 and x > 0.0 else x

    for n, seg in enumerate(segments):
        ends = {(round(here[0], 9), round(here[1], 9)), (round(seg.to[0], 9), round(seg.to[1], 9))}
        if seg.centre is None and ends == {(round(a, 9), round(b, 9)) for a, b in rims}:
            down = [replace(seg, to=(out(here[0]), -reach)), replace(seg, to=(out(seg.to[0]), -reach)), seg]
            carried = replace(profile, segments=(*segments[:n], *down, *segments[n + 1:]))
            if spread[0] != 0.0:
                carried = _straightened(carried, (outer, 0.0))
            return _straightened(carried, (inner, 0.0)) if spread[1] != 0.0 else carried
        here = seg.to
    raise PlanError("its outline doesn't run straight across its axis at height 0")


def _straightened(profile: Profile, corner: tuple[float, float]) -> Profile:
    """``profile`` without its corner at ``corner`` where the lines either side of it run on straight through it (a
    straight side carried on down its slope: one face, not two)."""
    points = [profile.start, *(seg.to for seg in profile.segments)]
    segments = list(profile.segments)
    for n in range(len(segments)):
        at = segments[n].to
        if abs(at[0] - corner[0]) > 1e-9 or abs(at[1] - corner[1]) > 1e-9:
            continue
        after = (n + 1) % len(segments)
        before, beyond = points[n], segments[after].to
        if segments[n].centre is not None or segments[after].centre is not None:
            return profile
        cross = (at[0] - before[0]) * (beyond[1] - at[1]) - (at[1] - before[1]) * (beyond[0] - at[0])
        size = fs.hypot(at[0] - before[0], at[1] - before[1]) * fs.hypot(beyond[0] - at[0], beyond[1] - at[1])
        if abs(cross) > 1e-9 * size:
            return profile
        if after == 0:  # the corner is where it starts: it starts at the next one instead
            return replace(profile, start=segments[0].to,
                           segments=(*segments[1:n], replace(segments[n], to=segments[0].to)))  # fmt: skip
        return replace(profile, segments=(*segments[:n], *segments[n + 1:]))
    return profile


def _turned_rims(chain: Chain, queries: Queries, target: Item, copy: Instance,
                 which: str) -> frozenset[frozenset[str]]:  # fmt: skip
    """A revolution's rims (revolution.md): round each flat end, a circle where it meets the side next to it at an angle, off the axis."""
    ends = {"top": ["+end"], "bottom": ["-end"]}.get(which)
    if ends is None:
        raise PlanError(f"a revolution has no {which!r} edges", item=target.id)
    key = (target.id, copy.index)
    names = chain.names_of(target.id, copy.index)
    o, u = copy.origin, copy.normal
    shape = Shape.of_profile(_profile(target))
    for end in ends:
        found, rims = (
            turned_extremes(shape, end == "+end"),
            turned_rims(shape, end == "+end"),
        )
        if found is None or rims is None or end not in names:
            raise PlanError(f"it has no flat {end}: no edges there", item=target.id)
        if not rims:
            raise PlanError(
                f"its side runs on smoothly into its {end}: no edges there",
                item=target.id,
            )
        for radius in rims:  # a rim the side runs on smoothly into is no edge
            where = circle_where(add(o, u, found[0]), u, radius)
            queries.add(
                names[end], names["side"], where=where, count=_count(chain, where, key)
            )
    return frozenset(frozenset((end, "side")) for end in ends)


#: The most a ring taking a rim's corner (5.12) is carried out into the air beyond it (mm).
_OUT = 1.0


def _rim_section(shape: Shape, top: bool, rim: float, size: float, bevel: bool) -> list[list[float]] | None:
    """The section a rounding (a bevel) of a turned outline's end's rim takes, turned about its axis (5.12): from where
    it ends on the end, along its bevel (its ball's arc) to where it ends on the side, and round the corner through the
    air, :data:`_OUT` at most out of both; None where it isn't the rim of a side meeting the end at an angle."""
    ends = turned_extremes(shape, top)
    if ends is None:
        return None
    height = ends[0]
    pieces = shape.pieces
    for n, q in enumerate(pieces):
        after = pieces[(n + 1) % len(pieces)]
        corner = q.ends()[1]
        if fs.dist(corner, (rim, height)) > 1e-9:
            continue
        flat_first = isinstance(q, Line) and abs(q.a[1] - height) <= 1e-9
        end, side = (q, after) if flat_first else (after, q)
        backs = setbacks(q, after, size, bevel)
        if backs is None or not isinstance(end, Line):
            return None
        along, down = backs if flat_first else (backs[1], backs[0])
        way = 1.0 if (end.a[0] + end.b[0]) / 2 > rim else -1.0  # over the end, in from the rim
        on_end = (rim + way * along, height)
        on_side, out = _along_piece(side, down, not flat_first)
        up = 1.0 if top else -1.0
        if out[0] * -way < 0.0:  # out of the material: away from the end's own way in
            out = (-out[0], -out[1])
        far = min(_OUT, size)
        beyond = (on_side[0] + far * out[0], on_side[1] + far * out[1])
        above = height + up * far
        corner_out = max(abs(beyond[0] - rim), far)
        points = [[on_end[0], on_end[1]]]
        if bevel:
            points.append([on_side[0], on_side[1]])
        else:
            centre = (on_end[0], height - up * size)
            a, b = fs.atan2(on_end[1] - centre[1], on_end[0] - centre[0]), fs.atan2(on_side[1] - centre[1],
                                                                                     on_side[0] - centre[0])  # fmt: skip
            sweep = (b - a + math.pi) % (2 * math.pi) - math.pi
            middle = a + sweep / 2
            points.append([on_side[0], on_side[1], centre[0] + size * fs.cos(middle), centre[1] + size * fs.sin(middle)])
        wide = max(rim - way * corner_out, 0.0)
        points += [[beyond[0], beyond[1]], [wide, beyond[1]] if abs(wide - beyond[0]) > 1e-9 else [],
                   [wide, above], [on_end[0], above], [on_end[0], on_end[1]]]  # fmt: skip
        points = [p for p in points if p]
        air = [(p[0], p[1]) for p in points[1:]]  # its way round through the air: clear of the rest of the outline
        for p, q_ in pairwise(air):
            for piece in pieces:
                if any(min(fs.dist(x, on_end), fs.dist(x, on_side)) > 1e-6 for x in meet(Line(p, q_), piece)):
                    return None
        return points
    return None


def _along_piece(q: Line | Arc, by: float, from_end: bool) -> tuple[tuple[float, float], tuple[float, float]]:
    """The point ``by`` along a piece from its end (or its start), and a unit way square to it there."""
    long = fs.dist(q.a, q.b) if isinstance(q, Line) else abs(q.sweep) * q.radius
    t = 1.0 - by / long if from_end else by / long
    p = q.at(t)
    if isinstance(q, Line):
        dx, dy = (q.b[0] - q.a[0]) / long, (q.b[1] - q.a[1]) / long
        return p, (-dy, dx)
    return p, ((p[0] - q.centre[0]) / q.radius, (p[1] - q.centre[1]) / q.radius)


def _ring_clear(ctx: Context, item: Item, copy: Instance, points: list[list[float]]) -> bool:
    """Whether nothing else added to the part reaches where a ring (its section ``points``, turned about a copy's axis)
    runs: the box round each other thing's copy, its nearest and farthest from the axis and its heights along it."""
    from forge_spec.items.solve import SOLVE

    o, n = copy.origin, copy.normal
    k = max(range(3), key=lambda i: abs(n[i]))
    if abs(n[k]) < 1.0 - 1e-12:
        return False
    near, far = min(p[0] for p in points), max(p[0] for p in points)
    low, high = min(p[1] for p in points), max(p[1] for p in points)
    sign = 1.0 if n[k] > 0 else -1.0
    across = [i for i in range(3) if i != k]
    for other_id, others in ctx.layout.instances.items():
        other = ctx.items.get(other_id)
        if other is None or SOLVE[other.kind].cut or SOLVE[other.kind].modifies:
            continue
        for inst in others:
            if (inst.item, inst.index) == (item.id, copy.index):
                continue
            if inst.lo is None or inst.hi is None:
                return False
            a, b = sorted((sign * (inst.lo[k] - o[k]), sign * (inst.hi[k] - o[k])))
            if b < low - 1e-6 or a > high + 1e-6:
                continue
            nearest = fs.hypot(*(max(inst.lo[i] - o[i], o[i] - inst.hi[i], 0.0) for i in across))
            farthest = fs.hypot(*(max(abs(inst.lo[i] - o[i]), abs(inst.hi[i] - o[i])) for i in across))
            if nearest < far + 1e-6 and farthest > near - 1e-6:
                return False
    return True


class Revolution(BodyPlan):
    key = "revolution"

    #: Standing round a side, on a ball or on a cone, round about its axis (V2-stage4b-0c.md 3.5, revision 28, step 4's
    #: thirty-fifth part): turned an eighth about it there, its seam off theirs.
    round_section = True

    def foot_radius(self, item: Item, depth: float = 0.0) -> float:
        """Its -end's outer radius (``depth`` behind its point, its foot widening down its side's tangent where that
        leaves its rim narrowing: its thirty-ninth part)."""
        end = turned_extremes(Shape.of_profile(_profile(item)), False)
        if end is None:
            raise PlanError("it has no flat -end to stand on", item=item.id)
        return end[2] + max(_slope(item), 0.0) * depth

    def taper_reach(self, item: Item, radius: float) -> float | None:
        """Where its side leaves its -end's outer rim, or its bore its inner rim, other than square (V2-stage4b-0c.md
        3.5, revision 28, step 4's thirty-ninth and fortieth parts), its foot following them as a cone's its taper,
        carried :data:`_TAPER_PAST` past where the deeper of them meets the side all round, as a cone's is (each
        :func:`_meets`; a square one's where a rod or a tube's bore as wide would); None where all leave them square,
        or one doesn't meet it."""
        slopes = _rim_slopes(item)
        if slopes is None:
            return None
        found = [_meets(r, k, radius) for r, k in slopes]
        if any(d is None for d in found):
            return None
        return max(d for d in found if d is not None) + _TAPER_PAST

    def side_prism(self, chain: Chain, item: Item, copy: Instance, reach: float) -> tuple[str, Vec, Vec]:
        """Round a side or on a cone's side: as on a ball (:meth:`round_side_prism`), but where its side leaves its
        -end's outer rim, or its bore its inner rim, other than square, its foot following them, the cones along their
        tangents there (its thirty-ninth and fortieth parts: a flaring one's to short of its apex)."""
        slopes = _rim_slopes(item)
        if slopes is None:
            return self.round_side_prism(chain, item, copy, reach)
        k = slopes[0][1]
        if k < 0.0:
            reach = min(reach, 0.99 * self.foot_radius(item) / -k)
        bored = slopes[-1][1] if len(slopes) > 1 else 0.0
        return self.round_side_prism(chain, item, copy, reach, (k * reach, bored * reach))

    def round_side_prism(
        self, chain: Chain, item: Item, copy: Instance, reach: float, spread: tuple[float, float] = (0.0, 0.0)
    ) -> tuple[str, Vec, Vec]:
        """Standing round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fifth
        part), as a cylinder there: its foot, a rod as wide as its -end (less its ring's bore: what it stands on shows
        there; ``spread`` wider at its foot, following its side: :meth:`side_prism`), from ``reach`` behind its point
        to it, and itself from there out, its far end its +end."""
        k, w, u = copy.index, copy.origin, copy.normal
        shape = Shape.of_profile(_profile(item))
        end = turned_extremes(shape, False)
        if end is None:
            raise PlanError("it has no flat -end to stand on", item=item.id)
        _, inner, outer = end
        tool = _revolve(chain, item, copy, _carried(_profile(item), inner, outer, reach, spread))
        if turned_extremes(shape, True) is not None:
            chain.name(item.id, k, "+end", Ref(tool, "top"))
        # Its foot's side is its side too: where it meets what it stands on is its joint (edges.md, "joint").
        chain.name(item.id, k, "side", Ref(tool, "side"))
        (_, _), (widest, top) = shape.box()
        lo, hi = _bounds_of_cylinder(add(w, u, -reach), u, max(widest, outer + spread[0]), reach + top)
        return tool, lo, hi

    def body_tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, dome_cut: bool
    ) -> str:
        return _revolution(chain, item, copy)

    def rim_sections(self, ctx: Context, item: Item, copy: Instance, which: str, size: float,
                     bevel: bool) -> list[list[list[float]]] | None:  # fmt: skip
        """Where a side next to the end is an arc (5.12): OpenCascade's bevel there lies its size off the edge by a
        chord, its legs the definitions' by the arc's length, and its own surface is a spline."""
        shape = Shape.of_profile(_profile(item))
        top = which == "top"
        rims = turned_rims(shape, top)
        if not rims or which not in ("top", "bottom"):
            return None
        height = (turned_extremes(shape, top) or (0.0, 0.0, 0.0))[0]
        if not any(isinstance(q, Arc) and any(fs.dist(e, (rim, height)) <= 1e-9 for e in q.ends())
                   for q in shape.pieces for rim in rims):  # fmt: skip
            return None
        found = []
        for rim in rims:
            points = _rim_section(shape, top, rim, size, bevel)
            if points is None or min(p[0] for p in points) < 0.0 or not _ring_clear(ctx, item, copy, points):
                return None
            found.append(points)
        return found

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        return _turned_rims(chain, queries, target, copy, which)


ENTRY = Revolution()

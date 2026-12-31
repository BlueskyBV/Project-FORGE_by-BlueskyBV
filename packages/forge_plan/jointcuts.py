"""A bevelled joint of what stands with sharp corners on a ball or on a rod's side, made of its walls' own sections and
joined to the part (V2-stage4.md, 5.16).

Where a wall's plane meets a ball, the bevel between them is the same all round the line through the ball's centre
square to the wall; between a rod's side and a wall square to its axis, all round the axis, and along a wall that runs
along the rod, all along it. What each two walls across from each other leave under their bevels is such a section
turned about its line (pushed along the rod), and what the joint bevelled leaves, near its foot, is where they all are:
at a corner of the foot, where one wall's bevel runs into the next's. All of that but the bevels' own fill is in what
stands there or in what it stands on already. The mirror image of a cut's rim's (:mod:`forge_plan.curvedrims`).
OpenCascade made no bevel of many such joints where a wall meets the ball at a wide angle (a block 36 mm by 12 on a dome
40 mm across, 2 mm: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-first part), nor where the foot's own upright
edges are bevelled (its eighty-second part): eight walls then, by fours of two.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from forge_numeric import scalar as fs
from forge_spec.draft import EdgeSet, Item
from forge_spec.geometry import BallFace, SideFace
from forge_spec.outline import Shape, rounded
from forge_spec.placement import Instance
from forge_spec.values import Value

from .edges import runs
from .items.plan import PLAN
from .rimcuts import pushed_flare, turned_flare
from .rims import Walls, mouth_walls
from .tools import Context
from .write import Box, Chain, Vec, add, box_round, scale, unit

__all__ = ["Foot", "joint_flares"]

#: A section's point: how far from the ball's centre or the rod's axis, how far along the walls' way out.
Section = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class _Flares:
    """What each two walls leave under their bevels: those to be turned (about the line along their way out through the
    ball's centre, or the rod's axis) and those to be pushed along the rod; how far from the centre or the axis, the
    foot's way out, all of it begins and ends; how ``wide`` the bevels reach from the foot's point, and from where to
    where along its two coordinates."""

    turned: tuple[tuple[Walls, Section], ...]
    pushed: tuple[tuple[Walls, Section], ...]
    begin: float
    end: float
    wide: float
    reach: tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class Foot:
    """One copy's: its walls' sections (``flares``) about ``centre`` (the ball's, the rod's axis's nearest point), the
    way ``out`` of its foot there and the ways its foot's two coordinates go (``across``); and the box round its
    bevels."""

    copy: Instance
    centre: Vec
    out: Vec
    across: tuple[Vec, Vec]
    flares: _Flares
    box: Box

    def tool(self, chain: Chain, key: str, item: str) -> str:
        """All of what they leave, in one."""
        found, made = self.flares, ""
        if not found.pushed:  # on a ball: the side its foot is on
            made = chain.cylinder(f"{key}.under", add(self.centre, self.out, found.begin), self.out, 4.0 * found.wide,
                                  found.end - found.begin, item=item)  # fmt: skip
        for k, (two, points) in enumerate((*found.turned, *found.pushed)):
            way = add(scale(self.across[0], two.normal[0]), scale(self.across[1], two.normal[1]), 1.0)
            if k < len(found.turned):
                flare = turned_flare(chain, f"{key}.{k}", self.centre, self.out, way, points, item)
            else:
                flare = pushed_flare(chain, f"{key}.{k}", self.centre, self.out, way, two.run, points, item)
            made = chain.boolean(f"{key}.flared.{k}", "intersect", [made, flare], item=item) if made else flare
        return made


def joint_flares(ctx: Context, item: Item) -> tuple[Item, Item, list[Foot]] | None:
    """What a bevel of a joint leaves by each copy's foot, with what stands there and what it stands on; None where it
    isn't made so: not a bevel, on another kind of face, a foot that isn't a convex outline of straight walls, moved
    otherwise than with what it is on, or a bevel that doesn't fit."""
    edges, value = item.get("edges"), item.get("size")
    if not PLAN[item.kind].bevel or not isinstance(edges, EdgeSet) or edges.which != "joint" or not isinstance(value, Value):
        return None
    target, meets = ctx.items.get(edges.of), ctx.items.get(edges.where_meets or "")
    if target is None or meets is None:
        return None
    for standing, host in ((target, meets), (meets, target)):
        copies = [c for c in ctx.layout.instances.get(standing.id, []) if c.host is not None and c.host[0] == host.id]
        if copies:
            break
    else:
        return None
    bevelled = _corners(ctx, standing.id)
    if bevelled is None:
        return None
    feet = [_foot(ctx, item, standing, copy, value.made_in("mm"), bevelled) for copy in copies]
    found = [foot for foot in feet if foot is not None]
    return (standing, host, found) if len(found) == len(copies) else None


def _corners(ctx: Context, standing: str) -> float | None:
    """How far a bevel of its upright edges cuts the corners of a foot (0 where they are sharp), whichever of the two is
    drafted first: round its foot the joint's bevel runs round what is left (5.5); None where they are round, or
    something else is."""
    found = 0.0
    for other in ctx.spec.items:
        edges = other.get("edges")
        if not isinstance(edges, EdgeSet) or edges.of != standing or edges.which == "joint" or not (
                {"along", "foot"} & runs(edges.which, ctx.layout.instances.get(standing, ()))):  # fmt: skip
            continue
        size = other.get("size")
        if edges.which != "vertical" or found or not PLAN[other.kind].bevel or not isinstance(size, Value):
            return None
        found = size.made_in("mm")
    return found


def _foot(ctx: Context, item: Item, standing: Item, copy: Instance, size: float, bevelled: float) -> Foot | None:
    from forge_spec.items.checks import SPEC_CHECKS
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import curved_named, height_of, turned_outline

    face, n, height = ctx.face(copy), copy.normal, height_of(standing)
    if copy.direction is not None or height is None:
        return None
    tall = min(height[0], SPEC_CHECKS[standing.kind].straight_side(standing) or math.inf)
    named = standing
    before = after = math.inf  # how far it is from the rod's ends
    if isinstance(face, SideFace) and face.outward and face.half is None:
        e2 = face.frame.n  # its axis, where it is
        e1 = (e2[1] * n[2] - e2[2] * n[1], e2[2] * n[0] - e2[0] * n[2], e2[0] * n[1] - e2[1] * n[0])
        axes = (face.reference[0], face.axis)
        before = sum((copy.origin[k] - face.frame.origin[k]) * e2[k] for k in range(3))
        after = face.length - before
    elif isinstance(face, BallFace) and copy.face_axes is not None and copy.face_axes[0] != copy.face_axes[1]:
        axes = copy.face_axes
        e1, e2 = unit(f"+{axes[0]}"), unit(f"+{axes[1]}")
        if copy.frame is not None:
            e1, e2 = copy.frame.vector(e1), copy.frame.vector(e2)
        named = curved_named(standing, axes, face.up[1])
    else:
        return None
    foot = turned_outline(named, ctx.layout, axes) or SOLVE[standing.kind].turned_shape(named, ctx.layout, axes)
    if foot is None:
        sizes = SOLVE[standing.kind].turnable(named, ctx.layout, axes)
        if sizes is None or sizes[2] > 0.0:
            return None
        foot = Shape.rect((0.0, 0.0), (sizes[0], sizes[1]))
    if bevelled:
        cut = rounded(foot, bevelled, True)
        if cut is None:
            return None
        foot = cut
    walls, radius = mouth_walls(foot, size), face.radius
    found = None if walls is None else _sections(walls, size, radius, isinstance(face, SideFace))
    if found is None:
        return None
    # All it leaves but the bevels' fill is in what stands there, or in the ball (the rod): not in its hollow, nor past a
    # dome's flat face, or the rod's ends.
    (lo1, lo2), (hi1, hi2) = found.reach
    if found.begin < max(0.05 * radius, radius - face.wall) or found.end > radius + tall - 1e-6 \
            or hi2 > after - 1e-6 or -lo2 > before - 1e-6:  # fmt: skip
        return None
    if isinstance(face, BallFace) and face.dome:
        lean = fs.acos(min(1.0, max(-1.0, sum(n[k] * face.frame.n[k] for k in range(3)))))
        if lean + fs.acos(min(found.begin / radius, 1.0)) > math.pi / 2:
            return None
    centre = add(copy.origin, n, -radius)
    lo, hi = box_round([add(add(add(centre, n, h), e1, a), e2, b)
                        for h in (found.begin, found.end) for a in (lo1, hi1) for b in (lo2, hi2)])  # fmt: skip
    return Foot(copy, centre, n, (e1, e2), found, Box(lo, hi, item.id, -1))


#: Where a wall's bevel starts and ends, each how far from the centre (the axis) and how far along the wall's way out: up
#: the wall, and on the ball (the rod).
_Bevel = tuple[tuple[float, float], tuple[float, float]]


def _sections(walls: Sequence[Walls], size: float, radius: float, side: bool) -> _Flares | None:
    """What each two walls leave under their bevels. None for walls at a slant to a rod, or a bevel that runs round past
    the middle of the ball."""
    lines: list[tuple[tuple[float, float], float]] = []  # each bevel's edge on the ball: its way out, how far out
    turned: list[tuple[Walls, list[_Bevel]]] = []
    pushed: list[tuple[Walls, list[_Bevel]]] = []
    top = 0.0
    for two in walls:
        along = side and abs(two.normal[0]) > 1.0 - 1e-12  # its walls run along the rod
        if side and not along and abs(two.normal[1]) < 1.0 - 1e-12:
            return None
        bevels = []
        for way, far in ((1.0, two.half + two.middle), *(() if two.one else ((-1.0, two.half - two.middle),))):
            bevel = _bevel(far, size, radius, side and not along)
            if bevel is None:
                return None
            bevels.append(bevel)
            lines.append(((way * two.normal[0], way * two.normal[1]), bevel[1][1]))
            top = max(top, bevel[0][0])
        (pushed if along else turned).append((two, bevels))
    outer = _meeting(lines)
    if outer is None:
        return None
    # The lowest of it, where the bevels' edges on the ball (the rod) meet round the foot.
    lowest = radius * radius - max(p[0] * p[0] + (0.0 if side else p[1] * p[1]) for p in outer)
    if lowest <= 0.0:
        return None
    begin, end = math.sqrt(lowest) - 0.1 * size, top + 0.05 * size
    wide = max(fs.hypot(*p) for p in outer)
    # Those turned go on out past all the rest, each to a height of its own (as a cut's rim's do).
    out = fs.hypot(end, wide)
    return _Flares(
        tuple((two, _section(bevels, two, (0.9 - 0.05 * k) * begin, out + (0.5 + 0.25 * k) * size))
              for k, (two, bevels) in enumerate(turned)),
        tuple((two, _section(bevels, two, begin, end + size)) for two, bevels in pushed), begin, end, wide,
        ((min(p[0] for p in outer), min(p[1] for p in outer)), (max(p[0] for p in outer), max(p[1] for p in outer))))  # fmt: skip


def _bevel(far: float, size: float, radius: float, straight: bool) -> _Bevel | None:
    """The bevel between a wall ``far`` out and a ball or a rod seen along its axis (a circle: its size round it), or a
    rod's side seen square to its axis (``straight``: a line)."""
    if straight:
        return (radius + size, far), (radius, far + size)
    if not -radius < far < radius:
        return None
    turn = fs.asin(far / radius) + size / radius
    if turn >= math.pi / 2:
        return None
    s, c = fs.sincos(turn)
    return (math.sqrt(radius * radius - far * far) + size, far), (radius * c, radius * s)


def _meeting(lines: Sequence[tuple[tuple[float, float], float]]) -> list[tuple[float, float]] | None:
    """Where each two lines (their way out, how far out) next to each other round the foot meet."""
    ranked = sorted(lines, key=lambda line: fs.atan2(line[0][1], line[0][0]))
    found = []
    for (n, a), (m, b) in zip(ranked, [*ranked[1:], ranked[0]], strict=True):
        square = n[0] * m[1] - n[1] * m[0]
        if square <= 1e-9:
            return None
        found.append(((a * m[1] - b * n[1]) / square, (n[0] * b - m[0] * a) / square))
    return found


def _section(bevels: Sequence[_Bevel], two: Walls, low: float, high: float) -> Section:
    """Two walls' (one's: straight on its other side), from ``low`` to ``high``: from under the first wall out to its
    bevel's edge on the ball, up the bevel and on by the same line, and down the other side so; where the two lines
    meet under ``high``, no higher."""

    def slope(bevel: _Bevel) -> float:  # how far in the bevel's line goes for each mm up
        (up, wall), (down, foot) = bevel
        return (foot - wall) / (up - down)

    (_, wall), (down, foot) = bevels[0]
    k = slope(bevels[0])
    if two.one:
        back, j, base = two.half - two.middle, 0.0, low
    else:
        (_, back_wall), (base, back) = bevels[1]
        j = slope(bevels[1])
    peak = (foot + back + k * down + j * base) / (k + j)
    top = [(peak, foot - k * (peak - down))] if peak <= high else [
        (high, foot - k * (high - down)), (high, j * (high - base) - back)]  # fmt: skip
    return ((low, wall), (down, foot), *top, *(((low, -back),) if two.one else ((base, -back), (low, -back_wall))))

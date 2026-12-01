"""What the planner writes for a revolution: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
revolution's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs
from forge_spec.draft import Item, Profile
from forge_spec.outline import Shape, turned_extremes, turned_rim_slopes, turned_rims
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
    return chain.revolve(_id(item.id, k, "body"), outline, axis, item=item.id)


def _carried(profile: Profile, inner: float, outer: float, reach: float, spread: float = 0.0) -> Profile:
    """Its half outline with its foot carried ``reach`` below its -end (V2-stage4b-0c.md 3.5, revision 28, step 4's
    thirty-fifth part): the -end's piece, from one of its rims to the other at height 0, gone down from the first
    straight to ``-reach``, across, and up to the second, so that its sides run on down from their rims, a rod or a
    tube as wide, turned with it in one revolve (made apart, a rod's seam lies elsewhere than the revolve's, and
    OpenCascade joining their faces round it after a subtract held the part 4 root 2 mm loosely: a flange on a dome);
    its outer rim's ``spread`` further out there, following its side (its thirty-ninth part), a straight side one line
    on down (two, OpenCascade cutting a spire's from a cone held it 0.127 mm loosely)."""
    rims = {(inner, 0.0), (outer, 0.0)}
    here = profile.start
    segments = list(profile.segments)

    def out(x: float) -> float:
        return x + spread if abs(x - outer) <= 1e-9 else x

    for n, seg in enumerate(segments):
        ends = {(round(here[0], 9), round(here[1], 9)), (round(seg.to[0], 9), round(seg.to[1], 9))}
        if seg.centre is None and ends == {(round(a, 9), round(b, 9)) for a, b in rims}:
            down = [replace(seg, to=(out(here[0]), -reach)), replace(seg, to=(out(seg.to[0]), -reach)), seg]
            carried = replace(profile, segments=(*segments[:n], *down, *segments[n + 1:]))
            return _straightened(carried, (outer, 0.0)) if spread != 0.0 else carried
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
        if abs(cross) > 1e-9 * size or after == 0:
            return profile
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
        """Where its side leaves its -end's outer rim other than square (V2-stage4b-0c.md 3.5, revision 28, step 4's
        thirty-ninth part), its foot following it as a cone's its taper, carried :data:`_TAPER_PAST` past where it
        meets the side all round, as a cone's is (the smaller root of ``(1 + k^2) d^2 - 2 (radius - b k) d + b^2``: its
        -end's radius ``b``, its side's ``k`` there); None where it leaves it square, or doesn't meet it."""
        k = _slope(item)
        if k == 0.0:
            return None
        base = self.foot_radius(item)
        near = radius - base * k
        disc = near * near - (1.0 + k * k) * base * base
        if near <= 0.0 or disc < 0.0:
            return None
        return (near - math.sqrt(disc)) / (1.0 + k * k) + _TAPER_PAST

    def side_prism(self, chain: Chain, item: Item, copy: Instance, reach: float) -> tuple[str, Vec, Vec]:
        """Round a side or on a cone's side: as on a ball (:meth:`round_side_prism`), but where its side leaves its
        -end's outer rim other than square, its foot following it, the cone along its tangent there (its thirty-ninth
        part: a flaring one's to short of its apex)."""
        k = _slope(item)
        if k < 0.0:
            reach = min(reach, 0.99 * self.foot_radius(item) / -k)
        return self.round_side_prism(chain, item, copy, reach, k * reach)

    def round_side_prism(
        self, chain: Chain, item: Item, copy: Instance, reach: float, spread: float = 0.0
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
        lo, hi = _bounds_of_cylinder(add(w, u, -reach), u, max(widest, outer + spread), reach + top)
        return tool, lo, hi

    def body_tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, dome_cut: bool
    ) -> str:
        return _revolution(chain, item, copy)

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        return _turned_rims(chain, queries, target, copy, which)


ENTRY = Revolution()

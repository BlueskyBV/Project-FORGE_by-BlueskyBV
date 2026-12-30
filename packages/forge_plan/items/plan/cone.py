"""What the planner writes for a cone: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
cone's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs
from forge_spec.draft import Item

from forge_plan.items.plan._edges import _rims
from forge_plan.items.plan._families import BodyPlan
from forge_plan.items.plan._shells import _span, _walls
from forge_plan.items.plan._tools import _bounds_of_cylinder, _id, _mm
from forge_plan.write import Box, Hollow, Ref, add, axis_of

if TYPE_CHECKING:
    from forge_spec.placement import Instance

    from forge_plan.items.plan._edges import Queries
    from forge_plan.tools import Context
    from forge_plan.write import Chain

Vec = tuple[float, float, float]

#: How far past where its foot, following its taper, meets a round side or a cone's side all round a cone standing
#: there is carried (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-seventh part: the solver and the judge have it
#: go on in at least so far before it would come out again).
_TAPER_PAST = 0.05


class Cone(BodyPlan):
    key = "cone"

    round_section = True

    def round_side_prism(
        self, chain: Chain, item: Item, copy: Instance, reach: float
    ) -> tuple[str, Vec, Vec]:
        """Standing on a ball (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-second part): its foot, a rod as wide
        as its base, from ``reach`` behind its point to it, and itself from there out to its length, its far end its
        +end (none where it comes to a point)."""
        k, w, u = copy.index, copy.origin, copy.normal
        base, top, long = _mm(item, "base_diameter"), _mm(item, "top_diameter"), _mm(item, "length")
        start = add(w, u, -reach)
        foot = chain.cylinder(_id(item.id, k, "foot"), start, u, base, reach, item=item.id)
        made = chain.cone(_id(item.id, k, "frustum"), w, u, base, top, long, item=item.id)
        tool = chain.boolean(_id(item.id, k, "carried"), "union", [made, foot], item=item.id)
        if top > 0.0:
            chain.name(item.id, k, "+end", Ref(made, "top"))
        # Its foot's side is its side too: where it meets what it stands on is its joint (edges.md, "joint").
        chain.name(item.id, k, "side", Ref(made, "lateral"), Ref(foot, "lateral"))
        lo, hi = _bounds_of_cylinder(start, u, max(base, top) / 2, reach + long)
        return tool, lo, hi

    def side_prism(self, chain: Chain, item: Item, copy: Instance, reach: float) -> tuple[str, Vec, Vec]:
        """Round a side or on a cone's side (revision 28, step 4's thirty-seventh part): itself, its foot following its
        taper from ``reach`` behind its point (a flared one's, narrowing, to short of where it would come to a point),
        one cone, out to its length, its far end its +end (none where it comes to a point); its side all one face, down
        to what it stands on, where its joint is."""
        k, w, u = copy.index, copy.origin, copy.normal
        base, top, long = _mm(item, "base_diameter"), _mm(item, "top_diameter"), _mm(item, "length")
        deep = reach if top <= base else min(reach, 0.99 * base * long / (top - base))
        start = add(w, u, -deep)
        wide = base + (base - top) * deep / long
        made = chain.cone(_id(item.id, k, "carried"), start, u, wide, top, deep + long, item=item.id)
        if top > 0.0:
            chain.name(item.id, k, "+end", Ref(made, "top"))
        chain.name(item.id, k, "side", Ref(made, "lateral"))
        lo, hi = _bounds_of_cylinder(start, u, max(wide, top) / 2, deep + long)
        return made, lo, hi

    def taper_reach(self, item: Item, radius: float) -> float | None:
        """Its foot following its taper, carried :data:`_TAPER_PAST` past where it meets the side all round, the
        smaller root of ``(1 + k^2) d^2 - 2 (radius - b k) d + b^2`` (its base's radius ``b``, its taper ``k``), short
        of where a widening one would come out of it again, the larger: carried to a rod's axis, a steep one's foot
        hung out past the rod's sides (a fuzz's, round a tube); past where it meets a cone's side, out past its end
        (one near it). None where it doesn't meet it (the solver's and the judge's UNABLE)."""
        base, top, long = _mm(item, "base_diameter") / 2, _mm(item, "top_diameter") / 2, _mm(item, "length")
        k = (base - top) / long
        near = radius - base * k
        disc = near * near - (1.0 + k * k) * base * base
        if near <= 0.0 or disc < 0.0:
            return None
        return (near - math.sqrt(disc)) / (1.0 + k * k) + _TAPER_PAST

    def foot_radius(self, item: Item, depth: float = 0.0) -> float:
        """Its foot's radius ``depth`` behind its point, following its taper (a flared one's no less than its base's:
        how far it reaches round is from its base)."""
        base, top, long = _mm(item, "base_diameter"), _mm(item, "top_diameter"), _mm(item, "length")
        return max(base, base + (base - top) * depth / long) / 2

    def body_tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, dome_cut: bool
    ) -> str:
        k, o, u = copy.index, copy.origin, copy.normal
        base, top, long = (
            _mm(item, "base_diameter"),
            _mm(item, "top_diameter"),
            _mm(item, "length"),
        )
        from forge_plan.seams import cone_motion

        turn = cone_motion(ctx, item.id, k, o, u, min(base, top) / 2)
        if turn is not None:
            chain.seams[(item.id, k)] = turn
        made = chain.cone(_id(item.id, k, "cone"), o, u, base, top, long, item=item.id)
        tool = chain.seamed(made, (item.id, k), item=item.id)
        if top > 0.0:
            chain.name(item.id, k, "+end", Ref(made, "top"))
        chain.name(item.id, k, "-end", Ref(made, "base"))
        chain.name(item.id, k, "side", Ref(made, "lateral"))
        chain.add_box(
            Box(*_bounds_of_cylinder(o, u, max(base, top) / 2, long), item.id, k)
        )
        return tool

    def hollow_tool(
        self,
        chain: Chain,
        shell: Item,
        body: Item,
        copy: Instance,
        cavity: tuple[Vec, Vec] | None,
    ) -> str:
        """A hollowed cone's hollow (shell.md, "cone"): a cone of its own, its side ``thickness`` in from the cone's
        square to it (its radius the cone's less the thickness times the side's slant over the cone's length), its ends
        each wall in from the cone's."""
        key = (body.id, copy.index)
        t = _mm(shell, "thickness")
        # Standing on a ball, made upright and moved (revision 28, step 4's thirty-sixth part): its hollow so too.
        moved = key in chain.motions and copy.local is not None and copy.direction is None
        o, u = (copy.local.origin, copy.local.normal) if moved and copy.local is not None else (copy.origin, copy.normal)
        r0, r1, long = _mm(body, "base_diameter") / 2, _mm(body, "top_diameter") / 2, _mm(body, "length")
        walls = _walls(shell, {"+end": "-end", "-end": "+end"})
        slant = fs.hypot(long, r1 - r0) / long
        start, end = walls["-end"], long - walls["+end"]
        if r1 <= 0.0:  # it comes to a point, and so does its hollow, below it
            walls, end = {**walls, "+end": 0.0}, long * (1.0 - t * slant / r0)

        def radius(s: float) -> float:
            return r0 + (r1 - r0) * s / long - t * slant

        bottom, top = radius(start), radius(end) if r1 > 0.0 else 0.0
        step = f"{shell.id}.{copy.index}.hollow"
        tool = chain.cone(step, add(o, u, start), u, 2 * bottom, 2 * top, end - start, item=shell.id)
        chain.name(body.id, copy.index, "inner side", Ref(step, "lateral"))
        if walls["-end"] > 0.0:
            chain.name(body.id, copy.index, "inner -end", Ref(step, "base"))
        if walls["+end"] > 0.0:
            chain.name(body.id, copy.index, "inner +end", Ref(step, "top"))
        widest = max(bottom, top)
        lo, hi = _span(add(o, u, start), u, 0.0, end - start, {a: widest for a in "xyz" if a != axis_of(u)})
        chain.hollows[key] = Hollow(lo, hi, widest)
        if moved:
            from forge_plan.moved import transform_params

            motion = chain.motions[key][2]
            tool = chain.step(f"{step}.moved", "transform", transform_params(motion), item=shell.id, inputs=(tool,))
            moved_lo, moved_hi = motion.box(lo, hi)
            chain.cut_box(Box(moved_lo, moved_hi, shell.id, copy.index))
            return tool
        chain.cut_box(Box(lo, hi, shell.id, copy.index))
        return tool

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        return _rims(chain, queries, target, copy, which, open_faces, part)

    def outer_rim(self, target: Item, end: str) -> float:
        return _mm(target, "top_diameter" if end == "+end" else "base_diameter") / 2


ENTRY = Cone()

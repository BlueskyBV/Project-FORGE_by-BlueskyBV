"""The joint of what leans on a flat face, and a leaning hole's rim, rounded or bevelled: how big that may be, and what
it would run into (docs/definitions/edges.md, "A leaning item's edges"; V2-stage4b-0d1.md, 6). A leaf of the ``checks`` role, as
``_common`` is.

All of a leaning item's foot is on its face (the solver asks about one that
isn't), so its joint is the whole outline of its foot, with an inside corner
all round it: narrower than a right angle on the side it leans towards, as
wide as it is past one on the other. A ball in a corner between two faces
``w`` apart rests ``r / tan(w / 2)`` from the edge on both: ``r tan(45° +
tilt/2)`` on the side it leans towards, ``r tan(45° - tilt/2)`` on the other,
``r`` on a box's other two. A round one's foot is an ellipse, and the ball
rests on the face along another (:class:`Reach`). A leaning hole's rim is the
same corner turned over, the material's where the joint's is the air's: the
ball is in the material, resting on the face from under it, and as much
narrower a corner on the side the hole leans away from.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from forge_numeric import scalar as fs

from forge_spec.draft import EdgeSet, Item, On, PartSpec
from forge_spec.geometry import EPS, FlatFace, SideFace, shapes_overlap
from forge_spec.items.checks._common import (
    SLIVER,
    Collect,
    _asked,
    _copies_near,
    _rounded_edges,
    _spreads,
    _unmoved,
    _unrolled,
    coming_out,
    cut_rounding_limit,
    joint_buried,
)
from forge_spec.lean import Lean, ellipse, lean_of, leaning
from forge_spec.outline import Shape, pieces_apart
from forge_spec.placement import Instance, Layout, height_of, mm
from forge_spec.problems import pointer
from forge_spec.values import Value

__all__ = ["Reach", "check_leaning", "leaning_joint"]


def leaning_joint(spec: PartSpec, target: Item, meets: str | None) -> tuple[Item, Item] | None:
    """The item that leans and the one it leans on, where a joint between two is its; None where neither leans on the
    other."""
    other = spec.item(meets) if meets is not None else None
    if other is None:
        return None
    for standing, host in ((target, other), (other, target)):
        on = standing.get("on")
        if isinstance(on, On) and on.item == host.id:
            return (standing, host) if leaning(standing) else None
    return None


@dataclass(frozen=True)
class Reach:
    """How far a rounding (a bevel) of a leaning item's joint reaches: ``half``, a box's half sizes along its lean and
    across it, or a round one's radius twice (``round``); ``height``, its length along its own axis from its point."""

    lean: Lean
    half: tuple[float, float]
    round: bool
    height: float
    bevel: bool
    #: The way it leans in its corner, in the face's coordinates: a hole's rim's, the other way than the hole does.
    way: tuple[float, float]

    def beyond(self, size: float) -> tuple[float, float, float]:
        """How far it runs out over the face from the foot's edge: where it leans towards, away from there, and at its
        sides (a round one's, along its axes)."""
        if self.bevel:
            return size, size, size
        c, s = self.lean.c, self.lean.s
        return size * (1.0 + s) / c, size * (1.0 - s) / c, size

    def foot(self) -> Shape:
        """Its foot's outline on the face, about its point."""
        return self._shape(0.0, 0.0, 0.0)

    def band(self, size: float, more: float = 0.0) -> Shape:
        """What the foot and its rounding cover of the face, about its point: a box's, a rectangle (its corners square: no
        round there runs out as far); a round one's, the ellipse the ball rests along; and ``more`` past it."""
        ahead, behind, aside = self.beyond(size)
        return self._shape(ahead + more, behind + more, aside + more)

    def _shape(self, ahead: float, behind: float, aside: float) -> Shape:
        along, across = self.half[0] / self.lean.c, self.half[1]
        middle = (ahead - behind) / 2
        w1, w2 = self.way
        if self.round:
            shape = ellipse(along + (ahead + behind) / 2, across + aside, self.way)
            return shape.moved(middle * w1, middle * w2)
        return Shape.rect((middle, 0.0), (along + (ahead + behind) / 2, across + aside)).turned(w1, w2)

    def up(self, size: float) -> float:
        """How far along its axis from its point its side must go for the rounding to end on it, at the highest."""
        ahead, behind, aside = self.beyond(size)
        c, tan = self.lean.c, self.lean.tan
        if self.round:
            return size / c + (self.half[0] + size) * tan
        # A box's side where it leans towards starts as far up its axis as it is out from it, times the tilt's tan. On its
        # other two sides the rounding's end is a line along the face, ``aside`` over it, highest up them there too.
        return max(ahead + self.half[0] * tan, behind - self.half[0] * tan, aside / c + self.half[0] * tan)

    def fits(self, size: float) -> bool:
        """Whether a ball that big rolls all round it at all: a round one's foot bends more tightly than a big ball does
        where it leans."""
        return not self.round or self.bevel or size * (1.0 - self.lean.c) < self.half[0] * self.lean.c - EPS


def _reach(standing: Item, axes: tuple[str, str], layout: Layout, bevel: bool) -> Reach | None:
    from forge_spec.items.solve import SOLVE

    lean = lean_of(standing, axes)
    if lean is None:
        return None
    if SOLVE[standing.kind].cut:
        parts, deep = SOLVE[standing.kind].outline(standing, layout, axes), cut_rounding_limit(standing, layout, rim=True)
        if len(parts) != 1 or not parts[0].disc:
            return None
        radius = parts[0].half[0]
        return Reach(lean, (radius, radius), True, math.inf if deep is None else deep, bevel, (-lean.way[0], -lean.way[1]))
    rises = height_of(standing)
    if rises is None:
        return None
    sizes = SOLVE[standing.kind].turnable(standing, layout, axes)
    if sizes is not None:
        half = (sizes[0], sizes[1]) if lean.along_first else (sizes[1], sizes[0])
        return Reach(lean, half, False, rises[0], bevel, lean.way)
    parts = SOLVE[standing.kind].outline(standing, layout, axes)
    if len(parts) != 1 or not parts[0].disc:
        return None
    return Reach(lean, (parts[0].half[0], parts[0].half[0]), True, rises[0], bevel, lean.way)


def _most(holds: Callable[[float], bool], up_to: float) -> float:
    """The biggest size that holds, of those from none up."""
    low, high = 0.0, up_to
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if holds(middle) else (low, middle)
    return low


def check_leaning(spec: PartSpec, item: Item, standing: Item, host: Item, size_name: str, layout: Layout,
                  at: str, c: Collect) -> None:  # fmt: skip
    """A fillet (a chamfer) of where ``standing`` leans on ``host``, or of its rim, where it is a leaning hole in it:
    whether Forge makes it, whether it fits, and what it would run into."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _in_its_axes, _outline_fields, _place_values

    bevel, size_value, cut = size_name == "size", item.get(size_name), SOLVE[standing.kind].cut
    where = f"round {standing.id}'s rim" if cut else f"where {standing.id} meets {host.id}"
    beside, top = _own_roundings(spec, item, standing)
    if beside is not None:
        c.add("unable", at + pointer("edges"),
              f"{beside} rounds or bevels edges of {standing.id} that run into its joint, aslant: Forge doesn't "
              f"round where a leaning {standing.kind} meets its face beside them yet")  # fmt: skip
        return
    if not cut and joint_buried(spec, item, standing, host.id, layout, at, c):
        return
    for copy in layout.instances.get(standing.id, ()):
        if copy.host is None or copy.host[0] != host.id:
            continue
        found = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
        if not isinstance(found, FlatFace):
            continue  # (nothing leans on another)
        moved = found.local is not None
        face = _in_its_axes(standing, found.upright())
        reach = _reach(standing, face.axes, layout, bevel)
        if reach is None:
            continue
        if reach.round and bevel:
            c.add("unable", at + pointer("edges"),
                  f"{standing.id} is round and leans: the angle between its side and the face changes all round where they "
                  "meet, and Forge rounds that edge but doesn't bevel it yet")  # fmt: skip
            return
        if not isinstance(size_value, Value):
            return
        size = mm(size_value)
        here = face.frame.on(_unmoved(copy, moved).origin)
        limit, why, over = _limit(reach, face, here, top)
        rises = height_of(standing)
        fields = _outline_fields(standing) if over else (rises[1] if rises is not None else "depth",)
        values = [*(layout.values_of(face.sources) if over else ()), *(standing.get(name) for name in fields),
                  *(_place_values(standing) if over else ()), standing.get("tilt")]  # fmt: skip
        if size > limit - EPS:
            most = f"less than {limit:.4g} mm: {why} leaves no more" if limit > EPS else f"none does: {why} leaves it nothing"
            c.problem("cant", at + pointer(size_name),
                      f"a {size:g} mm {item.kind} doesn't fit {where}, leaning {reach.lean.tilt:g}\u00b0 ({most})",
                      size_value, *values)  # fmt: skip
            return
        if size > limit - SLIVER:
            c.problem("cant", at + pointer(size_name),
                      f"a {size:g} mm {item.kind} {where} leaves less than {SLIVER:g} mm of what it ends on, too narrow to "
                      f"measure a size by: at most {limit - SLIVER:.4g} mm", size_value, *values)  # fmt: skip
            return
        if _runs_into(spec, item, standing, host, copy, found, face, reach, size, moved, here, layout, at, c):
            return
        if not cut and _on_its_sides(spec, item, standing, copy, reach, size, layout, at, c):
            return
        mine = reach.band(size).moved(*here)
        for other in layout.instances.get(standing.id, ()):
            if other.host != copy.host or other.index <= copy.index:
                continue
            there = face.frame.on(_unmoved(other, moved).origin)
            if shapes_overlap(mine, reach.band(size).moved(*there)):
                if cut:
                    c.problem("question", at + pointer("edges"),
                              f"the rims of copies {copy.index + 1} and {other.index + 1} of {standing.id}, each rounded "
                              f"{size:g} mm, would run into each other: should they be further apart, or the rounding "
                              "smaller?", size_value, *_place_values(standing))  # fmt: skip
                elif shapes_overlap(reach.foot().moved(*here), reach.foot().moved(*there)):
                    c.problem("unable", at + pointer("edges"),
                              f"copies {copy.index + 1} and {other.index + 1} of {standing.id} run into each other where they "
                              f"lean on {host.id}: Forge doesn't round the joint round both yet", size_value,
                              *_place_values(standing))  # fmt: skip
                else:
                    _copies_near(item, standing, host, copy, other, size, bevel, at, c)
                return


def _limit(reach: Reach, face: FlatFace, here: tuple[float, float], top: float) -> tuple[float, str, bool]:
    """How big its rounding may be, what leaves no more, and whether that is the face beyond its foot. ``top``: how much
    of its side at its far end isn't there (rounded)."""
    up_to = 4 * max(face.half)
    over = _most(lambda x: face.holds(reach.band(x), here), up_to)
    high = _most(lambda x: reach.up(x) <= reach.height - top, up_to)
    turns = _most(reach.fits, up_to)
    limit = min(over, high, turns)
    if over <= limit:
        return limit, "the face beyond its foot" if reach.way == reach.lean.way else "the face beyond its rim", True
    return limit, "its side" if high <= limit else "how tightly its edge bends where it leans", False


def _own_roundings(spec: PartSpec, item: Item, standing: Item) -> tuple[str | None, float]:
    """What else rounds the leaning item's own edges: the first that rounds edges running into its joint, if any does, and
    how far down its side from its far end a rounding of its top runs."""
    top = 0.0
    for other in spec.items:
        edges = other.get("edges")
        if other is item or not isinstance(edges, EdgeSet) or edges.of != standing.id or edges.which == "joint":
            continue
        if edges.which != "top":
            return other.id, 0.0
        value = other.get("size") or other.get("radius")
        top = max(top, mm(value) + EPS if isinstance(value, Value) else 0.0)
    return None, top


def _runs_into(spec: PartSpec, item: Item, standing: Item, host: Item, copy: Instance, found: FlatFace, face: FlatFace,
               reach: Reach, size: float, moved: bool, here: tuple[float, float], layout: Layout, at: str,
               c: Collect) -> bool:  # fmt: skip
    """What is on the face round the foot, or cut into it there, or coming out there, within the rounding: asked about, as
    for one standing square (:func:`~._common.joint_reached_into`). Whether it asked."""
    from forge_spec.placement import _in_its_axes, _place_values, _print_of

    assert copy.host is not None
    foot = reach.foot().moved(*here)
    there: list[tuple[Item, Instance, list[Shape], str, float]] = []
    for other in spec.items:
        if other.id == standing.id:
            continue
        spread, _ = _spreads(spec, other)
        for inst in layout.instances.get(other.id) or []:
            if inst.host != copy.host:
                continue
            point = face.frame.on(_unmoved(inst, moved).origin)
            covers = _print_of(other, inst.index, _in_its_axes(other, face), point, layout)
            shapes = [covers.shape] if covers.shape is not None else [
                Shape.disc(p.centre, p.half[0]) if p.disc else Shape.rect(p.centre, p.half)
                for p in covers.parts if p.half[0] > EPS and p.half[1] > EPS]  # fmt: skip
            there.append((other, inst, [q.moved(*point) for q in shapes], "on", spread))
    if not moved:
        there += [(other, inst, shapes, "coming out on", 0.0)
                  for other, inst, shapes in coming_out(spec, found, copy.host, layout)]  # fmt: skip
    bevel = item.get("size") is not None
    rim = item.get("edges")
    whose = (f"the foot of {standing.id}, whose joint" if isinstance(rim, EdgeSet) and rim.which == "joint"
             else f"the rim of {standing.id}, which")  # fmt: skip
    what = f"{whose} {item.id} {'bevels' if bevel else 'rounds'}"
    for other, inst, shapes, where, spread in there:
        band = reach.band(size, spread).moved(*here)
        if any(shapes_overlap(band, q) for q in shapes):
            _asked(item, other, inst.index, host, copy.host[2], size, bevel, at, c,
                   [*_place_values(other), *_place_values(standing)], what, where)  # fmt: skip
            return True
    for rounding, edge, extra in [] if moved else _rounded_edges(spec, item, found, copy.host, layout):
        if pieces_apart(foot.pieces, edge) < max(reach.beyond(size)) + extra - 1e-9:
            c.problem("question", at,
                      f"{what}, is within reach of where {rounding.id}'s {rounding.kind} starts on that face: the two "
                      f"would run into each other. Should it stand further from the edge, or the "
                      f"{'bevel' if bevel else 'rounding'} be smaller?", item.get("size" if bevel else "radius"),
                      rounding.get("size") or rounding.get("radius"), *_place_values(standing))  # fmt: skip
            return True
    return False


def _on_its_sides(spec: PartSpec, item: Item, standing: Item, copy: Instance, reach: Reach, size: float, layout: Layout,
                  at: str, c: Collect) -> bool:  # fmt: skip
    """What is on the leaning item's own sides, or cut into them, within the rounding running up them: asked about.
    Whether it asked."""
    from forge_spec.placement import _covered, _place_values

    upright = copy.local or copy
    high = reach.up(size)
    bevel = item.get("size") is not None
    for name, face in layout.faces.get((standing.id, copy.index), {}).items():
        for other in spec.items:
            if other.id == standing.id:
                continue
            spread, _ = _spreads(spec, other)
            for inst in layout.instances.get(other.id) or []:
                if inst.host != (standing.id, copy.index, name):
                    continue
                point = (inst.local or inst).origin
                along = sum((point[k] - upright.origin[k]) * upright.normal[k] for k in range(3))
                if along >= reach.height - EPS:
                    continue  # on its far end
                wide = math.inf
                if isinstance(face, FlatFace):
                    wide = max((fs.hypot(*p.half) + fs.hypot(*p.centre) for p in _covered(other, layout, face)), default=wide)
                elif isinstance(face, SideFace) and (flat := _unrolled(other, inst.local or inst, face, layout)) is not None:
                    wide = max(abs(x) for x in (flat[2].box()[0][1], flat[2].box()[1][1]))
                if along - wide - spread < high:
                    _asked(item, other, inst.index, standing, name, size, bevel, at, c,
                           [*_place_values(other), *_place_values(standing)],
                           f"the foot of {standing.id}, whose joint {item.id} {'bevels' if bevel else 'rounds'}")  # fmt: skip
                    return True
    return False

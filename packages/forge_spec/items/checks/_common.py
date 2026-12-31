"""What the spec checks of several kinds share (the ``checks`` role's leaf: it imports neither the kinds' modules, but for the registry when asked, nor ``checks.py``).

Moved from ``checks.py`` at stage 4b.0b's step 3, unchanged but for each
kind's branch, which is its own module's, and what another kind publishes,
asked of the registry.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Protocol

from forge_numeric import scalar as fs

from forge_spec.draft import (
    Choice,
    Counterbore,
    Countersink,
    EdgeRule,
    EdgeSet,
    Faces,
    Item,
    On,
    PartSpec,
    Place,
    Profile,
    Through,
)
from forge_spec.edge_names import (
    by_corners,
    by_faces,
    corners_of,
    faces_of,
    one_by_one,
    said,
)
from forge_spec.geometry import (
    EPS,
    BallFace,
    ConeFace,
    FlatFace,
    Footprint,
    Part,
    SideFace,
    _on_face,
    bbox,
    disc,
    rect,
    shapes_overlap,
)
from forge_spec.outline import (
    Arc,
    Line,
    Piece,
    Shape,
    corner_numbers,
    corners,
    inset,
    meet,
    moved_left,
    pieces_apart,
    rounded,
    rounded_at,
)
from forge_spec.placement import (
    Instance,
    Layout,
    _outline,
    edges_named,
    footing_values,
    height_of,
    made_by,
    mm,
)
from forge_spec.problems import pointer
from forge_spec.schema import FACE_AXES, KINDS
from forge_spec.values import Value
from forge_spec.words import NumberedBrief


class Collect(Protocol):
    """What a kind's check reports through: the spec checks' collector."""

    #: The brief the spec is drafted from.
    brief: NumberedBrief

    def fault(self, at: str, message: str) -> None: ...

    def add(self, kind: str, at: str, message: str) -> None: ...

    def problem(self, kind: str, at: str, message: str, *values: object) -> None: ...


def size_of(item: Item, name: str) -> float | None:
    value = item.get(name)
    return mm(value) if isinstance(value, Value) else None


def material_of_cut(cut: Item, layout: Layout) -> float | None:
    """The material under a cut's first copy's point, on a flat face: how deep a cut through it goes there."""
    copies = layout.instances.get(cut.id) or []
    if not copies or copies[0].host is None:
        return None
    host_item, host_index, face_name = copies[0].host
    face = layout.faces.get((host_item, host_index), {}).get(face_name)
    if not isinstance(face, FlatFace):
        return None
    return face.most_material_under((disc(0.0),), face.frame.on(copies[0].origin))


def rim_rounded(
    target: Item, which: str, open_faces: tuple[str, ...], layout: Layout
) -> bool:
    """Whether the edges rounded include the rim of a face the shell leaves open.

    An edge borders an open face when either face it lies between is open
    (:func:`forge_spec.placement.edges_of`, from the way the body really
    stands). Such an edge is the rim's: its outside and inside edges are both
    rounded, after the hollow (docs/definitions/frame.md).
    """
    copies = layout.instances.get(target.id) or []
    normal = copies[0].normal if copies else (0.0, 0.0, 1.0)
    k = max(range(3), key=lambda i: abs(normal[i]))
    up = ("+" if normal[k] > 0 else "-") + "xyz"[k]
    return any(set(open_faces) & set(pair) for pair in edges_named(target, which, up, copies[0] if copies else None, layout))


def _foot_on_face(standing: Item, copy: Instance, face: FlatFace, bevel: bool, layout: Layout) -> float | None:
    """How far a joint's rounding (its bevel) can run out over a flat face that is no rectangle, round the foot of what
    stands there: its band, the foot grown by its size all round, its corners round (a bevel's square), lies on the
    face; None where the foot isn't all on it (it hangs over) or isn't its outline's own (an extrusion's). A box in the
    middle of a rod's end is no further from the rim than its corners are, which its sides don't tell (a fuzz's tab on
    one, its joint bevelled 2.29 mm, its corner's bevel run off the rim: OpenCascade made none: V2-stage4b-0c.md 3.5,
    revision 28, step 4's seventy-eighth part)."""
    from forge_spec.placement import _covered, _footing

    moved = face.local is not None
    face = face.upright()
    foot = _covered(standing, layout, face)
    if not foot or _footing(standing) is not None or face.shape == "rect":
        return None
    here = face.frame.on(_unmoved(copy, moved).origin)
    if not face.holds(foot, here):
        return None
    corners = [(p.centre[0] + s1 * p.half[0], p.centre[1] + s2 * p.half[1])
               for p in foot if not p.disc for s1 in (1.0, -1.0) for s2 in (1.0, -1.0)]  # fmt: skip
    corners = [q for q in corners if sum(_in_piece(o, q, (0.0, 0.0)) for o in foot) == 1]

    def band(size: float) -> list[Part]:
        grown = [disc(p.half[0] + size, *p.centre) for p in foot if p.disc]
        for p in foot:
            if not p.disc:
                grown += [rect(p.half[0] + size, p.half[1], *p.centre), rect(p.half[0], p.half[1] + size, *p.centre)]
        return grown + [rect(size, size, *q) if bevel else disc(size, *q) for q in corners]

    low, high = 0.0, 2 * max(face.half)
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if face.holds(band(middle), here) else (low, middle)
    return low


def joint_room(spec: PartSpec, target: Item, meets: str | None, layout: Layout, at: str,
                c: Collect, *, bevel: bool) -> tuple[float, list[object]] | None:  # fmt: skip
    """How big a rounding can fill the inside corner where two items meet, and what binds it.

    One must stand on the other. Where the standing item sits inside the
    face, the rounding runs up its side and out over the face: it can be no
    bigger than the item's height or the face left beyond it. Where the item
    hangs over the face's edge, the corner is under the overhang: no bigger
    than the overhang or the host's own side below the edge. Flush sides have no
    corner. The rounding must fit all along the joint, so the smallest of
    these bounds it.
    """
    from forge_spec.items.checks import SPEC_CHECKS
    from forge_spec.items.solve import SOLVE

    other = spec.item(meets) if meets is not None else None
    if other is None:
        c.fault(at + pointer("edges", "where_meets"), f"no item {meets!r}")
        return None
    for standing, host in ((target, other), (other, target)):
        on = standing.get("on")
        if isinstance(on, On) and on.item == host.id:
            break
    else:
        c.fault(at + pointer("edges", "where_meets"),
                f"{target.id} and {other.id} don't meet: a joint is where one stands on the other")  # fmt: skip
        return None
    height = height_of(standing)
    if height is None:
        return None
    rising: list[object] = [standing.get(height[1])]
    straight = SPEC_CHECKS[standing.kind].straight_side(standing)
    if straight is not None and straight < height[0]:  # its side turns over before its far end (a round-ended tab's)
        height = (straight, height[1])
        rising += [standing.get("width")]
    best: tuple[float, list[object]] | None = None
    flush: FlatFace | None = None
    for copy in layout.instances.get(standing.id, ()):
        if copy.host is None or copy.lo is None or copy.hi is None:
            continue
        face = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
        if not isinstance(face, FlatFace):
            best = smaller(
                best, (height[0], rising)
            )  # on a round side: its height bounds it
            continue
        flush = face
        for k, axis in enumerate(face.axes):
            i = "xyz".index(axis)
            edges = (face.centre[i] - face.half[k], face.centre[i] + face.half[k])
            reach = layout.values_of(face.axis_sources[k]) + footing_values(
                standing, face.axes, k
            )
            for sign, gap in (
                ("-", copy.lo[i] - edges[0]),
                ("+", edges[1] - copy.hi[i]),
            ):
                if abs(gap) <= EPS and SOLVE[standing.kind].round:
                    # Its round foot touches the face's edge at a point: nothing of the face past it there for the
                    # joint's rounding to run out over (a fuzz's cone at a block's edge, its joint bevelled 0.1 mm:
                    # V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).
                    c.problem("cant", at + pointer("edges"),
                              f"the round foot of {standing.id} copy {copy.index + 1} touches the edge of {host.id}'s "
                              f"{copy.host[2]} face, with none of the face past it there for a rounding of the joint to "
                              "run out over: stand it further in, or leave the joint", *reach)  # fmt: skip
                    return None
                if gap > EPS:
                    best = smaller(best, (gap, reach))
                    best = smaller(best, (height[0], rising))
                elif gap < -EPS:
                    best = smaller(best, (-gap, reach))
                    below = side_below(
                        layout, (copy.host[0], copy.host[1]), face, sign + axis
                    )
                    if below is not None:
                        best = smaller(best, below)
        beyond = _foot_on_face(standing, copy, face, bevel, layout)
        if beyond is not None and (beyond > EPS or best is not None):
            best = smaller(best, (beyond, [*layout.values_of(face.sources), *footing_values(standing, face.axes, 0),
                                           *footing_values(standing, face.axes, 1)]))  # fmt: skip
    if best is None and flush is not None:
        values = layout.values_of(flush.sources) + [
            v for k in (0, 1) for v in footing_values(standing, flush.axes, k)
        ]
        c.problem("cant", at + pointer("edges"),
                 f"{standing.id} is flush with every edge of the {on.face} face of {host.id}: "
                 "where they meet there is no inside corner to round", *values)  # fmt: skip
    return best


def copies_joined(item: Item, target: Item, edges: EdgeSet, layout: Layout, at: str, c: Collect) -> bool:
    """A rounding (a bevel) of the edges round the far face of a body standing on a face (a block's, a post's, a rod's)
    whose copies on one face overlap: as high, their far faces are one, and each one's edges there run on into the
    other's where they join (a fuzz's six blocks in a small circle, their top edges rounded: OpenCascade's edge ran past
    the stretch its query meant, onto the copy beside it: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part;
    four rods in a small circle on a dome's flat face, their rims bevelled, made no bevel: its fifty-sixth part).
    Forge doesn't round such edges yet (UNABLE). Whether it said so."""
    from forge_spec.items.solve import SOLVE

    if not SOLVE[target.kind].solid or SOLVE[target.kind].cut:
        return False
    copies = layout.instances.get(target.id) or []
    for j, b in enumerate(copies):
        for a in copies[:j]:
            if a.host is None or a.host != b.host:
                continue
            if a.lo is not None and a.hi is not None and b.lo is not None and b.hi is not None and any(
                    a.hi[k] < b.lo[k] - EPS or b.hi[k] < a.lo[k] - EPS for k in range(3)):  # fmt: skip
                continue  # apart: their boxes alone say so (each pair's outlines, of thousands of copies, took minutes)
            n = (a.local or a).normal
            k = max(range(3), key=lambda i: abs(n[i]))
            up = ("+" if n[k] > 0 else "-") + "xyz"[k]
            far = SOLVE[target.kind].far_face(up)
            if not any(far in pair for pair in edges_named(target, edges.which, up, a, layout)):
                return False
            face = layout.faces.get((a.host[0], a.host[1]), {}).get(a.host[2])
            if not isinstance(face, FlatFace):
                continue
            mine, theirs = print_shapes(target, a, face, layout), print_shapes(target, b, face, layout)
            # Or side by side, a side of each along the other's for a stretch (two posts in a row as far apart as
            # they are wide, their top edges rounded: OpenCascade's edge ran on onto the other: V2-stage4b-0c.md
            # 3.5, revision 28, step 4's sixty-third part).
            touching = any(_along(w, q) for p in mine for q_shape in theirs for w in p.pieces for q in q_shape.pieces)
            if touching or any(shapes_overlap(p, q) for p in mine for q in theirs):
                how = "stand side by side" if touching else "overlap"
                c.add("unable", at + pointer("edges", "of"),
                      f"Forge doesn't yet round or bevel the edges round the far face of copies that {how}, as "
                      f"{target.id}'s copies {a.index + 1} and {b.index + 1} do: standing as high, their far faces "
                      "are one, each one's edges there running on into the other's")  # fmt: skip
                return True
    return False


def rim_runs_off(item: Item, target: Item, edges: EdgeSet, layout: Layout, at: str, c: Collect) -> bool:
    """A rounding (a bevel) of the rim round the foot of something round standing on a face, where the rim reaches past
    the face: over the face it is joined, with no edge. Running off the face partway, past it the rim is an edge
    ending at the face's edge where the face's own sides meet it (a fuzz's cone on a rib's end overhanging it to one
    side, its rims rounded: OpenCascade could make no fillet: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth
    part): Forge doesn't round such a rim yet (UNABLE). Past the face all round, the rounding runs in over its foot
    towards the face: rising square from it (a rod's), by its size, and within that of the face it would run into it
    (asked: smaller); leaving it at a slant (a cone's), further, which Forge doesn't work out yet (UNABLE). A box's foot
    (a block's, a post's) hanging off the face at a corner rounds there where the face's edge keeps clear of all the
    corner's rounding, within its size of both edges (asked otherwise: a fuzz's block on a dome's flat end, its
    corners just off it, rounded all over: OpenCascade made no fillet; V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventieth part). Whether it said so."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.items.solve._common import _direction_of, _opposite
    from forge_spec.placement import _covered, _farthest_of, _place_values

    entry = SOLVE[target.kind]
    size_value = item.get("size") or item.get("radius")
    size = mm(size_value) if isinstance(size_value, Value) else 0.0
    for copy in layout.instances.get(target.id) or []:
        if copy.host is None or copy.local is not None or copy.direction is not None:
            continue
        face = layout.faces.get(copy.host[:2], {}).get(copy.host[2])
        up = _direction_of(copy.normal)
        if not isinstance(face, FlatFace) or face.local is not None or up is None:
            continue
        foot = "-end" if entry.round or entry.profiled else _opposite(up)
        if not any(foot in pair for pair in edges_named(target, edges.which, up, copy, layout)):
            return False
        at_ = face.frame.on(copy.origin)
        where = f"{target.id} copy {copy.index + 1}"
        parts = _covered(target, layout, face)
        for part in parts:
            centre = (part.centre[0] + at_[0], part.centre[1] + at_[1])
            if not face.meets((part,), at_) or face.holds((part,), at_):
                continue
            if not part.disc:
                if copy.frame is None and _corner_by_edge(face, part, parts, at_, size):
                    what = "bevel" if item.get("size") is not None else "rounding"
                    c.problem("question", at + pointer("size" if item.get("size") is not None else "radius"),
                              f"a corner of {where}'s foot hangs off {copy.host[0]}'s {copy.host[2]} face, the face's "
                              f"edge within {size:g} mm of it: the {what} round its foot, running in over it by its "
                              f"size, would run into that edge there. Should {target.id} stand further onto the face or "
                              f"off it, or the {what} be smaller?", size_value, *_place_values(target))  # fmt: skip
                    return True
                continue
            gap = part.half[0] - _farthest_of(face, centre)
            if gap <= EPS:
                c.add("unable", at + pointer("edges", "which"),
                      f"Forge doesn't yet round or bevel the rim round the foot of {where} where it runs off "
                      f"{copy.host[0]}'s {copy.host[2]} face partway, ending at that face's edge")  # fmt: skip
                return True
            if not entry.rises_square(target):
                c.add("unable", at + pointer("edges", "which"),
                      f"Forge doesn't yet round or bevel the rim round the foot of {where}, past "
                      f"{copy.host[0]}'s {copy.host[2]} face all round, its side leaving its foot at a slant")  # fmt: skip
                return True
            if gap < size + EPS:
                what = "bevel" if item.get("size") is not None else "rounding"
                c.problem("question", at + pointer("size" if item.get("size") is not None else "radius"),
                          f"the rim round the foot of {where} is {gap:.3g} mm past {copy.host[0]}'s {copy.host[2]} "
                          f"face it stands on, all round: the {size:g} mm {what}, running in over its foot, would "
                          f"run into that face. Should the {what} be smaller?", size_value)  # fmt: skip
                return True
    return False



#: How many points along each side of a corner's rounding are tried for the face's material.
_CORNER_STEPS = 6
#: How far along a foot's edge from its corner it is tried for running off the face there (mm).
_CORNER_ALONG = 0.01


def _corner_by_edge(face: FlatFace, part: Part, parts: Sequence[Part], at_: tuple[float, float], size: float) -> bool:
    """Whether a corner of a box's foot ``part`` (a rectangle, in the face's axes about ``at_``) lies off the face with
    some of its rounding, within ``size`` of both its edges, on it: the face's edge there runs through the corner's
    rounding (``rim_runs_off``). A corner within another piece of the foot is none."""
    c1, c2 = part.centre[0] + at_[0], part.centre[1] + at_[1]
    h1, h2 = part.half
    for s1, s2 in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        p = (c1 + s1 * h1, c2 + s2 * h2)
        # Off the face, or on its edge with an edge of the foot running off it from there (a box's corner just on a
        # tube's bore's rim, its side over the bore).
        near = (p, (p[0] - s1 * min(_CORNER_ALONG, 2 * h1), p[1]), (p[0], p[1] - s2 * min(_CORNER_ALONG, 2 * h2)))
        if all(_on_face(face, q) for q in near) or any(other is not part and _in_piece(other, p, at_) for other in parts):
            continue
        a_reach, b_reach = min(size, 2 * h1), min(size, 2 * h2)
        tried = [(c1 + s1 * (h1 - a_reach * i / _CORNER_STEPS), c2 + s2 * (h2 - b_reach * j / _CORNER_STEPS))
                 for i in range(_CORNER_STEPS + 1) for j in range(_CORNER_STEPS + 1)]  # fmt: skip
        lo1, hi1 = sorted((p[0], p[0] - s1 * a_reach))
        lo2, hi2 = sorted((p[1], p[1] - s2 * b_reach))
        tried.append((min(max(0.0, lo1), hi1), min(max(0.0, lo2), hi2)))  # nearest the face's centre
        if any(_on_face(face, q) for q in tried):
            return True
    return False


def _in_piece(piece: Part, p: tuple[float, float], at_: tuple[float, float]) -> bool:
    """Whether a point lies within a piece of a foot (a rectangle or a disc, about ``at_``), its edge included."""
    d1, d2 = p[0] - piece.centre[0] - at_[0], p[1] - piece.centre[1] - at_[1]
    if piece.disc:
        return fs.hypot(d1, d2) <= piece.half[0] + EPS
    return abs(d1) <= piece.half[0] + EPS and abs(d2) <= piece.half[1] + EPS

def joint_hangs_over(spec: PartSpec, target: Item, meets: str | None, layout: Layout, at: str, c: Collect) -> bool:
    """A rounding (a bevel) of the joint of something standing on a flat face where it hangs over the face's edge, the
    joint running on under its overhang round the face's side below: of something round (a rod, a cone, a tube), its
    foot's circle running off the face; or over a cone's end, its side slanting below the edge. OpenCascade makes no
    such rounding of something round, at once or in two (a fuzz's block over a rod's end's rim is rounded in two,
    V2-stage4.md 5.10; a rod over it, or over a plate's edge, was refused every way, and its bevel never finished:
    V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part); and the judge holds the corner under an overhang
    square, which under a cone's end it isn't (a block over a cone's rim, rounded in two, failed). Forge doesn't round
    such a joint yet (UNABLE). Whether it said so."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _covered

    other = spec.item(meets) if meets is not None else None
    if other is None:
        return False
    for standing, host in ((target, other), (other, target)):
        on = standing.get("on")
        if isinstance(on, On) and on.item == host.id:
            break
    else:
        return False
    for copy in layout.instances.get(standing.id) or []:
        if copy.host is None or copy.host[0] != host.id or copy.direction is not None:
            continue
        faces = layout.faces.get(copy.host[:2], {})
        face = faces.get(copy.host[2])
        if not isinstance(face, FlatFace):
            continue
        # On a body turned at its own place, or moved with what it is on, as both stand upright.
        face = face.upright()
        foot, here = _covered(standing, layout, face), face.frame.on((copy.local or copy).origin)
        if not foot or not face.meets(foot, here) or face.holds(foot, here):
            continue
        slants = any(isinstance(f, ConeFace) and copy.host[2] in f.ends and abs(f.slope) > EPS for f in faces.values())
        if SOLVE[standing.kind].round or slants:
            why = "its round foot running off it" if SOLVE[standing.kind].round else "the side below it slanting"
            c.add("unable", at + pointer("edges", "where_meets"),
                  f"Forge doesn't yet round or bevel the joint of {standing.id} copy {copy.index + 1} where it hangs "
                  f"over the edge of {host.id}'s {copy.host[2]} face, {why}")  # fmt: skip
            return True
    return False


def joints_joined(item: Item, target: Item, layout: Layout, at: str, c: Collect) -> bool:
    """A rounding (a bevel) of the joint of copies of a box (a block's, a post's) that overlap on one face, side by side
    along a side of each: where both sides lie on one line and run on into each other, out from under any other copy,
    they are one edge of the part, past the stretch each copy's own joint means (a fuzz's two blocks 1.8 mm apart on a
    block's side, their joint bevelled: OpenCascade's edge ran 1.8 mm past it, onto the copy beside it: V2-stage4b-0c.md
    3.5, revision 28, step 4's fifty-fifth part). Forge doesn't round such a joint yet (UNABLE). Copies whose sides
    only cross (a ring of four), or a round foot's, each keep their own. Whether it said so."""
    from forge_spec.items.solve import SOLVE

    if not SOLVE[target.kind].prism:
        return False
    by_host: dict[tuple[str, int, str], list[tuple[Instance, tuple[tuple[float, float], tuple[float, float]], Shape]]] = {}
    for inst in layout.instances.get(target.id) or []:
        if inst.host is None or inst.local is not None or inst.direction is not None:
            continue
        face = layout.faces.get(inst.host[:2], {}).get(inst.host[2])
        if not isinstance(face, FlatFace):
            continue
        shapes = print_shapes(target, inst, face, layout)
        if len(shapes) != 1:
            continue
        lo, hi = shapes[0].box()
        if abs((hi[0] - lo[0]) * (hi[1] - lo[1]) - shapes[0].area()) > EPS:
            continue  # turned in its face: its sides cross the axes
        by_host.setdefault(inst.host, []).append((inst, (lo, hi), shapes[0]))
    for copies in by_host.values():
        for j, (b, (blo, bhi), bs) in enumerate(copies):
            for a, (alo, ahi), shape in copies[:j]:
                if any(ahi[k] < blo[k] - EPS or bhi[k] < alo[k] - EPS for k in (0, 1)):
                    continue  # apart: their boxes alone say so (400 posts on a plate took a minute pair by pair)
                if not shapes_overlap(shape, bs):
                    continue
                for k in (0, 1):
                    m = 1 - k
                    lines = [x for x, y in ((alo[k], blo[k]), (ahi[k], bhi[k])) if abs(x - y) <= EPS]
                    low, high = max(alo[m], blo[m]), min(ahi[m], bhi[m])
                    for line in lines:
                        for share in (0.1, 0.5, 0.9):
                            p = [0.0, 0.0]
                            p[k], p[m] = line, low + (high - low) * share
                            if any(other.inside((p[0], p[1])) and other.distance((p[0], p[1])) > EPS
                                   for o, _, other in copies if o is not a and o is not b):  # fmt: skip
                                continue
                            c.add("unable", at + pointer("edges", "of"),
                                  f"Forge doesn't yet round or bevel the joint of copies that overlap side by side, "
                                  f"as {target.id}'s copies {a.index + 1} and {b.index + 1} do: a side of each lies on "
                                  "one line with the other's, the two running on into each other as one edge")  # fmt: skip
                            return True
    return False


def joint_buried(spec: PartSpec, item: Item, target: Item, meets: str | None, layout: Layout, at: str,
                 c: Collect) -> bool:  # fmt: skip
    """A joint lying wholly inside another body (a dome over a post's foot on a boss's end): it has no edge there to
    round, made last (frame.md), and OpenCascade's queries found none (a broad fuzz's fillet of a post's joint with the
    boss it stood on, both under a dome). Asked about, with the values that put them there; whether it asked. The
    corners of the box round each part of the standing item's foot, each strictly inside the same body (a box, a
    rod, a tube, a cone, a ball or a dome: convex, so all its foot is): a foot only some of which is inside one is
    left, its edge rounded where it is."""
    from forge_spec.items.solve._common import _item_values
    from forge_spec.placement import (
        _covered,
        _in_a_cut,
        _inside_body,
        _outline_fields,
        _place_values,
    )

    other = spec.item(meets) if meets is not None else None
    if other is None:
        return False
    on = target.get("on")
    standing, host = (target, other) if isinstance(on, On) and on.item == other.id else (other, target)
    bodies = [b for b in spec.items if b.id not in (standing.id, host.id) and _solid(b)]
    for copy in layout.instances.get(standing.id) or []:
        face = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2]) if copy.host else None
        if not isinstance(face, FlatFace) or face.local is not None or _in_a_cut(copy, layout):
            continue  # in a cut's room (on a pocket's floor), which the bodies' own material doesn't leave
        here = face.frame.on(copy.origin)
        parts: list[Part] = list(_covered(standing, layout, face))
        corners = [face.frame.at(here[0] + p.centre[0] + s1 * p.half[0], here[1] + p.centre[1] + s2 * p.half[1])
                   for p in parts for s1 in (-1.0, 1.0) for s2 in (-1.0, 1.0)]  # fmt: skip
        if not corners:
            continue
        for body in bodies:
            for inside in layout.instances.get(body.id) or []:
                if not all(_inside_body(body, inside, q, layout) for q in corners):
                    continue
                c.problem("question", at,
                          f"where {standing.id} copy {copy.index + 1} meets {host.id}, the joint {item.id} "
                          f"{'bevels' if item.get('size') is not None else 'rounds'} lies wholly inside {body.id} "
                          f"copy {inside.index + 1}: it has no edge there to round. Should {body.id} stand clear of "
                          "it, or the joint be left?", item.get("size") or item.get("radius"),
                          *_item_values(body, *_outline_fields(body)), *_place_values(body),
                          *_place_values(standing))  # fmt: skip
                return True
    return False


def _solid(item: Item) -> bool:
    """Whether an item is material: a body or what stands."""
    from forge_spec.items.solve import SOLVE

    return SOLVE[item.kind].solid


def foot_band(spec: PartSpec, target: Item, meets: str | None, layout: Layout) -> tuple[float, list[object]] | None:
    """Where what stands on a ball meets it, the least height of its foot's side, carried down to the ball (place.md,
    "On a ball's surface"), where that side meets its own at a crease (its kind's ``creased_foot``: a cone's base): a
    rounding of the joint runs up no further than that (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-third
    part). None where it doesn't stand on a ball, or its side runs on into its foot's."""
    from forge_spec.items.checks import SPEC_CHECKS

    other = spec.item(meets) if meets is not None else None
    if other is None:
        return None
    for standing, host in ((target, other), (other, target)):
        on = standing.get("on")
        if isinstance(on, On) and on.item == host.id:
            break
    else:
        return None
    radius = SPEC_CHECKS[standing.kind].creased_foot(standing)
    if radius is None:
        return None
    best: tuple[float, list[object]] | None = None
    names = ("base_diameter", "top_diameter", "diameter", "length", "width")
    own = [v for v in (standing.get(n) for n in names) if isinstance(v, Value)]
    for copy in layout.instances.get(standing.id, ()):
        face = None if copy.host is None else layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
        if isinstance(face, BallFace) and radius < face.radius:
            band = face.radius - math.sqrt(face.radius * face.radius - radius * radius)
            best = smaller(best, (band, [*own, *layout.values_of(face.radius_sources)]))
    return best


def side_below(
    layout: Layout, host: tuple[str, int], face: FlatFace, side_name: str
) -> tuple[float, list[object]] | None:
    """How far the host's side runs down from the edge of ``face`` an item hangs over, and what sets it.

    Under an overhang the rounding runs down the host's own side, so the
    side's height bounds it: a post's height, not the plate's under it.
    """
    faces = layout.faces.get(host, {})
    normal_axis = face.normal[1]
    side = faces.get(side_name) or faces.get("side")
    if isinstance(side, FlatFace) and normal_axis in side.axes:
        k = side.axes.index(normal_axis)
        return 2 * side.half[k], layout.values_of(side.axis_sources[k])
    if isinstance(side, SideFace) and side.axis == normal_axis:
        return side.length, layout.values_of(side.length_sources)
    return None


def smaller(
    best: tuple[float, list[object]] | None, other: tuple[float, list[object]]
) -> tuple[float, list[object]]:
    return other if best is None or other[0] < best[0] else best


def check_rounding(
    spec: PartSpec, item: Item, at: str, layout: Layout, c: Collect, size_name: str
) -> None:
    """A fillet's or a chamfer's size, against the edges it rounds: ``size_name`` its own field (a radius, a size)."""
    from forge_spec.items.checks import SPEC_CHECKS
    from forge_spec.items.solve import SOLVE

    edges = item.get("edges")
    if isinstance(edges, EdgeRule):
        check_rule(spec, item, edges, at + pointer("edges"), layout, c)
        return
    if not isinstance(edges, EdgeSet):
        return
    target = spec.item(edges.of)
    if target is None:
        c.fault(at + pointer("edges", "of"), f"no item {edges.of!r} to round")
        return
    allowed = KINDS[target.kind].edges
    if one_by_one(edges.which):
        none = listed_missing(target, edges.which, layout)
        if none is not None:
            c.problem(none[0], at + pointer("edges", "which"), none[1],
                      *(v for v in (item.get("radius"), item.get("size")) if v))  # fmt: skip
            return
    elif edges.which not in allowed:
        one = ("an " if target.kind[:1] in "aeiou" else "a ") + target.kind
        c.fault(at + pointer("edges", "which"),
                f"{one}'s edges are {list(allowed)}, not {edges.which!r}" if allowed
                else f"{one} has no edges to round")  # fmt: skip
        return
    on = target.get("on")
    if edges.which == "top" and _cut(target) and target.get("tilt") is not None and isinstance(on, On):
        from forge_spec.items.checks._leaning import check_leaning

        host = spec.item(on.item)
        if host is not None and not earlier_roundings(spec, item, target, edges, 0.0, size_name, layout, at, c):
            check_leaning(spec, item, target, host, size_name, layout, at, c)
        return
    missing = SPEC_CHECKS[target.kind].edges_missing(target, edges.which, layout)
    if missing is not None:
        kind, why = missing
        c.problem(
            kind,
            at + pointer("edges", "which"),
            why,
            *(v for v in (item.get("radius"), item.get("size")) if v),
        )
        return
    if edges.which != "joint" and copies_joined(item, target, edges, layout, at, c):
        return
    if edges.which != "joint" and rim_runs_off(item, target, edges, layout, at, c):
        return
    size_value = item.get(size_name)
    joint: tuple[float, list[object]] | None = None
    if edges.which == "joint":
        from forge_spec.items.checks._leaning import check_leaning, leaning_joint

        if earlier_joint(spec, item, target, edges, at, c):
            return
        leans = leaning_joint(spec, target, edges.where_meets)
        if leans is not None:
            check_leaning(spec, item, *leans, size_name, layout, at, c)
            return
        if joints_joined(item, target, layout, at, c) or joint_hangs_over(spec, target, edges.where_meets, layout,
                                                                             at, c):  # fmt: skip
            return
        found = joint_room(spec, target, edges.where_meets, layout, at, c, bevel=size_name == "size")
        if found is None or joint_buried(spec, item, target, edges.where_meets, layout, at, c):
            return
        joint = found
    if not isinstance(size_value, Value):
        return
    size = mm(size_value)
    if joint is not None:
        band = foot_band(spec, target, edges.where_meets, layout)
        if band is not None and size > band[0] - SLIVER:
            # Past its foot's side, the rounding would run on over the crease onto its own (a cone's): OpenCascade
            # makes none there.
            keeps = f" (less than {band[0] - SLIVER:.3g} mm keeps to it)" if band[0] > SLIVER else ""
            c.problem("unable", at + pointer(size_name),
                      f"a {size:g} mm {item.kind} where {target.id} meets {edges.where_meets} runs up past the side "
                      f"of the foot under it, carried down to the ball and {band[0]:.3g} mm high at the least, over "
                      f"the crease onto its own side, which Forge doesn't make yet{keeps}", size_value,
                      *band[1])  # fmt: skip
            return
        if size > joint[0] + 1e-9:
            c.problem("cant", at + pointer(size_name),
                     f"a {size:g} mm {item.kind} doesn't fit where {target.id} meets {edges.where_meets} "
                     f"(at most {joint[0]:g} mm)", size_value, *joint[1])  # fmt: skip
        elif size > joint[0] - 1e-9 and not SPEC_CHECKS[target.kind].joint_whole(target, size_name == "size"):
            # All of what stands' side, or of the face beyond it (edges.md): not made round a rod's, nor bevelled
            # round a rib's or a tab's.
            c.problem("unable", at + pointer(size_name),
                      f"a {size:g} mm {item.kind} where {target.id} meets {edges.where_meets} is as big as fits "
                      f"there, taking all of a face beside it, which Forge doesn't make yet (less than "
                      f"{joint[0] - SLIVER:g} mm leaves some of it)", size_value, *joint[1])  # fmt: skip
        elif joint[0] - SLIVER < size <= joint[0] - 1e-9:
            c.problem("cant", at + pointer(size_name), _sliver(item, f"where {target.id} meets {edges.where_meets}",
                                                             size, joint[0], False), size_value, *joint[1])  # fmt: skip
        else:
            joint_reached_into(spec, item, target, edges, size, layout, at, c)
        return
    limit = (
        None
        if edges.which == "joint"
        else listed_limit(target, edges.which, layout) if by_faces(edges.which)
        else SPEC_CHECKS[target.kind].rounding_limit(target, edges.which, layout)
    )
    if size_name == "radius" and edges.which == "top" and _cut(target):
        rounded = curved_rim_rounding(target, layout)
        limit = limit if rounded is None else rounded if limit is None else min(limit, rounded)
    if limit is not None:
        bevelled = SPEC_CHECKS[target.kind].bevel_limit(target, edges.which, size_name == "size", layout)
        limit = limit if bevelled is None else min(limit, bevelled)
    names = ("length", "width", "height", "diameter", "outer_diameter", "inner_diameter",
             "base_diameter", "top_diameter", "thickness", "depth", "corner_radius")  # fmt: skip
    dims = [v for v in (target.get(n) for n in names) if isinstance(v, Value)]

    if limit is not None and size > limit + 1e-9:
        c.problem("cant", at + pointer(size_name),
                 f"a {size:g} mm {item.kind} doesn't fit on {target.id}'s {said(edges.which)} "
                 f"(at most {limit:g} mm)", size_value, *dims)  # fmt: skip
        return
    whole = limit is not None and (
        listed_whole(target, edges.which, size_name == "size", limit, layout) if by_faces(edges.which)
        else SPEC_CHECKS[target.kind].rounds_whole(target, edges.which, size_name == "size", layout))  # fmt: skip
    if limit is not None and size > limit - 1e-9 and not whole:
        # As big as fits, a face beside its edges goes whole (a rib's top rounded right over, a hole's rim rounded its
        # whole depth): OpenCascade makes no rounding there, or its faces aren't where the judge reads its sizes.
        c.problem("unable", at + pointer(size_name),
                  f"a {size:g} mm {item.kind} on {target.id}'s {said(edges.which)} is as big as fits there, taking "
                  f"all of a face beside them, which Forge doesn't make yet (less than {limit - SLIVER:g} mm leaves "
                  "some of it)", size_value, *dims)  # fmt: skip
        return
    if limit is not None and limit - SLIVER < size <= limit - 1e-9:
        c.problem("cant", at + pointer(size_name),
                  _sliver(item, f"on {target.id}'s {said(edges.which)}", size, limit, whole), size_value, *dims)
        return
    if earlier_roundings(spec, item, target, edges, size, size_name, layout, at, c):
        return
    if roundings_meet(spec, item, target, edges, size, size_name, layout, at, c):
        return
    reached_into(spec, item, target, edges, size, size_name == "size", layout, at, c)
    # What is made after it: what is cut there cuts it as it stands, but a boss, a post, a rib or a tab stands on the face.
    later = tuple(other for other in made_since(item, layout) if _solid(other) and not SOLVE[other.kind].body)
    if later:
        reached_into(replace(spec, items=(target, item, *later)), item, target, edges, size, size_name == "size", layout, at, c, True)
    base_over_cut(spec, item, target, edges, size_name == "size", layout, at, c)
    stood_across(spec, item, target, edges, size_name == "size", layout, at, c)
    floor_reached_into(spec, item, target, edges, size, size_name == "size", layout, at, c)
    if edges.which == "top" and _cut(target):
        rim_reached_into(spec, item, target, size, size_name == "size", layout, at, c)
    after_thread(spec, item, target, edges, layout, at, c)
    shell = layout.shells.get(target.id)
    if shell is not None:
        thickness = shell.get("thickness")
        opened = shell.get("open")
        open_faces = opened.faces if isinstance(opened, Faces) else ()
        # A rim's outside and inside edges are both rounded: two in the wall's thickness. Each half of it, they
        # meet in the middle, rounding the rim right over or bevelling it to a ridge: not made yet (OpenCascade
        # can't make the two meet).
        wall = mm(thickness) if isinstance(thickness, Value) else None
        half = None if wall is None else wall / 2
        if half is not None and rim_rounded(target, edges.which, open_faces, layout) and size > half - 1e-9:
            whole = size <= half + 1e-9
            c.problem("question", at + pointer(size_name),
                     f"a {size:g} mm {item.kind} on both edges of the {wall:g} mm wall at the open rim of "
                     + (f"{target.id} {'rounds' if size_name == 'radius' else 'bevels'} it right over, the two "
                        f"meeting in its middle, which Forge doesn't make yet (each less than {half:g} mm leaves a "
                        "flat between them): " if whole else
                        f"{target.id} doesn't fit (at most {half:g} mm): ")
                     + "which edges get it, or how big may the rim's be?", size_value, thickness)  # fmt: skip


def check_rule(spec: PartSpec, item: Item, rule: EdgeRule, at: str, layout: Layout, c: Collect) -> None:
    """A rounding's edges by a rule (schema 1.18; edges.md, "Edges by a rule"): the items it names are there and have edges
    a rule may take, the face it names is one, and it comes to some edge, once the preview has found which."""
    for name, listed_ in (("of", rule.of), ("between", rule.between or ()), ("but_not", rule.but_not)):
        for one in listed_:
            other = spec.item(one)
            if other is None or other is item:
                c.fault(at + pointer(name), f"no other item {one!r} whose edges to take" if other is None else
                        f"{one} makes no edge before it is made")  # fmt: skip
                return
            if name != "but_not" and not KINDS[other.kind].ruled_edges:
                c.fault(at + pointer(name), f"{one}'s own edges are never a rule's: name what it is on")
                return
    if rule.as_of and (rule.as_of not in layout.order or any(one not in made_by(layout.order, rule.as_of) for one in rule.names())):
        return  # said where the part is placed (schema 1.19)
    if rule.round is not None:
        host = spec.item(rule.round.item)
        if host is None or rule.round.face not in KINDS[host.kind].faces:
            there = f"no item {rule.round.item!r}" if host is None else (
                f"a {host.kind} has no face {rule.round.face!r}: its faces are {list(KINDS[host.kind].faces)}"
                if KINDS[host.kind].faces else f"a {host.kind}'s faces have no names: say of whose edges, in of")  # fmt: skip
            c.fault(at + pointer("round"), there)
            return
        faces = [layout.faces.get((host.id, copy.index), {}).get(rule.round.face) for copy in layout.instances.get(host.id) or []]
        if rule.loop and any(face is not None and not isinstance(face, FlatFace) for face in faces):
            c.fault(at + pointer("loop"), f"{host.id}'s {rule.round.face} isn't flat: only a flat face has an outer edge")
            return
    if rule.found is not None and not rule.found:
        c.add("question", at, f"no edge of the part, as it is when {item.id} is made, meets its rule. Which edges are meant, "
                              "or should they be left?")  # fmt: skip


def outline_corners(target: Item, which: str) -> frozenset[int] | None:
    """The corners of an extrusion's outline an edge set's edges along it run from (:func:`~forge_spec.outline.
    corner_numbers`): all of them, or those listed; None for what has no outline, or no edges there."""
    profile = target.get("profile")
    if not isinstance(profile, Profile) or KINDS[target.kind].single_edges != "points":
        return None
    shape = Shape.of_profile(profile)
    if by_corners(which):
        return corner_numbers(shape, corners_of(which))
    return corner_numbers(shape, corners(shape)) if which in ("vertical", "all") else None


def _rim_left(face: FlatFace, name: str, pairs: list[tuple[str, str]], size: float, bevel: bool,
              opened: frozenset[str]) -> tuple[FlatFace, tuple[float, float]] | None:  # fmt: skip
    """:func:`_rounded_face` of the rim of a face a shell leaves open (shell.md, "The rim"): along a wall whose edge there
    is rounded, both its edges are, its outside's and the mouth's (edges.md); at a corner two walls meet at, their
    upright edge rounded before the hollow was made, whose mouth follows it already."""
    named = {frozenset(pair) for pair in pairs}
    if face.shape == "annulus":
        if not any(name in pair for pair in named):
            return None
        outer, inner = face.half[0] - size, face.inner_radius + size
        return (replace(face, half=(outer, outer), inner_radius=inner) if outer - inner > EPS
                else replace(face, half=(0.0, 0.0), inner_radius=0.0)), (0.0, 0.0)  # fmt: skip
    a1, a2 = face.axes
    if face.shape != "profile" or face.profile is None or {name[1:], a1, a2} != {"x", "y", "z"}:
        return None
    (h1, h2) = face.half

    def wall(q: Line) -> tuple[str, bool]:
        """The side whose wall a straight edge of it is along, and whether it is outside it."""
        k = 0 if abs(q.b[0] - q.a[0]) <= EPS else 1  # along the other axis
        at, half = q.a[k], (h1, h2)[k]
        axis = (a1, a2)[k]
        if abs(abs(at) - half) <= EPS:
            return ("+" if at > 0.0 else "-") + axis, True
        ahead = (q.b[1] - q.a[1]) if k == 0 else (q.a[0] - q.b[0])  # the wall is on its left
        return ("+" if ahead < 0.0 else "-") + axis, False

    left: list[Piece] = []
    for loop in face.profile.loops():
        count = len(loop.pieces)
        corners = {}
        for n, q in enumerate(loop.pieces):
            after = loop.pieces[(n + 1) % count]
            if isinstance(q, Line) and isinstance(after, Line):
                (one, out), (other, out_too) = wall(q), wall(after)
                if out and out_too and frozenset((one, other)) in named and not {one, other} & opened:
                    corners[n] = (size, bevel)
        loop = (rounded_at(loop, corners) if corners else loop) or loop
        count = len(loop.pieces)
        by = [size if isinstance(q, Line) and _upright(q) and frozenset((name, wall(q)[0])) in named else 0.0 for q in loop.pieces]
        # A corner's own round, or bevel, goes with the edges beside it.
        by = [max(by[n - 1], by[(n + 1) % count]) if not (isinstance(q, Line) and _upright(q)) else by[n] for n, q in enumerate(loop.pieces)]
        found = moved_left(loop, by) if any(by) else loop
        if found is not None:
            left += found.pieces
    if left == list(face.profile.pieces):
        return None
    if not left:
        return replace(face, shape="rect", profile=None, half=(0.0, 0.0)), (0.0, 0.0)
    return replace(face, profile=Shape(tuple(left))), (0.0, 0.0)


def _upright(q: Line) -> bool:
    """Whether a line runs along one of its face's axes."""
    return abs(q.b[0] - q.a[0]) <= EPS or abs(q.b[1] - q.a[1]) <= EPS


def _rounded_face(face: FlatFace, name: str, pairs: list[tuple[str, str]], size: float, bevel: bool,
                  bands: tuple[float, float] | None = None,
                  numbers: frozenset[int] | None = None) -> tuple[FlatFace, tuple[float, float]] | None:  # fmt: skip
    """A body's flat face as a rounding (a bevel) of its edges leaves it, made after what is on it, and where its old
    centre is from the new one; None where it takes none of the face, and one of no size where it takes all of it
    (a block's upright edges rounded to half its width: a fuzz's tab on the side they took). A rectangle's side along a rounded edge is
    ``size`` further in, a corner where a rounded edge square to it ends is rounded (bevelled) by ``size``, unless a
    side at that corner is further in already: the corner's round lies within that side's (a block's top edges
    bevelled, on its sides: generated part 3063's post, by its side's corner, was asked about for a bevel cut at the
    corner of what was left, not of the side); a disc's rim, ``size`` in. (Faces at right angles: a block's, a
    cylinder's ends and its side.) An outline's (an extrusion's end) moved in all round, or its corners rounded; a
    turned outline's end's, its outer rim and its bore's as far in as ``bands`` says, its sides leaning. ``numbers``: the
    corners of an outline that are rounded, not all of them (:func:`outline_corners`)."""
    if face.shape == "profile" and face.profile is not None:
        if (name, "side") in pairs:
            left = inset(face.profile, size)
        elif ("side", "side") in pairs:
            left = rounded(face.profile, size, bevel) if numbers is None else rounded_at(
                face.profile, dict.fromkeys(numbers, (size, bevel)))  # fmt: skip
        else:
            return None
        return None if left is None else (replace(face, profile=left), (0.0, 0.0))
    nothing = replace(face, half=(0.0, 0.0), inner_radius=0.0)
    if bands is not None and face.shape in ("disc", "annulus") and any(name in pair for pair in pairs):
        outer = face.half[0] - bands[0]
        inner = face.inner_radius + bands[1] if face.shape == "annulus" else 0.0
        return replace(face, half=(outer, outer), inner_radius=inner) if outer - inner > EPS else nothing, (0.0, 0.0)
    if face.shape == "disc":
        if not any(name in pair for pair in pairs):
            return None
        r = face.half[0] - size
        return replace(face, half=(r, r)) if r > EPS else nothing, (0.0, 0.0)
    if face.shape == "annulus":  # a tube's end: its rim round its side further in, round its bore further out
        outer = face.half[0] - (size if (name, "side") in pairs else 0.0)
        inner = face.inner_radius + (size if (name, "bore") in pairs else 0.0)
        if outer == face.half[0] and inner == face.inner_radius:
            return None
        return replace(face, half=(outer, outer), inner_radius=inner) if outer - inner > EPS else nothing, (0.0, 0.0)
    if face.shape != "rect":
        return None
    a1, a2 = face.axes
    if any(face.corners):  # a round-ended tab's broad face, its rim rounded all round it but at its foot
        moved = _inset_rounded(face, {b if a == name else a for a, b in pairs if name in (a, b)}, size)
        return None if moved is None else moved
    lo, hi = [-face.half[0], -face.half[1]], [face.half[0], face.half[1]]
    corners: dict[tuple[int, int], float] = {}
    further: set[tuple[int, int]] = set()  # the sides further in: along which axis, and which way
    for a, b in pairs:
        if name in (a, b):  # along one of its sides: that side further in
            other = b if a == name else a
            if other[1] in (a1, a2):
                k = (a1, a2).index(other[1])
                further.add((k, 1 if other[0] == "+" else -1))
                if other[0] == "+":
                    hi[k] -= size
                else:
                    lo[k] += size
        elif {a[1], b[1]} == {a1, a2}:  # square to it, at a corner
            first, second = (a, b) if a[1] == a1 else (b, a)
            corners[(1 if first[0] == "+" else -1, 1 if second[0] == "+" else -1)] = size
    corners = {q: v for q, v in corners.items() if (0, q[0]) not in further and (1, q[1]) not in further}
    if hi[0] - lo[0] <= EPS or hi[1] - lo[1] <= EPS:
        return nothing, (0.0, 0.0)
    middle = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    half = ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2)
    if not corners and (lo[0], lo[1], hi[0], hi[1]) == (-face.half[0], -face.half[1], face.half[0], face.half[1]):
        return None
    quadrants = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    if not bevel:
        radii = tuple(min(corners.get(q, 0.0), *half) for q in quadrants)
        return replace(face, half=half, corners=(radii[0], radii[1], radii[2], radii[3])), middle
    points: list[tuple[float, float]] = []
    for s1, s2 in quadrants:  # anticlockwise, each corner cut by its bevel's legs
        c1, c2 = s1 * half[0], s2 * half[1]
        cut = min(corners.get((s1, s2), 0.0), *half)
        if cut <= 0.0:
            points.append((c1, c2))
        elif s1 == s2:
            points += [(c1, c2 - s2 * cut), (c1 - s1 * cut, c2)]
        else:
            points += [(c1 - s1 * cut, c2), (c1, c2 - s2 * cut)]
    outline = Shape(tuple(Line(p, q) for p, q in zip(points, [*points[1:], points[0]], strict=True) if p != q))
    return replace(face, shape="profile", profile=outline, half=half), middle


def made_since(item: Item, layout: Layout) -> list[Item]:
    """What is made after a rounding, a bevel or a thread, as it says or as what it waits on does (schema 1.19): none
    where nothing says so, however a hollowed body made whole comes before what is on it."""
    from forge_spec.placement import made_late

    late = made_late(layout)
    if not late or item.id not in layout.order:
        return []
    last = len(layout.order) - 1 - layout.order[::-1].index(item.id)
    return [layout.items[name] for name in layout.order[last + 1 :] if name in late]


def as_it_stands(spec: PartSpec, item: Item, layout: Layout) -> PartSpec:
    """The spec as a rounding, a bevel or a thread finds it: without what is made after it, in the order made, where
    anything says what it is made after; else as it is."""
    if not any(other.after for other in spec.items):
        return spec
    since = {other.id for other in made_since(item, layout)}
    order = {name: n for n, name in enumerate(layout.order)}
    kept = [other for other in spec.items if other.id not in since]
    return replace(spec, items=tuple(sorted(kept, key=lambda other: order.get(other.id, len(order)))))


def reached_into(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, size: float, bevel: bool, layout: Layout,
                 at: str, c: Collect, since: bool = False) -> None:  # fmt: skip
    """What is on a face a rounding (a bevel) of a body's edges takes some of, made before it: asked about.

    A rounding is made after what is on the faces either side of its edge
    (frame.md): where a hole's mouth, or what stands there, comes within its
    size of the edge, the ball rolling along the edge meets it, and the round
    isn't one (it runs into the hole, or cuts away what stands there).
    OpenCascade refuses to make most such roundings, and where it makes one
    the part is not what the definitions say. Asked, with the values that put
    it there: further in, or a smaller rounding. A block's faces, a
    cylinder's, a tube's and a cone's, and a dome's: their ends, their sides
    and bores, and its curve; an outline's ends (an extrusion's, a
    revolution's).

    Just touching a round's band is within it: the round would end right on
    the hole's mouth or on what stands there, which OpenCascade doesn't make
    (a hole's rim on the line where a rod's rounded rim starts: not built). A
    bevel ending there is made. ``since``: of what stands there and is made after the rounding instead (schema 1.19): it
    stands on what the rounding has left.
    """
    asked = functools.partial(_asked, since=since)
    from forge_spec.items.checks import SPEC_CHECKS
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import (
        _covered,
        _footing,
        _place_values,
        _reach_there,
        turned_outline,
    )

    copies = layout.instances.get(target.id) or []
    told: set[str] = set()  # asked about where it starts: not again where it comes out
    ends_too: list[tuple[FlatFace, FlatFace, tuple[float, float], tuple[str, int, str]]] = []
    shell = layout.shells.get(target.id)
    left_open = shell.get("open") if shell is not None else None
    opened = frozenset(left_open.faces) if isinstance(left_open, Faces) else frozenset()
    shown = size
    size += 0.0 if bevel else 2 * EPS  # a round's band, touched, is reached into
    for copy in copies:
        # Moved with what it stands on (a ball, a cone, a side, a turned or leaning item's face), as it is upright:
        # its faces, and what is on them (revision 28, step 4's fifty-second part).
        normal = (copy.local or copy).normal
        k = max(range(3), key=lambda i: abs(normal[i]))
        rising = normal[k] > 0  # its -end at the smaller coordinate along its axis
        pairs = edges_named(target, edges.which, ("+" if rising else "-") + "xyz"[k], copy, layout)
        faces = {name: found.upright() for name, found in layout.faces.get((target.id, copy.index), {}).items()}
        side = next((f for f in faces.values() if isinstance(f, ConeFace)), None)
        for name, face in faces.items():
            ends = [a if b == name else b for a, b in pairs if name in (a, b)]
            if name.startswith("inner ") and isinstance(face, FlatFace):  # a hollow's face, rounded as the hollow follows
                inner = name.removeprefix("inner ")
                band = _hollow_band(target, inner, pairs, size, bevel, layout)
                bare = None if band is None else _rounded_face(face, inner, pairs, band, bevel)
                if band is not None and bare is not None:
                    left, middle = bare
                    for other in spec.items:
                        for inst in layout.instances.get(other.id) or []:
                            if inst.host != (target.id, copy.index, name):
                                continue
                            shapes = print_shapes(other, inst.local or inst, face, layout)
                            if any(not left.holds(s, (-middle[0], -middle[1]), cut=True) for s in shapes):
                                asked(item, other, inst.index, target, name, float(f"{band:.4g}"), bevel, at, c,
                                       _place_values(other))  # fmt: skip
                                break
                continue
            if isinstance(face, BallFace) and ends:  # a dome's curve, over its flat face's rim
                run = max((run for _, end, run, _ in SPEC_CHECKS[target.kind].runs_along(target, edges.which, size, bevel)
                           if end in ends), default=0.0)  # fmt: skip
                for other in spec.items:
                    for moved in layout.instances.get(other.id) or []:
                        if moved.host != (target.id, copy.index, name):
                            continue
                        w = _reach_there(other, moved, face, layout)
                        high = sum((moved.origin[i] - copy.origin[i]) * copy.normal[i] for i in range(3)) / face.radius
                        low = fs.asin(min(max(high, -1.0), 1.0)) - fs.asin(min(w / face.radius, 1.0))
                        if low < run / face.radius - EPS:
                            asked(item, other, moved.index, target, name, shown, bevel, at, c, _place_values(other))
                            break
                for other, inst, points in coming_through(spec, face, (target.id, copy.index, name), layout):
                    highs = [sum((p[i] - copy.origin[i]) * copy.normal[i] for i in range(3)) / face.radius for p in points]
                    if fs.asin(min(max(min(highs), -1.0), 1.0)) < (run + SLIVER) / face.radius:
                        asked(item, other, inst.index, target, name, shown, bevel, at, c, _place_values(other),
                               where="coming out on")  # fmt: skip
                continue
            if isinstance(face, (SideFace, ConeFace)) and ends:
                axis = "xyz".index(face.axis)
                low, high = face.start[axis], face.start[axis] + face.length
                for end in ends:
                    # (a round-ended tab's half: along its thickness, from one broad face to the other)
                    at_start = end[0] == "-" if getattr(face, "half", None) is not None else (end == "-end") == rising
                    band = _cone_band(face, at_start, size, bevel)[1] if isinstance(face, ConeFace) else size
                    low, high = (low + band, high) if at_start else (low, high - band)
                for other in spec.items:
                    for moved in layout.instances.get(other.id) or []:
                        if moved.host != (target.id, copy.index, name):
                            continue
                        inst = moved.local or moved
                        if inst.lo is not None and inst.hi is not None:  # what stands round it: its box along it
                            first, last = inst.lo[axis], inst.hi[axis]
                        else:  # a cut: its outline along it (a cone's: along its slope, seen along its axis)
                            parts = _outline(other, layout, (face.reference[0], face.axis))
                            along = bbox(parts)[1] if parts else 0.0
                            if isinstance(face, ConeFace):
                                along *= face.lean[0]
                            first, last = inst.origin[axis] - along, inst.origin[axis] + along
                        if first < low - EPS or last > high + EPS:
                            where = other.get("place")
                            along_values = [p.distance for a, p in where.axes.items() if a == face.axis] if isinstance(
                                where, Place) else []  # fmt: skip
                            asked(item, other, inst.index, target, name, shown, bevel, at, c, along_values)  # not round it
                            break
                for other, inst, points in coming_through(spec, face, (target.id, copy.index, name), layout):
                    if any(p[axis] < low + SLIVER or p[axis] > high - SLIVER for p in points):  # or a sliver from it
                        asked(item, other, inst.index, target, name, shown, bevel, at, c, _place_values(other),
                               where="coming out on")  # fmt: skip
                continue
            if not isinstance(face, FlatFace):
                continue
            band = size
            if side is not None and face.shape == "disc" and ends:  # a cone's end: as far in as the round meets it
                axis = "xyz".index(side.axis)
                band = _cone_band(side, abs(face.centre[axis] - side.start[axis]) < EPS, size, bevel)[0]
            found = _rim_left(face, name, pairs, size, bevel, opened) if name in opened else _rounded_face(
                face, name, pairs, band, bevel, SPEC_CHECKS[target.kind].end_bands(target, name, size, bevel) if ends else None,
                outline_corners(target, edges.which))  # fmt: skip
            if found is None:
                continue
            rounded, middle = found
            for other in spec.items:
                for moved in layout.instances.get(other.id) or []:
                    if moved.host != (target.id, copy.index, name):
                        continue
                    inst = moved.local or moved
                    footing = _footing(other)
                    turned = turned_outline(other, layout, face.axes)
                    footprint = turned if turned is not None else footing if footing is not None else _covered(
                        other, layout, face)  # fmt: skip
                    if not footprint:
                        continue
                    p1, p2 = face.frame.on(inst.origin)
                    cut = SOLVE[other.kind].cut
                    on = face.holds(footprint, (p1, p2), cut=cut)
                    if (on and not rounded.holds(footprint, (p1 - middle[0], p2 - middle[1]), cut=cut)) or (
                            not on and _over_rounded_side(face, rounded, middle, footprint, (p1, p2))):  # fmt: skip
                        asked(item, other, inst.index, target, name, shown, bevel, at, c, _place_values(other),
                               whole=target.id in layout.shells)  # fmt: skip
                        told.add(other.id)
                        break
            if copy.local is None:
                ends_too.append((face, rounded, middle, (target.id, copy.index, name)))
    for face, rounded, middle, host in ends_too:
        for other, inst, shapes in coming_out(spec, face, host, layout):
            if other.id not in told and any(
                    face.holds(s, (0.0, 0.0), cut=True) and not rounded.holds(s, (-middle[0], -middle[1]), cut=True)
                    for s in shapes):  # fmt: skip
                asked(item, other, inst.index, target, host[2], shown, bevel, at, c, _place_values(other),
                       where="coming out on")  # fmt: skip
                return


def _hollow_band(target: Item, name: str, pairs: Sequence[tuple[str, str]], size: float, bevel: bool,
                 layout: Layout) -> float | None:  # fmt: skip
    """How far in on the inside of a hollowed body's face ``name`` its hollow's own round, following a rounding of the
    edges ``pairs`` made before it (shell.md), takes: the size less the wall (a bevel's, the wall by ``2 - √2`` less);
    None where it takes nothing there, or the face is open. A fuzz's slot in the floor of a hollowed rod, its rims
    rounded nearly to its middle, ran out under the hollow's round (V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-eighth part)."""
    shell = layout.shells.get(target.id)
    wall = shell.get("thickness") if shell is not None else None
    if shell is None or not isinstance(wall, Value) or not any(name in pair for pair in pairs):
        return None
    opened = shell.get("open")
    if isinstance(opened, Faces) and any(name in pair and set(pair) & set(opened.faces) for pair in pairs):
        return None
    band = size - mm(wall) * ((2.0 - math.sqrt(2.0)) if bevel else 1.0)
    return band if band > EPS else None


def _over_rounded_side(face: FlatFace, rounded: FlatFace, middle: tuple[float, float], footprint: Footprint,
                       at: tuple[float, float]) -> bool:  # fmt: skip
    """Whether what overhangs a rectangular face lies over a side of it a rounding takes in (where the face as the
    rounding leaves it, ``rounded`` about ``middle``, stops short of it): over the edge it rounds, joined there, the
    round would run into it (a tube on a post's side, wider than it, its vertical edges rounded: a fuzz's,
    OpenCascade's solid invalid). What overhangs only sides not rounded is left. A round end's rim rounded runs all
    round it: what overhangs it, or a tube's end's bore, lies over a rounded rim (rods on a rod's end past its rim,
    which is rounded: a fuzz's, held 0.022 mm loosely: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third
    part)."""
    if face.shape in ("disc", "annulus"):
        return rounded.half[0] < face.half[0] - EPS or rounded.inner_radius > face.inner_radius + EPS
    if face.shape == "profile" and face.profile is not None and rounded.profile is not None:
        # An outline's end: its edges rounded all round it, over one of them; its corners alone, over one.
        (a, b), (c, d) = face.profile.box(), rounded.profile.box()
        if max(abs(a[k] - c[k]) + abs(b[k] - d[k]) for k in (0, 1)) > EPS:
            return True
        over = ([footprint.moved(*at)] if isinstance(footprint, Shape) else
                [(Shape.disc((q.centre[0] + at[0], q.centre[1] + at[1]), q.half[0]) if q.disc else
                  Shape.rect((q.centre[0] + at[0], q.centre[1] + at[1]), q.half)) for q in footprint])  # fmt: skip
        return any(shape.inside(p) for shape in over for p in corners(face.profile)
                   if rounded.profile.distance((p[0] - middle[0], p[1] - middle[1])) > EPS)  # fmt: skip
    if face.shape != "rect":
        return False
    shapes = ([footprint.moved(*at)] if isinstance(footprint, Shape) else
              [(Shape.disc((q.centre[0] + at[0], q.centre[1] + at[1]), q.half[0]) if q.disc else
                Shape.rect((q.centre[0] + at[0], q.centre[1] + at[1]), q.half)) for q in footprint])  # fmt: skip
    far = max(face.half) + max(max(abs(b) for b in shape.box()[k]) for shape in shapes for k in (0, 1))
    for k in (0, 1):
        o = 1 - k
        for sign in (1.0, -1.0):
            inner = middle[k] + sign * rounded.half[k]
            if sign * inner >= face.half[k] - EPS:
                continue  # this side isn't taken in
            lo, hi = sorted((inner, sign * far))
            half = [0.0, 0.0]
            centre = [0.0, 0.0]
            half[k], centre[k] = (hi - lo) / 2, (hi + lo) / 2
            half[o], centre[o] = face.half[o], 0.0
            strip = Shape.rect((centre[0], centre[1]), (half[0], half[1]))
            if any(shapes_overlap(strip, shape) for shape in shapes):
                return True
    return False


def rim_reached_into(spec: PartSpec, item: Item, target: Item, size: float, bevel: bool, layout: Layout, at: str,
                     c: Collect) -> None:  # fmt: skip
    """What is on the face round a cut's mouth within a rounding (a bevel) of its rim: asked about (edges.md).

    A cut's rim is rounded after what is cut into the face round it or
    stands there (frame.md), the round running out over the face by its size
    all round the mouth: another copy's mouth within twice that (rounded
    too), another cut's mouth or what stands there within it (and further, by
    as much as a rounding of that one's rim or of its joint runs out), or the
    face's edge, and the round runs into it (OpenCascade made none round a
    fuzz's two holes 1.5 apart, their rims rounded 0.9 mm; where it makes
    one, the part is not what the definitions say). The face's edge a mouth
    lies along (a pocket flush with it: a step) is no rim's: the round stops
    there. Asked, with the values that put them there: further apart, or a
    smaller rounding. On a flat face.
    """
    from forge_spec.geometry import _walls
    from forge_spec.items.solve._common import _item_values
    from forge_spec.placement import _outline_fields, _place_values

    what = "bevel" if bevel else "rounding"
    verb = "bevels" if bevel else "rounds"
    reach = size + (0.0 if bevel else 2 * EPS)  # a round's band, touched, is reached into
    printed: dict[tuple[str, int, str], list[tuple[Item, Instance, list[Shape], str, _Span | None]]] = {}
    spreads: dict[str, tuple[float, Item | None]] = {}
    for copy in layout.instances.get(target.id) or []:
        if copy.host is None:
            continue
        face = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
        if isinstance(face, SideFace):
            if _side_rim(spec, item, target, copy, face, size, bevel, layout, at, c):
                return
            continue
        if isinstance(face, (BallFace, ConeFace)):
            if _curved_rim(spec, item, target, copy, face, size, bevel, layout, at, c):
                return
            continue
        if not isinstance(face, FlatFace):
            continue
        mouth = print_shapes(target, copy, face, layout)
        if not mouth:
            continue
        rim = [q for m in mouth for q in m.pieces]
        walls = [w for w in _walls(face) if not any(_along(w, q) for q in rim)]
        mine = [*_item_values(target, *_outline_fields(target)), *_place_values(target)]
        whose = f"the rim of {target.id} copy {copy.index + 1} on {copy.host[0]}'s {copy.host[2]} face, which {item.id} "
        apart = pieces_apart(rim, walls)
        if apart < reach - 1e-9:
            c.problem("question", at,
                      whose + f"{verb} {size:g} mm, is within {size:g} mm of the face's edge: the {what} would run off "
                      f"it. Should it be further from the edge, or the {what} smaller?",
                      item.get("size" if bevel else "radius"), *mine)  # fmt: skip
            return
        if apart < reach + 2 * SLIVER - 1e-9:
            # A sliver of the face left between the round and the face's edge (a fuzz's pocket's corner 0.22 mm from
            # a peg's end's rim, its rim rounded 0.19 mm: OpenCascade made an invalid solid, every way; 0.15 mm built:
            # V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-third part), as one beside a rounding as big as fits.
            c.problem("question", at,
                      whose + f"{verb} {size:g} mm, is {apart:.3g} mm from the face's edge: the {what} would leave a "
                      f"sliver of the face, less than {2 * SLIVER:g} mm across, between them. Should it be further "
                      f"from the edge, or the {what} smaller?", item.get("size" if bevel else "radius"), *mine)  # fmt: skip
            return
        for rounding, edge, extra in _rounded_edges(spec, item, face, copy.host, layout):
            if pieces_apart(rim, [w for w in edge if not any(_along(w, q) for q in rim)]) < reach + extra - 1e-9:
                edges = rounding.get("edges")
                assert isinstance(edges, EdgeSet)
                theirs_size = rounding.get("size") or rounding.get("radius")
                c.problem("question", at,
                          whose + f"{verb} {size:g} mm, is within {size + extra:g} mm of where {rounding.id}'s "
                          f"{rounding.kind} of {edges.of}'s {said(edges.which)} starts on it: the two would run into "
                          f"each other. Should it be further from the edge, or the {what} smaller?",
                          item.get("size" if bevel else "radius"), theirs_size, *mine)  # fmt: skip
                return
        if copy.host not in printed:  # what is on each face, read once (thousands of copies: V2-stage4b-0c.md 3.5)
            on_face = [(other, inst, print_shapes(other, inst, face, layout), "on") for other in spec.items
                       for inst in layout.instances.get(other.id) or [] if inst.host == copy.host]  # fmt: skip
            on_face += [(other, inst, shapes, "coming out on")
                        for other, inst, shapes in coming_out(spec, face, copy.host, layout)]  # fmt: skip
            printed[copy.host] = [(*entry, _span(entry[2]) if entry[2] else None) for entry in on_face]
        here = _span(mouth)
        for other, inst, theirs, where, there in printed[copy.host]:
            if other.id == target.id and (where != "on" or inst.index <= copy.index):
                continue
            both = other.id == target.id
            if other.id not in spreads:
                spreads[other.id] = _spreads(spec, other)
            spread, by = (size, None) if both else spreads[other.id]
            if where != "on":
                spread, by = 0.0, None  # its rim's rounding is where it goes in
            need = reach + spread
            if not theirs or there is None or _far(here, there, need):
                continue
            if not _within(mouth, theirs, need, inside=where == "on"):
                continue
            theirs_too = "" if by is None else (
                f" (with {by.id}'s {spread:g} mm {by.kind} of its "
                f"{'rim' if _cut(other) else 'joint'})")
            c.problem("question", at,
                      f"{other.id} copy {inst.index + 1} {where} {copy.host[0]}'s {copy.host[2]} face is within "
                      f"{size + spread:g} mm of the rim of {target.id} copy "
                      f"{copy.index + 1}, which {item.id} {verb} {size:g} mm"
                      + (" (each copy's)" if both else theirs_too)
                      + f": the {what}, made after it, would run into it. Should they be further apart, or the "
                      f"{what} smaller?", item.get("size" if bevel else "radius"), *mine,
                      *([] if both else [*_item_values(other, *_outline_fields(other)), *_place_values(other)]),
                      *([] if by is None else [by.get("size") or by.get("radius")]))  # fmt: skip
            return


def _curved_gaps(spec: PartSpec, copy: Instance, near: float, face: BallFace | ConeFace, layout: Layout,
                 ) -> list[tuple[Item, Instance, float, float, str]]:  # fmt: skip
    """What is on a ball's surface or a cone's side with a copy there, or comes out on it (a cut right through:
    :func:`~forge_spec.placement.curved_exits`), each with how far it is from the cap (the circle) within ``near`` of
    the copy's point, and how far within it, held as the cap within its own reach of its point: on a ball, along the
    arc between the two caps; on a cone, the chord between their points less their reaches."""
    from forge_spec.placement import _reach_there, curved_exits

    host = copy.host
    assert host is not None

    def apart(point: Sequence[float], far: float, normal: Sequence[float] | None = None) -> tuple[float, float]:
        if isinstance(face, BallFace):
            n = normal if normal is not None else tuple((point[k] - face.centre[k]) / face.radius for k in range(3))
            angle = fs.acos(min(1.0, max(-1.0, sum(copy.normal[k] * n[k] for k in range(3)))))
            mine, theirs = (fs.asin(min(r / face.radius, 1.0)) for r in (near, far))
            return face.radius * (angle - mine - theirs), face.radius * (mine - angle - theirs)
        between = fs.hypot(*(copy.origin[k] - point[k] for k in range(3)))
        return between - near - far, near - between - far

    found: list[tuple[Item, Instance, float, float, str]] = []
    for other in spec.items:
        for inst in layout.instances.get(other.id) or []:
            if inst.host == host and not (other.id == copy.item and inst.index == copy.index):
                gap, inner = apart(inst.origin, _reach_there(other, inst, face, layout), inst.normal)
                found.append((other, inst, gap, inner, "on"))
    for other, inst, point, far in curved_exits(spec, layout, host):
        if not (other.id == copy.item and inst.index == copy.index):  # its own way out
            found.append((other, inst, *apart(point, far), "coming out on"))
    return found


def _curved_rim(spec: PartSpec, item: Item, target: Item, copy: Instance, face: BallFace | ConeFace, size: float,
                bevel: bool, layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A cut's rim on a ball's surface or a cone's side, rounded (bevelled): what is within it there, as on a flat face
    (:func:`rim_reached_into`), each held as the cap (the circle) within its reach of its point (:func:`_curved_gaps`;
    a fuzz's hole right through a ball, a boss standing over the edge of its mouth, made after it, its rim bevelled
    last: OpenCascade's bevel made an invalid solid: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part);
    and where a cut right through comes out there (a hole up through a dome from its flat face by a hole's rim on its
    surface, rounded: OpenCascade's round made an invalid solid: the fifty-seventh part), unless it comes out within
    the mouth clear of its rim. Whether it asked."""
    from forge_spec.items.solve._common import _item_values
    from forge_spec.placement import _outline_fields, _place_values, _reach_there

    host = copy.host
    if host is None:
        return False
    what, verb = ("bevel", "bevels") if bevel else ("rounding", "rounds")
    reach = size + (0.0 if bevel else 2 * EPS)
    mine = [*_item_values(target, *_outline_fields(target)), *_place_values(target)]
    for other, inst, gap, inner, where in _curved_gaps(spec, copy, _reach_there(target, copy, face, layout), face,
                                                        layout):  # fmt: skip
        both = other.id == target.id and where == "on"
        if both and inst.index <= copy.index:
            continue
        spread, spreader = (size, None) if both else _spreads(spec, other)
        if where != "on":
            spread, spreader = 0.0, None  # its rim's rounding is where it goes in
        if gap >= reach + spread - 1e-9 or (where != "on" and inner >= reach - 1e-9):
            continue
        theirs_too = "" if spreader is None else (
            f" (with {spreader.id}'s {spread:g} mm {spreader.kind} of its "
            f"{'rim' if _cut(other) else 'joint'})")
        c.problem("question", at,
                  f"{other.id} copy {inst.index + 1} {where} {host[0]}'s {host[2]} is within {size + spread:g} mm of "
                  f"the rim of {target.id} copy {copy.index + 1}, which {item.id} {verb} {size:g} mm"
                  + (" (each copy's)" if both else theirs_too)
                  + f": the {what}, made after it, would run into it. Should they be further apart, or the "
                  f"{what} smaller?", item.get("size" if bevel else "radius"), *mine,
                  *([] if both else [*_item_values(other, *_outline_fields(other)), *_place_values(other)]),
                  *([] if spreader is None else [spreader.get("size") or spreader.get("radius")]))  # fmt: skip
        return True
    return False


def _side_rim(spec: PartSpec, item: Item, target: Item, copy: Instance, face: SideFace, size: float, bevel: bool,
              layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A cut's rim round a side (a rod's, a bore's, a round-ended tab's end), rounded (bevelled): what is within it on
    the side, as on a flat face (:func:`rim_reached_into`), the side unrolled flat, which keeps how far apart things on
    it are (:func:`_unrolled`); its ends' edges, and where a rounding of them starts on it, and on a tab's end the
    edges where its half meets the tab's flat sides. Whether it asked."""
    from forge_spec.items.solve._common import _item_values
    from forge_spec.placement import _outline_fields, _place_values

    host = copy.host
    found = _unrolled(target, copy, face, layout)
    if host is None or found is None:
        return False
    angle, along, mouth = found
    what, verb = ("bevel", "bevels") if bevel else ("rounding", "rounds")
    reach = size + (0.0 if bevel else 2 * EPS)
    mine = [*_item_values(target, *_outline_fields(target)), *_place_values(target)]
    whose = f"the rim of {target.id} copy {copy.index + 1} round {host[0]}'s {host[2]}, which {item.id} "
    (_, lo), (_, hi) = mouth.box()
    ends: dict[str, tuple[float, float, Item | None]] = {"start": (along + lo, 0.0, None),
                                                         "end": (face.length - along - hi, 0.0, None)}
    for by, end, extra in _rounded_ends(spec, item, face, host, layout):
        gap, more, _ = ends[end]
        if extra > more:
            ends[end] = (gap, extra, by)
    for gap, extra, rounding in ends.values():
        if gap < reach + extra - 1e-9:
            where = "the side's end" if rounding is None else f"where {rounding.id}'s {rounding.kind} of its end starts"
            c.problem("question", at,
                      whose + f"{verb} {size:g} mm, is within {size + extra:g} mm of {where}: the {what} would run "
                      f"{'off it' if rounding is None else 'into it'}. Should it be further from the end, or the {what} "
                      "smaller?", item.get("size" if bevel else "radius"),
                      *([] if rounding is None else [rounding.get("size") or rounding.get("radius")]), *mine)  # fmt: skip
            return True
    if face.half is not None:  # a tab's round end: the half's edges, a quarter turn round from its middle either way
        (low, _), (high, _) = mouth.box()
        off = math.remainder(angle - math.radians(face.middle), 2 * math.pi) * face.radius
        if face.radius * math.pi / 2 - max(off + high, -(off + low)) < reach - 1e-9:
            c.problem("question", at,
                      whose + f"{verb} {size:g} mm, is within {size:g} mm of the edge of its round end: the {what} "
                      f"would run off it. Should it be further from the edge, or the {what} smaller?",
                      item.get("size" if bevel else "radius"), *mine)  # fmt: skip
            return True
    for other in spec.items:
        for inst in layout.instances.get(other.id) or []:
            if inst.host != copy.host or (other.id == target.id and inst.index <= copy.index):
                continue
            theirs = _unrolled(other, inst, face, layout)
            if theirs is None:
                continue
            both = other.id == target.id
            spread, spreader = (size, None) if both else _spreads(spec, other)
            moved = theirs[2].moved(math.remainder(theirs[0] - angle, 2 * math.pi) * face.radius, theirs[1] - along)
            if not _within([mouth], [moved], reach + spread):
                continue
            theirs_too = "" if spreader is None else (
                f" (with {spreader.id}'s {spread:g} mm {spreader.kind} of its "
                f"{'rim' if _cut(other) else 'joint'})")
            c.problem("question", at,
                      f"{other.id} copy {inst.index + 1} round {host[0]}'s {host[2]} is within "
                      f"{size + spread:g} mm of the rim of {target.id} copy {copy.index + 1}, which {item.id} {verb} "
                      f"{size:g} mm" + (" (each copy's)" if both else theirs_too)
                      + f": the {what}, made after it, would run into it. Should they be further apart, or the {what} "
                      "smaller?", item.get("size" if bevel else "radius"), *mine,
                      *([] if both else [*_item_values(other, *_outline_fields(other)), *_place_values(other)]),
                      *([] if spreader is None else [spreader.get("size") or spreader.get("radius")]))  # fmt: skip
            return True
    return False


def _unrolled(item: Item, inst: Instance, face: SideFace, layout: Layout,
              grow: float = 0.0) -> tuple[float, float, Shape] | None:  # fmt: skip
    """Where a copy of an item is round a side (the angle round it, in radians from its first reference axis, and how
    far along it from where it starts) and what it covers on it, the side unrolled flat (round it, the length of the
    arc; along it, as it is): a cut's mouth, the foot of what stands there. What is cut (stands) square to the side at
    its point, its outline a distance ``w`` across from it there, meets the side ``R asin(w / R)`` round it: a
    rectangle's sides stay straight, its half size round it ``R asin(w / R)``; a circle's ellipse, as wide round it,
    holds its outline (the arc's sine is no more than its sine at the widest). ``grow``: as far again out all round
    (a joint's rounding round the foot)."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.lean import ellipse
    from forge_spec.placement import _round_outline_axes

    frame = face.frame
    o = frame.origin
    du, dv, dn = frame.across((inst.origin[0] - o[0], inst.origin[1] - o[1], inst.origin[2] - o[2]))
    axes = (inst.face_axes if inst.face_axes is not None and not SOLVE[item.kind].cut
            else _round_outline_axes(item, face.upright()))  # fmt: skip
    parts = _outline(item, layout, axes)
    if not parts:
        return None
    h1, h2 = bbox(parts)
    if h1 >= face.radius - EPS or h2 <= EPS:
        return None
    arc = face.radius * fs.asin(h1 / face.radius)
    round_ = len(parts) == 1 and parts[0].disc
    shape = (ellipse(arc + grow, h2 + grow, (1.0, 0.0)) if round_ else
             Shape.rect((0.0, 0.0), (arc + grow, h2 + grow), (grow, grow, grow, grow)))  # fmt: skip
    return fs.atan2(dv, du), dn, shape


def _rounded_ends(spec: PartSpec, item: Item, face: SideFace, host: tuple[str, int, str],
                  layout: Layout) -> list[tuple[Item, str, float]]:  # fmt: skip
    """Each other rounding (bevel) of a round side's rims, at its start or its end, and how far along the side it
    runs from there."""
    body = spec.item(host[0])
    copies = layout.instances.get(host[0]) or []
    if body is None or host[1] >= len(copies):
        return []
    normal = copies[host[1]].normal
    k = max(range(3), key=lambda i: abs(normal[i]))
    rising = normal[k] > 0
    up = ("+" if rising else "-") + "xyz"[k]
    found: list[tuple[Item, str, float]] = []
    for other in spec.items:
        edges = other.get("edges")
        if other is item or not isinstance(edges, EdgeSet) or edges.of != body.id or edges.which == "joint":
            continue
        size_value = other.get("size") or other.get("radius")
        if not isinstance(size_value, Value):
            continue
        for a, b in edges_named(body, edges.which, up, copies[host[1]], layout):
            if host[2] not in (a, b):
                continue
            end = b if a == host[2] else a
            if end in ("+end", "-end"):
                found.append((other, "start" if (end == "-end") == rising else "end", mm(size_value)))
    return found


def _rounded_edges(spec: PartSpec, item: Item, face: FlatFace, host: tuple[str, int, str],
                   layout: Layout) -> list[tuple[Item, list[Line | Arc], float]]:  # fmt: skip
    """Each other rounding (bevel) of the edges round a face of a body, the face's edge as it leaves it (where its
    round starts), and how much further out it runs from there: none where the face is worked out as it leaves it
    (:func:`_rounded_face`: an upright rectangle's or disc's), its size along the face's whole edge
    otherwise."""
    from forge_spec.geometry import _walls
    from forge_spec.items.checks import SPEC_CHECKS

    body = spec.item(host[0])
    copies = layout.instances.get(host[0]) or []
    if body is None or host[1] >= len(copies):
        return []
    normal = copies[host[1]].normal
    k = max(range(3), key=lambda i: abs(normal[i]))
    up = ("+" if normal[k] > 0 else "-") + "xyz"[k]
    side = next((f for f in layout.faces.get((host[0], host[1]), {}).values()
                 if isinstance(f, ConeFace) and f.local is None), None)  # fmt: skip
    found: list[tuple[Item, list[Line | Arc], float]] = []
    for other in spec.items:
        edges = other.get("edges")
        if other is item or not isinstance(edges, EdgeSet) or edges.of != body.id or edges.which == "joint":
            continue
        size_value = other.get("size") or other.get("radius")
        if not isinstance(size_value, Value):
            continue
        size, bevel = mm(size_value), other.get("size") is not None
        pairs = edges_named(body, edges.which, up, copies[host[1]], layout)
        if not any(host[2] in pair for pair in pairs):
            continue
        if face.local is None and face.shape in ("rect", "disc", "annulus", "profile") and not any(face.corners):
            band = size
            if side is not None and face.shape == "disc":  # a cone's end: as far in as the round meets it
                axis = "xyz".index(side.axis)
                band = _cone_band(side, abs(face.centre[axis] - side.start[axis]) < EPS, size, bevel)[0]
            left = _rounded_face(face, host[2], pairs, band, bevel,
                                 SPEC_CHECKS[body.kind].end_bands(body, host[2], size, bevel),
                                 outline_corners(body, edges.which))  # fmt: skip
            if left is not None and max(left[0].half) > 0.0:  # (none of it left: as far as its whole edge runs in)
                rounded, middle = left
                found.append((other, list(Shape(tuple(_walls(rounded))).moved(*middle).pieces), 0.0))
                continue
        found.append((other, list(_walls(face)), size))
    return found


def _cut(item: Item) -> bool:
    """Whether an item is cut into what it is on (a hole, a slot, a pocket, letters cut in)."""
    from forge_spec.items.solve import SOLVE

    return SOLVE[item.kind].cut


def print_shapes(item: Item, inst: Instance, face: FlatFace, layout: Layout) -> list[Shape]:
    """What a copy of an item covers on a flat face, where it is on it: its outline's parts, or its turned (leaning)
    outline; letters, their ink's box."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.items.solve._common import _place_of, _turn, degrees
    from forge_spec.placement import _covered, _in_its_axes, _print_of

    on = _in_its_axes(item, face)
    p1, p2 = face.frame.on(inst.origin)
    if SOLVE[item.kind].lettered:
        parts = _covered(item, layout, on)
        place = _place_of(item)
        if place is not None and place.turn is not None:  # turned about its point, its ink's box with it
            turn = _turn(degrees(place.turn))
            return [Shape.rect(q.centre, q.half).turned(*turn).moved(p1, p2) for q in parts
                    if q.half[0] > EPS and q.half[1] > EPS]  # fmt: skip
    else:
        found = _print_of(item, inst.index, on, (p1, p2), layout)
        if found.shape is not None:
            return [found.shape.moved(p1, p2)]
        parts = found.parts
    return [(Shape.disc(q.centre, q.half[0]) if q.disc else Shape.rect(q.centre, q.half)).moved(p1, p2)
            for q in parts if q.half[0] > EPS and q.half[1] > EPS]  # fmt: skip


def coming_out(spec: PartSpec, face: FlatFace, host: tuple[str, int, str], layout: Layout,
               ) -> list[tuple[Item, Instance, list[Shape]]]:  # fmt: skip
    """Where cuts made into other faces come out on this one (a hole right through a block from its far face), as
    what is cut into it is there (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third part): each cut square to
    its face and unmoved whose way in crosses this face's plane, square to it, within its length, meeting the face
    there, with its outline where it crosses (:meth:`~forge_spec.items.solve.protocol.SolveKind.far_outline`), turned
    in its own face, turned (a fuzz's slot turned 176 degrees, right through a cone, its far end bevelled over it: its
    seventy-eighth part); from a face to one of them turned in its plane, turned between the two (its eighty-first)."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _in_its_axes, turned_outline

    if face.local is not None:
        return []
    frame = face.frame
    found: list[tuple[Item, Instance, list[Shape]]] = []
    for other in spec.items:
        entry = SOLVE[other.kind]
        if not entry.cut or entry.lettered:
            continue
        for inst in layout.instances.get(other.id) or []:
            if inst.host is None or inst.host == host or inst.local is not None or inst.direction is not None:
                continue
            n = inst.normal
            if sum(n[k] * frame.n[k] for k in range(3)) > -1.0 + 1e-9:
                continue
            length = inst.depth if inst.depth is not None else size_of(other, "depth")
            if length is None and isinstance(other.get("depth"), Through):  # as deep as the material under its face
                length = material_of_cut(other, layout)
            far = sum((inst.origin[k] - face.centre[k]) * n[k] for k in range(3))
            if length is None or not EPS < far <= length + EPS:
                continue
            p1, p2 = frame.on(tuple(inst.origin[k] - far * n[k] for k in range(3)))  # type: ignore[arg-type]
            into = layout.faces.get(inst.host[:2], {}).get(inst.host[2])
            if isinstance(into, FlatFace) and into.local is None and (into.turn != 0.0 or face.turn != 0.0):
                own = _in_its_axes(other, into).axes
                turned = turned_outline(other, layout, own)
                shapes = [turned] if turned is not None else [
                    Shape.disc(q.centre, q.half[0]) if q.disc else Shape.rect(q.centre, q.half)
                    for q in entry.far_outline(other, layout, own) if q.half[0] > EPS and q.half[1] > EPS]  # fmt: skip
                shapes = [_between(shape, into, face).moved(p1, p2) for shape in shapes]
                if any(face.meets(shape, (0.0, 0.0)) for shape in shapes):
                    found.append((other, inst, shapes))
                continue
            if isinstance(into, FlatFace) and into.local is None:
                turned = turned_outline(other, layout, _in_its_axes(other, into).axes)
                if turned is not None:  # turned, or an outline of its own (a hexagon's): in this face's axes
                    turned = turned if into.axes == face.axes else turned.swapped()
                    if face.meets(turned, (p1, p2)):
                        found.append((other, inst, [turned.moved(p1, p2)]))
                    continue
            parts = [q for q in entry.far_outline(other, layout, face.axes) if q.half[0] > EPS and q.half[1] > EPS]
            if not parts or not face.meets(parts, (p1, p2)):
                continue
            found.append((other, inst, [(Shape.disc(q.centre, q.half[0]) if q.disc else Shape.rect(q.centre, q.half))
                                        .moved(p1, p2) for q in parts]))  # fmt: skip
    return found


def _between(shape: Shape, into: FlatFace, face: FlatFace) -> Shape:
    """An outline about a point of one face, as another square to the same line names it, about where the line meets
    it: its axes turned to the other's, and seen from its other side where theirs run round the other way."""
    a, b = into.frame, face.frame
    (c, s), (p, q) = ((sum(w[k] * u[k] for k in range(3)) for u in (b.u, b.v)) for w in (a.u, a.v))
    if c * q - s * p > 0.0:
        return shape.turned(c, s)
    return shape.swapped().turned(p, q)


#: Across a box's side from its middle, in parts of its half size.
_FIFTHS = (-1.0, -0.5, 0.0, 0.5, 1.0)


def coming_through(spec: PartSpec, face: SideFace | ConeFace | BallFace, host: tuple[str, int, str], layout: Layout,
                   ) -> list[tuple[Item, Instance, list[tuple[float, float, float]]]]:  # fmt: skip
    """Where cuts made into other faces come out through a curved one (a hole up through a cone from its base and out of
    its side; V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part): each, with the points where the lines
    of its wall cross that face on their way in, as deep as it goes. A round cut's, or a box's square to its face,
    turned in it too."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _axis_vec, _cut_reach, turned_outline

    found: list[tuple[Item, Instance, list[tuple[float, float, float]]]] = []
    if face.local is not None or (isinstance(face, SideFace) and face.half is not None):
        return found
    for other in spec.items:
        entry = SOLVE[other.kind]
        if not entry.cut or entry.lettered or other.id in layout.unplaced:
            continue
        for inst in layout.instances.get(other.id) or []:
            if inst.host is None or inst.host == host or inst.frame is not None:
                continue
            axes = inst.face_axes or ("x", "y")
            parts = [q for q in entry.far_outline(other, layout, axes) if q.half[0] > EPS and q.half[1] > EPS]
            depth = inst.depth if inst.depth is not None else size_of(other, "depth") or _cut_reach(other, inst, layout)
            if depth is None and isinstance(other.get("depth"), Through):  # leaning: right through, too
                depth = math.inf
            if depth is None or (depth == math.inf and inst.host[0] != host[0]):
                continue  # right through what it is cut into, no further
            way = inst.direction if inst.direction is not None else inst.normal
            upright = inst.direction is None and axes[0] != axes[1]
            turned = turned_outline(other, layout, axes) if upright else None
            turns = [fs.sincos(2 * math.pi * j / _ACROSS_ALONG) for j in range(_ACROSS_ALONG)]
            rim: list[tuple[float, float]] = []
            if upright:
                e1, e2 = _axis_vec(axes[0]), _axis_vec(axes[1])
                if turned is not None:
                    rim = [q.at(j / _ACROSS_ALONG) for q in turned.pieces for j in range(_ACROSS_ALONG)]
                for part in parts if turned is None else ():
                    (c1, c2), (h1, h2) = part.centre, part.half
                    rim += ([(c1 + h1 * co, c2 + h1 * si) for si, co in turns] if part.disc else
                            [(c1 + h1 * a, c2 + h2 * b) for a in _FIFTHS for b in _FIFTHS if max(abs(a), abs(b)) == 1.0])
            elif len(parts) == 1 and parts[0].disc:
                e1 = _unit_cross((1.0, 0.0, 0.0) if abs(way[0]) < 0.9 else (0.0, 1.0, 0.0), way)
                e2 = _unit_cross(way, e1)
                rim = [(parts[0].half[0] * co, parts[0].half[0] * si) for si, co in turns]
            else:
                continue
            points = []
            for u, v in rim:
                p = tuple(inst.origin[i] + u * e1[i] + v * e2[i] for i in range(3))
                for t in _crossings(face, p, way):
                    if EPS < t <= depth + EPS:
                        points.append((p[0] - t * way[0], p[1] - t * way[1], p[2] - t * way[2]))
            if points:
                found.append((other, inst, points))
    return found


def _unit_cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]
    size = fs.hypot(x, y, z)
    return x / size, y / size, z / size


def _crossings(face: SideFace | ConeFace | BallFace, p: Sequence[float], way: Sequence[float]) -> list[float]:
    """How far along ``-way`` from a point its line crosses a curved face: within the face's ends, its half."""
    if isinstance(face, BallFace):
        o = [p[i] - face.centre[i] for i in range(3)]
        b = -sum(o[i] * way[i] for i in range(3))
        c = sum(x * x for x in o) - face.radius * face.radius
        roots = _roots(1.0, 2.0 * b, c)
        k = "xyz".index(face.up[1])
        sign = 1.0 if face.up[0] == "+" else -1.0
        return [t for t in roots if not face.dome or sign * (o[k] - t * way[k]) >= -EPS]
    k = "xyz".index(face.axis)
    i, j = (n for n in range(3) if n != k)
    if isinstance(face, SideFace):
        r0, slope = face.radius, 0.0
    else:
        r0, slope = face.start_radius, (face.end_radius - face.start_radius) / face.length
    x, y, z = p[i] - face.start[i], p[j] - face.start[j], p[k] - face.start[k]
    dx, dy, dz = -way[i], -way[j], -way[k]
    r, dr = r0 + slope * z, slope * dz
    roots = _roots(dx * dx + dy * dy - dr * dr, 2.0 * (x * dx + y * dy - r * dr), x * x + y * y - r * r)
    return [t for t in roots if -EPS <= z + t * dz <= face.length + EPS and r + t * dr >= 0.0]


def _roots(a: float, b: float, c: float) -> list[float]:
    """The real roots of ``a t^2 + b t + c``."""
    if abs(a) <= 1e-12:
        return [-c / b] if abs(b) > 1e-12 else []
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    root = math.sqrt(disc)
    return [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]


def _along(wall: Line | Arc, q: Line | Arc) -> bool:
    """Whether a piece of a face's edge and one of a mouth's run along each other for a stretch (a pocket flush with
    the face's edge), not meeting at a point only."""
    if type(wall) is not type(q):
        return False
    found = meet(wall, q)
    return any(abs(a[0] - b[0]) + abs(a[1] - b[1]) > EPS for a in found for b in found)


def _within(mine: Sequence[Shape], theirs: Sequence[Shape], gap: float, *, inside: bool = True) -> bool:
    """Whether two outlines (each as parts) share some area, or come within ``gap`` of each other; not ``inside``,
    theirs wholly within mine isn't (a cut coming out within a mouth comes out into it, not at its rim)."""
    if mine and theirs and _far(_span(mine), _span(theirs), gap):
        return False  # their boxes alone say so (400 holes' rims rounded on a plate took seconds pair by pair)
    for m in mine:
        for t in theirs:
            if pieces_apart(m.pieces, t.pieces) < gap - 1e-9:
                return True
            if (inside and m.inside(t.pieces[0].at(0.0))) or t.inside(m.pieces[0].at(0.0)):
                return True
    return False


#: A box round outlines on a face: its least corner and its greatest.
_Span = tuple[tuple[float, float], tuple[float, float]]


def _span(shapes: Sequence[Shape]) -> _Span:
    """The box round outlines: its least corner and its greatest."""
    boxes = [s.box() for s in shapes]
    return ((min(b[0][0] for b in boxes), min(b[0][1] for b in boxes)),
            (max(b[1][0] for b in boxes), max(b[1][1] for b in boxes)))  # fmt: skip


def _far(a: _Span, b: _Span, gap: float) -> bool:
    """Whether two boxes (each its least corner and its greatest) are more than ``gap`` apart along an axis."""
    return a[1][0] + gap < b[0][0] or b[1][0] + gap < a[0][0] or a[1][1] + gap < b[0][1] or b[1][1] + gap < a[0][1]


def _spreads(spec: PartSpec, other: Item) -> tuple[float, Item | None]:
    """How far a rounding (a bevel) of an item runs out over the face it is on, and which: a cut's rim's, a standing
    item's joint's; none, 0."""
    which = "top" if _cut(other) else "joint"
    for r in spec.items:
        edges = r.get("edges")
        if not isinstance(edges, EdgeSet) or edges.of != other.id or edges.which != which:
            continue
        v = r.get("radius") or r.get("size")
        if isinstance(v, Value):
            return mm(v), r
    return 0.0, None


#: The edge sets one names, by name (edges.md): "all" a box's every edge, "both" a rod's two rims.
_SETS = {"all": frozenset({"vertical", "top", "bottom"}), "both": frozenset({"top", "bottom"})}


def earlier_joint(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, at: str, c: Collect) -> bool:
    """A rounding (a bevel) of a joint another before it in the spec rounds already, named from either side: the
    writer's to fix, as for a body's own edges (:func:`earlier_roundings`; a fuzz's post's joint with a block bevelled
    0.21 mm, then 0.94 mm: the second found no edge, and the part was built with the first alone: V2-stage4b-0c.md
    3.5, revision 28, step 4's sixty-ninth part). Whether it said so."""
    mine = {target.id, edges.where_meets}
    for other in spec.items[: spec.items.index(item)]:
        theirs = other.get("edges")
        if isinstance(theirs, EdgeSet) and theirs.which == "joint" and {theirs.of, theirs.where_meets} == mine:
            c.fault(at + pointer("edges", "which"),
                    f"{item.id} {'bevels' if item.get('size') is not None else 'rounds'} the joint where {target.id} "
                    f"meets {edges.where_meets}, which {other.id} has already: an edge is rounded or bevelled once")  # fmt: skip
            return True
    return False


def earlier_roundings(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, size: float, size_name: str,
                      layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A rounding (a bevel) against those of the same body before it in the spec (edges.md; frame.md: made in the
    spec's order). Edges another rounds already aren't there to round again: the writer's to fix (all of a box's
    edges rounded 2 mm, then its top edges 1 mm, wasn't built). Edges running round corners an earlier rounding has
    rounded follow them, so the round is no bigger than theirs (it would reach past its own middle: the judge can't
    make it). Round corners another has bevelled ``s``, they run along each corner's bevel, ``s`` root 2 wide, cut
    back at each end by their own size times tan 22.5 degrees where they meet the edges beside it: less than
    ``s (1 + 1/root 2)``, they leave some of it (OpenCascade makes none that takes it all: a box's corners bevelled
    1 mm, then its top edges 2 mm, wasn't built). Edge sets that share edges by other names share them too (a tube's
    ``top`` and its ``outer``, both its far end's rim round its side: a fuzz's, its second bevel finding no edge:
    V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third part). Of edges named one by one (schema 1.17), a rounding
    that would run on smoothly round an earlier one's corner into an edge it doesn't name is asked about
    (:func:`_runs_on_round`). Whether it said so."""
    from forge_spec.items.solve import SOLVE

    up = _rising(target, layout)

    def named(which: str) -> frozenset[str]:
        found = SOLVE[target.kind].edges_named(target, which, up, {})
        pairs = {f"{a} {b}" for a, b in (sorted(p) for p in found)}
        numbers = outline_corners(target, which) if "side side" in pairs else None
        profile = target.get("profile")
        if numbers is not None and isinstance(profile, Profile):  # an outline's, each edge along it by its corner
            at_ = [q.ends()[1] for n, q in enumerate(Shape.of_profile(profile).pieces) if n in numbers]
            pairs = pairs - {"side side"} | {f"corner ({x:g}, {y:g})" for x, y in at_}
        return frozenset(pairs)

    mine = _SETS.get(edges.which, frozenset({edges.which}))
    bevel = size_name == "size"
    for other in spec.items[: spec.items.index(item)]:
        theirs_edges = other.get("edges")
        if not isinstance(theirs_edges, EdgeSet) or theirs_edges.of != target.id or theirs_edges.which == "joint":
            continue
        theirs = _SETS.get(theirs_edges.which, frozenset({theirs_edges.which}))
        shared = named(edges.which) & named(theirs_edges.which)
        if theirs & mine or shared:
            what = (f"{', '.join(sorted(theirs & mine))} edges" if theirs & mine else
                    "edge" + ("s" if len(shared) > 1 else "") + " " + ", and ".join(
                        f"at its outline's {e}" if e.startswith("corner") else f"between {' and '.join(e.split(' '))}"
                        for e in sorted(shared)))  # fmt: skip
            c.fault(at + pointer("edges", "which"),
                    f"{item.id} {'bevels' if bevel else 'rounds'} {target.id}'s {what}, which {other.id} has "
                    "already: an edge is rounded or bevelled once")  # fmt: skip
            return True
        if by_faces(edges.which) or by_faces(theirs_edges.which):
            if not _runs_round(box_pairs(target, edges.which, up), box_pairs(target, theirs_edges.which, up)):
                continue
        elif not ("vertical" in theirs or by_corners(theirs_edges.which)) or not mine & {"top", "bottom"}:
            continue
        their_size = other.get("size")
        if isinstance(their_size, Value):
            most = mm(their_size) * (1 + math.sqrt(0.5))
            if size < most - 1e-9:
                continue
            c.problem("cant", at + pointer(size_name),
                      f"a {size:g} mm {item.kind} of {target.id}'s {said(edges.which)} runs round its corners, which "
                      f"{other.id} bevels {mm(their_size):g} mm: it would take each corner's bevel away along them, "
                      f"so it must be less than {most:.4g} mm", item.get(size_name), their_size)  # fmt: skip
            return True
        radius = other.get("radius")
        if isinstance(radius, Value) and size > mm(radius) + 1e-9:
            c.problem("cant", at + pointer(size_name),
                      f"a {size:g} mm {item.kind} of {target.id}'s {said(edges.which)} runs round its corners, which "
                      f"{other.id} rounds {mm(radius):g} mm: it can be no bigger than they are", item.get(size_name),
                      radius)  # fmt: skip
            return True
    return KINDS[target.kind].single_edges == "faces" and _runs_on_round(spec, item, target, edges, up, at, c)


def _rising(target: Item, layout: Layout) -> str:
    """The way a body or a standing item rises, by its own faces' names (upright, where it is moved with what it is on)."""
    copies = layout.instances.get(target.id) or []
    n = (copies[0].local or copies[0]).normal if copies else (0.0, 0.0, 1.0)
    k = max(range(3), key=lambda i: abs(n[i]))
    return ("+" if n[k] > 0 else "-") + "xyz"[k]


def box_pairs(target: Item, which: str, up: str) -> frozenset[frozenset[str]]:
    """The edges a box's edge set names, each the two faces it lies between."""
    from forge_spec.items.solve import SOLVE

    return frozenset(frozenset(pair) for pair in SOLVE[target.kind].edges(which, up))


def _opposite(face: str) -> str:
    return ("-" if face[0] == "+" else "+") + face[1]


def _beside(corner: frozenset[str]) -> list[tuple[frozenset[str], frozenset[str]]]:
    """At each end of a box's edge, the two edges that run on from it there, each between one of its two faces and the
    face at that end."""
    a, b = sorted(corner)
    axis = next(iter({*"xyz"} - {a[1], b[1]}))
    return [(frozenset({a, end}), frozenset({b, end})) for end in ("+" + axis, "-" + axis)]


def _runs_round(mine: frozenset[frozenset[str]], theirs: frozenset[frozenset[str]]) -> bool:
    """Whether a rounding of edges ``mine`` runs round a corner an earlier one of ``theirs`` has rounded or bevelled:
    both the edges that corner is between at an end of it are its own."""
    return any(one in mine and two in mine for corner in theirs for one, two in _beside(corner))


def _runs_on_round(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, up: str, at: str, c: Collect) -> bool:
    """A box's edges rounded (bevelled), one ending at a corner an earlier fillet has rounded, and not the edge beyond
    it (schema 1.17; V2-stage4b-0d2.md 3): the one runs on smoothly round the corner into the other, and a ball rolled
    along it with it, so both are rounded or neither is. Asked: which. Not where two of the corner's edges are rounded
    already: there each stops at the others' (a box's upright edges, its top's rounded first)."""
    mine = box_pairs(target, edges.which, up)
    rounded: dict[frozenset[str], Item] = {}
    for other in spec.items[: spec.items.index(item)]:
        theirs = other.get("edges")
        if isinstance(theirs, EdgeSet) and theirs.of == target.id and theirs.which != "joint" and other.get("radius") is not None:
            rounded.update(dict.fromkeys(box_pairs(target, theirs.which, up), other))
    every = box_pairs(target, "all", up) or box_pairs(target, "vertical", up) | box_pairs(target, "top", up)
    for corner, other in sorted(rounded.items(), key=lambda r: sorted(r[0])):
        for one, two in _beside(corner):
            if (one in mine) == (two in mine) or one in rounded or two in rounded or not {one, two} <= every:
                continue
            here, beyond = (one, two) if one in mine else (two, one)
            c.add("question", at + pointer("edges", "which"),
                  f"{item.id} {'bevels' if item.get('size') is not None else 'rounds'} {target.id}'s edge between its "
                  f"{_and(here)} faces, which runs on smoothly round the corner {other.id} rounds into the edge between "
                  f"its {_and(beyond)} faces, and the {'bevel' if item.get('size') is not None else 'rounding'} with "
                  f"it. Should that edge be {'bevelled' if item.get('size') is not None else 'rounded'} too, or neither?")  # fmt: skip
            return True
    return False


def _and(edge: frozenset[str]) -> str:
    return " and ".join(sorted(edge, key=lambda face: face[1]))


def listed_missing(target: Item, which: str, layout: Layout) -> tuple[str, str] | None:
    """Why a list of edges, each named by its two faces (schema 1.17), names one its item hasn't, if it does: the kind
    of problem, and what it says."""
    kind = KINDS[target.kind]
    one = ("an " if target.kind[:1] in "aeiou" else "a ") + target.kind
    how, called = ("faces", "faces") if by_faces(which) else ("points", "corners")
    if kind.single_edges != how:
        if not kind.edges:
            return "fault", f"{one} has no edges to round"
        other = {"faces": ', or edges by their two faces, ["+x+z"]',
                 "points": ", or edges along it by its outline's corners, [[x, y]]"}.get(kind.single_edges, "")  # fmt: skip
        return "fault", f"{one}'s edges aren't named by their {called}: say one of {list(kind.edges)}{other}"
    if how == "points":
        profile = target.get("profile")
        shape = Shape.of_profile(profile) if isinstance(profile, Profile) else None
        if shape is None or corner_numbers(shape, corners_of(which)) is not None:
            return None
        lost = next(p for p in corners_of(which) if corner_numbers(shape, [p]) is None)
        there = ", ".join(f"({x:g}, {y:g})" for x, y in corners(shape))
        return "fault", (f"{target.id}'s outline has no corner at ({lost[0]:g}, {lost[1]:g}): "
                         + (f"its corners are at {there}" if there else "it runs on smoothly all round"))  # fmt: skip
    end = target.get("end")
    if isinstance(end, Choice) and end.value == "round":
        return "unable", (f"{target.id}'s end is round, and the edges down its sides run on smoothly round it: Forge rounds "
                          'and bevels all of its rim ("vertical", or "top"), not that of one broad face alone, for now')  # fmt: skip
    foot = _opposite(_rising(target, layout))
    at_foot = [f"{a}{b}" for a, b in faces_of(which) if foot in (a, b)]
    if at_foot and "bottom" not in kind.edges:
        on = target.get("on")
        where = f"{on.item}" if isinstance(on, On) else "what it stands on"
        return "fault", (f"{target.id} has no edge {at_foot[0]} of its own: its {foot} face is its foot, where it is "
                         f'joined to {where} (its "joint")')  # fmt: skip
    return base_edges_missing(target, "bottom", layout) if at_foot else None


def listed_limit(target: Item, which: str, layout: Layout) -> float | None:
    """The largest rounding that fits on edges of a box named one by one: along each of an edge's two faces, as wide as
    the face is across from it, or half that where the edge across is rounded with it."""
    across = box_sizes(target, layout)
    if across is None:
        return None
    named = {frozenset(pair) for pair in faces_of(which)}
    return min(across[far[1]] / (2 if frozenset({face, _opposite(far)}) in named else 1)
               for a, b in faces_of(which) for face, far in ((a, b), (b, a)))  # fmt: skip


def listed_whole(target: Item, which: str, bevel: bool, limit: float, layout: Layout) -> bool:
    """Whether edges of a box named one by one, rounded as far as fits (``limit``), leave a whole shape: two along the
    same way either side of a face, which goes, its end round (as :func:`box_rounds_whole`'s ends)."""
    across = box_sizes(target, layout)
    if bevel or across is None:
        return False
    named = {frozenset(pair) for pair in faces_of(which)}
    if len({next(iter({*"xyz"} - {a[1], b[1]})) for a, b in faces_of(which)}) != 1:
        return False
    return all(across[far[1]] > limit + 1e-9 or frozenset({face, _opposite(far)}) in named
               for a, b in faces_of(which) for face, far in ((a, b), (b, a)))  # fmt: skip


def box_sizes(target: Item, layout: Layout) -> dict[str, float] | None:
    """How big a box-like item is along each axis its own faces are named by."""
    copies, height = layout.instances.get(target.id) or [], height_of(target)
    if not copies or height is None:
        return None
    up = _rising(target, layout)
    axes = (copies[0].local or copies[0]).face_axes or FACE_AXES[up]
    outline = _outline(target, layout, axes)
    if len(outline) != 1 or outline[0].disc:
        return None
    (h1, h2) = outline[0].half
    return {axes[0]: 2 * h1, axes[1]: 2 * h2, up[1]: height[0]}


def roundings_meet(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, size: float, size_name: str,
                   layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A rounding (a bevel) that runs along a face as far as an earlier one of the same body's runs from the edge across
    it, or leaves a sliver between them: a rod's two ends' rims, a plate's top and bottom edges, a tube's end's outer
    and inner rims, each rounded by its own item, each fitting alone (V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-eighth part: a disc 5 mm thick, its top rounded 3 mm and its bottom 3 mm, was accepted, and OpenCascade
    made no fillet). Asked: which is smaller. Whether it said so."""
    from forge_spec.items.checks import SPEC_CHECKS

    entry = SPEC_CHECKS[target.kind]
    bevel = size_name == "size"
    for other in spec.items[: spec.items.index(item)]:
        theirs = other.get("edges")
        if not isinstance(theirs, EdgeSet) or theirs.of != target.id or theirs.which == "joint":
            continue
        their_bevel = other.get("size") is not None
        their_size = other.get("size") or other.get("radius")
        if not isinstance(their_size, Value):
            continue
        listed = by_faces(edges.which) or by_faces(theirs.which)
        if listed:
            mine = _box_runs(target, edges.which, size, layout)
            across = _box_runs(target, theirs.which, mm(their_size), layout)
        else:
            mine = entry.runs_along(target, edges.which, size, bevel)
            across = entry.runs_along(target, theirs.which, mm(their_size), their_bevel)
        for face, edge, run, long in across:
            for my_face, my_edge, my_run, _ in mine:
                if listed and edge[1:] != my_edge[1:]:  # round a corner of the face, not across it
                    continue
                if my_face != face or my_edge == edge or my_run + run <= long - 2 * SLIVER + 1e-9:
                    continue
                c.problem("question", at + pointer(size_name),
                          f"{item.id}'s {size:g} mm {'bevel' if bevel else 'rounding'} of {target.id}'s "
                          f"{said(edges.which)} and {other.id}'s {mm(their_size):g} mm of its {said(theirs.which)} run "
                          f"{my_run + run:.4g} mm along the {long:.4g} mm between them: they would meet, or leave a "
                          "sliver. Should one of them be smaller?", item.get(size_name), their_size)  # fmt: skip
                return True
    return False


def _box_runs(target: Item, which: str, size: float, layout: Layout) -> list[tuple[object, str, float, float]]:
    """How far a rounding of a box's edges ``which`` runs along each of their faces: the face, the other face of the edge
    it runs from, how far, and how wide the face is across from it."""
    across = box_sizes(target, layout)
    if across is None:
        return []
    return [(face, far, size, across[far[1]]) for pair in box_pairs(target, which, _rising(target, layout))
            for face, far in (sorted(pair), sorted(pair, reverse=True))]  # fmt: skip


def after_thread(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, layout: Layout, at: str,
                 c: Collect) -> None:  # fmt: skip
    """A rounding or a bevel of a rod's end its thread reaches, after the thread in the spec: the writer's to reorder.

    Roundings, bevels and threads are made last, in the spec's order
    (frame.md): made after the thread, it would round or bevel the thread's
    end, which OpenCascade can't (an M8 rod, its thread then its ends'
    chamfers, was accepted and not built). A thread is cut into a bevelled
    end: listed before the thread, it is made so. So too the rim of what is
    cut into the rod's side where it is threaded (an M8 rod, a hole across
    it, its rim rounded after the thread: V2-stage4b-0c.md 3.5, revision 28,
    step 4's eightieth part).
    """
    copies = layout.instances.get(target.id) or []
    if not copies:
        return
    if edges.which == "top" and _cut(target):
        _rim_after_thread(spec, item, target, layout, at, c)
        return
    k = max(range(3), key=lambda i: abs(copies[0].normal[i]))
    ends = {e for pair in edges_named(target, edges.which, ("+" if copies[0].normal[k] > 0 else "-") + "xyz"[k], copies[0], layout)
            for e in pair if e in ("+end", "-end")}  # fmt: skip
    rod = height_of(target)
    for thread in spec.items[: spec.items.index(item)]:
        if thread.get("of") != target.id or "designation" not in KINDS[thread.kind].field_names:
            continue
        length = thread.get("length")
        reached = {"+end"} | ({"-end"} if not isinstance(length, Value) or rod is None or mm(length) >= rod[0] - EPS
                              else set())  # fmt: skip
        if ends & reached:
            c.fault(at + pointer("edges"),
                    f"{item.id} {'bevels' if item.get('size') is not None else 'rounds'} the end of {target.id} its "
                    f"thread {thread.id} reaches, but comes after the thread in the spec: list it before {thread.id} "
                    "(a thread is cut into a bevelled or rounded end; the thread's own end can't be bevelled after)")  # fmt: skip
            return


def _rim_after_thread(spec: PartSpec, item: Item, target: Item, layout: Layout, at: str, c: Collect) -> None:
    """:func:`after_thread` of the rim of a cut into a rod's side: any of it on the threaded stretch, the cut's reach
    along the rod and the rounding's past it."""
    from forge_spec.placement import _round_outline_axes

    size = item.get("size") if item.get("size") is not None else item.get("radius")
    for thread in spec.items[: spec.items.index(item)]:
        if "designation" not in KINDS[thread.kind].field_names:
            continue
        rod = spec.item(str(thread.get("of")))
        whole = height_of(rod) if rod is not None else None
        length = thread.get("length")
        for copy in layout.instances.get(target.id) or []:
            if rod is None or copy.host is None or copy.host[0] != rod.id or copy.host[2] != "side":
                continue
            stands = (layout.instances.get(rod.id) or [])[copy.host[1]]
            way = stands.direction or stands.normal
            along = sum((copy.origin[k] - stands.origin[k]) * way[k] for k in range(3))
            face = layout.faces.get((copy.host[0], copy.host[1]), {}).get("side")
            hole = layout.diameters.get(target.id)
            wide = [mm(m.diameter) for m in (target.get("counterbore"), target.get("countersink"))
                    if isinstance(m, (Counterbore, Countersink))]  # fmt: skip
            reach = (max([hole, *wide]) / 2 if hole is not None else
                     bbox(_outline(target, layout, _round_outline_axes(target, face)))[1] if isinstance(face, SideFace)
                     else 0.0) + (mm(size) if isinstance(size, Value) else 0.0)  # fmt: skip
            if isinstance(length, Value) and whole is not None and along + reach <= whole[0] - mm(length) + EPS:
                continue  # below where it is threaded
            c.fault(at + pointer("edges"),
                    f"{item.id} {'bevels' if item.get('size') is not None else 'rounds'} the rim of {target.id} in "
                    f"{rod.id}'s side where {thread.id} threads it, but comes after the thread in the spec: list it before "
                    f"{thread.id} (a thread is cut into what is rounded or bevelled there; its own cut edges can't be)")  # fmt: skip
            return


def joint_reached_into(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, size: float, layout: Layout,
                       at: str, c: Collect) -> None:  # fmt: skip
    """What is on a face round the foot of something standing there, within a joint's rounding (bevel) of it: asked
    about, as by a body's edge (:func:`reached_into`). The rounding fills the corner where it stands, out over the face
    by its size, after what is cut into the face or stands on it: a hole there would be filled over. What runs under
    its foot leaves the joint no whole edge to round: asked about too."""
    from forge_spec.placement import _covered, _footing, _place_values

    other_id = edges.where_meets
    meets = spec.item(other_id) if other_id is not None else None
    if meets is None:
        return
    on = target.get("on")
    standing, host = (target, meets) if isinstance(on, On) and on.item == meets.id else (meets, target)
    bevel = item.get("size") is not None
    for copy in layout.instances.get(standing.id) or []:
        if copy.host is None or copy.host[0] != host.id:
            continue
        if _joint_sides(spec, item, standing, copy, size, bevel, layout, at, c):
            return
        face = layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
        if isinstance(face, (BallFace, ConeFace)):
            if _curved_joint(spec, item, standing, host, copy, face, size, bevel, layout, at, c):
                return
            continue
        if isinstance(face, SideFace) and face.local is None:
            if _side_joint(spec, item, standing, host, copy, face, size, bevel, layout, at, c):
                return
            continue
        if not isinstance(face, FlatFace):
            continue
        # On a face moved with what it is on (a turned tab's side), as it stands upright, all on it so; on a turned
        # item's far face, along its own axes.
        moved = face.local is not None
        face = face.upright()
        foot = _covered(standing, layout, face)
        if not foot or _footing(standing) is not None:
            continue
        grown = [Shape.disc(p.centre, p.half[0] + size) if p.disc else
                 Shape.rect(p.centre, (p.half[0] + size, p.half[1] + size), (size, size, size, size)) for p in foot]  # fmt: skip
        here = face.frame.on(_unmoved(copy, moved).origin)
        on_it: list[tuple[Item, Instance, list[Shape], str]] = []
        for other in spec.items:
            for inst in layout.instances.get(other.id) or []:
                parts = _covered(other, layout, face) if inst.host == copy.host and other.id != standing.id else ()
                if parts:
                    there = face.frame.on(_unmoved(inst, moved).origin)
                    on_it.append((other, inst, [(Shape.disc(p.centre, p.half[0]) if p.disc else
                                                 Shape.rect(p.centre, p.half)).moved(*there) for p in parts], "on"))  # fmt: skip
        out = [] if moved else [(other, inst, shapes, "coming out on")
                                for other, inst, shapes in coming_out(spec, face, copy.host, layout)]  # fmt: skip
        for inst in layout.instances.get(standing.id) or []:
            if inst.host == copy.host and inst.index > copy.index and _bands_meet(
                    standing, _unmoved(copy, moved), _unmoved(inst, moved), face, layout, size, bevel):  # fmt: skip
                _copies_near(item, standing, host, copy, inst, size, bevel, at, c)
                return
        if not moved and _joint_by_rounded_edge(spec, item, standing, copy, face, foot, here, size, bevel, layout, at, c):
            return
        for other, inst, shapes, where in [*on_it, *out]:
            feet = [Shape.disc(p.centre, p.half[0]) if p.disc else Shape.rect(p.centre, p.half) for p in foot]
            apart = not any(shapes_overlap(f.moved(*here), q) for f in feet for q in shapes)
            if not apart:
                # Over its foot, cut into the face there or standing on it (revision 28, step 4's forty-ninth
                # part): the joint isn't whole there to round (a fuzz's chamfer round a ball's foot over a pocket,
                # and a cylinder's over one, OpenCascade made with its tolerance far too loose, or not at all).
                c.problem("question", at,
                          f"{other.id} copy {inst.index + 1} {where} {host.id}'s {copy.host[2]} face runs under the "
                          f"foot of {standing.id}, whose joint {item.id} {'bevels' if bevel else 'rounds'}: the "
                          "joint isn't whole there to round. Should they stand apart, or the joint be left?",
                          item.get("size" if bevel else "radius"), *_place_values(other), *_place_values(standing))  # fmt: skip
                return
            if any(shapes_overlap(g.moved(*here), q) for g in grown for q in shapes):
                _asked(item, other, inst.index, host, copy.host[2], size, bevel, at, c,
                       [*_place_values(other), *_place_values(standing)],
                       f"the foot of {standing.id}, whose joint {item.id} {'bevels' if bevel else 'rounds'}", where)  # fmt: skip
                return


def _joint_by_rounded_edge(spec: PartSpec, item: Item, standing: Item, copy: Instance, face: FlatFace,
                           foot: Sequence[Part], here: tuple[float, float], size: float, bevel: bool, layout: Layout,
                           at: str, c: Collect) -> bool:  # fmt: skip
    """A joint rounded (bevelled) whose rounding runs out over the face to where another rounding of the face's edges
    starts, or past it: asked about, as a cut's rim there is (:func:`rim_reached_into`; a fuzz's rib on a tube's end,
    its joint bevelled 0.28 mm with 0.19 left to the bevel of the tube's rim: V2-stage4b-0c.md 3.5, revision 28, step
    4's eightieth part). Not where the foot runs over the edge itself, or lies along it. Whether it asked."""
    from forge_spec.placement import _place_values

    if copy.host is None:
        return False
    sides = [q for p in foot for q in (Shape.disc(p.centre, p.half[0]) if p.disc else
                                       Shape.rect(p.centre, p.half)).moved(*here).pieces]  # fmt: skip
    for rounding, edge, extra in _rounded_edges(spec, item, face, copy.host, layout):
        edges = rounding.get("edges")
        apart = pieces_apart(sides, [w for w in edge if not any(_along(w, q) for q in sides)])
        if not isinstance(edges, EdgeSet) or not EPS < apart < size + extra - 1e-9:
            continue
        what, verb = ("bevel", "bevels") if bevel else ("rounding", "rounds")
        c.problem("question", at,
                  f"the foot of {standing.id} copy {copy.index + 1}, whose joint {item.id} {verb} {size:g} mm, is within "
                  f"{size + extra:g} mm of where {rounding.id}'s {rounding.kind} of {edges.of}'s {said(edges.which)} "
                  f"starts on that face: the two would run into each other. Should it stand further from the edge, or the "
                  f"{what} be smaller?", item.get("size" if bevel else "radius"),
                  rounding.get("size") or rounding.get("radius"), *_place_values(standing))  # fmt: skip
        return True
    return False


def _unmoved(inst: Instance, moved: bool) -> Instance:
    """A copy on a face moved with what it is on, as it stands with that upright; else itself."""
    return inst.local if moved and inst.local is not None else inst


def _joint_sides(spec: PartSpec, item: Item, standing: Item, copy: Instance, size: float, bevel: bool, layout: Layout,
                 at: str, c: Collect) -> bool:  # fmt: skip
    """What is cut into or stands on a flat side of something standing on a face, within a rounding (a bevel) of its
    joint of its foot: the rounding runs up that side by its size from the foot, after what is there, and would run
    into it, as on the face round its foot (:func:`joint_reached_into`; a fuzz's tube on a post's side beside the
    post's foot, its joint bevelled 0.2 mm: OpenCascade could make no bevel: V2-stage4b-0c.md 3.5, revision 28, step
    4's fifty-sixth part). Held as it stands upright, its sides with it. Whether it asked."""
    from forge_spec.placement import _covered, _place_values

    upright = copy.local or copy
    reach = size + (0.0 if bevel else 2 * EPS)
    for name, face in layout.faces.get((standing.id, copy.index), {}).items():
        if not isinstance(face, FlatFace):
            continue
        ways = [sum(w[k] * upright.normal[k] for k in range(3)) for w in (face.frame.u, face.frame.v)]
        j = next((m for m in (0, 1) if abs(abs(ways[m]) - 1.0) <= EPS), None)
        if j is None:
            continue  # not a side: its far face, or a face across its foot
        foot = -face.half[j] if ways[j] > 0.0 else face.half[j]
        for other in spec.items:
            spread, _ = (0.0, None) if other.id == standing.id else _spreads(spec, other)
            for inst in layout.instances.get(other.id) or []:
                if inst.host != (standing.id, copy.index, name):
                    continue
                parts = _covered(other, layout, face)
                if not parts:
                    continue
                there = face.frame.on((inst.local or inst).origin)
                for part in parts:
                    low, high = part.centre[j] + there[j] - part.half[j], part.centre[j] + there[j] + part.half[j]
                    apart = low - foot if foot < 0.0 else foot - high
                    if apart < reach + spread - 1e-9:
                        _asked(item, other, inst.index, standing, name, size, bevel, at, c,
                               [*_place_values(other), *_place_values(standing)],
                               f"the foot of {standing.id}, whose joint {item.id} {'bevels' if bevel else 'rounds'}")  # fmt: skip
                        return True
    return False


def _curved_joint(spec: PartSpec, item: Item, standing: Item, host: Item, copy: Instance, face: BallFace | ConeFace,
                  size: float, bevel: bool, layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A joint on a ball's surface or a cone's side rounded (bevelled): what is cut into the surface or stands on it
    under the foot, or within the rounding's size of it, or a cut right through coming out there, as on a flat face
    (:func:`joint_reached_into`), each held as the cap (the circle) within its reach of its point, as a cut's rim there
    is (:func:`_curved_rim`; a fuzz's slot on a ball under the edge of a boss's foot, its joint rounded 0.4 mm:
    OpenCascade held the solid 0.015 mm loosely: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part).
    Whether it asked."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _place_values, _reach_there

    verb = "bevels" if bevel else "rounds"
    reach = size + (0.0 if bevel else 2 * EPS)
    assert copy.host is not None
    if isinstance(face, BallFace) and _joint_by_rim(spec, item, standing, copy, face, size, bevel, layout, at, c):
        return True
    for other, inst, gap, _, where in _curved_gaps(spec, copy, _reach_there(standing, copy, face, layout), face,
                                                    layout):  # fmt: skip
        if other.id == standing.id and where == "on":
            # Another copy (overlapping ones are joined): their bands meeting, a bevel's reaching out from a box's
            # corners its size's diagonal (held as the cap round each, whose corners may point at each other).
            corners = math.sqrt(2.0) if bevel and not SOLVE[standing.kind].round else 1.0
            if inst.index > copy.index and -EPS <= gap < 2 * reach * corners - 1e-9:
                _copies_near(item, standing, host, copy, inst, size, bevel, at, c)
                return True
            continue
        if gap < -EPS:
            c.problem("question", at,
                      f"{other.id} copy {inst.index + 1} {where} {host.id}'s {copy.host[2]} runs under the foot of "
                      f"{standing.id}, whose joint {item.id} {verb}: the joint isn't whole there to round. Should "
                      "they stand apart, or the joint be left?", item.get("size" if bevel else "radius"),
                      *_place_values(other), *_place_values(standing))  # fmt: skip
            return True
        spread = _spreads(spec, other)[0] if where == "on" else 0.0
        if gap < reach + spread - 1e-9:
            _asked(item, other, inst.index, host, copy.host[2], size, bevel, at, c,
                   [*_place_values(other), *_place_values(standing)],
                   f"the foot of {standing.id}, whose joint {item.id} {verb}", where)  # fmt: skip
            return True
    return False


def _joint_by_rim(spec: PartSpec, item: Item, standing: Item, copy: Instance, face: BallFace, size: float,
                  bevel: bool, layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A joint on a ball rounded (bevelled) whose rounding runs down over it past a dome's rim (the foot of a dome or a
    ball standing on a face), or to where another rounding there starts: asked about, as on a flat face (:func:`_joint_by_rounded_edge`; a fuzz's block on a
    small dome's top, its joint bevelled 0.38 mm, the two bevels at its corner meeting over the bevel of the dome's rim:
    OpenCascade could make none: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-first part); and two bevels of a
    foot's corner that never meet, each running round past where the other could reach it. Whether it asked."""
    from forge_spec.placement import _place_values, _reach_there

    big, own, pole = face.radius, copy.local or copy, face.upright().frame.n
    foot = _reach_there(standing, copy, face, layout)
    corners = _bevels_meet(standing, own, face, size, layout) if bevel else None
    what, whose = ("bevel" if bevel else "rounding"), item.get("size" if bevel else "radius")
    if corners is not None and any(q is None for q in corners):
        c.problem("question", at,
                  f"the bevels {item.id} makes of the joint of {standing.id} copy {copy.index + 1} run so far round "
                  f"{copy.host[0] if copy.host else ''}'s ball that they never meet at its foot's corner. Should the "
                  "bevel, or the foot, be smaller?", whose, *_place_values(standing))  # fmt: skip
        return True
    if not (face.dome or face.seated) or copy.host is None:
        return False
    if corners is not None:  # as low as the lowest of them
        low = min(fs.asin(min(1.0, max(-1.0, sum(q[k] * pole[k] for k in range(3)) / big))) for q in corners if q)
    else:  # its foot held as the cap within its reach of its point; a round's ball rolled round it, against the dome
        high = fs.asin(min(1.0, max(-1.0, sum(own.normal[k] * pole[k] for k in range(3)))))
        low = high - (fs.asin(min(foot / big, 1.0)) + size / big if bevel else
                      fs.asin(min((foot + size) / (big + size), 1.0)))  # fmt: skip
    stands = next((i.host[0] for i in layout.instances.get(copy.host[0]) or [] if i.host is not None), None)
    bands: list[tuple[float, Item | None]] = [(0.0, None)]
    for other in spec.items:
        edges, value = other.get("edges"), other.get("size") or other.get("radius")
        if other is item or not isinstance(edges, EdgeSet) or not isinstance(value, Value):
            continue
        joint = edges.which == "joint" and {edges.of, edges.where_meets} == {copy.host[0], stands}
        if not joint and (edges.of != copy.host[0] or edges.which == "joint"):
            continue
        r = mm(value)
        if other.get("size") is not None:
            bands.append((r / big, other))
        elif joint:  # the ball rolled round its foot, against it from outside
            bands.append((fs.asin(r / (big + r)), other))
        elif 2 * r < big:  # the ball rolled round the rim, against the dome from within
            bands.append((fs.asin(r / (big - r)), other))
    band, rounding = max(bands, key=lambda b: b[0])
    if low >= band - 1e-9:
        return False
    foot_or_rim = "rim" if face.dome and stands is None else "foot"
    where = f"past its {foot_or_rim}" if rounding is None else (
        f"to where {rounding.id}'s {rounding.kind} round its {foot_or_rim} starts: the two would run into each other")  # fmt: skip
    c.problem("question", at,
              f"the {what} {item.id} makes of the joint of {standing.id} copy {copy.index + 1} runs down over "
              f"{copy.host[0]} {where}. Should it stand further from the {foot_or_rim}, or the {what} be smaller?", whose,
              *([] if rounding is None else [rounding.get("size") or rounding.get("radius")]), *_place_values(standing))  # fmt: skip
    return True


def _bevels_meet(standing: Item, copy: Instance, face: BallFace, size: float, layout: Layout) -> list[
        tuple[float, float, float] | None] | None:  # fmt: skip
    """Where the bevels of the joint of what stands on a ball with straight walls meet on the ball round its foot, from
    the ball's centre: a wall's edge there is as far out as the wall's plane's circle, its size further round the ball.
    None among them where two never meet; none at all of a foot that isn't such an outline."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import curved_named, turned_outline

    axes = copy.face_axes
    if axes is None or axes[0] == axes[1]:
        return None
    named, big = curved_named(standing, axes, face.up[1]), face.radius
    foot = turned_outline(named, layout, axes)
    if foot is None:
        sizes = SOLVE[standing.kind].turnable(named, layout, axes)
        if sizes is None or sizes[2] > 0.0:
            return None
        foot = Shape.rect((0.0, 0.0), (sizes[0], sizes[1]))
    sides = [p.ends() for p in foot.pieces if isinstance(p, Line)]
    if len(sides) != len(foot.pieces) or len(sides) < 3:
        return None
    around = 1.0 if foot.signed_area() > 0.0 else -1.0
    walls = []  # each one's way out, and how far out its bevel's edge is
    for a, b in sides:
        long = fs.hypot(b[0] - a[0], b[1] - a[1])
        n = (around * (b[1] - a[1]) / long, -around * (b[0] - a[0]) / long)
        walls.append((n, big * fs.sin(fs.asin(min(1.0, max(-1.0, (n[0] * a[0] + n[1] * a[1]) / big))) + size / big)))
    ways = [tuple(float(x == a) for x in "xyz") for a in axes]
    if copy.frame is not None:
        ways = [copy.frame.vector((w[0], w[1], w[2])) for w in ways]
    found: list[tuple[float, float, float] | None] = []
    for (n, far), (m, other) in zip(walls, [*walls[1:], walls[0]], strict=True):
        across = n[0] * m[1] - n[1] * m[0]
        if abs(across) < 1e-9:
            continue  # one wall, drawn in two
        p = ((far * m[1] - other * n[1]) / across, (n[0] * other - m[0] * far) / across)
        high = big * big - p[0] * p[0] - p[1] * p[1]
        found.append(None if high <= 0.0 else tuple(  # type: ignore[arg-type]
            p[0] * ways[0][k] + p[1] * ways[1][k] + math.sqrt(high) * copy.normal[k] for k in range(3)))
    return found


def _side_joint(spec: PartSpec, item: Item, standing: Item, host: Item, copy: Instance, face: SideFace, size: float,
                bevel: bool, layout: Layout, at: str, c: Collect) -> bool:  # fmt: skip
    """A joint round a side rounded (bevelled): what is cut into the side or stands on it under the foot, or within
    the rounding's size of it, the side unrolled flat (:func:`_unrolled`), as on a flat face (:func:`joint_reached_into`:
    a fuzz's pocket round a tube's side beside a tube standing there, its joint bevelled 1 mm, OpenCascade's solid
    invalid: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third part). Whether it asked."""
    from forge_spec.placement import _place_values

    found = _unrolled(standing, copy, face, layout)
    grown = _unrolled(standing, copy, face, layout, size + (0.0 if bevel else 2 * EPS))
    if found is None or grown is None or copy.host is None:
        return False
    angle, along, foot = found
    verb = "bevels" if bevel else "rounds"
    for other in spec.items:
        for inst in layout.instances.get(other.id) or []:
            if inst.host != copy.host or (other.id == standing.id and inst.index == copy.index):
                continue
            theirs = _unrolled(other, inst, face, layout)
            if theirs is None:
                continue
            moved = theirs[2].moved(math.remainder(theirs[0] - angle, 2 * math.pi) * face.radius, theirs[1] - along)
            if other.id == standing.id:  # another copy (overlapping ones are joined): their bands meeting
                if inst.index > copy.index and not shapes_overlap(foot, moved):
                    theirs_grown = _unrolled(other, inst, face, layout, size + (0.0 if bevel else 2 * EPS))
                    if theirs_grown is not None and shapes_overlap(grown[2], theirs_grown[2].moved(
                            math.remainder(theirs[0] - angle, 2 * math.pi) * face.radius, theirs[1] - along)):  # fmt: skip
                        _copies_near(item, standing, host, copy, inst, size, bevel, at, c)
                        return True
                continue
            if shapes_overlap(foot, moved):
                c.problem("question", at,
                          f"{other.id} copy {inst.index + 1} round {host.id}'s {copy.host[2]} runs under the foot of "
                          f"{standing.id}, whose joint {item.id} {verb}: the joint isn't whole there to round. Should "
                          "they stand apart, or the joint be left?", item.get("size" if bevel else "radius"),
                          *_place_values(other), *_place_values(standing))  # fmt: skip
                return True
            if shapes_overlap(grown[2], moved):
                _asked(item, other, inst.index, host, copy.host[2], size, bevel, at, c,
                       [*_place_values(other), *_place_values(standing)], f"the foot of {standing.id}, whose joint "
                       f"{item.id} {verb}", "round")  # fmt: skip
                return True
    return False


def _cone_band(cone: ConeFace, at_start: bool, size: float, bevel: bool) -> tuple[float, float]:
    """How far a rounding (a bevel) of a cone's rim at its start or its end reaches back from the edge: on its end, and
    along its axis on its side. A bevel's legs are its size; a round's, its radius over the tangent of half the angle
    the material makes there: 90 degrees less the cone's half angle at its wider end, more at its narrower
    (fillet.md: further back for faces at a narrower angle)."""
    here, there = (cone.start_radius, cone.end_radius) if at_start else (cone.end_radius, cone.start_radius)
    k = abs(cone.slope)
    q = math.sqrt(1.0 + k * k)
    t = k / (q + 1.0)  # the tangent of half the cone's half angle
    back = size if bevel else size * ((1.0 + t) / (1.0 - t) if here >= there else (1.0 - t) / (1.0 + t))
    return back, back / q  # along its slope, seen along its axis


def _bands_meet(standing: Item, a: Instance, b: Instance, face: FlatFace, layout: Layout, size: float,
                bevel: bool) -> bool:  # fmt: skip
    """Whether the bands two copies' joint's rounding (bevel) runs out over a flat face round their feet meet, the
    copies apart (overlapping ones are joined, their joint round both): each foot grown by its size, a bevel's band
    mitred at a box's corners (its two faces meet out there), a round's round; a foot turned in the face, held by how
    far apart the two are, a bevel's corners reaching out its size's diagonal (:func:`_copies_near`)."""
    from forge_spec.placement import _in_its_axes, _print_of

    reach = 2 * size * math.sqrt(2.0) + EPS  # what the two bands span between them at most
    if a.lo is not None and a.hi is not None and b.lo is not None and b.hi is not None and any(
            a.hi[k] + reach < b.lo[k] or b.hi[k] + reach < a.lo[k] for k in range(3)):  # fmt: skip
        return False  # far apart: their boxes alone say so
    on = _in_its_axes(standing, face)
    feet: list[list[Shape]] = []
    bands: list[list[Shape]] | None = []
    for inst in (a, b):
        p1, p2 = face.frame.on(inst.origin)
        found = _print_of(standing, inst.index, on, (p1, p2), layout)
        if found.shape is not None:
            feet.append([found.shape.moved(p1, p2)])
            bands = None
            continue
        parts = [q for q in found.parts if q.half[0] > EPS and q.half[1] > EPS]
        feet.append([(Shape.disc(q.centre, q.half[0]) if q.disc else Shape.rect(q.centre, q.half)).moved(p1, p2)
                     for q in parts])  # fmt: skip
        if bands is not None:
            bands.append([(Shape.disc(q.centre, q.half[0] + size) if q.disc else
                           Shape.rect(q.centre, (q.half[0] + size, q.half[1] + size),
                                      (0.0,) * 4 if bevel else (size,) * 4)).moved(p1, p2) for q in parts])  # fmt: skip
    if not feet[0] or not feet[1] or any(shapes_overlap(f, g) for f in feet[0] for g in feet[1]):
        return False
    if bands is not None:
        return any(shapes_overlap(f, g) for f in bands[0] for g in bands[1])
    apart = min(pieces_apart(f.pieces, g.pieces) for f in feet[0] for g in feet[1])
    return apart < 2 * size * (math.sqrt(2.0) if bevel else 1.0) - 1e-9


def _copies_near(item: Item, standing: Item, host: Item, copy: Instance, other: Instance, size: float, bevel: bool,
                 at: str, c: Collect) -> None:  # fmt: skip
    """Two copies of what stands on a face, apart, whose joint's rounding (bevel) bands meet between them, each running
    out by its size round its foot (a bevel's mitred at a box's corners, its two faces meeting out there): they run
    into each other, as a cut's copies' rims rounded within twice its size do (a fuzz's four posts round a ball's
    pole, their corners 0.34 mm apart, their joint bevelled 0.5 mm, OpenCascade refused, as down to 0.15 mm, and made
    at 0.1 mm; two posts on a plate turned to point corner to corner 0.6 mm apart, bevelled 0.25 mm, were built
    otherwise than the definitions say: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-eighth part). Asked:
    further apart, or a smaller rounding."""
    from forge_spec.items.solve._common import _item_values
    from forge_spec.placement import _outline_fields, _place_values

    what = "bevel" if bevel else "rounding"
    assert copy.host is not None
    c.problem("question", at,
              f"copies {copy.index + 1} and {other.index + 1} of {standing.id} on {host.id}'s {copy.host[2]} stand "
              f"so near each other that the {what}s of their joint, {item.id}'s {size:g} mm, each running out "
              f"round its foot, would run into each other. Should they stand further apart, or the {what} be "
              "smaller?",
              item.get("size" if bevel else "radius"), *_item_values(standing, *_outline_fields(standing)),
              *_place_values(standing))  # fmt: skip


def _asked(item: Item, other: Item, index: int, target: Item, face: str, size: float, bevel: bool, at: str,
           c: Collect, placed: Sequence[object] | None = None, edge: str | None = None, where: str = "on",
           whole: bool = False, since: bool = False) -> None:  # fmt: skip
    """Ask about what is within a rounding's (a bevel's) reach of an edge; ``whole``: of a hollowed body, rounded before
    anything is cut into it or stands on it (frame.md, "The order"); ``since``: what stands on a face made after it."""
    from forge_spec.items.solve._common import _item_values
    from forge_spec.placement import _outline_fields, _place_values

    what = "bevel" if bevel else "rounding"
    near = edge or f"an edge that {item.id} {'bevels' if bevel else 'rounds'}"
    c.problem("question", at,
              f"{other.id} copy {index + 1} {where} {target.id}'s {face}{'' if where == 'round' else ' face'} is within "
              f"{size:g} mm of {near}: the "
              + (f"{what} leaves none of the face under some of it ({target.id} is hollowed: it is made whole first, its "
                 "edges rounded). " if whole else f"{what}, made before it, leaves nothing under some of its foot. " if since
                 else f"{what}, made after it, would run into it. ")
              + f"Should it be further from {'it' if edge else 'the edge'}, or the {what} smaller?",
              item.get("size" if bevel else "radius"), *_item_values(other, *_outline_fields(other)),
              *(placed if placed is not None else _place_values(other)))  # fmt: skip


def base_over_cut(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, bevel: bool, layout: Layout, at: str,
                  c: Collect) -> None:  # fmt: skip
    """What is cut into a face under the foot of a body standing there, its edge set holding its base's edges with
    others (a cylinder's ``both``, a block's ``all``): asked about.

    Standing on the face, its base has no outside edges where the face
    holds it (edges.md), and the set rounds the rest; but over a pocket, a
    hole or letters cut there, its base is open, with edges round it, which
    the set rounds too (a fuzz's 12 mm rod on a block's face engraved under
    its foot, its ends bevelled 0.62 mm: OpenCascade could make no bevel,
    nor a rounding, over a pocket there; a pocket made after the rod is cut
    into the face under it alone, and its bevel was made there, not as the
    spec has it). Asked: stand apart, or leave its base out. Its base's
    edges alone (``bottom``) are asked about as none
    (:func:`base_edges_missing`).
    """
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _place_values

    if edges.which in ("bottom", "joint"):
        return
    for copy in layout.instances.get(target.id) or []:
        host = copy.host
        face = layout.faces.get((host[0], host[1]), {}).get(host[2]) if host is not None else None
        if host is None or not isinstance(face, FlatFace):
            continue
        face = face.upright()  # on a turned or leaning item's face: as they stand on it upright
        here = copy.local or copy
        k = max(range(3), key=lambda i: abs(here.normal[i]))
        up = ("+" if here.normal[k] > 0 else "-") + "xyz"[k]
        base = "-end" if "-end" in KINDS[target.kind].faces else ("-" if up[0] == "+" else "+") + up[1]
        if not any(base in pair for pair in edges_named(target, edges.which, up, copy, layout)):
            continue
        feet = print_shapes(target, here, face, layout)
        cuts = [(other, inst, print_shapes(other, inst.local or inst, face, layout), "cut into")
                for other in spec.items if _cut(other) and not SOLVE[other.kind].embossed(other)
                for inst in layout.instances.get(other.id) or [] if inst.host == host]  # fmt: skip
        out = [(other, inst, shapes, "coming out on") for other, inst, shapes in coming_out(spec, face, host, layout)]
        for other, inst, shapes, where in [*cuts, *out]:
            if any(shapes_overlap(f, q) for f in feet for q in shapes):
                c.problem("question", at,
                          f"{other.id} copy {inst.index + 1} {where} {host[0]}'s {host[2]} face runs under "
                          f"the foot of {target.id}: {target.id}'s base is open over it, and "
                          f"{item.id} would {'bevel' if bevel else 'round'} its edges there with the rest "
                          f"({said(edges.which)}), which can't be made. Should they stand apart, or {item.id} leave "
                          f"{target.id}'s base out?",
                          item.get("size" if bevel else "radius"), *_place_values(other), *_place_values(target))  # fmt: skip
                return


#: Points along each straight edge, and round each rim, what stands across it is looked for at.
_ACROSS_ALONG = 24


def stood_across(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, bevel: bool, layout: Layout, at: str,
                 c: Collect) -> None:  # fmt: skip
    """What stands across edges a rounding (a bevel) rounds, its material over them: asked about.

    Another body or what stands, beside the one rounded on the face they
    stand on (or anywhere), whose material lies over an edge the rounding
    runs along with the edge going on past it either side: the rounding
    would run into it and on again, which OpenCascade can't make (a fuzz's
    rod across a post's top edges on a ball, the post's top bevelled 0.56
    mm: refused every way; a round-ended tab across a post's top edges on a
    plate, so too). An edge all within it, or running into it at an end, is
    made (a block beside a post, over the whole of one of its top edges and
    the ends of two more: built). What stands on the rounded body is
    :func:`reached_into`'s; what it stands on, and its joint, are others'.
    Asked: stand apart, or the rounding left off them.
    """
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import _inside_body, _place_values

    if edges.which == "joint":
        return
    for copy in layout.instances.get(target.id) or []:
        normal = (copy.local or copy).normal
        k = max(range(3), key=lambda i: abs(normal[i]))
        faces = layout.faces.get((target.id, copy.index), {})
        lines = [found for a, b in edges_named(target, edges.which, ("+" if normal[k] > 0 else "-") + "xyz"[k], copy, layout)
                 for found in _edge_lines(faces, a, b) if found[0]]  # fmt: skip
        points = [p for line, _ in lines for p in line]
        if not points:
            continue
        lo = [min(p[i] for p in points) - EPS for i in range(3)]
        hi = [max(p[i] for p in points) + EPS for i in range(3)]
        for other in spec.items:
            if other.id == target.id or SOLVE[other.kind].cut:
                continue
            for inst in layout.instances.get(other.id) or []:
                if inst.host is not None and inst.host[:2] == (target.id, copy.index):
                    continue  # on the body rounded: reached_into's
                if copy.host is not None and (other.id, inst.index) == copy.host[:2]:
                    continue  # what it stands on
                if inst.lo is not None and inst.hi is not None and any(
                        inst.lo[i] > hi[i] or inst.hi[i] < lo[i] for i in range(3)):  # fmt: skip
                    continue
                if any(_runs_on_past([_inside_body(other, inst, p, layout) for p in line], rim) for line, rim in lines):
                    c.problem("question", at,
                              f"{other.id} copy {inst.index + 1} stands across {target.id}'s {said(edges.which)}, "
                              f"which {item.id} {'bevels' if bevel else 'rounds'}: the "
                              f"{'bevel' if bevel else 'rounding'} would run into it. Should they stand apart, or "
                              f"{item.id} be left off them?",
                              item.get("size" if bevel else "radius"), *_place_values(other),
                              *_place_values(target))  # fmt: skip
                    return


def floor_reached_into(spec: PartSpec, item: Item, target: Item, edges: EdgeSet, size: float, bevel: bool,
                       layout: Layout, at: str, c: Collect) -> None:  # fmt: skip
    """What is on a pocket's floor within a rounding (a bevel) of its floor's rim: asked about.

    The rounding fills the corner round the floor, out over it by its size,
    after what is cut into the floor or stands on it (frame.md): a hole's
    mouth there is filled over, what stands there run into (a fuzz's round
    pocket 2.86 mm across in a rod's end, its floor's rim bevelled 0.61 mm, a
    hole 1.01 mm across 0.67 mm off its middle: OpenCascade made no bevel).
    Asked, as round a body's edges (:func:`reached_into`): further in, or a
    smaller rounding.
    """
    from forge_spec.placement import _covered, _footing, _place_values, turned_outline

    if not _cut(target) or edges.which != "bottom":
        return
    for copy in layout.instances.get(target.id) or []:
        floor = layout.faces.get((target.id, copy.index), {}).get("bottom")
        if not isinstance(floor, FlatFace) or floor.shape not in ("rect", "disc"):
            continue
        half = (floor.half[0] - size, floor.half[1] - size)
        if min(half) <= EPS:
            continue
        r1, r2, r3, r4 = (max(r - size, 0.0) for r in floor.corners)
        flat = replace(floor, half=half, corners=(r1, r2, r3, r4))
        host = (target.id, copy.index, "bottom")
        for other in spec.items:
            for moved in layout.instances.get(other.id) or []:
                if moved.host != host:
                    continue
                inst = moved.local or moved
                footing = _footing(other)
                turned = turned_outline(other, layout, floor.axes)
                footprint = turned if turned is not None else footing if footing is not None else _covered(
                    other, layout, floor)  # fmt: skip
                if not footprint:
                    continue
                where = floor.frame.on(inst.origin)
                cut = _cut(other)
                if floor.holds(footprint, where, cut=cut) and not flat.holds(footprint, where, cut=cut):
                    _asked(item, other, inst.index, target, "bottom", size, bevel, at, c, _place_values(other))
                    return


def _runs_on_past(within: list[bool], rim: bool) -> bool:
    """Whether an edge, some of the points along it ``within`` another body, runs into it and on past it again: within
    it between points that aren't, either side (round a ``rim``, any stretch of it so)."""
    if not any(within) or all(within):
        return False
    if rim:
        return True
    first = within.index(True)
    last = len(within) - 1 - within[::-1].index(True)
    return first > 0 and last < len(within) - 1


def _inset_rounded(face: FlatFace, beside: set[str], size: float) -> tuple[FlatFace, tuple[float, float]] | None:
    """A rectangle with rounded corners, each side by the faces ``beside`` it moved in by ``size``, its corners between
    two of them rounded that much less; None where one of its rounded corners is between others."""
    a1, a2 = face.axes
    lo, hi = [-face.half[0], -face.half[1]], [face.half[0], face.half[1]]
    far = {(k, s): ("+" if s > 0 else "-") + axis in beside for k, axis in enumerate((a1, a2)) for s in (1, -1)}
    corners = []
    for (s1, s2), r in zip(((1, 1), (-1, 1), (-1, -1), (1, -1)), face.corners, strict=True):
        if r > 0.0 and not (far[(0, s1)] and far[(1, s2)]):
            return None
        corners.append(max(r - size, 0.0))
    for (k, s), moved in far.items():
        if moved and s > 0:
            hi[k] -= size
        elif moved:
            lo[k] += size
    if hi[0] - lo[0] <= EPS or hi[1] - lo[1] <= EPS:
        return replace(face, half=(0.0, 0.0), corners=(0.0, 0.0, 0.0, 0.0)), (0.0, 0.0)
    half = ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2)
    return (replace(face, half=half, corners=(corners[0], corners[1], corners[2], corners[3])),
            ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2))  # fmt: skip


def _edge_lines(faces: Mapping[str, object], a: str, b: str) -> list[tuple[list[tuple[float, float, float]], bool]]:
    """The edges where two faces of a body meet, each as :func:`_edge_points` gives one: an outline's end's, one along
    each of its pieces, and those along it, one at each of its corners from one end to the other; a turned outline's
    end's rims."""
    one, other = faces.get(a), faces.get(b)
    if isinstance(one, FlatFace) and other is None and b in ("side", "bore"):
        f, o = one.frame, one.centre

        def at(p: tuple[float, float]) -> tuple[float, float, float]:
            x, y, z = (o[i] + p[0] * f.u[i] + p[1] * f.v[i] for i in range(3))
            return x, y, z

        if one.shape == "profile" and one.profile is not None:
            return [([at(q.at(j / _ACROSS_ALONG)) for j in range(_ACROSS_ALONG + 1)], False)
                    for q in one.profile.pieces]  # fmt: skip
        if one.shape in ("disc", "annulus"):
            r = one.half[0] if b == "side" else one.inner_radius
            turns = [fs.sincos(2 * math.pi * j / _ACROSS_ALONG) for j in range(_ACROSS_ALONG)]
            return [([at((r * c, r * s)) for s, c in turns], True)] if r > EPS else []
    if a == b == "side":
        far, near = faces.get("+end"), faces.get("-end")
        ends = [e for e in (far, near) if isinstance(e, FlatFace) and e.profile is not None]
        if len(ends) == 2 and ends[0].profile is not None:
            f, o, n = ends[0].frame, ends[0].centre, ends[0].frame.n
            long = sum((o[i] - ends[1].centre[i]) * n[i] for i in range(3))
            return [([(o[0] + p[0] * f.u[0] + p[1] * f.v[0] - long * j / _ACROSS_ALONG * n[0],
                       o[1] + p[0] * f.u[1] + p[1] * f.v[1] - long * j / _ACROSS_ALONG * n[1],
                       o[2] + p[0] * f.u[2] + p[1] * f.v[2] - long * j / _ACROSS_ALONG * n[2])
                      for j in range(_ACROSS_ALONG + 1)], False) for p in corners(ends[0].profile)]  # fmt: skip
    return [_edge_points(one, other)]


def _edge_points(a: object, b: object) -> tuple[list[tuple[float, float, float]], bool]:
    """Points along the edge where two faces of a body meet, in turn, and whether it is a rim (closing on itself): two
    flat faces' (a box's), or a flat end's rim round a round side; none where the edge isn't one of those."""
    if isinstance(b, FlatFace) and not isinstance(a, FlatFace):
        a, b = b, a
    if not isinstance(a, FlatFace):
        return [], False
    f = a.frame
    o = a.centre
    found: list[tuple[float, float, float]] = []
    if isinstance(b, FlatFace):
        n = b.frame.n
        du = sum(n[i] * f.u[i] for i in range(3))
        dv = sum(n[i] * f.v[i] for i in range(3))
        if abs(abs(du) - 1.0) <= 1e-9:
            edge, way, half, along = f.u, du, a.half[0], (f.v, a.half[1])
        elif abs(abs(dv) - 1.0) <= 1e-9:
            edge, way, half, along = f.v, dv, a.half[1], (f.u, a.half[0])
        else:
            return [], False
        sign = 1.0 if way > 0 else -1.0
        for j in range(_ACROSS_ALONG + 1):
            t = along[1] * (2.0 * j / _ACROSS_ALONG - 1.0)
            x, y, z = (o[i] + sign * half * edge[i] + t * along[0][i] for i in range(3))
            found.append((x, y, z))
        return found, False
    if isinstance(b, SideFace) and b.half is not None and a.shape == "rect":  # a round-ended tab's half-circle
        out = [(1.0 if b.half[0] == "+" else -1.0) if axis == b.half[1] else 0.0 for axis in "xyz"]
        flat = "xyz".index(b.axis)
        across = [1.0 if k not in (flat, "xyz".index(b.half[1])) else 0.0 for k in range(3)]
        for j in range(_ACROSS_ALONG + 1):
            sin, cos = fs.sincos(math.pi * j / _ACROSS_ALONG)
            place = [b.start[i] + b.radius * (sin * out[i] + cos * across[i]) for i in range(3)]
            place[flat] = o[flat]  # on this broad face
            found.append((place[0], place[1], place[2]))
        return found, False
    if isinstance(b, SideFace | ConeFace | BallFace) and a.shape in ("disc", "annulus"):
        r = a.half[0] if not isinstance(b, SideFace) or b.outward else a.inner_radius
        for j in range(_ACROSS_ALONG):
            sin, cos = fs.sincos(2 * math.pi * j / _ACROSS_ALONG)
            x, y, z = (o[i] + r * (cos * f.u[i] + sin * f.v[i]) for i in range(3))
            found.append((x, y, z))
        return found, True
    return found, False


def base_edges_missing(
    target: Item, which: str, layout: Layout
) -> tuple[str, str] | None:
    """A body's base standing wholly on a face has no outside edges (docs/definitions/edges.md): asked whether its joint
    is meant; said where it has no joint to round (a revolution's: its edges are its ends' rims)."""
    if which != "bottom":
        return None
    copies = layout.instances.get(target.id) or []
    on = target.get("on")
    if not copies or not isinstance(on, On):
        return None
    joint = "joint" in KINDS[target.kind].edges
    kind = "question" if joint else "fault"
    instead = f": round the inside corner where they meet ({target.id}'s joint with {on.item}) instead?" if joint else ""
    for copy in copies:
        face = (
            layout.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
            if copy.host
            else None
        )
        if isinstance(face, (BallFace, ConeFace, SideFace)):
            # Round a side, on a ball or on a cone its foot is carried into what it stands on, following its curve
            # (place.md): it has no base of its own there (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-third
            # part; a cylinder's bottom on a dome was a planner's error).
            return kind, (f"{target.id} stands on {on.item}'s {on.face}, its foot carried into it, so its base has no "
                          f"edges{instead}")  # fmt: skip
        if not isinstance(face, FlatFace):
            return None
        if not face.holds(_outline(target, layout, face.axes), face.frame.on(copy.origin)):
            return None  # it overhangs: its base has outside edges there
    return kind, f"{target.id} stands wholly on {on.item}'s {on.face} face, so its base has no outside edges{instead}"


def box_rounding_limit(target: Item, which: str) -> float | None:
    """A box's edges (a block's, a post's): a radius up to its height and half its length and width; ``all`` halves the height too."""

    def s(name: str) -> float | None:
        return size_of(target, name)

    length, width, height = s("length"), s("width"), s("height")
    if length is None or width is None or height is None:
        return None
    across = min(length, width) / 2
    return {"vertical": across, "top": min(across, height), "bottom": min(across, height),
            "all": min(across, height / 2)}.get(which)  # fmt: skip


#: How near as big as fits a rounding leaves a sliver of a face beside its edges (mm): less than twice this across,
#: too few of its points for the judge to read its size by (a cylinder's end bevelled 2.99 mm of its 3 mm radius).
SLIVER = 0.05


def _sliver(item: Item, where: str, size: float, limit: float, whole: bool) -> str:
    """What is said of a rounding that leaves a sliver of a face beside its edges (:data:`SLIVER`)."""
    return (f"a {size:g} mm {item.kind} {where} leaves a sliver of a face beside them, less than {2 * SLIVER:g} mm "
            f"across: less than {limit - SLIVER:g} mm leaves more of it"
            + (f", or {limit:g} mm takes all of it" if whole else ""))  # fmt: skip


def box_rounds_whole(which: str, bevel: bool) -> bool:
    """A box's edges (a block's, a post's, a rib's, a tab's) rounded as far as fits, taking all of a face: its
    vertical edges rounded, its ends round whole (an obround), and nothing else (edges.md)."""
    return which == "vertical" and not bevel


def rod_rounds_whole(radius: float | None, length: float | None, which: str) -> bool:
    """A round end (a cylinder's, a boss's, a cone's, ``radius`` across it) rounded or bevelled as far as fits,
    taking all of it (a dome, a point), where its ``length`` leaves some of its side (edges.md)."""
    if radius is None or length is None or which not in ("top", "bottom", "both"):
        return False
    return radius < (length / 2 if which == "both" else length) - 1e-9


def rod_rounding_limit(target: Item, which: str) -> float | None:
    """A rod's end edges (a cylinder's, a boss's): limited by its radius and length."""

    def s(name: str) -> float | None:
        return size_of(target, name)

    diameter, length = s("diameter"), s("length") or s("height")
    if diameter is None or length is None:
        return None
    return {"top": min(diameter / 2, length), "bottom": min(diameter / 2, length),
            "both": min(diameter / 2, length / 2)}.get(which)  # fmt: skip


def curved_rim_rounding(target: Item, layout: Layout) -> float | None:
    """The largest rounding of a cut's rim on a ball's surface, round a rod's side or on a cone's (its bevel's is
    :func:`cut_rounding_limit`'s): the
    ball falling away under its mouth, the round's own ball, ``R - r`` from the ball's centre and ``w + r`` off the
    cut's axis (``w`` its outline's farthest reach from its point), touches its wall further down than ``r``, and stays
    above its floor, ``R - depth`` along its axis from the centre: ``r <= (R^2 - w^2 - (R - depth)^2) / (2 (R + w))``
    (a hole 8 mm across and 2 deep on a ball 21.17 across, its rim rounded 0.8 mm, its walls 1.2 mm high: OpenCascade
    made no fillet; 0.64 mm on one 4 across and 1 deep, at most, built: V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-first part). Past the ball's middle, or right through, it stays above that: ``r <= (R - w) / 2``, where the
    round's ball no longer fits between the cut's wall and the ball's surface (a hole 1.29 across, 2 deep, in a ball
    2.667 across, its rim rounded 0.58 mm: its seventy-eighth part). Round a side the same across it, where the mouth's
    edges face round it, ``w`` its half size round the side; on a cone's, its radius at the cut's point (a hole 6.65
    across in a cone 13.4 across there, its rim rounded 2 mm where 1.69 fits). None on any other face, or from inside a
    bore."""
    from forge_spec.placement import _reach_there, _round_outline_axes

    bored, sink = target.get("counterbore"), target.get("countersink")
    depth = mm(bored.depth) if isinstance(bored, Counterbore) else size_of(target, "depth")
    copies = layout.instances.get(target.id) or []
    host = copies[0].host if copies else None
    face = layout.faces.get((host[0], host[1]), {}).get(host[2]) if host is not None else None
    if host is not None and host[2].startswith("inner "):
        return None
    hole = layout.diameters.get(target.id)
    wide = [mm(m.diameter) for m in (bored, sink) if isinstance(m, (Counterbore, Countersink))]
    if isinstance(face, BallFace):
        w, big = _reach_there(target, copies[0], face, layout), face.radius
    elif isinstance(face, SideFace) and face.outward:
        big = face.radius
        w = (max(hole, *wide) if wide else hole) / 2 if hole is not None else bbox(
            _outline(target, layout, _round_outline_axes(target, face)))[0]  # fmt: skip
    elif isinstance(face, ConeFace):
        here, frame = copies[0].origin, face.upright().frame
        big = face.radius_at(sum((here[k] - frame.origin[k]) * frame.n[k] for k in range(3)) - face.length / 2)
        w = (max(hole, *wide) if wide else hole) / 2 if hole is not None else bbox(_outline(
            target, layout, copies[0].face_axes or (face.reference[0], face.axis)))[0]  # fmt: skip
    else:
        return None
    floor = max(big - depth, 0.0) if depth is not None else 0.0
    if w >= big:
        return None
    return max((big * big - w * w - floor * floor) / (2 * (big + w)), 0.0)

def cut_rounding_limit(target: Item, layout: Layout, *, rim: bool = False) -> float | None:
    """A cut's rim (a hole's, a slot's, a pocket's): limited by the material it is cut into; a counterbored hole's rim
    (``rim``), by its counterbore's depth, its wall's height. Into a rod's side from
    outside, its depth from its point less how far the side falls away under its mouth's edges round it
    (``R - sqrt(R^2 - w^2)``, ``w`` its half size round it): its wall is no higher there (a hole 18 across, 3 deep,
    into a rod 30 across, its walls nothing where they face round it, its rim rounded 0.3 mm, wasn't built). On a
    ball's surface, so too under its outline's farthest reach from its point, every way round (a fuzz's pocket 3.72 by
    3.63 mm and 1.11 deep on a ball 21.17 across, its walls 0.79 mm high at its corners, its rim bevelled 0.82 mm:
    OpenCascade made an invalid solid; V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-first part); on a cone's
    side, round it, at its narrowest under the outline (a hole 6 across and 1 deep on a cone 18 across there, its rim
    bevelled 0.6 mm: OpenCascade made none)."""

    def s(name: str) -> float | None:
        return size_of(target, name)

    material = material_of_cut(target, layout)
    depth = s("depth")
    bored = target.get("counterbore")
    if rim and isinstance(bored, Counterbore):
        depth = mm(bored.depth)
    copies = layout.instances.get(target.id) or []
    host = copies[0].host if copies else None
    side = layout.faces.get((host[0], host[1]), {}).get(host[2]) if host is not None else None
    if depth is not None and isinstance(side, SideFace) and side.outward and side.half is None:
        from forge_spec.placement import _round_outline_axes

        hole = mm(bored.diameter) if rim and isinstance(bored, Counterbore) else layout.diameters.get(target.id)
        w = hole / 2 if hole is not None else bbox(_outline(target, layout, _round_outline_axes(target, side)))[0]
        if w < side.radius:
            depth = max(depth - (side.radius - math.sqrt(side.radius * side.radius - w * w)), 0.0)
    elif depth is not None and host is not None and isinstance(side, (BallFace, ConeFace)) \
            and not host[2].startswith("inner "):  # fmt: skip
        from forge_spec.placement import _curve_fall

        depth = max(depth - _curve_fall(target, copies[0], layout, round_it=True), 0.0)
    deepest = (
        material
        if depth is None
        else min(depth, material)
        if material is not None
        else depth
    )
    return deepest

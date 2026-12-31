"""What a rounding's rule comes to, found on the part built before it (edges.md, "Edges by a rule"; V2-stage4b-0d2.md, 4).

A rounding's edges may be named by a rule (schema 1.18): every edge of the part, as it is when the rounding is made, that
turns one way and that each narrowing lets through. The preview builds what is made before it and asks each of its edges:
which way it turns (its two faces' ways out, half way along it), and which items made the faces either side of it, by the
names each step gave them. What it finds is written into the draft (``found``: each edge by those two faces, and where it
runs), the person confirms it, and the judge holds it to the rule on the spec's own shape (:mod:`forge_checks.ruled`),
which shares nothing with this.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from forge_plan.items.plan import PLAN
from forge_plan.planner import Plan
from forge_plan.write import Chain, Ref
from forge_spec.draft import EdgeRule, FaceOf, FoundEdge, Item, On
from forge_spec.geometry import Face, FlatFace, disc
from forge_spec.schema import KINDS
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepTools import BRepTools
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaces,
)
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as IndexedMap,
)
from OCP.ElSLib import ElSLib
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.IntTools import IntTools_FClass2d
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopoDS import TopoDS

from .names import Names
from .occt import boundary, edges, faces, vertices

__all__ = ["Asked", "CannotNameError", "found_edges"]

#: Two faces whose ways out differ by less than this along an edge run on smoothly into each other (radians), as the
#: judge has it; and two edges whose ways do (their cosine from 1).
_SMOOTH, _ALONG = math.radians(0.01), 1e-6
#: How far off an axis an edge that runs along it may be (mm).
_STRAIGHT = 1e-6
#: How far off an edge of the part as it stood one that runs along it now may be (mm).
_OFF = 1e-5

Vec = tuple[float, float, float]
Placed = Mapping[tuple[str, int], Mapping[str, Face]]
#: Places asked over a flat face, so many each way, to tell whose it is (:func:`_is_there`).
_EACH_WAY = 24
#: Places along an edge, for the area its loop goes round; and how near a corner the ways edges leave it are held, as much
#: of the shortest's length (two that leave alike bend apart there).
_ROUND, _NEAR = 48, 1e-3


class CannotNameError(Exception):
    """What a rule comes to can't be written: an edge of a sort Forge doesn't round yet."""


@dataclass
class _Edge:
    """One edge of the built part, as a rule asks of it."""

    edge: Any
    #: The numbers of the faces either side, which items made each, and each one's names on them.
    sides: tuple[int, int]
    by: tuple[frozenset[str], frozenset[str]]
    names: tuple[tuple[FaceOf, ...], tuple[FaceOf, ...]]
    turn: str
    curve: Any
    #: Whether it is on each face's outer boundary; None of a face that isn't flat.
    outer: tuple[bool | None, bool | None]
    ends: tuple[Any, Any] = field(default=(None, None))


@dataclass(frozen=True, eq=False)
class Asked:
    """A built part a rule is asked of: its shape, whose its faces are, and how it was made."""

    shape: Any
    names: Names
    plan: Plan
    chain: Chain
    items: Mapping[str, Item]
    #: Each item's faces where the solver has them, by its copy.
    placed: Placed


def found_edges(part: Asked, rule: EdgeRule, then: Asked | None = None) -> tuple[FoundEdge, ...]:
    """The edges of a built part a rule comes to, in the order of the shape; asked of the part as it stood ``then``
    (schema 1.19), those of it now that run along one it came to then and turn as that did."""
    with boundary("finding the edges a rule comes to"):
        every = _of(part)
        if then is None:
            return _joined([_written(e, part.items) for e in _come_to(part, every, rule)])
        before = _of(then)
        meant = _come_to(then, before, rule)
        still = [e for e in _sharp(part, every) if _runs_on(e, [one for one in meant if one.turn == e.turn])]
        return _joined([_written(e, part.items) for e in _smoothly_on(every, still)])


def _of(part: Asked) -> list[_Edge]:
    return _edges(part.shape, part.names, part.plan, part.chain, part.items, part.placed)


def _sharp(part: Asked, every: Sequence[_Edge]) -> list[_Edge]:
    """The edges a rule may take: where the part turns, but for letters' own and a thread's."""
    fine = {i.id for i in part.items.values() if not KINDS[i.kind].ruled_edges}
    return [e for e in every if e.turn in ("outside", "inside") and not (e.by[0] | e.by[1]) & fine]


def _come_to(part: Asked, every: Sequence[_Edge], rule: EdgeRule) -> list[_Edge]:
    return _smoothly_on(every, [e for e in _sharp(part, every) if _meets(e, rule)])


def _runs_on(e: _Edge, others: Sequence[_Edge]) -> bool:
    """Whether an edge runs along others, within their ends, all its length (a ball's seam cuts one in two, or no more)."""
    first, last = e.curve.FirstParameter(), e.curve.LastParameter()
    for share in (0.2, 0.5, 0.8):
        place = BRepBuilderAPI_MakeVertex(e.curve.Value(first + share * (last - first))).Vertex()
        if not any(BRepExtrema_DistShapeShape(place, other.edge).Value() <= _OFF for other in others):
            return False
    return True


# ----------------------------------------------------------------------
# The part's edges
# ----------------------------------------------------------------------
def _edges(shape: Any, names: Names, plan: Plan, chain: Chain, items: Mapping[str, Item], placed: Placed) -> list[_Edge]:
    whose = _Makers(plan, chain, items, placed)
    listed = faces(shape)
    made = [whose.of(face, names.of(face)) for face in listed]
    around = EdgeFaces()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, around)
    outer = _outers(listed)
    found = []
    for i in range(1, around.Extent() + 1):
        edge = TopoDS.Edge(around.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        beside: list[int] = []
        for other in around.FindFromIndex(i):
            n = next(n for n, face in enumerate(listed) if face.IsSame(other))
            if n not in beside:
                beside.append(n)
        if len(beside) != 2:  # a round face's seam
            continue
        a, b = beside
        curve = BRepAdaptor_Curve(edge)
        found.append(_Edge(edge, (a, b), (made[a][0], made[b][0]), (made[a][1], made[b][1]),
                           _turn(edge, curve, listed[a], listed[b]), curve,
                           (_on(outer[a], edge), _on(outer[b], edge)),
                           tuple(vertices(edge)[:2]) if len(vertices(edge)) > 1 else (None, None)))  # fmt: skip
    return _whole(found, listed, frozenset(i.id for i in items.values() if PLAN[i.kind].rounding))


def _whole(edges: Sequence[_Edge], listed: Sequence[Any], rounds: frozenset[str]) -> list[_Edge]:
    """Edges with each of their faces whole: pieces of one surface that run on into each other are one face, by all that
    made any of it (as :mod:`forge_checks.ruled` has it), though the build kept them apart."""
    into = list(range(len(listed)))

    def head(n: int) -> int:
        while into[n] != n:
            n = into[n]
        return n

    for e in edges:
        a, b = head(e.sides[0]), head(e.sides[1])
        if e.turn == "smooth" and a != b and _one_surface(listed[e.sides[0]], listed[e.sides[1]]):
            into[a] = b
    by: dict[int, tuple[frozenset[str], tuple[FaceOf, ...]]] = {}
    for e in edges:
        for n, who, named in zip(e.sides, e.by, e.names, strict=True):
            held = by.get(head(n), (frozenset(), ()))
            by[head(n)] = held[0] | who, tuple(dict.fromkeys((*held[1], *named)))
    # A round's own face is its round: where it ends flush with a face, that face goes on.
    for n, (who, named) in by.items():
        others = who - rounds
        if others:
            by[n] = others, tuple(one for one in named if one.item in others)
    return [replace(e, by=(by[head(e.sides[0])][0], by[head(e.sides[1])][0]), names=(by[head(e.sides[0])][1], by[head(e.sides[1])][1]))
            for e in edges]  # fmt: skip


def _one_surface(a: Any, b: Any) -> bool:
    """Whether two faces that run on smoothly into each other lie on one surface: a flat one, or one ball's, rod's, cone's
    or ring's."""
    p, q = BRepAdaptor_Surface(TopoDS.Face(a)), BRepAdaptor_Surface(TopoDS.Face(b))
    if p.GetType() != q.GetType():
        return False
    made = {GeomAbs_Plane: ("Plane", ()), GeomAbs_Sphere: ("Sphere", ("Radius",)), GeomAbs_Cylinder: ("Cylinder", ("Radius",)),
            GeomAbs_Cone: ("Cone", ("SemiAngle",)), GeomAbs_Torus: ("Torus", ("MinorRadius", "MajorRadius"))}.get(p.GetType())  # fmt: skip
    if made is None:
        return False
    kind, sizes = made
    s, t = getattr(p, kind)(), getattr(q, kind)()
    if any(abs(abs(getattr(s, size)()) - abs(getattr(t, size)())) > _STRAIGHT for size in sizes):
        return False
    if kind == "Plane":
        return True
    if kind == "Cone":  # its point, whichever circle it is made from
        return bool(s.Apex().Distance(t.Apex()) <= _STRAIGHT)
    if kind == "Cylinder":
        return bool(s.Axis().IsCoaxial(t.Axis(), 1e-9, _STRAIGHT) or s.Axis().IsCoaxial(t.Axis().Reversed(), 1e-9, _STRAIGHT))
    return bool(s.Location().Distance(t.Location()) <= _STRAIGHT)


def _on(outer: Any, edge: Any) -> bool | None:
    return None if outer is None else bool(outer.Contains(edge))


@dataclass(frozen=True, eq=False)
class _Side:
    """An edge of a flat face run with the face on its left, seen from outside: the numbers of its corners, and its curve
    from the one to the other."""

    edge: Any
    start: int
    end: int
    curve: Any
    back: bool

    def leaving(self, last: bool, by: float) -> Any:
        """Where it is ``by`` from its start (its end, back along it): held by its way and its bend there."""
        first = last == self.back
        t = self.curve.FirstParameter() if first else self.curve.LastParameter()
        at, way, bend = gp_Pnt(), gp_Vec(), gp_Vec()
        self.curve.D2(t, at, way, bend)
        v, a = np.array([way.X(), way.Y(), way.Z()]), np.array([bend.X(), bend.Y(), bend.Z()])
        step = by / float(fv.norm(v)) * (1.0 if first else -1.0)
        return step * v + step * step / 2.0 * a

    def places(self) -> Any:
        a, b = self.curve.FirstParameter(), self.curve.LastParameter()
        found = [self.curve.Value(a + (b - a) * k / _ROUND) for k in range(_ROUND + 1)]
        points = np.array([(p.X(), p.Y(), p.Z()) for p in found])
        return points[::-1] if self.back else points


def _outers(listed: Sequence[Any]) -> list[Any]:
    """The edges of each flat face's outer boundary (None for any other face). A face goes on over all that is in its plane,
    faces its way and meets it, if only at a point; and each loop of its edges goes round one piece of what isn't the face,
    as the judge has it: what is round a boss that touches the face's edge is none of what is round the face."""
    found: list[Any] = [None] * len(listed)
    planes: dict[int, tuple[Any, float]] = {}
    corners = IndexedMap()
    of: list[list[int]] = [[] for _ in listed]
    for n, face in enumerate(listed):
        if _is_flat(face):
            plane, held = BRepAdaptor_Surface(TopoDS.Face(face)).Plane(), TopoDS.Face(face)
            axis, at = plane.Axis().Direction(), plane.Location()
            out = np.array([axis.X(), axis.Y(), axis.Z()]) * (1.0 if plane.Direct() else -1.0)
            out = -out if held.Orientation() == TopAbs_REVERSED else out
            planes[n] = out, float(fv.dot(out, np.array([at.X(), at.Y(), at.Z()])))
            of[n] = [corners.Add(vertex) for vertex in vertices(face)]
    into = {n: n for n in planes}

    def head(n: int) -> int:
        while into[n] != n:
            n = into[n]
        return n

    at_corner: dict[int, list[int]] = {}
    for n in planes:
        for corner in of[n]:
            at_corner.setdefault(corner, []).append(n)
    for there in at_corner.values():
        for i, a in enumerate(there):
            for b in there[i + 1 :]:
                if head(a) != head(b) and float(fv.norm(planes[a][0] - planes[b][0])) < 1e-9 and abs(planes[a][1] - planes[b][1]) < _STRAIGHT:
                    into[head(a)] = head(b)
    whole: dict[int, list[int]] = {}
    for n in planes:
        whole.setdefault(head(n), []).append(n)
    for pieces in whole.values():
        outer = _round_the_outside([listed[n] for n in pieces], planes[pieces[0]][0], corners)
        for n in pieces:
            found[n] = outer
    return found


def _round_the_outside(pieces: Sequence[Any], out: Any, corners: Any) -> Any:
    """The edges round the outside of one flat face, in the pieces the build keeps it in."""
    sides: dict[int, list[_Side]] = {}
    known = IndexedMap()
    for piece in pieces:
        at = TopExp_Explorer(piece, TopAbs_EDGE)
        while at.More():
            edge = TopoDS.Edge(at.Current())
            at.Next()
            if BRep_Tool.Degenerated_s(edge):
                continue
            start, end = (corners.FindIndex(corner) for corner in (TopExp.FirstVertex_s(edge, True), TopExp.LastVertex_s(edge, True)))
            sides.setdefault(known.Add(edge), []).append(_Side(edge, start, end, BRepAdaptor_Curve(edge), edge.Orientation() == TopAbs_REVERSED))
    # (One that two pieces share, or that a face runs along both sides of, is none of its edges.)
    round_it = [one[0] for one in sides.values() if len(one) == 1]
    leaves: dict[int, list[_Side]] = {}
    for one in round_it:
        leaves.setdefault(one.start, []).append(one)
    outer, left = IndexedMap(), {id(one): one for one in round_it}
    while left:
        loop = [left.pop(next(iter(left)))]
        while (on := _over_the_air(loop[-1], leaves.get(loop[-1].end, []), out)) is not None and id(on) in left:
            loop.append(left.pop(id(on)))
        places = np.concatenate([one.places() for one in loop])
        if float(fv.matmul(np.cross(places, np.roll(places, -1, axis=0)).sum(axis=0), out)) > 0.0:
            for one in loop:
                outer.Add(one.edge)
    return outer


def _over_the_air(one: _Side, leave: Sequence[_Side], out: Any) -> _Side | None:
    """The next of a flat face's edges on from the end of one: of several that leave the corner there, the first round it
    on the side the face isn't."""
    if len(leave) < 2:
        return leave[0] if leave else None
    by = _NEAR * min(abs(each.curve.LastParameter() - each.curve.FirstParameter()) if each.curve.GetType() == GeomAbs_Line else
                     float(np.ptp(each.places(), axis=0).max()) for each in (one, *leave))  # fmt: skip
    back = one.leaving(True, by)
    back = back / float(fv.norm(back))
    square = np.cross(out, back)

    def turn(each: _Side) -> float:
        v = each.leaving(False, by)
        return fs.atan2(float(fv.matmul(v, square)), float(fv.matmul(v, back))) % (2.0 * math.pi)

    return min(leave, key=turn)


class _Makers:
    """Who made a face: by the step that made it and the role it gave it."""

    def __init__(self, plan: Plan, chain: Chain, items: Mapping[str, Item], placed: Placed) -> None:
        self.placed = placed
        #: A hollow's faces are its body's too.
        self.bodies = {i.id: str(i.get("of")) for i in items.values() if PLAN[i.kind].hollows}
        item_of = {planned.key: planned.item for planned in plan.items}
        # (a rounding made early, in its body's own tool, has its own steps there: they begin with its name)
        self.step = {step: first if (first := step.partition(".")[0]) in items else item_of.get(key, key)
                     for step, key in chain.owners.items()}  # fmt: skip
        self.refs: dict[tuple[str, str], list[tuple[Ref, FaceOf]]] = {}
        for (item, copy), named in chain.faces.items():
            for made, refs in named.items():
                # (a dome's foot, carried on down into what it stands on, goes on from its surface)
                name = "surface" if made == "side" and "surface" in KINDS[items[item].kind].faces else made
                for ref in refs:
                    self.refs.setdefault((ref.step, ref.role), []).append((ref, FaceOf(item, copy, name)))
        for (_, copy), done in chain.rounded.items():
            for each in done:
                for ref in each.refs:
                    self.refs.setdefault((ref.step, ref.role), []).append(
                        (ref, FaceOf(each.rounding, copy, "bevel" if each.bevel else "round")))  # fmt: skip

        for item, own in chain.rounds().items():
            for ref in own:
                if (ref.step, ref.role) not in self.refs:
                    self.refs[ref.step, ref.role] = [(ref, FaceOf(item, 0, ref.role))]

    def of(self, face: Any, names: frozenset[Any]) -> tuple[frozenset[str], tuple[FaceOf, ...]]:
        found: list[FaceOf] = []
        made: set[str] = set()
        for name in sorted(names):
            for ref, who in self.refs.get((name.step, name.role), ()):
                if any(way and not _faces(face, way) for way in (ref.normal, ref.flat)) or (ref.bent and _is_flat(face)):
                    continue
                made |= {who.item, *({self.step[name.step]} & self.bodies.keys() if name.step in self.step else ())}
                if who not in found:
                    found.append(who)
        # What was one face as it was made, and is left of one item's alone: a cone's end within another's, taken away with
        # that one's hollow (its name is on what is left of the other's still).
        if len({who.item for who in found}) > 1 and _is_flat(face):
            gone = [who for who in found if isinstance(at := self.placed.get((who.item, who.copy), {}).get(who.face), FlatFace)
                    and not _is_there(face, at)]  # fmt: skip
            if gone and len(gone) < len(found):
                found = [who for who in found if who not in gone]
                made -= {who.item for who in gone} - {who.item for who in found}
        # A turned outline's flat end is one of all it swept, its sides: it is the end (revolution.md, "Faces").
        ends = {(who.item, who.copy) for who in found if who.face in ("+end", "-end")}
        found = [who for who in found if who.face != "side" or (who.item, who.copy) not in ends]
        # By its names, where it has any: a cut's tool that starts flush with a face ends on it, and makes none of it.
        by = made or {self.step[name.step] for name in names if name.step in self.step}
        return frozenset(by | {self.bodies[one] for one in by if one in self.bodies}), tuple(found)


def _is_there(face: Any, own: FlatFace) -> bool:
    """Whether some of a flat face of the part is where an item's own face is, as the solver has it: a place on the one,
    or on its edges, that is on the other."""
    built = TopoDS.Face(face)
    frame, point = own.frame, disc(0.0)

    def holds(p: Any) -> bool:
        return own.holds((point,), frame.on((p.X(), p.Y(), p.Z())))

    for edge in edges(built):
        curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
        a, b = curve.FirstParameter(), curve.LastParameter()
        if any(holds(curve.Value(a + (b - a) * k / 8)) for k in range(9)):
            return True
    plane, inside = BRepAdaptor_Surface(built).Plane(), IntTools_FClass2d(built, 1e-7)
    u0, u1, v0, v1 = BRepTools.UVBounds_s(built)
    steps = [(k + 0.5) / _EACH_WAY for k in range(_EACH_WAY)]
    if any(inside.Perform(gp_Pnt2d(u, v)) == TopAbs_IN and holds(ElSLib.Value_s(u, v, plane))
           for u in (u0 + (u1 - u0) * s for s in steps) for v in (v0 + (v1 - v0) * t for t in steps)):  # fmt: skip
        return True
    h1, h2 = own.half
    for p1, p2 in ((h1 * (2 * s - 1), h2 * (2 * t - 1)) for s in steps for t in steps):
        if own.holds((point,), (p1, p2)):
            u, v = ElSLib.Parameters_s(plane, gp_Pnt(*frame.at(p1, p2)))
            if inside.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                return True
    return False


def _is_flat(face: Any) -> bool:
    return bool(BRepAdaptor_Surface(TopoDS.Face(face)).GetType() == GeomAbs_Plane)


def _faces(face: Any, way: Sequence[float]) -> bool:
    """Whether a face is flat and faces a way."""
    surface = BRepAdaptor_Surface(TopoDS.Face(face))
    if surface.GetType() != GeomAbs_Plane:
        return False
    n = surface.Plane().Axis().Direction()
    sign = -1.0 if TopoDS.Face(face).Orientation() == TopAbs_REVERSED else 1.0
    if not surface.Plane().Direct():
        sign = -sign
    return bool(sign * (n.X() * way[0] + n.Y() * way[1] + n.Z() * way[2]) > 1.0 - 1e-9)


def _way_out(face: Any, edge: Any, t: float) -> Any:
    """The way out of a face's material at a place on one of its edges."""
    held = TopoDS.Face(face)
    at = BRep_Tool.CurveOnSurface_s(edge, held, 0.0, 0.0).Value(t)  # in the face's own two numbers
    props = BRepLProp_SLProps(BRepAdaptor_Surface(held), at.X(), at.Y(), 1, 1e-9)
    if not props.IsNormalDefined():
        raise CannotNameError("a face has no way out at an edge's middle")
    n = props.Normal()
    way = np.array([n.X(), n.Y(), n.Z()])
    return -way if held.Orientation() == TopAbs_REVERSED else way


def _turn(edge: Any, curve: Any, a: Any, b: Any) -> str:
    """Which way an edge turns, half way along it: outside, inside or smooth; or folded, its faces flat against each
    other there (under what stands on the line a round starts from), which is no edge a rule asks of."""
    t = (curve.FirstParameter() + curve.LastParameter()) / 2.0
    n, m = _way_out(a, edge, t), _way_out(b, edge, t)
    if 2.0 * float(fv.norm(n - m)) / 2.0 < _SMOOTH:
        return "smooth"
    if float(fv.norm(n + m)) < _SMOOTH:
        return "folded"
    at, along = gp_Pnt(), gp_Vec()
    curve.D1(t, at, along)
    way = np.array([along.X(), along.Y(), along.Z()])
    # The edge as it runs round the face it bounds, its face on its left: into that face from the edge.
    explorer = TopExp_Explorer(a, TopAbs_EDGE)
    while not explorer.Current().IsSame(edge):
        explorer.Next()
    if explorer.Current().Orientation() == TopAbs_REVERSED:
        way = -way
    into = np.asarray(np.cross(n, way), dtype=np.float64)
    return "outside" if float(fv.matmul(into, m)) < 0.0 else "inside"


# ----------------------------------------------------------------------
# The rule
# ----------------------------------------------------------------------
def _meets(e: _Edge, rule: EdgeRule) -> bool:
    a, b = e.by
    if rule.every not in ("any", e.turn) or (a | b) & {*rule.but_not} or (rule.of and not (a | b) & {*rule.of}):
        return False
    if rule.between is not None:
        p, q = rule.between
        if not ((p in a and q in b) or (q in a and p in b)):
            return False
    if rule.round is not None:
        sides = [outer for named, outer in zip(e.names, e.outer, strict=True) if _is(named, rule.round)]
        if rule.loop and None in sides:
            raise CannotNameError(f"only a flat face has an outer edge and inner ones, not {rule.round.item}'s {rule.round.face}")
        if not sides or (rule.loop and (rule.loop == "outer") not in sides):
            return False
    return not rule.along or _runs_along(e.curve, "xyz".index(rule.along))


def _is(named: Sequence[FaceOf], face: On) -> bool:
    return any(one.item == face.item and one.face == face.face for one in named)


def _runs_along(curve: Any, k: int) -> bool:
    if curve.GetType() != GeomAbs_Line:
        return False
    a, b = (_xyz(curve.Value(t)) for t in (curve.FirstParameter(), curve.LastParameter()))
    return all(abs(a[i] - b[i]) <= _STRAIGHT for i in range(3) if i != k)


def _smoothly_on(every: Sequence[_Edge], mine: Sequence[_Edge]) -> list[_Edge]:
    """Edges, and those they run on into smoothly, turning the same way: a ball rolled along the one rolls along the
    other."""
    corners, at = IndexedMap(), dict[int, list[_Edge]]()
    for e in every:
        for end in e.ends:
            if end is not None:
                at.setdefault(corners.Add(end), []).append(e)
    found, waiting = {id(e) for e in mine}, list(mine)
    while waiting:
        e = waiting.pop()
        for end in e.ends:
            if end is None:
                continue
            on = [other for other in at[corners.FindIndex(end)] if other is not e and other.turn == e.turn
                  and float(fv.matmul(_leaving(e, end), _leaving(other, end))) < -1.0 + _ALONG]  # fmt: skip
            if len(on) == 1 and id(on[0]) not in found:
                found.add(id(on[0]))
                waiting.append(on[0])
    return [e for e in every if id(e) in found]


def _leaving(e: _Edge, end: Any) -> Any:
    """The way an edge leaves one of its ends."""
    first, last = e.curve.FirstParameter(), e.curve.LastParameter()
    at = BRep_Tool.Pnt_s(TopoDS.Vertex(end))
    t = first if e.curve.Value(first).Distance(at) <= e.curve.Value(last).Distance(at) else last
    p, way = gp_Pnt(), gp_Vec()
    e.curve.D1(t, p, way)
    d = np.array([way.X(), way.Y(), way.Z()])
    d = d / float(fv.norm(d))
    return d if t == first else -d


# ----------------------------------------------------------------------
# As a draft holds it
# ----------------------------------------------------------------------
def _written(e: _Edge, items: Mapping[str, Item]) -> FoundEdge:
    first, last = e.curve.FirstParameter(), e.curve.LastParameter()
    a, b = (_xyz(e.curve.Value(t)) for t in (first, last))
    sides: list[FaceOf] = []
    order = list(items)
    for named, by in zip(e.names, e.by, strict=True):
        if not named:  # (a rounding's, made another way than by one step of its own)
            if not by:
                raise CannotNameError(f"which item made a face of an edge by {_said(a)} isn't told")
            earliest = min(by, key=order.index)
            who = next((items[one] for one in sorted(by, key=order.index) if PLAN[items[one].kind].rounding), None)
            # (or none any name says: a hollow's end past its open face, a hole's under what covers its mouth)
            sides.append(FaceOf(earliest, 0, "face") if who is None else FaceOf(who.id, 0, "bevel" if PLAN[who.kind].bevel else "round"))
            continue
        sides.append(min(named, key=lambda who: (order.index(who.item) if who.item in order else len(order), who.copy, who.face)))
    between = (sides[0], sides[1])
    kind = e.curve.GetType()
    if kind == GeomAbs_Line:
        return FoundEdge(between, (_kept(a), _kept(b)), turn=e.turn)
    if kind == GeomAbs_Circle:
        circle = e.curve.Circle()
        centre, axis = circle.Location(), circle.Axis().Direction()
        way = (axis.X(), axis.Y(), axis.Z())
        round_ = last - first > 2.0 * math.pi - 1e-9
        return FoundEdge(between, () if round_ else (_kept(a), _kept(b)), _kept(_xyz(centre)), _kept(way, 12),
                         round(float(circle.Radius()), 9), e.turn)  # fmt: skip
    raise CannotNameError(f"the edge between {between[0].item}'s {between[0].face} and {between[1].item}'s {between[1].face} is "
                          "neither straight nor round a circle: Forge doesn't round such an edge by a rule yet")  # fmt: skip


def _joined(found: Sequence[FoundEdge]) -> tuple[FoundEdge, ...]:
    """Pieces of one edge, split only where OpenCascade's own seam of a face comes to it, as one: between the same two
    faces, on one line or circle, the one ending where the other begins."""
    left = list(found)
    out: list[FoundEdge] = []
    while left:
        edge = left.pop(0)
        going = True
        while going and edge.ends:
            going = False
            for other in left:
                if other.between not in (edge.between, edge.between[::-1]) or (other.centre, other.radius, other.turn) != (
                        edge.centre, edge.radius, edge.turn):  # fmt: skip
                    continue
                if edge.centre is not None and edge.axis is not None and other.axis is not None and (
                        sum(a * b for a, b in zip(edge.axis, other.axis, strict=True)) < 0.0):  # fmt: skip
                    other_ends = other.ends[::-1]
                else:
                    other_ends = other.ends
                joined = _end_to_end(edge, other_ends)
                if joined is not None:
                    edge = joined
                    left.remove(other)
                    going = True
                    break
        out.append(edge)
    return tuple(out)


def _end_to_end(edge: FoundEdge, ends: tuple[Vec, ...]) -> FoundEdge | None:
    a, b = edge.ends
    if not ends:
        return None
    if edge.centre is not None:  # each anticlockwise about its axis
        if ends[0] == b and ends[1] == a:
            return replace(edge, ends=())
        return replace(edge, ends=(a, ends[1])) if ends[0] == b else replace(edge, ends=(ends[0], b)) if ends[1] == a else None
    for p, q in (ends, ends[::-1]):
        for near, far in ((a, b), (b, a)):
            if p != near:
                continue
            u = [x - y for x, y in zip(far, near, strict=True)]
            v = [x - y for x, y in zip(q, p, strict=True)]
            long = math.sqrt(sum(x * x for x in u) * sum(x * x for x in v))
            if sum(x * y for x, y in zip(u, v, strict=True)) < -long * (1.0 - 1e-12):  # straight on, the other way
                return replace(edge, ends=(far, q))
    return None


def _said(p: Vec) -> str:
    return f"({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g})"


def _xyz(p: Any) -> Vec:
    return float(p.X()), float(p.Y()), float(p.Z())


def _kept(v: Sequence[float], places: int = 9) -> Vec:
    """A place as the draft keeps it: no float noise."""
    return round(v[0], places) + 0.0, round(v[1], places) + 0.0, round(v[2], places) + 0.0

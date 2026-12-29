"""Whether a part held for its topology is pinched as drafted: two of its surfaces only touching, along a line or at a
point, the part meeting itself there with no thickness.

Two holes just side by side, one cut from each end of a rod; a hole tangent to the hollow it comes out in; a letter's
foot standing on the very edge of a bore; a hole along the bottom of another that crosses it, the two touching at one
point: each is a line (a point) where the material on one side joins the other by
nothing. No kernel makes such a part a solid whose faces join two by two, no file format carries it and no machine
makes it, so the judge holds every build of it, rightly, for its topology. The spec's checks ask about the touching
outlines they know on one face (:func:`~forge_spec.placement._check_pinched`); a part drawn wildly enough gets past
them (a fuzz's: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part). The ending is then the spec's (a
CAN'T that says what touches, and where), as a part that comes apart is (:mod:`forge_occ.apart`), and not Forge's.

Never guessed: the exact part built says where (an edge more than two faces meet at, a corner whose faces make more
than one fan, two faces touching elsewhere than at their edges), and the spec's own shape (the judge's oracle) whether it is so there too. Round such a line, on a small
circle square to it, the spec's part must be in and out by turns twice or more; round such a point, on a small sphere,
its material or its air in two pieces or more. Where the oracle has it otherwise, OpenCascade misread a step, nothing
is said, and the part is held. Two round walls that touch from within one another (a turned foot 3.32 mm across over a
bore of 3.28, its rim touching the bore's at a point) part so slowly that no sphere shows it: once every other way to
build the part is held too, the point is told by the edges that meet there, each on the spec's own surface either side
of it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from forge_checks.view import Side
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedDataMapOfShapeListOfShape,
)
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS

from .fans import corners_in_pieces
from .occt import faces
from .view import _distinct, _is_bad, _uses, touching

__all__ = ["Pinched", "meets_itself"]

Array = NDArray[np.float64]

#: How far round the place the spec's part is asked (mm), in turn: near enough that nothing else is by it, far enough
#: that a wedge between two round walls is wide.
_ROUND = (0.03, 0.1, 0.01, 0.3)
#: Points on the circle round a line, and on the sphere round a point.
_ON_CIRCLE, _ON_SPHERE = 720, 3000
#: How far past a point where two faces touch, on either side, the spec's part is asked (mm).
_PAST = (0.003, 0.01, 0.03)
#: The least an edge is taken to be held to (mm).
_HELD_TO = 1e-6
#: Fewer points of the sphere than this in a piece of it say nothing.
_PIECE = 3


@dataclass(frozen=True)
class Pinched:
    """A part that meets itself: at ``at``, along a ``line`` there or at that point, between ``items`` (whose faces meet
    there)."""

    at: tuple[float, float, float]
    line: bool
    items: tuple[str, ...]

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        x, y, z = (0.0 if abs(c) < 5e-4 else round(c, 3) for c in self.at)
        who = " and ".join([", ".join(self.items[:-1]), self.items[-1]]) if len(self.items) > 1 else (
            f"two faces of {self.items[0]}" if self.items else "two of its faces")  # fmt: skip
        return (f"{who} only touch {'along a line' if self.line else 'at a point'}, at ({x:g}, {y:g}, {z:g}): the part "
                "would meet itself there with no thickness, and no part can. Have them clear of each other, or overlap")  # fmt: skip


def meets_itself(planned: Any, built: Any, judge: Any, *, tried: bool = False) -> Pinched | None:
    """Where the spec's part meets itself (see the module): ``planned`` the plan, ``built`` the part built (a
    :class:`~forge_occ.planned.PlannedBuild`) and held by ``judge``, the spec's; None where it doesn't, or that can't
    be told. ``tried``: every other way to build it was held as well."""
    if built.result is None:
        return None
    shape = built.result.shape
    back = None if judge.turned is None else judge.turned.inverse()  # the part turned: asked of it as drafted

    def asked(points: Array) -> NDArray[np.int64]:
        points = points if back is None else np.array([back.point(p) for p in points], dtype=np.float64)
        return np.asarray(judge.part.classify(points), dtype=np.int64)

    def near(points: Array, by: float) -> bool:
        points = points if back is None else np.array([back.point(p) for p in points], dtype=np.float64)
        return bool(judge.part.witness(points, by).all())

    written = planned.written(built.choice)
    items = {step: planned.planned(key).item for step, key in written.owners.items()}
    cuts = {items[s.id] for s in written.document.steps("part") if s.op == "subtract" and s.id in items}
    around = _around(shape, TopAbs_EDGE)
    for i in range(1, around.Extent() + 1):
        edge = TopoDS.Edge(around.FindKey(i))
        uses = _distinct(around.FindFromIndex(i))
        if BRep_Tool.Degenerated_s(edge) or not (
                _is_bad(edge, uses) or sum(len(_uses(face, edge)) for face in uses) > 2):  # fmt: skip
            continue  # (two walls may each run on past the line, their surfaces touching along it)
        curve = BRepAdaptor_Curve(edge)
        t0, t1 = curve.FirstParameter(), curve.LastParameter()
        for share in (0.5, 0.25, 0.75):
            p, d = gp_Pnt(), gp_Vec()
            curve.D1(t0 + share * (t1 - t0), p, d)
            if d.Magnitude() <= 0.0:
                continue
            at = np.array([p.X(), p.Y(), p.Z()])
            if _by_turns(asked, at, np.array([d.X(), d.Y(), d.Z()]) / d.Magnitude()):
                return Pinched((p.X(), p.Y(), p.Z()), True, _items_of(built.result.names, items, cuts, uses))
    fans = _around(shape, TopAbs_VERTEX)
    edges_at = _around(shape, TopAbs_VERTEX, TopAbs_EDGE)
    for vertex in corners_in_pieces(shape):
        uses = _distinct(fans.FindFromKey(vertex))
        q = BRep_Tool.Pnt_s(vertex)
        at = np.array([q.X(), q.Y(), q.Z()])
        if _in_pieces(asked, at) or (tried and _the_specs(near, at, edges_at.FindFromKey(vertex))):
            return Pinched((q.X(), q.Y(), q.Z()), False, _items_of(built.result.names, items, cuts, uses))
    every = faces(shape)
    for i, j, where in touching(shape, every):
        if where is not None and (_in_pieces(asked, where) or _only_there(asked, where, every[i])):
            return Pinched((float(where[0]), float(where[1]), float(where[2])), False,
                           _items_of(built.result.names, items, cuts, (every[i], every[j])))  # fmt: skip
    return None


def _around(shape: Any, of: Any, by: Any = TopAbs_FACE) -> Any:
    found = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, of, by, found)
    return found


def _by_turns(asked: Any, at: Array, way: Array) -> bool:
    """Whether the spec's part is in and out by turns, twice or more, round a line through ``at`` along ``way``."""
    other = np.eye(3)[int(np.argmin(np.abs(way)))]
    e1 = np.asarray(np.cross(way, other), dtype=np.float64)
    e1 /= float(fv.norm(e1))
    e2 = np.asarray(np.cross(way, e1), dtype=np.float64)
    turns = 2 * math.pi * np.arange(_ON_CIRCLE) / _ON_CIRCLE
    ring = fv.cos(turns)[:, None] * e1 + fv.sin(turns)[:, None] * e2
    for radius in _ROUND:
        sides = asked(at + radius * ring)
        sure = [int(s) for s in sides if s in (Side.IN, Side.OUT)]
        if sum(a != b for a, b in zip(sure, [*sure[1:], *sure[:1]], strict=True)) >= 4:
            return True
    return False


def _in_pieces(asked: Any, at: Array) -> bool:
    """Whether the spec's material, or its air, is in two pieces or more on a small sphere round ``at``."""
    k = np.arange(_ON_SPHERE) + 0.5
    height = 1.0 - 2.0 * k / _ON_SPHERE
    turn = math.pi * (1.0 + math.sqrt(5.0)) * k
    flat = np.sqrt(np.maximum(1.0 - height * height, 0.0))
    ball = np.stack([flat * fv.cos(turn), flat * fv.sin(turn), height], axis=1)
    near = math.sqrt(4.0 * math.pi / _ON_SPHERE) * 1.8  # each point's neighbours all round it
    for radius in _ROUND:
        sides = asked(at + radius * ball)
        for side in (Side.IN, Side.OUT):
            if _pieces(ball[sides == side], near) >= 2:
                return True
    return False


def _only_there(asked: Any, at: Array, face: Any) -> bool:
    """Whether the spec's part has no thickness (or the air in it no width) at a point of a face where another touches
    it: the same on both sides of it along the face's normal, near by, and the other beside it. Two round walls crossing
    part from each other so slowly there that no small sphere shows it in two pieces (a hole 11.25 mm across along the
    top of one of 20)."""
    foot = GeomAPI_ProjectPointOnSurf(gp_Pnt(*(float(c) for c in at)), BRep_Tool.Surface_s(TopoDS.Face(face)))
    if foot.NbPoints() < 1:
        return False
    u, v = foot.LowerDistanceParameters()
    local = BRepLProp_SLProps(BRepAdaptor_Surface(TopoDS.Face(face)), u, v, 1, 1e-9)
    if not local.IsNormalDefined():
        return False
    d = local.Normal()
    way = np.array([d.X(), d.Y(), d.Z()])
    other = np.eye(3)[int(np.argmin(np.abs(way)))]
    e1 = np.asarray(np.cross(way, other), dtype=np.float64)
    e1 /= float(fv.norm(e1))
    e2 = np.asarray(np.cross(way, e1), dtype=np.float64)
    turns = 2 * math.pi * (np.arange(_ON_CIRCLE) + 0.5) / _ON_CIRCLE
    ring = fv.cos(turns)[:, None] * e1 + fv.sin(turns)[:, None] * e2
    past = {int(s) for s in asked(np.array([at + sign * by * way for by in _PAST for sign in (-1.0, 1.0)]))}
    if past not in ({int(Side.IN)}, {int(Side.OUT)}):
        return False
    beside = int(Side.OUT) if past == {int(Side.IN)} else int(Side.IN)
    return any(bool((asked(at + radius * ring) == beside).any()) for radius in _ROUND)


def _the_specs(near: Any, at: Array, edges: Any) -> bool:
    """Whether every edge that meets at a corner lies on the spec's surface beside it, as nearly as it is held to: the
    faces there are the spec's."""
    found = 0
    for edge in edges:
        if BRep_Tool.Degenerated_s(TopoDS.Edge(edge)):
            continue
        curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
        t0, t1 = curve.FirstParameter(), curve.LastParameter()
        ends = [np.array([p.X(), p.Y(), p.Z()]) for p in (curve.Value(t0), curve.Value(t1))]
        here, far = (t0, t1) if fv.norm(ends[0] - at) <= fv.norm(ends[1] - at) else (t1, t0)
        points = [curve.Value(here + share * (far - here)) for share in (0.01, 0.03, 0.1)]
        held_to = max(BRep_Tool.Tolerance_s(TopoDS.Edge(edge)), _HELD_TO)
        if not near(np.array([[p.X(), p.Y(), p.Z()] for p in points]), held_to):
            return False
        found += 1
    return found >= 2


def _pieces(points: Array, near: float) -> int:
    """How many pieces points make, each joined to those within ``near`` of it: those of :data:`_PIECE` or more."""
    left = np.ones(len(points), dtype=bool)
    found = 0
    while left.any():
        front = [int(np.flatnonzero(left)[0])]
        left[front[0]] = False
        size = 0
        while front:
            size += len(front)
            gaps = points[left][:, None, :] - points[front][None, :, :]
            reached = np.flatnonzero(left)[(fv.dot(gaps, gaps) <= near * near).any(axis=1)] if left.any() else []
            left[reached] = False
            front = [int(r) for r in reached]
        found += size >= _PIECE
    return found


def _items_of(names: Any, items: dict[str, str], cuts: set[str], faces: Sequence[Any]) -> tuple[str, ...]:
    """The items whose faces meet there, in the order their steps are written: of those that cut (``cuts``) alone, where
    two or more of the faces are theirs (it is they that touch, not what they cut into)."""
    met: dict[str, int] = {}
    for face in faces:
        try:
            for item in {items[n.step] for n in names.of(TopoDS.Face(face)) if n.step in items}:
                met[item] = met.get(item, 0) + 1
        except KeyError:
            continue
    if sum(met.get(i, 0) for i in cuts) >= 2:
        met = {i: n for i, n in met.items() if i in cuts}
    return tuple(i for i in dict.fromkeys(items.values()) if i in met)

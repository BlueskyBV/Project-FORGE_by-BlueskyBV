"""Edges rounded or bevelled by Forge itself: what the definitions say it takes along each outside edge there is, and
fills along each inside one, its section swept along that edge (docs/V2-stage3.md, 7.2; V2-stage4.md, 5.17).

OpenCascade's fillet and chamfer builders run a surface along each edge and on past its ends, where they must close it
against whatever faces meet there. Where another body covers the rest of the edge (a rod's rim under a block standing
over half of it, an outline's edge that runs into another outline), they often make nothing, or a solid wrong or held
loosely. The definitions ask for less: along the edge, the corner's section (the triangle of a bevel, or what is
between the two faces and the ball's circle); where two edges rounded meet at a corner, what either takes; and where
an edge goes under another body, the round ends there, how is left open (fillet.md; the judge's zones). So where the
section is the same all along an edge, which it is along a straight edge between two flat faces and round a circle
between two faces turned about its axis (flat ones square to it, rods', cones', balls'), it is pushed or turned from
end to end, a hair past an end in the air (a fill's, a hair into what covers it); where three of a box's edges rounded
meet, the ball rests against all three faces there. Where a round side meets a flat face aslant, the angle between
them changes all round it, and what the ball leaves is worked out whole (:mod:`~forge_occ.rolled`). What is filled is joined first, then the rest taken, the edges the
fills leave between them with it. Only where OpenCascade made nothing sound
(:func:`~forge_occ.make.round_edges`); what is made is judged as anything built is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaces,
)
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.gp import gp_Ax1, gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS

from .rolled import aslant, corner_of

__all__ = ["OUTS", "edge_faces", "is_inside", "round_across", "tools_along"]

Array = NDArray[np.float64]
Point = tuple[float, float]

#: How far past an end in the air an edge's section goes on (as much of the size); and, where the section as the
#: definitions have it makes nothing sound, out past the faces either side.
_OUT = 0.05


#: How far out past the faces the sections go (as much of the size), each tried in turn: none, their sides on the faces
#: themselves, takes nothing of what stands past them; a little, their sides cross no face where it is.
OUTS = (0.0, _OUT)


#: An arc's middle in a section (out from the axis, along it), and its radius (:class:`_Along`).
_Bow = tuple[float, float, float]


@dataclass(frozen=True, eq=False)
class _Along:
    """An edge and its section: the plane square to it at ``place(t)`` (its point there, and the section's two
    axes), the corner in it, the way into each face from there, and each face's way out; its ends (``t0``, ``t1``),
    how far it goes for each unit of ``t``, the axis it turns about (a circle's), and whether it is an inside one, its
    corner the air's. ``balls``: for each face, where its own section is an arc (a ball's, a ring's, a turned outline's
    side that bulges), that arc's middle in the section (a ball's is on the axis) and its radius, less than nothing where
    the material is outside it."""

    edge: Any
    place: Any
    corner: Point
    into: tuple[Point, Point]
    out: tuple[Point, Point]
    t0: float
    t1: float
    scale: float
    axis: gp_Ax1 | None
    inside: bool
    balls: tuple[_Bow | None, _Bow | None] = (None, None)

    def at(self, t: float, p: Point) -> Array:
        o, e1, e2 = self.place(t)
        return np.asarray(o + p[0] * e1 + p[1] * e2, dtype=np.float64)

    def way(self, t: float) -> Array:
        """The way the edge goes at ``t``: square to the section, round a circle from its first axis (out) towards the
        way round, from its second (up)."""
        _, e1, e2 = self.place(t)
        return np.asarray(np.cross(e1, e2) if self.axis is None else np.cross(e2, e1), dtype=np.float64)


def edge_faces(shape: Any) -> Any:
    """Each edge of a shape, with the faces it is between."""
    beside = EdgeFaces()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, beside)
    return beside


def is_inside(edge: Any, beside: Any) -> bool | None:
    """Whether an edge is an inside one, a rounding of it a fill; None where its section isn't one all along it, nor is it
    where a round side meets a flat face aslant (:mod:`.rolled`)."""
    along = _along(TopoDS.Edge(edge), beside)
    if along is not None:
        return along.inside
    corner = aslant(TopoDS.Edge(edge), _faces_of(TopoDS.Edge(edge), beside))
    return None if corner is None else corner.inside


def tools_along(shape: Any, chosen: Sequence[Any], sizes: Sequence[float], bevel: bool,
                out: float = 0.0) -> list[Any] | None:  # fmt: skip
    """What a rounding (a bevel) of ``chosen``, all of them inside edges or none, each its size, fills of ``shape``, or
    takes from it, their sections ``out`` past the faces (:data:`OUTS`); None where one of them hasn't one section all
    along it, or its round doesn't fit there."""
    beside = edge_faces(shape)
    classifier = BRepClass3d_SolidClassifier(shape)
    found: list[tuple[_Along, float]] = []
    tools: list[Any] = []
    for edge, size in zip(chosen, sizes, strict=True):
        along = _along(TopoDS.Edge(edge), beside)
        if along is None:
            corner = None if bevel else aslant(TopoDS.Edge(edge), _faces_of(TopoDS.Edge(edge), beside))
            tool = None if corner is None else corner_of(corner, size)
            if tool is None or (tool := _outward(tool)) is None:
                return None
            tools.append(tool)
            continue
        if found and along.inside != found[0][0].inside:
            return None
        found.append((along, size))
    if not _apart(found, bevel, beside):
        return None
    for along, size in found:
        rows = _section(along, size, bevel, out)
        if rows is None:
            return None
        ends = [0.0, 0.0]
        walls: list[list[tuple[Any, bool]]] = [[], []]
        back = [0.0, 0.0]
        if along.axis is None or along.t1 - along.t0 < 2 * math.pi - 1e-9:
            for k in (0, 1):
                past = _past(classifier, beside, along, size, k, rows, [a.edge for a, _ in found if a is not along])
                if past is None:
                    return None
                ends[k], walls[k], back[k] = past
        t0, t1 = along.t0 - ends[0] / along.scale, along.t1 + ends[1] / along.scale
        parts = [(t0, t1, [*walls[0], *walls[1]])]
        if parts[0][2] and (along.axis is not None or any(w and not b for w, b in zip(walls, back, strict=True))):
            # An arc may come back across the faces it ends on: each is what its own end's stretch is kept to, as far back
            # along it as it crosses the section, the rest swept whole (a tube standing over a plate's side, its rim running
            # in under the side one end and out past the plate's corner the other).
            by = [min(b / along.scale, (along.t1 - along.t0) / 2.5) for b in back]
            a, b = (along.t0 + by[0] if walls[0] else t0), (along.t1 - by[1] if walls[1] else t1)
            parts = [(a, b, []), *([(t0, a, walls[0])] if walls[0] else []), *([(b, t1, walls[1])] if walls[1] else [])]
        for a, b, kept in parts:
            tool = _swept(along, rows, a, b)
            if tool is None or (tool := _within(tool, kept)) is None:
                return None
            tools.append(tool)
    for more in (_turned_in(found, bevel, beside, out), [] if bevel else _balls_at(found, beside)):
        if more is None:
            return None
        tools += more
    return tools


def round_across(shape: Any, chosen: Sequence[Any]) -> bool:
    """Whether a face beside some of the edges bends square to its edge: a rod's side along its length, a ball's round it."""
    beside = edge_faces(shape)
    sections = (_along(TopoDS.Edge(edge), beside) for edge in chosen)
    return any(along is not None and any(along.balls) for along in sections)


#: How many places along an edge :func:`_apart` looks at.
_LOOKS = 7


def _apart(found: Sequence[tuple[_Along, float]], bevel: bool, beside: Any) -> bool:
    """Whether each edge's round (bevel) keeps some line of its own on both its faces, clear of what the others take of
    them: two that together are wider than the face between them have none (a 9.9 mm round of a 10 mm box's edges,
    which would leave a ridge neither of them makes). Where something else stands on the face there, or cuts it, is no
    matter: it lies over the round, or takes it too. Nor is the edge it meets at a corner, for a stub whose other end
    something covers: it may be shorter than what the other takes of the face there."""
    legs: list[list[tuple[Any, float, list[Array]]]] = []
    for along, size in found:
        rows = _section(along, size, bevel, 0.0)
        if rows is None:
            return False
        ts = [along.t0 + (along.t1 - along.t0) * (k + 1) / (_LOOKS + 1) for k in range(_LOOKS)]
        legs.append([(face, fs.hypot(p[0] - along.corner[0], p[1] - along.corner[1]), [along.at(t, (p[0], p[1])) for t in ts])
                     for face, p in zip(_faces_of(along.edge, beside), rows, strict=False)])  # fmt: skip
    for i, mine in enumerate(legs):
        ends = _vertices(found[i][0].edge)
        at_end = [{j for j, (a, _) in enumerate(found) if j != i and any(v.IsSame(w) for w in _vertices(a.edge))} for v in ends]
        beyond = set() if all(at_end) else set().union(*at_end)
        for face, _, points in mine:
            others = [(found[j][0].edge, back) for j, theirs in enumerate(legs) if j != i and j not in beyond
                      for other, back, _ in theirs if other.IsSame(face)]  # fmt: skip
            if not any(all(_gap(p, edge) > back - 1e-9 for edge, back in others) for p in points):
                return False
    return True


def _gap(point: Array, shape: Any) -> float:
    """How far a point is from a shape."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    meter = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(_pnt(point)).Vertex(), shape)
    return float(meter.Value()) if meter.IsDone() else math.inf


def _faces_of(edge: Any, beside: Any) -> list[Any]:
    k = beside.FindIndex(edge)
    found: list[Any] = []
    for face in beside.FindFromIndex(k) if k >= 1 else ():
        if not any(face.IsSame(f) for f in found):
            found.append(TopoDS.Face(face))
    return found


def _along(edge: Any, beside: Any) -> _Along | None:
    """An edge's section, where it is one all along it."""
    faces = _faces_of(edge, beside)
    if len(faces) != 2 or BRep_Tool.Degenerated_s(edge):
        return None
    curve = BRepAdaptor_Curve(edge)
    surfaces = [BRepAdaptor_Surface(f) for f in faces]
    t0, t1 = curve.FirstParameter(), curve.LastParameter()
    middle = (t0 + t1) / 2
    normals = []
    for face, surface in zip(faces, surfaces, strict=True):
        uv = BRepAdaptor_Curve2d(edge, face).Value(middle)
        local = BRepLProp_SLProps(surface, uv.X(), uv.Y(), 1, 1e-9)
        if not local.IsNormalDefined():
            return None
        normal = _xyz(local.Normal())
        normals.append(-normal if face.Orientation() == TopAbs_REVERSED else normal)
    point, tangent = gp_Pnt(), gp_Vec()
    curve.D1(middle, point, tangent)
    here = _xyz(point)
    corner: Point
    balls: list[_Bow | None] = [None, None]
    if curve.GetType() == GeomAbs_Line:
        way = _unit(_xyz(tangent))
        e1 = _unit(normals[0])
        e2 = np.cross(way, e1)
        base = _xyz(curve.Value(0.0))
        speed = float(tangent.Magnitude())
        for which, surface in enumerate(surfaces):
            if surface.GetType() == GeomAbs_Plane:
                continue
            # A rod's side, or a hole's, along the edge: a circle in every section of it (a slot's side across a rod).
            if surface.GetType() != GeomAbs_Cylinder:
                return None
            axis_of, big = surface.Cylinder().Axis(), float(surface.Cylinder().Radius())
            if 1.0 - abs(float(fv.dot(_xyz(axis_of.Direction()), way))) > 1e-15:
                return None
            to = _xyz(axis_of.Location()) - base
            off = (float(fv.dot(to, e1)), float(fv.dot(to, e2)))
            if abs(fs.hypot(*off) - big) > 1e-7:
                return None
            outward = float(fv.dot(normals[which], here - _xyz(axis_of.Location()))) > 0.0
            balls[which] = (*off, big if outward else -big)

        def place(t: float) -> tuple[Array, Array, Array]:
            return np.asarray(base + t * speed * way, dtype=np.float64), e1, e2

        corner, axis, scale = (0.0, 0.0), None, speed
    elif curve.GetType() == GeomAbs_Circle:
        circle = curve.Circle()
        centre, up = _xyz(circle.Location()), _xyz(circle.Axis().Direction())
        x, y = _xyz(circle.XAxis().Direction()), _xyz(circle.YAxis().Direction())
        radius = float(circle.Radius())
        for which, surface in enumerate(surfaces):
            if _turned_about(surface, centre, up):
                continue
            bow = _bowed(surface, centre, up, radius)
            if bow is None:
                return None
            middle_at = centre + bow[0] * (here - centre) / radius + bow[1] * up
            outward = float(fv.dot(normals[which], here - middle_at)) > 0.0
            balls[which] = (bow[0], bow[1], bow[2] if outward else -bow[2])

        def place(t: float) -> tuple[Array, Array, Array]:
            s, c = fs.sincos(t)
            return centre, np.asarray(c * x + s * y, dtype=np.float64), up

        corner, scale = (radius, 0.0), radius
        axis = gp_Ax1(circle.Location(), circle.Axis().Direction())
    else:
        return None
    _, e1, e2 = place(middle)
    out = [(float(fv.dot(n, e1)), float(fv.dot(n, e2))) for n in normals]
    if any(abs(fs.hypot(*n) - 1.0) > 1e-9 for n in out):
        return None  # a face at a slant to the edge
    if abs(out[0][0] * out[1][1] - out[0][1] * out[1][0]) < 1e-6:
        return None
    # The way into each face from the corner: behind the other where the corner is an outside one, before it at an inside.
    into: list[Point] = []
    for n, face in zip(out, faces, strict=True):
        d: Point = (-n[1], n[0])
        inside = _on_face(face, here, d[0] * e1 + d[1] * e2)
        if inside is None:
            return None
        into.append(d if inside else (-d[0], -d[1]))
    leans = [d[0] * n[0] + d[1] * n[1] for d, n in zip(into, reversed(out), strict=True)]
    if min(abs(x) for x in leans) < 1e-9 or (leans[0] > 0.0) != (leans[1] > 0.0):
        return None
    return _Along(edge, place, corner, (into[0], into[1]), (out[0], out[1]), t0, t1, scale, axis, leans[0] > 0.0,
                  (balls[0], balls[1]))  # fmt: skip


def _bowed(surface: BRepAdaptor_Surface, centre: Array, up: Array, radius: float) -> _Bow | None:
    """The arc a face's surface is turned of about an axis, through a circle ``radius`` round ``centre``: a ball's whose
    middle is on it, a ring's, or a turned outline's whose side bulges (a fuzz's, its arc's middle 2.59 mm past the
    axis, its end's rim rounded up to what is joined to it: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-third
    part); its middle on this side of the axis, or past it (less than nothing). None where it is none."""
    kind = surface.GetType()
    if kind == GeomAbs_Sphere:
        gap, off, big = _xyz(surface.Sphere().Location()) - centre, 0.0, float(surface.Sphere().Radius())
    elif kind == GeomAbs_Torus:
        ring = surface.Torus()
        gap, off, big = _xyz(ring.Location()) - centre, float(ring.MajorRadius()), float(ring.MinorRadius())
        if abs(abs(float(fv.dot(_xyz(ring.Axis().Direction()), up))) - 1.0) > 1e-12:
            return None
    elif kind == GeomAbs_SurfaceOfRevolution:
        axis, curve = surface.AxeOfRevolution(), surface.BasisCurve()
        if curve.GetType() != GeomAbs_Circle or abs(abs(float(fv.dot(_xyz(axis.Direction()), up))) - 1.0) > 1e-12:
            return None
        beside = _xyz(axis.Location()) - centre
        beside = beside - float(fv.dot(beside, up)) * up
        if float(fv.dot(beside, beside)) > 1e-18 or abs(float(fv.dot(_xyz(curve.Circle().Axis().Direction()), up))) > 1e-12:
            return None
        big, gap = float(curve.Circle().Radius()), _xyz(curve.Circle().Location()) - centre
        side = gap - float(fv.dot(gap, up)) * up
        off, gap = math.sqrt(float(fv.dot(side, side))), gap - side
    else:
        return None
    along = float(fv.dot(gap, up))
    away = gap - along * up
    if float(fv.dot(away, away)) > 1e-18:
        return None
    found = [out for out in dict.fromkeys((off, -off)) if abs(fs.hypot(radius - out, along) - big) < 1e-7]
    return (found[0], along, big) if len(found) == 1 else None


def _turned_about(surface: BRepAdaptor_Surface, centre: Array, up: Array) -> bool:
    """Whether a face's surface is turned of a straight line about an axis: flat and square to it, a rod's or a cone's
    round it."""
    kind = surface.GetType()
    if kind == GeomAbs_Plane:
        return abs(abs(float(fv.dot(_xyz(surface.Plane().Axis().Direction()), up))) - 1.0) < 1e-12
    if kind not in (GeomAbs_Cylinder, GeomAbs_Cone):
        return False
    axis = (surface.Cylinder() if kind == GeomAbs_Cylinder else surface.Cone()).Axis()
    gap = _xyz(axis.Location()) - centre
    away = gap - float(fv.dot(gap, up)) * up
    return abs(abs(float(fv.dot(_xyz(axis.Direction()), up))) - 1.0) < 1e-12 and float(fv.dot(away, away)) < 1e-18


def _on_face(face: Any, at: Array, way: Array) -> bool | None:
    """Whether a face goes on from a point of its edge along ``way`` (else back along it); None where it can't be told."""
    gaps = [_gap(at + sign * 1e-3 * way, face) for sign in (1.0, -1.0)]
    return None if abs(gaps[0] - gaps[1]) < 1e-6 else gaps[0] < gaps[1]


def _section(along: _Along, size: float, bevel: bool, out: float) -> list[tuple[float, ...]] | None:
    """The corner's section, ``out`` of its size past both faces (an inside corner's, behind them): its points, one an
    arc runs to with the arc's middle too."""
    k, (d1, d2), (n1, n2) = along.corner, along.into, along.out
    if any(along.balls):
        return _on_a_ball(along, size, bevel) if out == 0.0 else None
    if along.inside:
        n1, n2 = (-n1[0], -n1[1]), (-n2[0], -n2[1])
    gap = out * size
    between = max(-1.0, min(1.0, d1[0] * d2[0] + d1[1] * d2[1]))
    half = fs.acos(between) / 2
    back = size if bevel else size / fs.tan(half)
    p1, p2 = (_add(k, d, back) for d in (d1, d2))
    if along.axis is not None:  # nor past the middle of its circle
        inner = min(p1[0], p2[0])
        if inner < 1e-3 and abs(inner) > 1e-6:
            return None
        if inner < 1e-3:  # right to it: a cone's end bevelled whole, down to a point
            p1, p2 = ((0.0 if p[0] == inner else p[0], p[1]) for p in (p1, p2))
        gap = min(gap, 0.25 * inner) if inner >= 1e-3 else 0.0
    outer = _add(k, _add(n1, n2, 1.0), gap / max(1.0 + n1[0] * n2[0] + n1[1] * n2[1], 0.05))
    if bevel:
        # Its line on out past each face, so it crosses them.
        way = _unit2((p2[0] - p1[0], p2[1] - p1[1]))
        rise = [abs(way[0] * n[0] + way[1] * n[1]) for n in (n1, n2)]
        if min(rise) < 1e-6:
            return None
        rows: list[tuple[float, ...]] = [_add(p1, way, -gap / rise[0]), _add(p2, way, gap / rise[1]), outer]
    else:
        middle = _unit2(_add(d1, d2, 1.0))
        centre = _add(k, middle, size / fs.sin(half))
        arc = (*p2, *_add(centre, middle, -size))
        rows = [_add(p1, n1, gap), p1, arc, _add(p2, n2, gap), outer] if gap > 0.0 else [p1, arc, outer]
    if along.axis is not None and min(r[0] for r in rows) < (1e-6 if min(p1[0], p2[0]) > 0.0 else 0.0):
        return None  # past the middle of its circle
    return rows


def _on_a_ball(along: _Along, size: float, bevel: bool) -> list[tuple[float, ...]] | None:
    """:func:`_section` where a face or both are an arc's (a ball's): a bevel's leg its size round it, a round's ball
    against it from within or without, and the section's own sides round it."""
    k = along.corner
    if bevel:
        ends = [_on_side(along, n, size) for n in (0, 1)]
        across = None
    else:
        centre = _against(along, size)
        if centre is None:
            return None
        ends, sign = [], 1.0 if along.inside else -1.0
        for n, ball in enumerate(along.balls):
            if ball is None:  # flat, or a rod's or a cone's side: as far from it, square to it
                ends.append(_add(centre, along.out[n], -sign * size))
            else:
                way = _unit2((centre[0] - ball[0], centre[1] - ball[1]))
                ends.append(_add((ball[0], ball[1]), way, abs(ball[2])))
        middle = _unit2(_add((ends[0][0] - centre[0], ends[0][1] - centre[1]), (ends[1][0] - centre[0], ends[1][1] - centre[1]), 1.0))
        across = _add(centre, middle, size)
    if any((p[0] - k[0]) * d[0] + (p[1] - k[1]) * d[1] <= 0.0 or (along.axis is not None and p[0] < 1e-3)
           for p, d in zip(ends, along.into, strict=True)):  # fmt: skip
        return None  # behind the corner, or past the middle of its circle
    p1, p2 = ends
    return [(*p1, *_midway(along, 0, p1)), (*p2, *(across or ())), (*k, *_midway(along, 1, p2))]


def _on_side(along: _Along, n: int, size: float) -> Point:
    """The point ``size`` along a face from the corner, in the section."""
    ball, k, d = along.balls[n], along.corner, along.into[n]
    if ball is None:
        return _add(k, d, size)
    big = abs(ball[2])
    s, c = fs.sincos(size / big)
    return (ball[0] + c * (k[0] - ball[0]) + s * big * d[0], ball[1] + c * (k[1] - ball[1]) + s * big * d[1])


def _midway(along: _Along, n: int, p: Point) -> tuple[float, ...]:
    """The middle of a face's own arc from the corner to a point of it; nothing on a straight side."""
    ball, k = along.balls[n], along.corner
    if ball is None:
        return ()
    return _add((ball[0], ball[1]), _unit2((k[0] + p[0] - 2 * ball[0], k[1] + p[1] - 2 * ball[1])), abs(ball[2]))


def _against(along: _Along, size: float) -> Point | None:
    """The middle of a round's ball, against a straight side and an arc's: on the line its size off the one, as far from the
    other's middle as the two's radii say, the nearer of the two to the corner; against two arcs', as far from both
    middles; None where it doesn't fit."""
    flat = [n for n, ball in enumerate(along.balls) if ball is None]
    k, sign = along.corner, 1.0 if along.inside else -1.0
    aparts = [0.0 if ball is None else abs(ball[2]) + (size if (ball[2] > 0.0) == along.inside else -size) for ball in along.balls]
    if not flat:
        return _between_two(along, aparts)
    ball, apart = along.balls[1 - flat[0]], aparts[1 - flat[0]]
    if ball is None:
        return None
    p, way = _add(k, along.out[flat[0]], sign * size), along.into[flat[0]]
    x, y = p[0] - ball[0], p[1] - ball[1]
    b, c = x * way[0] + y * way[1], x * x + y * y - apart * apart
    if apart <= 0.0 or b * b < c:
        return None
    root = math.sqrt(b * b - c)
    return _add(p, way, min((-b - root, -b + root), key=abs))


def _between_two(along: _Along, aparts: Sequence[float]) -> Point | None:
    """The point ``aparts`` from the middles of a section's two arcs, the nearer of the two to the corner; None if none is."""
    a, b = along.balls
    if a is None or b is None or min(aparts) <= 0.0:
        return None
    way = (b[0] - a[0], b[1] - a[1])
    far = fs.hypot(*way)
    if far < 1e-9:
        return None
    on = (aparts[0] * aparts[0] - aparts[1] * aparts[1] + far * far) / (2.0 * far)
    aside = aparts[0] * aparts[0] - on * on
    if aside < 0.0:
        return None
    way, k = (way[0] / far, way[1] / far), along.corner
    foot, by = _add(a, way, on), math.sqrt(aside)
    ends = [_add(foot, (-way[1], way[0]), sign * by) for sign in (1.0, -1.0)]
    return min(ends, key=lambda p: fs.hypot(p[0] - k[0], p[1] - k[1]))


def _balls_at(found: Sequence[tuple[_Along, float]], beside: Any) -> list[Any] | None:
    """Where three straight edges or more, every one there is at a corner of flat faces, all rounded by one size, meet:
    what is between the faces and the one ball that rests against them all; None where they meet otherwise, or no ball
    does (four faces and more, but where they are alike: a box's corner under its bevelled top). Where another edge of
    the corner is left sharp, what each of them takes is all."""
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

    from .make import boolean

    made: list[Any] = []
    done: list[Any] = []
    for along, size in found:
        for v in _vertices(along.edge):
            if any(v.IsSame(w) for w in done):
                continue
            done.append(v)
            meeting = [(a, s) for a, s in found if any(v.IsSame(w) for w in _vertices(a.edge))]
            if len(meeting) < 3:
                continue
            if any(a.axis is not None or any(a.balls) or abs(s - size) > 1e-12 for a, s in meeting):
                return None
            if len(_edges_at(v, beside)) > len(meeting):
                continue
            corner = _corner_of(_xyz(BRep_Tool.Pnt_s(v)), [a for a, _ in meeting], size, beside)
            if corner is None:
                return None
            centre, sides = corner
            ball = BRepPrimAPI_MakeSphere(_pnt(centre), size).Solid()
            made.append(boolean("subtract", [_flat_sided(sides)], [ball]).shape)
    return made


def _corner_of(at: Array, meeting: Sequence[_Along], size: float, beside: Any) -> tuple[Array, list[list[Array]]] | None:
    """The middle of the ball that rests against every face of a corner, and what is between it, where it touches them and
    the corner, by its flat sides: on each face, from the corner along two of its edges as far as the ball reaches and back
    to where it touches it; and square across each edge there. None where there is no such ball."""
    faces: list[Any] = []
    normals: list[Array] = []
    on: list[list[int]] = []  # each edge's two faces
    ways: list[Array] = []
    for along in meeting:
        way = _leaving(along, at)
        mine = _faces_of(along.edge, beside)
        if way is None or len(mine) != 2 or not all(_flat(face) for face in mine):
            return None
        ways.append(way[1])
        _, e1, e2 = along.place((along.t0 + along.t1) / 2)
        on.append([])
        for face, n in zip(mine, along.out, strict=True):
            k = next((k for k, other in enumerate(faces) if other.IsSame(face)), len(faces))
            if k == len(faces):
                faces.append(face)
                normals.append((n[0] * e1 + n[1] * e2) * (-1.0 if along.inside else 1.0))
            on[-1].append(k)
    if len(faces) != len(meeting) or any(sum(k in two for two in on) != 2 for k in range(len(faces))):
        return None
    if any(float(fv.dot(n, way)) > 1e-9 for n in normals for way in ways):
        return None  # not all of it on one side of each face
    three = max(combinations(range(len(faces)), 3), key=lambda t: abs(float(fv.dot(np.cross(normals[t[0]], normals[t[1]]), normals[t[2]]))))
    a, b, c = (normals[k] for k in three)
    square = float(fv.dot(np.cross(a, b), c))
    if abs(square) < 1e-6:
        return None
    to = np.asarray(-size * (np.cross(b, c) + np.cross(c, a) + np.cross(a, b)) / square, dtype=np.float64)
    if any(abs(float(fv.dot(n, to)) + size) > 1e-9 for n in normals):
        return None
    reach = [float(fv.dot(to, way)) for way in ways]
    if min(reach) < 1e-9:
        return None
    centre = at + to
    touched = [centre + size * n for n in normals]
    along_ = [at + far * way for far, way in zip(reach, ways, strict=True)]
    sides = [[at, along_[i], touched[k], along_[j]] for k in range(len(faces))
             for i, j in [[e for e, two in enumerate(on) if k in two]]]  # fmt: skip
    sides += [[centre, touched[i], along_[e], touched[k]] for e, (i, k) in enumerate(on)]
    return centre, sides


def _flat_sided(sides: Sequence[Sequence[Array]]) -> Any:
    """A solid of flat sides, each by its corners in order."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeSolid,
        BRepBuilderAPI_Sewing,
    )
    from OCP.BRepLib import BRepLib

    sewing = BRepBuilderAPI_Sewing(1e-7)
    for side in sides:
        outline = BRepBuilderAPI_MakePolygon()
        for p in side:
            outline.Add(_pnt(p))
        outline.Close()
        sewing.Add(BRepBuilderAPI_MakeFace(outline.Wire(), True).Face())
    sewing.Perform()
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(sewing.SewedShape())).Solid()
    BRepLib.OrientClosedSolid_s(solid)
    return solid


def _past(classifier: Any, beside: Any, along: _Along, size: float, end: int,
          rows: Sequence[Sequence[float]], others: Sequence[Any]) -> tuple[float, list[tuple[Any, bool]], float] | None:  # fmt: skip
    """How far past an end of an edge its section goes on, the faces there it stops at, each with whether what it is
    kept to is that face's own material's side, and how far back from the end they cross it. None where what is filled ends on a face it can't be cut to
    (:func:`_reach`).

    What is taken: far enough past where the edge ends in the air to be out of the face it ends on; where something
    covers the rest of it, up to that thing's face and no further (a post's upright edge, bevelled down to the ball it
    stands on: the ball is higher where the bevel meets the post's sides than at their corner). What is filled: up to
    the face it ends on in the air; a hair past the face of what covers the rest of it. Where one of the ``others`` goes
    on from a corner that turns in, what both take there is :func:`_turned_in`'s."""
    t, sign = (along.t0, -1.0) if end == 0 else (along.t1, 1.0)
    past: float
    walls: list[tuple[Any, bool]]
    back = 2.0 * size

    def crossed(face: Any) -> list[float] | None:
        """:func:`_reach`, along the edge itself: an arc's points nearer its axis than it is turn as far on for less of
        the way."""
        found = _reach(face, from_, way)
        if found is None or along.axis is None:
            return found
        return [x * along.scale / max(r[0], 0.1 * along.scale) for x, r in zip(found, rows, strict=True)]
    way = sign * along.way(t)
    step = min(0.02 * size, 0.01)
    inward = _unit2(_add(along.into[0], along.into[1], 1.0))
    # (Hardly in from the edge: a face it ends on aslant is soon above what is a little way in: a mitre's end at a top.)
    p = along.at(t, _add(along.corner, inward, 0.1 * step)) + step * way
    classifier.Perform(_pnt(p), 1e-9)
    covered = classifier.State() == TopAbs_IN
    corner = along.at(t, along.corner)
    ends = [v for v in _vertices(along.edge) if float(fv.norm(_xyz(BRep_Tool.Pnt_s(v)) - corner)) < 1e-6]
    from_ = [along.at(t, (r[0], r[1])) for r in rows]
    on = [edge for edge in others if any(v.IsSame(w) for w in _vertices(edge) for v in ends)]
    if covered and on:
        if along.inside:
            return _OUT * size, [], back
        if any(_goes_on(edge, corner, way) for edge in on):
            return 0.0, [], back  # straight on into the other's, or smoothly round
        # Up to the face the other's edge is of, or its plane carried on past the corner, where that isn't square across
        # this one's end (a slot's square corner on a ball, a triangle's): past it both take what is taken.
        past, walls = 0.0, []
        for other in _faces_at(ends, beside, along.edge):
            reach = crossed(other)
            if reach is None:
                return None
            if max(abs(x) for x in reach) > 1e-9 or not _flat(other):
                past, back = max(past, 1.05 * max(reach) + _OUT * size), max(back, size - 1.05 * min(reach))
                walls.append((other, False))
        return past, walls, back
    past, walls = _OUT * size if along.inside == covered else 0.0 if covered or along.inside else 2 * _OUT * size, []
    # What is filled goes on round a corner that turns out as far as the other's does. The face the other's is on, aslant
    # across this one's end, takes nothing of it (a post on a ball, its corners cut off at 45°: each side's fill was cut
    # off so too, and between them were what both fill past it, and air); it goes on past the end up to there.
    mine = _faces_of(along.edge, beside)
    theirs = [f for edge in on if any(f.IsSame(g) for f in _faces_of(edge, beside) for g in mine)
              for f in _faces_of(edge, beside)] if along.inside and not covered else []  # fmt: skip
    round_it, sides = 0.0, []
    for other in _faces_at(ends, beside, along.edge):
        reach = crossed(other)
        if any(other.IsSame(f) for f in theirs):
            if reach is not None and max(reach) > 1e-9:
                round_it = max(1.05 * max(reach) + _OUT * size, round_it)
                sides.append((other, True))
            continue
        if reach is None:
            if along.inside and covered:
                return None
            if along.inside:  # flush with where the edge ends: beside a bore's rim, say, the foot's side going on over it
                continue
            if covered:  # as far as the edge goes: what is left beside a rod it runs in under is the judge's to tell
                return 0.0, [], back
            past = max(past, 0.5 * size)  # across a little of its air
            continue
        if max(abs(x) for x in reach) < 1e-9 and _flat(other):
            continue  # square across the edge
        if covered and not along.inside and along.axis is not None and min(reach) < -2.0 * size:
            return 0.0, [], back  # so aslant that it crosses the section far back along the edge: as far as the edge goes
        past, back = max(past, min(max(reach), 10 * size) + _OUT * size), max(back, size - 1.05 * min(reach))
        if along.inside != covered:
            walls.append((other, along.inside))
    if covered and len(walls) > 1:
        return None  # over an edge of what covers it
    if sides and not walls:
        return round_it, sides, 0.0
    if not covered and not along.inside and _something_past(classifier, along, size, t, way, past):
        # In the air at the edge itself, but not all across its section: no further than the face it ends on (a post's
        # upright edge over a slot's mouth, rounded 8 mm out over the slot's side, and 0.8 mm down into it).
        ended = [face for face in _faces_at(ends, beside, along.edge) if crossed(face) is not None]
        square = [face for face in ended if _flat(face) and max(abs(x) for x in crossed(face) or [0.0]) < 1e-9]
        return (0.0, [], back) if len(square) == len(ended) else (past, [(face, True) for face in ended], back)
    return past, walls, back


def _something_past(classifier: Any, along: _Along, size: float, t: float, way: Array, past: float) -> bool:
    """Whether there is material past an edge's end, anywhere across what its rounding takes there (along the section's
    two legs, a hair within them)."""
    (d1, d2), hair = along.into, 0.02 * size
    for mine, other in ((d1, d2), (d2, d1)):
        for share in (0.1, 0.3, 0.5, 0.7, 0.9):
            p = along.at(t, _add(_add(along.corner, mine, share * size), other, hair))
            for on in (min(0.1 * past, 0.01), 0.9 * past):
                classifier.Perform(_pnt(p + on * way), 1e-9)
                if classifier.State() == TopAbs_IN:
                    return True
    return False


def _goes_on(edge: Any, at: Array, way: Array) -> bool:
    """Whether an edge leaves a corner of its own the way ``way`` goes."""
    curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
    for t, sign in ((curve.FirstParameter(), 1.0), (curve.LastParameter(), -1.0)):
        p, d = gp_Pnt(), gp_Vec()
        curve.D1(t, p, d)
        if float(fv.norm(_xyz(p) - at)) < 1e-6 and d.Magnitude() > 0.0:
            return sign * float(fv.dot(_unit(_xyz(d)), way)) > 1.0 - 1e-6
    return False


def _flat(face: Any) -> bool:
    return bool(BRepAdaptor_Surface(face).GetType() == GeomAbs_Plane)


def _reach(face: Any, points: Sequence[Array], way: Array) -> list[float] | None:
    """How far each of the points is from a face's surface along ``way``, where it is nearest; None where that is
    neither flat, a rod's or a hole's side, a cone's nor a ball's, or one of the points doesn't meet it."""
    surface = BRepAdaptor_Surface(face)
    if surface.GetType() == GeomAbs_Plane:
        n, at = _xyz(surface.Plane().Axis().Direction()), _xyz(surface.Plane().Location())
        lean = float(fv.dot(n, way))
        return None if abs(lean) < 1e-3 else [float(fv.dot(n, at - p)) / lean for p in points]
    slope = 0.0  # how fast its radius grows along its axis
    if surface.GetType() == GeomAbs_Cylinder:
        axis, radius = surface.Cylinder().Axis(), float(surface.Cylinder().Radius())
        along, at = _xyz(axis.Direction()), _xyz(axis.Location())
    elif surface.GetType() == GeomAbs_Cone:
        axis, radius = surface.Cone().Axis(), float(surface.Cone().RefRadius())
        along, at, slope = _xyz(axis.Direction()), _xyz(axis.Location()), fs.tan(float(surface.Cone().SemiAngle()))
    elif surface.GetType() == GeomAbs_Sphere:
        along, at, radius = np.zeros(3), _xyz(surface.Sphere().Location()), float(surface.Sphere().Radius())
    else:
        return None
    rises = float(fv.dot(way, along))
    e = way - rises * along
    grows = rises * slope
    a = float(fv.dot(e, e)) - grows * grows
    if abs(a) < 1e-6:
        return None  # along it, or as a cone's side runs
    found = []
    for p in points:
        q = p - at
        high = float(fv.dot(q, along))
        q = q - high * along
        here = radius + high * slope
        b, c = float(fv.dot(q, e)) - here * grows, float(fv.dot(q, q)) - here * here
        if b * b < a * c:
            return None
        root = math.sqrt(b * b - a * c)
        steps = [s for s in ((-b - root) / a, (-b + root) / a) if here + s * grows >= 0.0]  # not past a cone's tip
        if not steps:
            return None
        found.append(min(steps, key=abs))
    return found


def _within(tool: Any, walls: Sequence[tuple[Any, bool]]) -> Any | None:
    """What is filled or taken, no further than the faces it ends on: on the side of each its material is (what is
    filled), or its air (what is taken)."""
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeSphere,
    )
    from OCP.gp import gp_Ax2, gp_Dir

    from .boxes import sure_box
    from .make import boolean
    from .occt import box_limits

    for wall, material in walls:
        box = box_limits(sure_box(tool))
        lo, hi = np.asarray(box[:3]), np.asarray(box[3:])
        middle, far = (lo + hi) / 2, float(fv.norm(hi - lo))
        surface = BRepAdaptor_Surface(wall)
        direct, turned = True, wall.Orientation() == TopAbs_REVERSED
        if surface.GetType() == GeomAbs_Plane:
            n = _xyz(surface.Plane().Axis().Direction())
            into = n if turned == bool(surface.Plane().Position().Direct()) else -n  # behind it, its material
            near = middle + float(fv.dot(_xyz(surface.Plane().Location()) - middle, into)) * into
            frame = gp_Ax2(_pnt(near), gp_Dir(*(float(c) for c in into)))
            side = _xyz(frame.XDirection()) + _xyz(frame.YDirection())
            frame.SetLocation(_pnt(near - far * side))
            by, turned = BRepPrimAPI_MakeBox(frame, 2 * far, 2 * far, 2 * far).Solid(), False
        elif surface.GetType() == GeomAbs_Sphere:
            ball = surface.Sphere()
            by, direct = BRepPrimAPI_MakeSphere(ball.Location(), float(ball.Radius())).Solid(), bool(ball.Position().Direct())
        elif surface.GetType() == GeomAbs_Cone:
            cone = surface.Cone()
            axis, slope = cone.Axis(), fs.tan(float(cone.SemiAngle()))
            along, at = _xyz(axis.Direction()), _xyz(axis.Location())
            h = float(fv.dot(middle - at, along))
            tip = -float(cone.RefRadius()) / slope
            h0, h1 = (max(h - far, tip), h + far) if slope > 0.0 else (h - far, min(h + far, tip))
            r0, r1 = (max(float(cone.RefRadius()) + x * slope, 0.0) for x in (h0, h1))
            frame = gp_Ax2(_pnt(at + h0 * along), axis.Direction(), cone.XAxis().Direction())
            by, direct = BRepPrimAPI_MakeCone(frame, r0, r1, h1 - h0).Solid(), bool(cone.Position().Direct())
        else:
            axis = surface.Cylinder().Axis()
            along, at = _xyz(axis.Direction()), _xyz(axis.Location())
            foot = at + (float(fv.dot(middle - at, along)) - far) * along
            frame = gp_Ax2(_pnt(foot), axis.Direction(), surface.Cylinder().XAxis().Direction())
            by = BRepPrimAPI_MakeCylinder(frame, float(surface.Cylinder().Radius()), 2 * far).Solid()
            direct = bool(surface.Cylinder().Position().Direct())
        # In a rod or a ball its material is within, round a hole outside.
        hollow = direct == turned
        tool = boolean("subtract" if hollow == material else "intersect", [tool], [by]).shape
    return tool


def _edges_at(vertex: Any, beside: Any) -> list[Any]:
    """The edges that meet at a corner."""
    every = (TopoDS.Edge(beside.FindKey(i)) for i in range(1, beside.Extent() + 1))
    return [edge for edge in every if not BRep_Tool.Degenerated_s(edge) and any(vertex.IsSame(v) for v in _vertices(edge))]


def _faces_at(ends: Sequence[Any], beside: Any, edge: Any) -> list[Any]:
    """The faces that meet at the ends given, but the edge's own two."""
    mine = _faces_of(edge, beside)
    found: list[Any] = []
    for i in range(1, beside.Extent() + 1):
        other = TopoDS.Edge(beside.FindKey(i))
        if not any(v.IsSame(w) for v in _vertices(other) for w in ends):
            continue
        for face in _faces_of(other, beside):
            if not any(face.IsSame(f) for f in (*mine, *found)):
                found.append(face)
    return found


def _swept(along: _Along, rows: Sequence[Sequence[float]], t0: float, t1: float) -> Any | None:
    """A section pushed along a straight edge or turned about a round one's axis, from ``t0`` to ``t1``."""
    whole = along.axis is not None and t1 - t0 >= 2 * math.pi - 1e-9
    points = [along.at(t0, (r[0], r[1])) for r in rows]
    wire = BRepBuilderAPI_MakeWire()
    for k, r in enumerate(rows):
        a, b = points[k - 1], points[k]
        if len(r) == 4:
            arc = GC_MakeArcOfCircle(_pnt(a), _pnt(along.at(t0, (r[2], r[3]))), _pnt(b))
            if not arc.IsDone():
                return None
            wire.Add(BRepBuilderAPI_MakeEdge(arc.Value()).Edge())
        else:
            wire.Add(BRepBuilderAPI_MakeEdge(_pnt(a), _pnt(b)).Edge())
    if not wire.IsDone():
        return None
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True)
    if not face.IsDone():
        return None
    if along.axis is None:
        gap = along.at(t1, along.corner) - along.at(t0, along.corner)
        made: Any = BRepPrimAPI_MakePrism(face.Face(), gp_Vec(*(float(c) for c in gap)))
    else:
        made = BRepPrimAPI_MakeRevol(face.Face(), along.axis, 2 * math.pi if whole else t1 - t0)
    if not made.IsDone():
        return None
    return _outward(made.Shape())


def _outward(shape: Any) -> Any:
    """A solid with its inside in."""
    from OCP.BRepLib import BRepLib

    from .occt import solids

    found = solids(shape)
    if len(found) != 1:
        return None
    solid = TopoDS.Solid(found[0])
    BRepLib.OrientClosedSolid_s(solid)
    return solid


#: How far past a corner that turns in an arc's round is taken on for the other's to stop it (radians): short of where
#: their two circles meet again.
_ON_ROUND = 1.0


def _turned_in(found: Sequence[tuple[_Along, float]], bevel: bool, beside: Any, out: float) -> list[Any] | None:
    """Where two of the edges meet at a corner that turns in (an outline's, its side edge there an inside one), what both
    take run on past it: each one's round goes on to the other's, and there is no more of either (a square-ended slot's
    rim on a ball, its edges arcs, as on a flat face). None where what is filled goes on round one."""
    mitres = []
    for i, (a, size_a) in enumerate(found):
        for b, size_b in found[:i]:
            shared = [v for v in _vertices(a.edge) if any(v.IsSame(w) for w in _vertices(b.edge))]
            if not shared or not any(f.IsSame(g) for f in _faces_of(a.edge, beside) for g in _faces_of(b.edge, beside)):
                continue
            for v in shared:
                at = _xyz(BRep_Tool.Pnt_s(v))
                ways = [_leaving(x, at) for x in (a, b)]
                if any(w is None for w in ways):
                    return None
                (end_a, way_a), (end_b, way_b) = (w for w in ways if w is not None)
                turn = float(fv.dot(way_a, way_b))
                if turn < -1.0 + 1e-9:
                    continue  # straight on
                face = next(f for f in _faces_of(a.edge, beside) if any(f.IsSame(g) for g in _faces_of(b.edge, beside)))
                k = next(n for n, f in enumerate(_faces_of(a.edge, beside)) if f.IsSame(face))
                into = a.into[k]
                _, e1, e2 = a.place(end_a)
                if float(fv.dot(into[0] * e1 + into[1] * e2, way_b)) > 0.0:
                    continue  # it turns out: what each takes meets the other's there
                if a.inside and not bevel:
                    return None  # (round the corner of a foot, the ball goes on round: not made here)
                pieces = []
                for x, size, end in ((a, size_a, end_a), (b, size_b, end_b)):
                    rows = _section(x, size, bevel, out)
                    if rows is None:
                        return None
                    far = 4.0 * max(size_a, size_b) / math.sqrt(max((1.0 + abs(turn)) / 2, 0.01))
                    on = far / x.scale if x.axis is None else min(far / x.scale, _ON_ROUND)
                    t = (end, end + on) if end == x.t1 else (end - on, end)
                    pieces.append(_swept(x, rows, *t))
                if any(p is None for p in pieces):
                    return None
                mitres.append((pieces[0], pieces[1]))
    if not mitres:
        return []
    from .make import boolean

    return [boolean("intersect", [p], [q]).shape for p, q in mitres]


def _leaving(along: _Along, at: Array) -> tuple[float, Array] | None:
    """Which end of an edge a corner is, and the way the edge goes from there."""
    for t, sign in ((along.t0, 1.0), (along.t1, -1.0)):
        if float(fv.norm(along.at(t, along.corner) - at)) < 1e-6:
            return t, sign * along.way(t)
    return None


def _vertices(edge: Any) -> list[Any]:
    from .occt import vertices

    return list(vertices(edge))


def _xyz(p: Any) -> Array:
    return np.array([p.X(), p.Y(), p.Z()])


def _pnt(p: Array) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _unit(v: Array) -> Array:
    return np.asarray(v / float(fv.norm(v)), dtype=np.float64)


def _unit2(p: Point) -> Point:
    long = fs.hypot(*p)
    return (p[0] / long, p[1] / long)


def _add(p: Sequence[float], way: Sequence[float], by: float) -> Point:
    return (p[0] + by * way[0], p[1] + by * way[1])



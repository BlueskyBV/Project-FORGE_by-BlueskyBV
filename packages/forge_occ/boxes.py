"""Boxes round a face or a shape: OpenCascade's optimal one, and one that surely holds it.

The judge's view measures a point by the faces whose boxes hold it
(:meth:`~forge_occ.view.BrepView.distance`), and a step's after-check holds
what a cut keeps to the box round the body it cut
(:func:`~forge_occ.aftercheck.check_within`): both need boxes that hold
their faces surely. OpenCascade's optimal box can fall short of a face (a
B-spline's, found by searching the surface; a face bounded by a parabola,
whose arc's box missed its vertex), and its box from a face's parameters'
rectangle can lie far past it (a ball's face). Here a face's box
(:func:`add_face`) is OpenCascade's optimal box, or a ball's face's from its
boundary and those of the ball's six extremes that lie on it; and the box
that surely holds it (:func:`sure_face_box`) adds, where its surface or an
edge of it isn't of a kind worked out in closed form, its poles' box and
its parabolic and hyperbolic edges' own (:func:`add_open_conics`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from forge_numeric import scalar as fs
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.ElSLib import ElSLib
from OCP.Geom import Geom_Hyperbola, Geom_Parabola, Geom_TrimmedCurve
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Hyperbola,
    GeomAbs_Line,
    GeomAbs_Parabola,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.GeomConvert import GeomConvert
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP.IntTools import IntTools_FClass2d
from OCP.TopAbs import TopAbs_OUT
from OCP.TopoDS import TopoDS

from .evaluate import surface_at
from .occt import Remembered, edges, faces, vertices
from .uvclass import ON as ON_FACE

__all__ = ["add_face", "add_open_conics", "closed_form", "sure_box", "sure_face_box"]

#: Surfaces and curves whose optimal box OpenCascade works out in closed form.
CLOSED_SURFACES = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
CLOSED_CURVES = (GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse)


def add_face(face: Any, box: Any, held: bool = True) -> None:
    """A face's box, added: OpenCascade's optimal box; a ball's face's from its boundary and those of the ball's six
    extremes that lie on it. OpenCascade takes a ball's face's box from the whole of its parameters' rectangle, far
    past the face where its boundary isn't one of the ball's own circles (a ball made turned about its centre, then
    cut by a plane through it: forge_plan.seams; 20 mm across, 4.85 mm past the plane). ``held``: a ball's face's
    corners grown by the tolerance they are held to; else the points alone. A box that is searched for (a fitted
    face's, a turned or a pushed outline's side's) is remembered (:data:`_SEARCHED`)."""
    surface = BRepAdaptor_Surface(face, True)
    if surface.GetType() not in CLOSED_SURFACES:
        box.Add(_SEARCHED.of(face, _searched))
    else:
        _add_found(face, surface, box, held)


#: The boxes of the last faces asked for whose box is searched for (a box's joint with a bore, rounded: 22 s of the 68
#: its files took, V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-sixth part).
_SEARCHED = Remembered(2048)


def _searched(face: Any) -> Any:
    box = Bnd_Box()
    _add_found(face, BRepAdaptor_Surface(face, True), box, False)
    return box


def _add_found(face: Any, surface: BRepAdaptor_Surface, box: Any, held: bool) -> None:
    """:func:`add_face`, found now."""
    if surface.GetType() != GeomAbs_Sphere:
        if surface.GetType() != GeomAbs_SurfaceOfRevolution:
            BRepBndLib.AddOptimal_s(face, box, False, False)
        # (A surface of revolution's is far past it once it is turned: a side bulging out 21.9 mm from its axis, turned
        # 30 degrees, 8 mm past it. Its edges' and its own farthest points, below, are its box.)
        if surface.GetType() not in CLOSED_SURFACES:
            # Its edges' too, and its own farthest points: of a turned outline's side cut along its seam into halves,
            # as STEP writes it, OpenCascade's search finds none but its edges', its box 1.45 mm short of the side
            # bulging out between them (a fuzz's: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).
            for edge in edges(face):
                if not BRep_Tool.Degenerated_s(edge):
                    BRepBndLib.AddOptimal_s(edge, box, False, False)
            if surface.GetType() != GeomAbs_SurfaceOfExtrusion:  # its extremes are on its edges
                _add_extremes(face, surface, box)
        elif surface.GetType() == GeomAbs_Torus and surface.Torus().MajorRadius() < surface.Torus().MinorRadius():
            _add_rings_extremes(face, surface.Torus(), box)
        return
    ball = surface.Sphere()
    centre, radius = ball.Location(), ball.Radius()
    for edge in edges(face):
        BRepBndLib.AddOptimal_s(edge, box, False, False)
    for vertex in vertices(face):
        if held:
            BRepBndLib.Add_s(vertex, box)
        else:
            box.Add(BRep_Tool.Pnt_s(TopoDS.Vertex(vertex)))
    classifier = IntTools_FClass2d(face, ON_FACE)
    for k in range(3):
        for sign in (-1.0, 1.0):
            at = [centre.X(), centre.Y(), centre.Z()]
            at[k] += sign * radius
            point = gp_Pnt(at[0], at[1], at[2])
            u, v = ElSLib.Parameters_s(ball, point)
            if classifier.Perform(gp_Pnt2d(u, v)) != TopAbs_OUT:
                box.Add(point)


def _add_rings_extremes(face: Any, ring: Any, box: Any) -> None:
    """The farthest points along each frame axis of a face of a ring whose tube is wider than the ring it goes round, as
    a rod's end's rounding almost as wide as the rod is, and its edges' boxes. Turned, OpenCascade's optimal box of
    one falls short of it, one in some hundreds (a fuzz's rod 6.971 mm across on a ball, its end rounded 3.43 mm: 1.2
    mm short, a third of what the judge asked of the round held to be nowhere near the part).

    Along a way that is ``h`` square to its axis and ``z`` along it, a ring's farthest points are where it crosses the
    plane of the two, at the tube's angle whose tangent is z / h, on either side."""
    frame, big, small = ring.Position(), ring.MajorRadius(), ring.MinorRadius()
    for edge in edges(face):
        if not BRep_Tool.Degenerated_s(edge):
            BRepBndLib.AddOptimal_s(edge, box, False, False)
    classifier = IntTools_FClass2d(face, ON_FACE)
    ways = [frame.XDirection(), frame.YDirection(), frame.Direction()]
    for k in range(3):
        x, y, z = ((way.X(), way.Y(), way.Z())[k] for way in ways)
        h, u = fs.hypot(x, y), fs.atan2(y, x)
        for side in (0.0, math.pi):
            v = fs.atan2(z, h if side == 0.0 else -h)
            for turn in (0.0, math.pi):
                at = (math.fmod(u + side + 2.0 * math.pi, 2.0 * math.pi), math.fmod(v + turn + 2.0 * math.pi, 2.0 * math.pi))
                if classifier.Perform(gp_Pnt2d(*at)) != TopAbs_OUT:
                    box.Add(ElSLib.TorusValue_s(at[0], at[1], frame, big, small))


#: Points a side of the grid a face's farthest points are looked for from, and how many times a step of it is halved.
#: (a ten-millionth of the face's width at the last, past which a farthest point moves less than 1e-13 of it).
_LOOKED, _HALVED = 17, 20


def _add_extremes(face: Any, surface: Any, box: Any) -> None:
    """The farthest points of a face along each frame axis, added: from the best of a grid of points of it, climbed to
    the farthest near it. Points of the face all, so its box is never past it."""
    u0, u1 = surface.FirstUParameter(), surface.LastUParameter()
    v0, v1 = surface.FirstVParameter(), surface.LastVParameter()
    if not all(abs(x) < 1e6 for x in (u0, u1, v0, v1)):
        return
    classifier = IntTools_FClass2d(face, ON_FACE)

    def at(u: float, v: float) -> tuple[float, float, float]:
        p = surface.Value(u, v)
        return p.X(), p.Y(), p.Z()

    def on(u: float, v: float) -> bool:
        return u0 <= u <= u1 and v0 <= v <= v1 and bool(classifier.Perform(gp_Pnt2d(u, v)) != TopAbs_OUT)

    n = _LOOKED - 1
    grid = [(u0 + (u1 - u0) * i / n, v0 + (v1 - v0) * j / n) for i in range(_LOOKED) for j in range(_LOOKED)]
    points = surface_at(surface).points(np.array([u for u, _ in grid]), np.array([v for _, v in grid])).tolist()
    for k in range(3):
        for sign in (-1.0, 1.0):
            start = next((i for i in sorted(range(len(grid)), key=lambda i: -sign * points[i][k]) if on(*grid[i])), None)
            if start is None:
                return
            (u, v), best = grid[start], sign * points[start][k]
            du, dv = (u1 - u0) / n, (v1 - v0) / n
            for _ in range(_HALVED):
                moved = True
                while moved:
                    moved = False
                    for a, b in ((du, 0.0), (-du, 0.0), (0.0, dv), (0.0, -dv)):
                        if (reach := sign * at(min(max(u + a, u0), u1), min(max(v + b, v0), v1))[k]) > best + 1e-15 \
                                and on(min(max(u + a, u0), u1), min(max(v + b, v0), v1)):  # fmt: skip
                            u, v, best, moved = min(max(u + a, u0), u1), min(max(v + b, v0), v1), reach, True
                            break
                du, dv = du / 2, dv / 2
            box.Add(surface.Value(u, v))


def closed_form(face: Any) -> bool:
    """Whether a face's surface and every edge of it are of a kind whose optimal box is worked out in closed form."""
    if BRepAdaptor_Surface(face, True).GetType() not in CLOSED_SURFACES:
        return False
    return all(BRep_Tool.Degenerated_s(edge) or BRepAdaptor_Curve(edge).GetType() in CLOSED_CURVES
               for edge in edges(face))  # fmt: skip


def add_open_conics(shape: Any, box: Any) -> None:
    """A shape's parabolic and hyperbolic edges' boxes, added: each arc's B-spline's poles', which hold it surely.
    OpenCascade's box of such an arc, or of a face it bounds, can fall short of it: a fuzz's slot running round a cone
    of 45 degrees, its walls' top edges parabolas, their faces' boxes 0.01 mm short of their vertices, and the spec's
    points there taken for far from the part, the part failed (V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-second part)."""
    for edge in edges(shape):
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        kind = curve.GetType()
        if kind == GeomAbs_Parabola:
            conic: Any = Geom_Parabola(curve.Parabola())
        elif kind == GeomAbs_Hyperbola:
            conic = Geom_Hyperbola(curve.Hyperbola())
        else:
            continue
        arc = Geom_TrimmedCurve(conic, curve.FirstParameter(), curve.LastParameter())
        spline = GeomConvert.CurveToBSplineCurve_s(arc)
        for k in range(1, spline.NbPoles() + 1):
            box.Add(spline.Pole(k))


def sure_face_box(face: Any) -> Any:
    """A box that surely holds the face: its own (:func:`add_face`), and, where its surface or an edge of it isn't of a
    kind worked out in closed form, its poles' box (``BRepBndLib.Add``, which holds a B-spline's or a Bézier's surely)
    and its parabolic and hyperbolic edges' (:func:`add_open_conics`). A dome 9.83 mm across, its rim rounded
    0.99 mm: the rounding's optimal box was 3.6e-3 mm short of it at its seam."""
    box = Bnd_Box()
    add_face(face, box)
    if not closed_form(face):
        BRepBndLib.Add_s(face, box, False)
        add_open_conics(face, box)
    return box


def sure_box(shape: Any) -> Any:
    """A box that surely holds the shape: its faces' (:func:`sure_face_box`); OpenCascade's own where it has none."""
    box = Bnd_Box()
    found = faces(shape)
    if not found:
        BRepBndLib.Add_s(shape, box, False)
    for face in found:
        box.Add(sure_face_box(face))
    return box

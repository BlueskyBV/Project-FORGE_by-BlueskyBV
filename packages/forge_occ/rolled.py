"""The corner where a round side meets a flat face aslant, rounded by Forge itself: what a ball rolled round it leaves
(docs/V2-stage4b-0d1.md, 6).

OpenCascade's fillet along such an edge, an ellipse, isn't the ball's: its
section is a disc square to the edge, where the ball's is square to the way
its own centre goes, and the two part (2.5 micrometres for a rod 8 mm across
leaning 20 degrees, its joint rounded 1.5 mm, however closely it is asked
for). The ball's own surface is one OpenCascade can hold exactly. By the
angle ``s`` round the side's axis, its centre ``c(s)`` runs round the side
grown by its radius ``r``, where that is ``r`` off the face's plane; it rests
on the face straight across from its centre, and on the side straight in
towards the axis, the ways ``n`` and ``e(s)``, both square to the way its
centre goes. So the arc between the two is the ball's own section there, and
its surface is swept by them. As a rational quadratic, that arc's three
weighted poles are ``c - r n``, ``(1 + n·e)/2 c - r (n + e)/2`` and
``(1 + n·e)/2 (c - r e)``, their weights 1, ``(1 + n·e)/2`` and that again:
every coordinate a polynomial of degree 2 in ``cos s`` and ``sin s``, so a
rational curve of degree 4 round each quarter turn, exactly (6 here, for the
quarters to run on into each other smoothly: :func:`_quarters`).

The corner is what is between that surface, the face and the side: of the
face, between the edge and the ellipse the ball rests along; of the side,
between the edge and its section by the plane the ball rests on it in.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeHalfSpace
from OCP.collections import Array1_double, Array1_int, Array2_double, Array2_gp_Pnt
from OCP.Geom import Geom_BSplineSurface
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Ellipse, GeomAbs_Plane
from OCP.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pln, gp_Pnt
from OCP.TopAbs import TopAbs_REVERSED
from OCP.TopoDS import TopoDS

from .occt import faces, shells

__all__ = ["Aslant", "aslant", "corner_of", "rolled_surface"]

Array = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Aslant:
    """An edge where a round side meets a flat face aslant, the corner past the face along ``normal`` and outside the
    side: ``point``, where the side's axis meets the face; ``axis``, the way it goes on that side of it; ``inside``:
    the corner is the air's, and rounding it fills it."""

    edge: Any
    point: Array
    normal: Array
    axis: Array
    radius: float
    inside: bool

    @property
    def cos(self) -> float:
        return float(fv.dot(self.normal, self.axis))

    @property
    def sin(self) -> float:
        return float(fv.norm(np.cross(self.normal, self.axis)))

    def ways(self) -> tuple[Array, Array, Array]:
        """The way the side leans in the face; and the two square to its axis the angle round it is from and towards."""
        lean = (self.axis - self.cos * self.normal) / self.sin
        return lean, np.asarray(self.cos * lean - self.sin * self.normal), np.asarray(np.cross(self.normal, lean))

    def fits(self, size: float) -> bool:
        """Whether a ball that big rolls all round it, touching each face at one point at a time."""
        return size * (1.0 - self.cos) < self.radius * self.cos * (1.0 - 1e-6)


def _xyz(p: Any) -> Array:
    return np.array([p.X(), p.Y(), p.Z()], dtype=np.float64)


def _pnt(p: Array) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _dir(p: Array) -> gp_Dir:
    return gp_Dir(float(p[0]), float(p[1]), float(p[2]))


def aslant(edge: Any, sides: list[Any]) -> Aslant | None:
    """The corner at an edge between two faces, where it is a whole ellipse between a flat face and a round side it runs
    all the way round, the material on the same side of both; None for any other."""
    curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
    if len(sides) != 2 or curve.GetType() != GeomAbs_Ellipse:
        return None
    if abs(curve.LastParameter() - curve.FirstParameter() - 2 * math.pi) > 1e-9:
        return None
    kinds = [BRepAdaptor_Surface(TopoDS.Face(f)).GetType() for f in sides]
    if sorted(kinds, key=int) != sorted([GeomAbs_Plane, GeomAbs_Cylinder], key=int):
        return None
    flat, round_ = (sides[kinds.index(k)] for k in (GeomAbs_Plane, GeomAbs_Cylinder))
    plane, side = BRepAdaptor_Surface(TopoDS.Face(flat)), BRepAdaptor_Surface(TopoDS.Face(round_))
    out = _xyz(plane.Plane().Axis().Direction())
    if (flat.Orientation() == TopAbs_REVERSED) == bool(plane.Plane().Position().Direct()):
        out = -out  # away from its material
    cylinder = side.Cylinder()
    axis, at, radius = _xyz(cylinder.Axis().Direction()), _xyz(cylinder.Axis().Location()), float(cylinder.Radius())
    rod = (round_.Orientation() == TopAbs_REVERSED) != bool(cylinder.Position().Direct())  # its material inside it
    # Which way along its axis the side goes from the edge: its own middle, there.
    middle = (side.FirstVParameter() + side.LastVParameter()) / 2
    lean = float(fv.dot(axis, out))
    if abs(lean) < 1e-9 or abs(lean) > 1.0 - 1e-12:
        return None
    point = at + float(fv.dot(out, _xyz(plane.Plane().Location()) - at)) / lean * axis
    up = float(fv.dot(at + middle * axis - point, out)) > 0.0
    if up != rod:
        return None  # a rod standing on the face, or a hole into it: no other
    normal = out if rod else -out
    return Aslant(edge, point, normal, axis if float(fv.dot(axis, normal)) > 0.0 else -axis, radius, rod)


#: The degree round the axis, and how far a quarter turn's half is by its half angle's tangent.
_DEGREE, _HALF = 6, math.sqrt(2.0) - 1.0


def _quarters(at: Callable[[Array, Array], Array]) -> Array:
    """The poles of a closed curve given by its weighted coordinates, each a polynomial of degree 2 in ``cos s`` and
    ``sin s``, round four quarter turns from 0: exact, a curve of degree 6 whose quarters run on into each other with
    one derivative.

    Over a quarter about ``m``, with ``τ = tan((s - m)/2)``, the coordinates
    times ``(1 + τ²)²`` are polynomials of degree 4 in ``τ``; times ``1 +
    aτ²`` too, of degree 6, ``a`` such that the two factors' product is flat
    at the quarter's ends: then the coordinates' own derivatives, the same
    either side, are all there is, and a knot between two quarters is one
    less often there. A pole at one is the middle of those beside it, and is
    left out.
    """
    t = np.arange(_DEGREE + 1) / _DEGREE
    bernstein = np.array([[math.comb(_DEGREE, k) * math.prod([x] * k) * math.prod([1.0 - x] * (_DEGREE - k))
                           for k in range(_DEGREE + 1)] for x in t.tolist()], dtype=np.float64)  # fmt: skip
    tau = _HALF * (2.0 * t - 1.0)
    square = tau * tau
    flat = -2.0 / (1.0 + 3.0 * _HALF * _HALF)
    scale = (1.0 + square) * (1.0 + square) * (1.0 + flat * square)
    cos, sin = (1.0 - square) / (1.0 + square), 2.0 * tau / (1.0 + square)
    root = math.sqrt(0.5)
    found = []
    for k, (c, s) in enumerate(((root, root), (-root, root), (-root, -root), (root, -root))):
        values = at(cos * c - sin * s, sin * c + cos * s) * scale[:, None]
        poles = np.asarray(fv.solve(bernstein, values), dtype=np.float64)
        found.append(poles[0 if k == 0 else 1 : None if k == 3 else _DEGREE])
    return np.concatenate(found)


def rolled_surface(corner: Aslant, size: float) -> Geom_BSplineSurface:
    """The ball's own surface, from where it rests on the flat face (its first pole across) to where it rests on the side:
    round it from the way the side leans."""
    _, first, second = corner.ways()
    n, axis, c, s, r = corner.normal, corner.axis, corner.cos, corner.sin, corner.radius + size

    def poles(which: int) -> Callable[[Array, Array], Array]:
        def at(cos: Array, sin: Array) -> Array:
            out = cos[:, None] * first + sin[:, None] * second
            centre = ((size + r * s * cos) / c)[:, None] * axis + r * out
            share = ((1.0 - s * cos) / 2.0)[:, None]  # (1 + n·e)/2
            if which == 0:
                return np.concatenate([centre - size * n, np.ones((len(cos), 1))], axis=1)
            if which == 1:
                return np.concatenate([share * centre - size * (n + out) / 2.0, share], axis=1)
            return np.concatenate([share * (centre - size * out), share], axis=1)

        return at

    rows = np.stack([_quarters(poles(k)) for k in range(3)], axis=1)  # (round, across, 4)
    count = len(rows)
    points, weights = Array2_gp_Pnt(1, count, 1, 3), Array2_double(1, count, 1, 3)
    for i in range(count):
        for j in range(3):
            w = float(rows[i, j, 3])
            points.SetValue(i + 1, j + 1, _pnt(corner.point + rows[i, j, :3] / w))
            weights.SetValue(i + 1, j + 1, w)
    knots, times = Array1_double(1, 5), Array1_int(1, 5)
    for k in range(5):
        knots.SetValue(k + 1, float(k))
        times.SetValue(k + 1, _DEGREE + 1 if k in (0, 4) else _DEGREE - 1)
    across, ends = Array1_double(1, 2), Array1_int(1, 2)
    for k in range(2):
        across.SetValue(k + 1, float(k))
        ends.SetValue(k + 1, 3)
    return Geom_BSplineSurface(points, weights, knots, across, times, ends, _DEGREE, 2, False, False)


def corner_of(corner: Aslant, size: float) -> Any | None:
    """What the ball leaves in the corner, a solid between its surface, the flat face and the side; None where it doesn't
    roll all round it, or nothing sound comes of it."""
    from .make import boolean

    if not corner.fits(size):
        return None
    lean, first, _ = corner.ways()
    n, axis, c, s, radius = corner.normal, corner.axis, corner.cos, corner.sin, corner.radius
    surface = rolled_surface(corner, size)
    # Of the side: a rod's, from the face to the plane the ball rests on it in.
    grown = radius + size
    steep = grown / radius * s / c
    over = corner.point + size / c * axis  # on that plane, whose normal is (axis - steep first)
    tall = (size + grown * s) / c + size
    frame = gp_Ax2(_pnt(corner.point - (radius * s / c + size) * axis), _dir(axis), _dir(first))
    rod = BRepPrimAPI_MakeCylinder(frame, radius, tall + radius * s / c + size).Solid()
    for at, way in ((corner.point, -n), (over, axis - steep * first)):
        beyond = gp_Pln(_pnt(at), _dir(way / float(fv.norm(way))))
        half = BRepPrimAPI_MakeHalfSpace(BRepBuilderAPI_MakeFace(beyond).Face(), _pnt(at + way)).Solid()
        rod = boolean("subtract", [rod], [half]).shape
    sides = [f for f in faces(rod) if BRepAdaptor_Surface(TopoDS.Face(f)).GetType() == GeomAbs_Cylinder]
    if len(sides) != 1:
        return None
    # Of the face: between the edge and the ellipse the ball rests along.
    level = gp_Ax2(_pnt(corner.point), _dir(n), _dir(lean))
    middle = gp_Ax2(_pnt(corner.point + size * s / c * lean), _dir(n), _dir(lean))
    outer, inner = (BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Elips(f, a / c, a)).Edge()).Wire()
                    for f, a in ((middle, grown), (level, radius)))  # fmt: skip
    ring = BRepBuilderAPI_MakeFace(gp_Pln(_pnt(corner.point), _dir(n)), outer, True)
    ring.Add(TopoDS.Wire(inner.Reversed()))
    sewing = BRepBuilderAPI_Sewing(1e-6)
    for face in (BRepBuilderAPI_MakeFace(surface, 1e-7).Face(), sides[0], ring.Face()):
        sewing.Add(face)
    sewing.Perform()
    found = shells(sewing.SewedShape())
    if len(found) != 1 or sewing.NbFreeEdges() or sewing.NbMultipleEdges():
        return None
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(found[0]))
    if not solid.IsDone():
        return None
    return solid.Solid()

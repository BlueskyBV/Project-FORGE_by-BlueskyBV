"""Where two faces meet, followed again by Forge itself, for an edge OpenCascade holds only loosely (docs/V2-stage4b-0d1.md, 11).

A boolean's new edges are where two faces cross. OpenCascade follows each and
fits a curve to it, and on each face another; where the edge all but turns
back on itself (a hole's wall that passes a pointed cone's tip by a hundredth
of a millimetre), the fit is off, and where two edges meet at a grazing corner
(a slot across a boss, where a rounding runs into the boss's side), each stops
a little short of it or past it. The solid is right, its edges and corners
held to a tenth of a micrometre or ten, and no step's solid may be held so.

So they are made again. A corner is where three of its faces meet, or where an
edge that is held closely comes through another face. An edge is followed from
corner to corner by Newton's method: each place on it on both faces' own
surfaces, and the way it goes there square to both their normals; between
places a cubic, on each face another through the same places, each as far
along. Places are put in between until, everywhere it is asked, the cubic and
the two on the faces are within :data:`FITTED` of each other. The surfaces
don't change, nor what is joined to what: only how closely it is said.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from typing import Any

from forge_numeric import scalar as fs
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepLib import BRepLib
from OCP.collections import Array1_double, Array1_gp_Pnt, Array1_gp_Pnt2d, Array1_int
from OCP.Geom import Geom_BSplineCurve
from OCP.Geom2d import Geom2d_BSplineCurve
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCP.ShapeFix import ShapeFix_ShapeTolerance
from OCP.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCP.TopExp import TopExp

from .errors import OperationError
from .occt import (
    boundary,
    copy,
    edges,
    faces,
    forget,
    is_valid,
    loosest_tolerance,
    surface_area,
    vertices,
    volume,
    widened_to_curves,
)

__all__ = ["FITTED", "LOOSE", "followed", "mended"]

#: How closely an edge made again is held to both its faces (mm).
FITTED = 3e-8
#: An edge or a corner held more loosely than this is made again (mm).
LOOSE = 1e-5
#: The most places an edge is followed by, and the most steps of Newton's method to one.
_PLACES = 4000
_STEPS = 40
#: Two faces are taken to cross, not to touch, where the sine between them is no less; three faces, or an edge and a
#: face, to meet at a point, where what their directions span is no less.
_CROSSING = 1e-3
_MEETING = 1e-2
#: How near a place found is to what it is on (mm): a hundredth of the fit's.
_NEAR = 3e-10
#: What OpenCascade takes for one place (mm): the closest it holds an edge or a corner.
_CONFUSION = 1e-7

Vec = tuple[float, float, float]


class NotFollowedError(Exception):
    """An edge or a corner that isn't to be made again so."""


def _minus(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _plus(a: Vec, b: Vec, k: float = 1.0) -> Vec:
    return (a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a: Vec) -> Vec:
    size = fs.hypot(*a)
    if not size > 0.0:
        raise NotFollowedError("a direction of nothing")
    return (a[0] / size, a[1] / size, a[2] / size)


def _xyz(p: Any) -> Vec:
    return (p.X(), p.Y(), p.Z())


@dataclass(frozen=True)
class _On:
    """A surface at a place of it: its point, its two ways there and its normal."""

    u: float
    v: float
    point: Vec
    du: Vec
    dv: Vec
    normal: Vec

    def moved(self, by: Vec) -> tuple[float, float]:
        """How far along each parameter a small move in its plane goes."""
        a, b, c = _dot(self.du, self.du), _dot(self.du, self.dv), _dot(self.dv, self.dv)
        p, q = _dot(self.du, by), _dot(self.dv, by)
        size = a * c - b * b
        if not size > 0.0:
            raise NotFollowedError("a surface with no two ways")
        return (c * p - b * q) / size, (a * q - b * p) / size


class _Surface:
    """A face's surface, asked at a place."""

    def __init__(self, face: Any) -> None:
        self.face = face
        self._surface = BRep_Tool.Surface_s(face)

    def at(self, u: float, v: float) -> _On:
        p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
        self._surface.D1(u, v, p, du, dv)
        a, b = _xyz(du), _xyz(dv)
        return _On(u, v, _xyz(p), a, b, _unit(_cross(a, b)))

    def point(self, u: float, v: float) -> Vec:
        return _xyz(self._surface.Value(u, v))


def _planes_meet(planes: Sequence[tuple[Vec, Vec]]) -> Vec:
    """Where three planes meet, each a point and a normal."""
    (p, a), (q, b), (r, c) = planes
    bc, ca, ab = _cross(b, c), _cross(c, a), _cross(a, b)
    size = _dot(a, bc)
    if size == 0.0:
        raise NotFollowedError("three planes that meet in no point")
    x, y, z = _dot(p, a) / size, _dot(q, b) / size, _dot(r, c) / size
    return _plus(_plus((x * bc[0], x * bc[1], x * bc[2]), ca, y), ab, z)


def _where_all_meet(
    on: Sequence[tuple[_Surface, tuple[float, float]]], plane: tuple[Vec, Vec] | None = None
) -> tuple[Vec, list[_On]]:
    """The point on three surfaces, or on two and a plane, near the places given: it and each surface there."""
    uv = [place for _, place in on]
    for _ in range(_STEPS):
        there = [surface.at(*place) for (surface, _), place in zip(on, uv, strict=True)]
        planes = [(s.point, s.normal) for s in there] + ([plane] if plane is not None else [])
        point = _planes_meet(planes)
        off = max(fs.dist(point, s.point) for s in there)
        if off <= _NEAR:
            return point, there
        for n, s in enumerate(there):
            du, dv = s.moved(_minus(point, s.point))
            uv[n] = (s.u + du, s.v + dv)
    raise NotFollowedError("no place found on every face")


@dataclass(frozen=True)
class _Node:
    """A place on an edge: its point, the way it goes, and on each face where it is and how fast that goes."""

    point: Vec
    way: Vec
    on: tuple[tuple[float, float], ...]
    speed: tuple[tuple[float, float], ...]


class _Edge:
    """An edge of the part: its faces, its curve and its curve on each."""

    def __init__(self, edge: Any, around: Sequence[Any]) -> None:
        self.edge, self.around = edge, list(around)
        self.first, self.last = BRep_Tool.Range_s(edge)
        self.curve = BRep_Tool.Curve_s(edge, self.first, self.last)
        self.tolerance = float(BRep_Tool.Tolerance_s(edge))

    @property
    def between_two(self) -> bool:
        return len(self.around) == 2 and not self.around[0].IsSame(self.around[1])

    def ends(self) -> tuple[Any, Any]:
        """Its corners, at its curve's first end and its last."""
        return TopExp.FirstVertex_s(self.edge), TopExp.LastVertex_s(self.edge)

    def on(self, face: Any) -> Any:
        return BRep_Tool.CurveOnSurface_s(self.edge, face, self.first, self.last)

    def at(self, t: float) -> tuple[Vec, Vec]:
        p, way = gp_Pnt(), gp_Vec()
        self.curve.D1(t, p, way)
        return _xyz(p), _xyz(way)

    def length(self) -> float:
        """About how long it is: its chords'."""
        places = [self.at(self.first + (self.last - self.first) * n / 64.0)[0] for n in range(65)]
        return math.fsum(fs.dist(p, q) for p, q in pairwise(places))

    def nearest(self, point: Vec, start: float) -> float:
        """How far along its curve the place nearest a point is, by an end of it."""
        t = start
        for _ in range(_STEPS):
            p, way = self.at(t)
            step = _dot(_minus(point, p), way) / _dot(way, way)
            t += step
            if abs(step) * fs.hypot(*way) <= _NEAR:
                break
        lo, hi = self.curve.FirstParameter(), self.curve.LastParameter()
        return float(min(max(t, lo), hi))


def _place_on(face: Any, at: _Edge, t: float) -> tuple[float, float]:
    """Where on a face a place of its edge is."""
    p = at.on(face).Value(t)
    return (p.X(), p.Y())


def _all_meet(three: Sequence[tuple[_Surface, tuple[float, float]]]) -> Vec:
    return _where_all_meet(three)[0]


def _nth(name: str, k: int) -> Callable[[_Node], tuple[float, float]]:
    """A place's parameters on its k-th face (``on``), or how fast they go there (``speed``)."""

    def of(node: _Node) -> tuple[float, float]:
        found: tuple[float, float] = getattr(node, name)[k]
        return found

    return of


def _corner(vertex: Any, there: Sequence[_Edge]) -> Vec:
    """Where a corner is: on three of its faces that meet at a point, or where a closely held edge of it comes through
    another of its faces, or on the two faces it lies between."""
    old = _xyz(BRep_Tool.Pnt_s(vertex))
    near = 10.0 * float(BRep_Tool.Tolerance_s(vertex))

    def end(edge: _Edge) -> float:
        return float(edge.first if edge.ends()[0].IsSame(vertex) else edge.last)

    places: list[tuple[_Surface, tuple[float, float]]] = []
    for edge in there:
        for face in edge.around:
            if not any(face.IsSame(s.face) for s, _ in places):
                places.append((_Surface(face), _place_on(face, edge, end(edge))))
    normals = [s.at(*uv).normal for s, uv in places]
    found: list[tuple[float, Callable[[], Vec]]] = []
    for i in range(len(places)):
        for j in range(i + 1, len(places)):
            for k in range(j + 1, len(places)):
                size = abs(_dot(normals[i], _cross(normals[j], normals[k])))
                three = [places[i], places[j], places[k]]
                found.append((size, partial(_all_meet, three)))
    if not found or max(size for size, _ in found) < _MEETING:
        for edge in there:
            if edge.tolerance > LOOSE:
                continue
            t = end(edge)
            way = _unit(edge.at(t)[1])
            for (surface, uv), normal in zip(places, normals, strict=True):
                if not any(surface.face.IsSame(face) for face in edge.around):
                    found.append((abs(_dot(way, normal)), partial(_through, edge, t, surface, uv)))
    if not found or max(size for size, _ in found) < _MEETING:
        two = [n for n in range(len(places)) if fs.hypot(*_cross(normals[n], normals[0])) >= _CROSSING]
        if not two:
            raise NotFollowedError("a corner where nothing crosses")
        across = _unit(_cross(normals[0], normals[two[0]]))
        found = [(1.0, lambda: _where_all_meet([places[0], places[two[0]]], (old, across))[0])]
    point = max(found, key=lambda way: way[0])[1]()
    if fs.dist(point, old) > near:
        raise NotFollowedError("a corner far from where it was")
    return point


def _through(edge: _Edge, t: float, surface: _Surface, uv: tuple[float, float]) -> Vec:
    """Where an edge comes through a surface."""
    for _ in range(_STEPS):
        p, way = edge.at(t)
        there = surface.at(*uv)
        along = _dot(way, there.normal)
        if along == 0.0:
            break
        step = _dot(_minus(there.point, p), there.normal) / along
        du, dv = there.moved(_minus(_plus(p, way, step), there.point))
        if abs(step) * fs.hypot(*way) <= _NEAR and fs.dist(p, there.point) <= _NEAR:
            return p
        t, uv = t + step, (uv[0] + du, uv[1] + dv)
    raise NotFollowedError("an edge that comes through no face")


def _node(surfaces: Sequence[_Surface], guess: Sequence[tuple[float, float]], near: Vec, way: Vec,
          corner: bool = False) -> _Node:  # fmt: skip
    """The place on both faces across from a point, square to the way the edge goes there; at a corner, that point."""
    point, there = _where_all_meet(list(zip(surfaces, guess, strict=True)), (near, way))
    across = _cross(there[0].normal, there[1].normal)
    if fs.hypot(*across) < _CROSSING:
        raise NotFollowedError("two faces that only touch")
    along = _unit(across)
    if _dot(along, way) < 0.0:
        along = (-along[0], -along[1], -along[2])
    return _Node(near if corner else point, along, tuple((s.u, s.v) for s in there), tuple(s.moved(along) for s in there))


def _length(a: _Node, b: _Node) -> float:
    """How far it is from one place to the next along the edge, as an arc of a circle goes."""
    return fs.dist(a.point, b.point) * (1.0 + fs.sq(fs.dist(a.way, b.way)) / 24.0)


def _between(a: float, b: float, da: float, db: float, h: float, s: float) -> float:
    """A cubic, by its two ends and how fast it goes there, a share ``s`` of the way."""
    r = 1.0 - s
    return a * r * r * (1.0 + 2.0 * s) + b * s * s * (1.0 + 2.0 * r) + h * s * r * (da * r - db * s)


def _holds(a: _Node, b: _Node, surfaces: Sequence[_Surface]) -> bool:
    """Whether the cubic from one place to the next, and each on its face, are one within the fit."""
    h = _length(a, b)
    for s in (0.2, 0.5, 0.8):
        p = tuple(_between(a.point[i], b.point[i], a.way[i], b.way[i], h, s) for i in range(3))
        for n, surface in enumerate(surfaces):
            u, v = (_between(a.on[n][i], b.on[n][i], a.speed[n][i], b.speed[n][i], h, s) for i in range(2))
            if fs.dist(p, surface.point(u, v)) > FITTED:
                return False
    return True


def _spline(nodes: Sequence[_Node], lengths: Sequence[float], values: Callable[[_Node], Sequence[float]],
               speeds: Callable[[_Node], Sequence[float]]) -> tuple[list[tuple[float, ...]], Any, Any]:  # fmt: skip
    """The cubics as one B-spline: its poles, its knots and how often each counts."""
    poles = [tuple(values(nodes[0]))]
    for n, h in enumerate(lengths):
        a, b = nodes[n], nodes[n + 1]
        poles.append(tuple(x + h / 3.0 * d for x, d in zip(values(a), speeds(a), strict=True)))
        poles.append(tuple(x - h / 3.0 * d for x, d in zip(values(b), speeds(b), strict=True)))
    poles.append(tuple(values(nodes[-1])))
    knots, times = Array1_double(1, len(nodes)), Array1_int(1, len(nodes))
    along = 0.0
    for n in range(len(nodes)):
        knots.SetValue(n + 1, along)
        times.SetValue(n + 1, 4 if n in (0, len(nodes) - 1) else 2)
        along += lengths[n] if n < len(lengths) else 0.0
    return poles, knots, times


def _follow(edge: _Edge, start: Vec, end: Vec) -> tuple[Any, list[Any], float]:
    """An edge's curve and its curve on each of its faces, made again from corner to corner, and how long it is."""
    surfaces = [_Surface(face) for face in edge.around]

    def at(t: float, corner: Vec) -> _Node:
        return _node(surfaces, [_place_on(face, edge, t) for face in edge.around], corner, _unit(edge.at(t)[1]), corner=True)

    last = at(edge.last, end)
    done, far = [at(edge.first, start)], edge.length()
    step, gone = far / 32.0, 0.0
    while True:
        here = done[-1]
        nearly = gone > far / 2.0 and fs.dist(here.point, end) <= 1.5 * step
        try:
            ahead = last if nearly else _node(
                surfaces, [(u + step * du, v + step * dv) for (u, v), (du, dv) in zip(here.on, here.speed, strict=True)],
                _plus(here.point, here.way, step), here.way)  # fmt: skip
            held = _holds(here, ahead, surfaces)
        except NotFollowedError:
            held = False
        if not held:
            step /= 2.0
            if step <= 100.0 * _NEAR:
                raise NotFollowedError("an edge that can't be followed")
            continue
        done.append(ahead)
        if ahead is last:
            break
        gone += _length(here, ahead)
        step = min(1.5 * step, far / 16.0)
        if gone > 2.0 * far or len(done) >= _PLACES:
            raise NotFollowedError("an edge that comes to no end")
    lengths = [_length(a, b) for a, b in pairwise(done)]
    poles, knots, times = _spline(done, lengths, lambda n: n.point, lambda n: n.way)
    array = Array1_gp_Pnt(1, len(poles))
    for n, pole in enumerate(poles):
        array.SetValue(n + 1, gp_Pnt(*pole))
    curve = Geom_BSplineCurve(array, knots, times, 3)
    on = []
    for k in range(len(surfaces)):
        poles, knots, times = _spline(done, lengths, _nth("on", k), _nth("speed", k))
        flat = Array1_gp_Pnt2d(1, len(poles))
        for n, pole in enumerate(poles):
            flat.SetValue(n + 1, gp_Pnt2d(*pole))
        on.append(Geom2d_BSplineCurve(flat, knots, times, 3))
    return curve, on, math.fsum(lengths)


def followed(shape: Any) -> int:
    """The part's loosely held edges and corners made again, on the part itself; how many were. :class:`NotFollowedError`
    where one can't be, the part then left as far as it got: tried first on a copy."""
    builder = BRep_Builder()
    around: list[tuple[Any, list[Any]]] = [(edge, []) for edge in edges(shape)]
    for face in faces(shape):
        for edge in edges(face):
            next(faces_ for other, faces_ in around if other.IsSame(edge)).append(face)
    every = [_Edge(edge, there) for edge, there in around if not BRep_Tool.Degenerated_s(edge)]
    loose = [edge for edge in every if edge.tolerance > LOOSE]
    corners: list[Any] = [v for v in vertices(shape) if BRep_Tool.Tolerance_s(v) > LOOSE]
    for edge in loose:
        corners.extend(v for v in edge.ends() if not any(v.IsSame(c) for c in corners))

    def at(vertex: Any) -> list[_Edge]:
        return [edge for edge in every if any(vertex.IsSame(v) for v in edge.ends())]

    places = [_corner(vertex, at(vertex)) for vertex in corners]
    touched = loose + [e for e in every if e not in loose and any(v.IsSame(c) for v in e.ends() for c in corners)]

    def place(vertex: Any) -> Vec:
        return next((p for c, p in zip(corners, places, strict=True) if c.IsSame(vertex)), _xyz(BRep_Tool.Pnt_s(vertex)))

    made: list[tuple[_Edge, Any, list[Any], float, float]] = []
    for edge in touched:
        start, end = (place(v) for v in edge.ends())
        if edge.tolerance <= LOOSE:  # held closely: cut to its corners alone, where it comes to them
            first, last = edge.nearest(start, edge.first), edge.nearest(end, edge.last)
            if max(fs.dist(edge.at(first)[0], start), fs.dist(edge.at(last)[0], end)) <= 4.0 * FITTED and first < last:
                made.append((edge, None, [], first, last))
                continue
        if not edge.between_two:
            raise NotFollowedError("an edge of one face, held loosely")
        curve, on, size = _follow(edge, start, end)
        made.append((edge, curve, on, 0.0, size))
    for edge, curve, on, first, last in made:
        if curve is not None:
            builder.UpdateEdge(edge.edge, curve, FITTED)
            for face, flat in zip(edge.around, on, strict=True):
                builder.UpdateEdge(edge.edge, flat, face, FITTED)
        builder.Range(edge.edge, first, last)
        builder.SameRange(edge.edge, True)
        builder.SameParameter(edge.edge, True)
    for vertex, point in zip(corners, places, strict=True):
        # (Where a boolean said a corner is along a curve is of the curve that was: OpenCascade would widen it to that.)
        vertex.TShape().ChangePoints().Clear()
        builder.UpdateVertex(vertex, gp_Pnt(*point), FITTED)
    closely = ShapeFix_ShapeTolerance()
    for edge, *_ in made:
        closely.SetTolerance(edge.edge, _CONFUSION, TopAbs_EDGE)
    for vertex in corners:
        closely.SetTolerance(vertex, _CONFUSION, TopAbs_VERTEX)
    return len(made)



def mended(shape: Any, most: float) -> bool:
    """Whether the part's loosely held edges and corners could be made again (:func:`followed`), the part then valid,
    held no more loosely than ``most`` and the same but for what it was held by: done on the part itself, once a copy
    of it has shown so."""
    loosest = loosest_tolerance(shape)
    try:
        with boundary("following loosely held edges again"):
            before, trial = copy(shape), copy(shape)
            for part in (trial, shape):
                followed(part)
                BRepLib.UpdateTolerances_s(part, True)
                widened_to_curves(part)
                if (
                    loosest_tolerance(part) > min(most, loosest)
                    or not is_valid(part)
                    or (part is trial and abs(volume(trial) - volume(before)) > 2.0 * loosest * surface_area(before))
                ):
                    return False
    except (NotFollowedError, OperationError):
        return False
    finally:
        # The part is changed where it stands: what was remembered of it is of what it was (a fuzz's ball with holes
        # all round: 0.0018 cubic mm more, by the edges held loosely, and what was joined to it held too large).
        forget()
    return True

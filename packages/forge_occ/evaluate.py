"""Points and derivatives of an exact curve or surface at many parameters at once (docs/V2-stage4.md 13.2).

OpenCascade evaluates one parameter at a time, two to seven microseconds
each from Python: covering three long threads' faces, holding their mesh to
them and reading their boundaries asked it four million times, a third of
the judging. Here a curve or a surface is read once and evaluated in arrays:

- the analytic ones (a line, a circle, an ellipse, a parabola; a plane, a
  cylinder, a cone, a sphere, a torus) in closed form, OpenCascade's own
  parameterisations;
- a B-spline or a Bézier from its spans' own Bézier poles, worked out by de
  Boor's recurrence, on Bernstein's polynomials;
- a surface swept along a straight line, or turned about one, from its
  curve;
- any other, one by one from OpenCascade.

Every number is worked out by ``forge_numeric``'s functions and plain sums in
one order, the same on every machine. Each evaluator is of the adaptor it was
read from (``BRepAdaptor_Surface``, ``BRepAdaptor_Curve``,
``Geom2dAdaptor_Curve``), where that places it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.Geom2dConvert import Geom2dConvert
from OCP.GeomAbs import (
    GeomAbs_BezierCurve,
    GeomAbs_BezierSurface,
    GeomAbs_BSplineCurve,
    GeomAbs_BSplineSurface,
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Line,
    GeomAbs_Parabola,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_Torus,
)
from OCP.GeomConvert import GeomConvert
from OCP.gp import gp_Pnt, gp_Pnt2d, gp_Vec, gp_Vec2d

__all__ = ["ANALYTIC", "CurveAt", "SurfaceAt", "curve_at", "surface_at"]

Array = NDArray[np.float64]

#: The surfaces evaluated in closed form.
ANALYTIC = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
#: How many points of a B-spline surface are worked out together (each takes some twenty arrays as long).
_TOGETHER = 1 << 16


class CurveAt(Protocol):
    """A curve's points, and its derivatives with them, at many parameters."""

    def points(self, ts: Array) -> Array: ...

    def along(self, ts: Array) -> tuple[Array, Array]: ...


class SurfaceAt(Protocol):
    """A surface's points, and its two derivatives with them, at many parameters."""

    def points(self, u: Array, v: Array) -> Array: ...

    def with_derivatives(self, u: Array, v: Array) -> tuple[Array, Array, Array]: ...


def _of(p: Any) -> Array:
    """A point's, a vector's or a direction's coordinates, in the plane or in space."""
    return np.array([p.X(), p.Y(), p.Z()] if hasattr(p, "Z") else [p.X(), p.Y()])


# --- B-splines ---------------------------------------------------------------------------


def _basis(p: int, x: Array) -> list[Array]:
    """Bernstein's polynomials of degree ``p`` at each ``x``."""
    rest = 1.0 - x
    ups, downs = [np.ones_like(x)], [np.ones_like(x)]
    for _ in range(p):
        ups.append(ups[-1] * x)
        downs.append(downs[-1] * rest)
    return [math.comb(p, i) * (ups[i] * downs[p - i]) for i in range(p + 1)]


def _slopes(p: int, x: Array) -> list[Array]:
    """The same polynomials' derivatives."""
    if p == 0:
        return [np.zeros_like(x)]
    none = np.zeros_like(x)
    lower = [none, *_basis(p - 1, x), none]
    return [p * (lower[i] - lower[i + 1]) for i in range(p + 1)]


class _Spans:
    """One direction of a B-spline: its spans, and the Bézier poles of each from the B-spline's."""

    def __init__(self, degree: int, knots: Sequence[float], times: Sequence[int], period: float | None) -> None:
        self.degree = degree
        self.knots = np.repeat(np.asarray(knots, dtype=np.float64), np.asarray(times))
        count = len(self.knots) - degree - 1
        self.spans = np.array([i for i in range(degree, count) if self.knots[i] < self.knots[i + 1]])
        self.begin, self.end = self.knots[self.spans], self.knots[self.spans + 1]
        self.period = period

    def bezier(self, poles: Array) -> Array:
        """``poles`` (one a row, whatever each is) as each span's Bézier poles, (spans, degree + 1, ...)."""
        p, knots = self.degree, self.knots
        # Each span's j-th Bézier pole is the recurrence with the span's end put in j times, its start the others.
        span, which = np.repeat(self.spans, p + 1), np.tile(np.arange(p + 1), len(self.spans))
        d = poles[span[:, None] + np.arange(-p, 1)]
        tail = (1,) * (d.ndim - 2)
        for r in range(1, p + 1):
            low = span[:, None] - p + np.arange(r, p + 1)
            left, right = knots[low], knots[low + p - r + 1]
            put = np.where(r <= which, knots[span + 1], knots[span])[:, None]
            share = ((put - left) / np.where(right > left, right - left, 1.0)).reshape(*low.shape, *tail)
            d[:, r:] = (1.0 - share) * d[:, r - 1 : p] + share * d[:, r:]
        return np.asarray(d[:, p].reshape(len(self.spans), p + 1, *poles.shape[1:]))

    def place(self, ts: Array) -> tuple[NDArray[np.int64], Array, Array]:
        """Each parameter's span, where in it it is (0 at its start, 1 at its end), and how long the span is."""
        if self.period is not None:
            start = self.begin[0]
            past = (ts < start) | (ts > self.end[-1])
            ts = np.where(past, start + np.mod(ts - start, self.period), ts)
        k = np.clip(np.searchsorted(self.begin, ts, "right") - 1, 0, len(self.begin) - 1)
        long = self.end[k] - self.begin[k]
        return k, (ts - self.begin[k]) / long, long


class _Spline:
    """A B-spline curve's points and derivatives."""

    def __init__(self, spline: Any) -> None:
        period = None
        if spline.IsPeriodic():
            period = float(spline.Period())
            spline = spline.Copy()
            spline.SetNotPeriodic()
        n = spline.NbKnots()
        self.way = _Spans(int(spline.Degree()), [float(spline.Knot(i)) for i in range(1, n + 1)],
                          [int(spline.Multiplicity(i)) for i in range(1, n + 1)], period)  # fmt: skip
        count = range(1, int(spline.NbPoles()) + 1)
        weights = np.array([float(spline.Weight(i)) for i in count]) if spline.IsRational() else np.ones(len(count))
        poles = np.array([_of(spline.Pole(i)) for i in count])
        self.poles = self.way.bezier(np.concatenate([poles * weights[:, None], weights[:, None]], axis=1))

    def points(self, ts: Array) -> Array:
        k, x, _ = self.way.place(ts)
        p, x = self.way.degree, x[:, None]
        rest = 1.0 - x
        found, power, choose = self.poles[k, 0] * rest if p else self.poles[k, 0], np.ones_like(x), 1.0
        for i in range(1, p):
            power = power * x
            choose = choose * (p - i + 1) / i
            found = (found + (power * choose) * self.poles[k, i]) * rest
        if p:
            found = found + (power * x) * self.poles[k, p]
        return np.asarray(found[:, :-1] / found[:, -1:])

    def along(self, ts: Array) -> tuple[Array, Array]:
        k, x, long = self.way.place(ts)
        p = self.way.degree
        at = sum(b[:, None] * self.poles[k, i] for i, b in enumerate(_basis(p, x)))
        slope = sum(b[:, None] * self.poles[k, i] for i, b in enumerate(_slopes(p, x)))
        assert isinstance(at, np.ndarray) and isinstance(slope, np.ndarray)
        points = at[:, :-1] / at[:, -1:]
        return points, (slope[:, :-1] - points * slope[:, -1:]) / (at[:, -1:] * long[:, None])


class _SplineSurface:
    """A B-spline surface's points and derivatives."""

    def __init__(self, spline: Any) -> None:
        periods = [float(spline.UPeriod()) if spline.IsUPeriodic() else None,
                   float(spline.VPeriod()) if spline.IsVPeriodic() else None]  # fmt: skip
        if spline.IsUPeriodic() or spline.IsVPeriodic():
            spline = spline.Copy()
            if spline.IsUPeriodic():
                spline.SetUNotPeriodic()
            if spline.IsVPeriodic():
                spline.SetVNotPeriodic()
        nu, nv = spline.NbUKnots(), spline.NbVKnots()
        self.u = _Spans(int(spline.UDegree()), [float(spline.UKnot(i)) for i in range(1, nu + 1)],
                        [int(spline.UMultiplicity(i)) for i in range(1, nu + 1)], periods[0])  # fmt: skip
        self.v = _Spans(int(spline.VDegree()), [float(spline.VKnot(i)) for i in range(1, nv + 1)],
                        [int(spline.VMultiplicity(i)) for i in range(1, nv + 1)], periods[1])  # fmt: skip
        rows, columns = range(1, int(spline.NbUPoles()) + 1), range(1, int(spline.NbVPoles()) + 1)
        weighed = spline.IsURational() or spline.IsVRational()
        poles = np.array([[_of(spline.Pole(i, j)) for j in columns] for i in rows])
        weights = (np.array([[float(spline.Weight(i, j)) for j in columns] for i in rows]) if weighed
                   else np.ones(poles.shape[:2]))[:, :, None]  # fmt: skip
        by_u = self.u.bezier(np.concatenate([poles * weights, weights], axis=2))  # (spans, p + 1, poles along v, 4)
        both = self.v.bezier(np.moveaxis(by_u, 2, 0))  # (spans v, q + 1, spans u, p + 1, 4)
        self.poles = np.moveaxis(both, (2, 3), (0, 1))  # (spans u, p + 1, spans v, q + 1, 4)

    def points(self, u: Array, v: Array) -> Array:
        out = np.empty((len(u), 3))
        for k in range(0, len(u), _TOGETHER):
            out[k : k + _TOGETHER] = self._some(u[k : k + _TOGETHER], v[k : k + _TOGETHER], False)[0]
        return out

    def with_derivatives(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        out = np.empty((3, len(u), 3))
        for k in range(0, len(u), _TOGETHER):
            out[:, k : k + _TOGETHER] = self._some(u[k : k + _TOGETHER], v[k : k + _TOGETHER], True)
        return out[0], out[1], out[2]

    def _some(self, u: Array, v: Array, derivatives: bool) -> tuple[Array, ...]:
        """Along u first, then along v: a grid's points, many of one u, along u once for each u, the same sums."""
        j, y, long_v = self.v.place(v)
        p, q = self.u.degree, self.v.degree
        each, which = np.unique(u, return_inverse=True)
        shared = len(each) * self.poles.shape[2] <= len(u)
        i, x, long_u = self.u.place(each if shared else u)
        shape = (len(i), 1, 1, 1) if shared else (len(i), 1)

        def along_u(weights: list[Array], b: int) -> Array:
            """The v-direction's ``b``-th poles at each point."""
            total: Any = 0.0
            for a in range(p + 1):
                total = total + weights[a][:, None] * self.poles[i, a, j, b]
            return np.asarray(total)

        def rows(weights: list[Array]) -> Array:
            """All of them, of every span along v, at each u."""
            total: Any = 0.0
            for a in range(p + 1):
                total = total + weights[a].reshape(shape) * self.poles[i, a]
            return np.asarray(total)

        bu, bv = _basis(p, x), _basis(q, y)
        su, sv = (_slopes(p, x), _slopes(q, y)) if derivatives else ([], [])
        at, by_u, by_v = np.zeros((len(u), 4)), np.zeros((len(u), 4)), np.zeros((len(u), 4))
        level, rise = (rows(bu), rows(su) if derivatives else None) if shared else (None, None)
        for b in range(q + 1):
            row = level[which, j, b] if level is not None else along_u(bu, b)
            at += bv[b][:, None] * row
            if derivatives:
                by_v += sv[b][:, None] * row
                by_u += bv[b][:, None] * (rise[which, j, b] if rise is not None else along_u(su, b))
        if shared:
            long_u = long_u[which]
        points = at[:, :3] / at[:, 3:]
        if not derivatives:
            return (points,)
        return (points, (by_u[:, :3] - points * by_u[:, 3:]) / (at[:, 3:] * long_u[:, None]),
                (by_v[:, :3] - points * by_v[:, 3:]) / (at[:, 3:] * long_v[:, None]))  # fmt: skip


# --- curves ------------------------------------------------------------------------------


class _Conic:
    """A line's, a circle's, an ellipse's or a parabola's points and derivatives: ``o + a(t) x + b(t) y``."""

    def __init__(self, curve: Any, kind: Any) -> None:
        self.kind = kind
        if kind == GeomAbs_Line:
            line = curve.Line()
            self.o, self.x = _of(line.Location()), _of(line.Direction())
            self.y, self.a, self.b = np.zeros_like(self.x), 1.0, 0.0
            return
        conic = {GeomAbs_Circle: curve.Circle, GeomAbs_Ellipse: curve.Ellipse, GeomAbs_Parabola: curve.Parabola}[kind]()
        self.o = _of(conic.Location())
        # (A parabola in the plane has its frame, not its axes.)
        frame = conic if hasattr(conic, "XAxis") else conic.Axis()
        self.x, self.y = _of(frame.XAxis().Direction()), _of(frame.YAxis().Direction())
        if kind == GeomAbs_Parabola:
            self.a, self.b = 1.0 / (4.0 * float(conic.Focal())), 1.0
        elif kind == GeomAbs_Circle:
            self.a = self.b = float(conic.Radius())
        else:
            self.a, self.b = float(conic.MajorRadius()), float(conic.MinorRadius())

    def points(self, ts: Array) -> Array:
        return self.along(ts)[0]

    def along(self, ts: Array) -> tuple[Array, Array]:
        t = ts[:, None]
        if self.kind == GeomAbs_Line:
            return self.o + t * self.x, np.tile(self.x, (len(ts), 1))
        if self.kind == GeomAbs_Parabola:
            return self.o + (self.a * t * t) * self.x + t * self.y, (2.0 * self.a * t) * self.x + self.y
        cos, sin = fv.cos(ts)[:, None], fv.sin(ts)[:, None]
        return (self.o + (self.a * cos) * self.x + (self.b * sin) * self.y,
                (-self.a * sin) * self.x + (self.b * cos) * self.y)  # fmt: skip


class _OneByOne:
    """Any other curve's, from OpenCascade."""

    def __init__(self, curve: Any) -> None:
        self.curve = curve

    def points(self, ts: Array) -> Array:
        found = [self.curve.Value(t) for t in ts.tolist()]
        if found and not hasattr(found[0], "Z"):
            return np.array([(p.X(), p.Y()) for p in found])
        return np.array([(p.X(), p.Y(), p.Z()) for p in found]).reshape(-1, 3)

    def along(self, ts: Array) -> tuple[Array, Array]:
        flat = not hasattr(self.curve.Value(self.curve.FirstParameter()), "Z")
        p, way = (gp_Pnt2d(), gp_Vec2d()) if flat else (gp_Pnt(), gp_Vec())
        points, ways = np.empty((len(ts), 2 if flat else 3)), np.empty((len(ts), 2 if flat else 3))
        for k, t in enumerate(ts.tolist()):
            self.curve.D1(t, p, way)
            points[k], ways[k] = _of(p), _of(way)
        return points, ways


#: As few of a B-spline curve's points as this are asked of OpenCascade, one by one: reading it takes longer.
_FEW = 60


def curve_at(curve: Any, count: int | None = None) -> CurveAt:
    """A curve's (an adaptor's, in the plane or in space) points and derivatives at many parameters: ``count`` of them,
    where it is asked but once."""
    kind = curve.GetType()
    if count is not None and count <= _FEW and kind in (GeomAbs_BSplineCurve, GeomAbs_BezierCurve):
        return _OneByOne(curve)
    if kind in (GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Parabola):
        return _Conic(curve, kind)
    if kind == GeomAbs_BSplineCurve:
        return _Spline(curve.BSpline())
    if kind == GeomAbs_BezierCurve:
        flat = not hasattr(curve.Value(curve.FirstParameter()), "Z")
        return _Spline((Geom2dConvert if flat else GeomConvert).CurveToBSplineCurve_s(curve.Bezier()))
    return _OneByOne(curve)


# --- surfaces ----------------------------------------------------------------------------


class _Analytic:
    """A plane's, a cylinder's, a cone's, a sphere's or a torus's points and derivatives."""

    def __init__(self, surface: Any, kind: Any) -> None:
        self.kind = kind
        geometry = {GeomAbs_Plane: surface.Plane, GeomAbs_Cylinder: surface.Cylinder, GeomAbs_Cone: surface.Cone,
                    GeomAbs_Sphere: surface.Sphere, GeomAbs_Torus: surface.Torus}[kind]()  # fmt: skip
        frame = geometry.Position()
        self.o, self.x, self.y, self.z = (_of(p) for p in (frame.Location(), frame.XDirection(), frame.YDirection(),
                                                           frame.Direction()))  # fmt: skip
        self.r = self.small = self.cos = self.sin = 0.0
        if kind in (GeomAbs_Cylinder, GeomAbs_Sphere):
            self.r = float(geometry.Radius())
        elif kind == GeomAbs_Cone:
            self.r, angle = float(geometry.RefRadius()), float(geometry.SemiAngle())
            self.cos, self.sin = fs.cos(angle), fs.sin(angle)
        elif kind == GeomAbs_Torus:
            self.r, self.small = float(geometry.MajorRadius()), float(geometry.MinorRadius())

    def points(self, u: Array, v: Array) -> Array:
        return self.with_derivatives(u, v)[0]

    def with_derivatives(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        o, x, y, z, r = self.o, self.x, self.y, self.z, self.r
        if self.kind == GeomAbs_Plane:
            return o + u[:, None] * x + v[:, None] * y, np.tile(x, (len(u), 1)), np.tile(y, (len(u), 1))
        cu, su = fv.cos(u)[:, None], fv.sin(u)[:, None]
        radial, around = cu * x + su * y, -su * x + cu * y
        if self.kind == GeomAbs_Cylinder:
            return o + r * radial + v[:, None] * z, r * around, np.tile(z, (len(u), 1))
        if self.kind == GeomAbs_Cone:
            reach = (r + v * self.sin)[:, None]
            return (o + reach * radial + (v * self.cos)[:, None] * z, reach * around,
                    self.sin * radial + self.cos * z)  # fmt: skip
        cv, sv = fv.cos(v)[:, None], fv.sin(v)[:, None]
        if self.kind == GeomAbs_Sphere:
            return o + r * cv * radial + r * sv * z, r * cv * around, r * (-sv * radial + cv * z)
        reach = r + self.small * cv
        return o + reach * radial + self.small * sv * z, reach * around, self.small * (-sv * radial + cv * z)


class _Swept:
    """A curve's swept along a straight line."""

    def __init__(self, surface: Any) -> None:
        self.curve, self.way = curve_at(surface.BasisCurve()), _of(surface.Direction())

    def points(self, u: Array, v: Array) -> Array:
        return np.asarray(self.curve.points(u) + v[:, None] * self.way)

    def with_derivatives(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        points, along = self.curve.along(u)
        return points + v[:, None] * self.way, along, np.tile(self.way, (len(u), 1))


class _Turned:
    """A curve's turned about an axis."""

    def __init__(self, surface: Any) -> None:
        axis = surface.AxeOfRevolution()
        self.curve, self.o, self.z = curve_at(surface.BasisCurve()), _of(axis.Location()), _of(axis.Direction())

    def points(self, u: Array, v: Array) -> Array:
        return self._turn(self.curve.points(v) - self.o, u) + self.o

    def with_derivatives(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        points, along = self.curve.along(v)
        out = self._turn(points - self.o, u)
        return out + self.o, np.asarray(np.cross(self.z, out)), self._turn(along, u)

    def _turn(self, w: Array, u: Array) -> Array:
        cos, sin = fv.cos(u)[:, None], fv.sin(u)[:, None]
        along = (w[:, 0] * self.z[0] + w[:, 1] * self.z[1] + w[:, 2] * self.z[2])[:, None] * self.z
        return np.asarray(along + cos * (w - along) + sin * np.cross(self.z, w))


class _AskedOneByOne:
    """Any other surface's, from OpenCascade."""

    def __init__(self, surface: Any) -> None:
        self.surface = surface

    def points(self, u: Array, v: Array) -> Array:
        p, out = gp_Pnt(), np.empty((len(u), 3))
        for k, (a, b) in enumerate(zip(u.tolist(), v.tolist(), strict=True)):
            self.surface.D0(a, b, p)
            out[k] = _of(p)
        return out

    def with_derivatives(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        p, du, dv, out = gp_Pnt(), gp_Vec(), gp_Vec(), np.empty((3, len(u), 3))
        for k, (a, b) in enumerate(zip(u.tolist(), v.tolist(), strict=True)):
            self.surface.D1(a, b, p, du, dv)
            out[:, k] = _of(p), _of(du), _of(dv)
        return out[0], out[1], out[2]


def surface_at(surface: Any) -> SurfaceAt:
    """A surface's (a ``BRepAdaptor_Surface``'s) points and derivatives at many parameters."""
    kind = surface.GetType()
    if kind in ANALYTIC:
        return _Analytic(surface, kind)
    if kind == GeomAbs_BSplineSurface:
        return _SplineSurface(surface.BSpline())
    if kind == GeomAbs_BezierSurface:
        return _SplineSurface(GeomConvert.SurfaceToBSplineSurface_s(surface.Bezier()))
    if kind == GeomAbs_SurfaceOfExtrusion:
        return _Swept(surface)
    if kind == GeomAbs_SurfaceOfRevolution:
        return _Turned(surface)
    return _AskedOneByOne(surface)

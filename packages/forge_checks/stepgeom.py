"""The curves and surfaces a STEP file writes (ISO 10303-42), evaluated by Forge's own code.

Each is read off its instance's values by :mod:`~forge_checks.stepfile` and
answers for many parameters, or many points, at once:

- a curve its points and how it runs (:meth:`Curve.along`), the parameter of
  the place nearest each of some points on it (:meth:`Curve.params`), and
  into how many equal steps of its parameter a stretch of it is cut for its
  chords to keep within a distance of it (:meth:`Curve.steps`);
- a surface its points and how it runs along each of its two ways
  (:meth:`Surface.along`), and each point's foot on it (:meth:`Surface.params`).

The parameters are the standard's own: a circle's angle from its placement's
first axis, a cylinder's angle and height, a ball's longitude and latitude, a
B-spline's own. Points and lengths are in the file's units: the reader takes
only millimetres.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import pairwise

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from . import compiled
from .part21 import StepUnreadError

__all__ = ["Circle", "Cone", "Curve", "Cylinder", "Hyperbola", "Line", "Parabola", "Placement", "Plane", "Revolved",
           "Sphere", "Spline", "SplineSurface", "Surface", "Swept", "Torus"]  # fmt: skip

Array = NDArray[np.float64]

_TURN = 2.0 * math.pi
#: The steps to a curve's or a surface's nearest place that take it flat, which one by it needs no more of; and those of
#: Newton's method after them, at most.
_FLAT, _NEWTON = 5, 60
#: How little such a step moves a place on it that has settled (mm): under what a file's digits say of where it is.
_SETTLED = 1e-12
#: How far a curve would go at its speed at a place, all along it (mm), for it to stand still there.
_STILL = 1e-6
#: How near a B-spline's two ends are for it to close on itself (mm).
_SAME = 1e-7


def _unit(a: Array) -> Array:
    long = float(fv.norm(a))
    if not long > 0.0:
        raise ValueError("a direction has a length")
    return np.asarray(a / long)


@dataclass(frozen=True, eq=False)
class Placement:
    """An origin and three square unit axes: AXIS2_PLACEMENT_3D, its first axis its reference direction, made square to
    its ``z``."""

    o: Array
    x: Array
    y: Array
    z: Array

    @staticmethod
    def of(origin: Array, axis: Array | None, reference: Array | None) -> Placement:
        z = np.array([0.0, 0.0, 1.0]) if axis is None else _unit(axis)
        if reference is None:
            reference = np.array([1.0, 0.0, 0.0]) if abs(float(z[0])) < 1.0 - 1e-9 else np.array([0.0, 0.0, 1.0])
        x = _unit(reference - float(fv.matmul(reference, z)) * z)
        return Placement(np.asarray(origin, dtype=np.float64), x, np.asarray(np.cross(z, x), dtype=np.float64), z)

    def local(self, p: Array) -> tuple[Array, Array, Array]:
        """Each point's coordinates along the three axes."""
        d = p - self.o
        return fv.matmul(d, self.x), fv.matmul(d, self.y), fv.matmul(d, self.z)

    def ways(self, a: Array, b: Array, c: Array | float) -> Array:
        """The vectors of these coordinates along the axes."""
        return np.asarray(a[:, None] * self.x + b[:, None] * self.y + (c * self.z if isinstance(c, float) else c[:, None] * self.z))

    def points(self, a: Array, b: Array, c: Array | float) -> Array:
        return np.asarray(self.o + self.ways(a, b, c))


# ----------------------------------------------------------------------
# Curves
# ----------------------------------------------------------------------
class Curve:
    """A curve: ``period`` its parameter's, where it closes on itself."""

    kind = "other"
    period: float | None = None

    def along(self, t: Array) -> tuple[Array, Array]:
        """The points at these parameters, and the derivatives there."""
        raise NotImplementedError

    def walked(self, t: Array) -> tuple[Array, Array]:
        """The points at these parameters, and which way it goes on there: where it stands still, as a little way along
        it (a face's normal there was none, and the edge between it and another had the other's alone)."""
        return self.along(t)

    def points(self, t: Array) -> Array:
        return self.along(t)[0]

    def params(self, p: Array) -> Array:
        """The parameter of the place on it nearest each point (each near it)."""
        raise NotImplementedError

    def steps(self, a: float, b: float, off: float) -> int:
        """Into how many equal steps of its parameter it is cut between two, for each chord to keep within ``off`` of it."""
        raise NotImplementedError

    @property
    def span(self) -> tuple[float, float] | None:
        """Where its parameter runs from and to, where it ends."""
        return None


@dataclass(frozen=True, eq=False)
class Line(Curve):
    """LINE: a point and a vector."""

    p: Array
    d: Array
    kind = "line"

    def along(self, t: Array) -> tuple[Array, Array]:
        return np.asarray(self.p + t[:, None] * self.d), np.broadcast_to(self.d, (len(t), len(self.d)))

    def params(self, p: Array) -> Array:
        return np.asarray(fv.matmul(p - self.p, self.d) / float(fv.matmul(self.d, self.d)))

    def steps(self, a: float, b: float, off: float) -> int:
        return 1


@dataclass(frozen=True, eq=False)
class Circle(Curve):
    """CIRCLE and ELLIPSE: half axes ``a`` along its placement's first axis and ``b`` along its second."""

    at: Placement
    a: float
    b: float
    period = _TURN

    @property
    def kind(self) -> str:  # type: ignore[override]
        return "circle" if self.a == self.b else "other"

    def along(self, t: Array) -> tuple[Array, Array]:
        s, c = fv.sincos(t)
        return self.at.points(self.a * c, self.b * s, 0.0), self.at.ways(-self.a * s, self.b * c, 0.0)

    def params(self, p: Array) -> Array:
        x, y, _ = self.at.local(p)
        t = fv.arctan2(y / self.b, x / self.a)
        return np.asarray(t) if self.a == self.b else _nearer(self, p, t)

    def steps(self, a: float, b: float, off: float) -> int:
        big = max(self.a, self.b)
        return max(1, math.ceil(abs(b - a) / math.sqrt(8.0 * min(off, big) / big)))


@dataclass(frozen=True, eq=False)
class Hyperbola(Curve):
    """HYPERBOLA, the branch on its placement's first axis's side: ``a`` along that, ``b`` along the second."""

    at: Placement
    a: float
    b: float

    def along(self, t: Array) -> tuple[Array, Array]:
        up = fv.exp(t)
        c, s = (up + 1.0 / up) / 2.0, (up - 1.0 / up) / 2.0
        return self.at.points(self.a * c, self.b * s, 0.0), self.at.ways(self.a * s, self.b * c, 0.0)

    def params(self, p: Array) -> Array:
        _, y, _ = self.at.local(p)
        out = np.abs(y) / self.b
        t = np.copysign(fv.log(out + np.sqrt(1.0 + out * out)), y)
        return _nearer(self, p, t)

    def steps(self, a: float, b: float, off: float) -> int:
        # Its second derivative is its own way from its middle: longest at an end.
        ends = fv.norm(self.points(np.array([a, b])) - self.at.o, axis=1)
        return max(1, math.ceil(abs(b - a) * math.sqrt(float(ends.max()) / (8.0 * off))))


@dataclass(frozen=True, eq=False)
class Parabola(Curve):
    """PARABOLA: ``focal`` from its point to its focus, along its placement's first axis."""

    at: Placement
    focal: float

    def along(self, t: Array) -> tuple[Array, Array]:
        return (self.at.points(self.focal * t * t, 2.0 * self.focal * t, 0.0),
                self.at.ways(2.0 * self.focal * t, np.full(len(t), 2.0 * self.focal), 0.0))  # fmt: skip

    def params(self, p: Array) -> Array:
        _, y, _ = self.at.local(p)
        return _nearer(self, p, y / (2.0 * self.focal))

    def steps(self, a: float, b: float, off: float) -> int:
        return max(1, math.ceil(abs(b - a) * math.sqrt(2.0 * self.focal / (8.0 * off))))


def _nearer(curve: Curve, p: Array, t: Array) -> Array:
    """The parameters of the places on a curve nearest points, from those of places by them."""

    def along(x: Array) -> tuple[Array, tuple[Array, ...]]:
        q, d = curve.along(x[:, 0])
        return q, (d,)

    lo, hi = curve.span or (-math.inf, math.inf)
    return _foot(along, p, np.asarray(t, dtype=np.float64)[:, None], np.array([lo]), np.array([hi]))[:, 0]


def _foot(along: Callable[[Array], tuple[Array, tuple[Array, ...]]], p: Array, x: Array, lo: Array, hi: Array) -> Array:
    """The parameters (one, or two, a row) of the places nearest points, from those of places by them: ``along`` gives
    the places at some parameters and the derivatives along each, which run from ``lo`` to ``hi``.

    First the curve or the surface is taken flat at each step (Gauss's method), which finds the foot of a point by it at
    once. That one farther off needn't settle at all, or settles somewhere farther than it began (at an end of it):
    from where it began, Newton's method then, each step no longer than brings it nearer.

    Where a curve stands still (a Bézier curve's end, its last two poles one) no step leads anywhere: from a little way
    along it, then, and that place itself where none is nearer (a letter's side, its foot at its end 0.007 mm short:
    generated part 4090)."""
    began = np.array(x)
    x = np.array(x)
    if x.shape[1] == 1 and np.isfinite(hi[0] - lo[0]):
        still = fv.norm(along(x)[1][0], axis=1) * (hi[0] - lo[0]) < _STILL
        x[still] += np.where(x[still] - lo > hi - x[still], -1e-3, 1e-3) * (hi - lo)
    start = np.array(x)
    left = np.arange(len(p))
    for _ in range(_FLAT):
        if not len(left):
            break
        q, ways = along(x[left])
        step = _solved([[fv.dot(a, b) for b in ways] for a in ways], [fv.dot(p[left] - q, a) for a in ways])
        moved = np.clip(x[left] + step, lo, hi)
        still = _far(ways, moved - x[left]) > _SETTLED
        x[left] = moved
        left = left[still]
    gone = fv.norm(along(x)[0] - p, axis=1) > (1.0 + 1e-9) * fv.norm(along(start)[0] - p, axis=1) + 1e-12
    gone[left] = True
    left = np.flatnonzero(gone)
    x[left] = start[left]
    small = np.where(np.isfinite(hi - lo), hi - lo, 1.0) * 1e-6
    for _ in range(_NEWTON):
        if not len(left):
            break
        was = x[left]
        q, ways = along(was)
        off = p[left] - q
        flat = [[fv.dot(a, b) for b in ways] for a in ways]
        pull = [fv.dot(off, a) for a in ways]
        # How the ways turn along each parameter, by their difference a little way on (or back, at its end).
        bent = [[np.zeros(len(left)) for _ in ways] for _ in ways]
        for j in range(len(ways)):
            on = np.where(was[:, j] + small[j] <= hi[j], small[j], -small[j])
            there = was.copy()
            there[:, j] += on
            for i, (a, b) in enumerate(zip(ways, along(there)[1], strict=True)):
                bent[i][j] = fv.dot(off, b - a) / on
        # At an end it would go past, a parameter stays.
        stays = [((was[:, i] <= lo[i]) & (pull[i] < 0.0)) | ((was[:, i] >= hi[i]) & (pull[i] > 0.0)) for i in range(len(ways))]
        step = _solved(flat, pull, bent, stays)
        near = fv.dot(off, off)
        share = np.ones(len(left))
        moved = np.clip(was + step, lo, hi)
        for _ in range(40):
            gap = p[left] - along(moved)[0]
            worse = np.flatnonzero(fv.dot(gap, gap) > near)
            if not len(worse):
                break
            share[worse] *= 0.5
            moved[worse] = np.clip(was[worse] + share[worse, None] * step[worse], lo, hi)
        x[left] = moved
        left = left[_far(ways, moved - was) > _SETTLED]
    left = np.flatnonzero(np.any(began != start, axis=1))
    if len(left):
        far = [fv.norm(along(at[left])[0] - p[left], axis=1) for at in (began, x)]
        left = left[far[0] <= far[1]]
        x[left] = began[left]
    return x


def _far(ways: tuple[Array, ...], step: Array) -> Array:
    """How far a step of the parameters goes, at most."""
    return np.asarray(sum(fv.norm(a, axis=1) * np.abs(step[:, k]) for k, a in enumerate(ways)))


def _solved(flat: list[list[Array]], pull: list[Array], bent: list[list[Array]] | None = None,
            stays: list[NDArray[np.bool_]] | None = None) -> Array:  # fmt: skip
    """The step to where the pull is nought: of a surface taken flat, or, where it is nearest there, bent as it is;
    a parameter that ``stays`` left where it is."""
    if len(pull) == 1:
        a = np.maximum(flat[0][0], 1e-300)
        if bent is not None:
            real = a - bent[0][0]
            a = np.where(real > 1e-3 * a, real, a)
        return np.asarray(np.where(stays[0] if stays else False, 0.0, pull[0] / a))[:, None]
    (a, b), (_, c) = flat
    whole = np.maximum(a * c - b * b, 1e-300)
    if bent is not None:
        a_, b_, c_ = a - bent[0][0], b - (bent[0][1] + bent[1][0]) / 2.0, c - bent[1][1]
        least = (a_ > 0.0) & (a_ * c_ - b_ * b_ > 1e-3 * whole)
        a, b, c = np.where(least, a_, a), np.where(least, b_, b), np.where(least, c_, c)
        whole = np.maximum(a * c - b * b, 1e-300)
    e, f = pull
    u, v = (c * e - b * f) / whole, (a * f - b * e) / whole
    if stays is not None:
        first, second = stays
        u, v = (np.where(first, 0.0, np.where(second, e / np.maximum(a, 1e-300), u)),
                np.where(second, 0.0, np.where(first, f / np.maximum(c, 1e-300), v)))  # fmt: skip
    return np.stack([u, v], axis=1)


def _basis(knots: Array, degree: int, t: Array, count: int) -> tuple[NDArray[np.int64], Array]:
    """At each parameter, the first of the ``degree + 1`` basis functions that aren't nought there, and their values (de
    Boor's recurrence)."""
    span = np.clip(np.searchsorted(knots, t, side="right") - 1, degree, count - 1)
    values = np.zeros((len(t), degree + 1))
    values[:, 0] = 1.0
    for j in range(1, degree + 1):
        saved = np.zeros(len(t))
        for r in range(j):
            right, left = knots[span + r + 1] - t, t - knots[span + 1 - j + r]
            part = values[:, r] / (right + left)
            values[:, r] = saved + right * part
            saved = left * part
        values[:, j] = saved
    return np.asarray(span - degree, dtype=np.int64), values


def _spread(knots: tuple[float, ...], times: tuple[int, ...]) -> Array:
    """Knots written once each with how often, as they are."""
    return np.repeat(np.array(knots, dtype=np.float64), np.array(times, dtype=np.int64))


def _checked(knots: Array, degree: int, count: int) -> None:
    if degree < 1 or count < degree + 1 or len(knots) != count + degree + 1 or bool(np.any(np.diff(knots) < 0.0)):
        raise ValueError("a B-spline's knots, degree and poles don't go together")
    if not knots[degree] < knots[count]:
        raise ValueError("a B-spline has a length")


@dataclass(frozen=True, eq=False)
class Spline(Curve):
    """B_SPLINE_CURVE_WITH_KNOTS, and rational: poles (n, 2 or 3) with their weights."""

    degree: int
    knots: Array
    poles: Array
    weights: Array | None = None
    #: What of its parameter its feet are looked for in; None: all.
    among: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _checked(self.knots, self.degree, len(self.poles))
        if self.weights is not None and not bool(np.all(self.weights > 0.0)):
            raise ValueError("a B-spline's weights are more than nought")

    @property
    def span(self) -> tuple[float, float]:
        return float(self.knots[self.degree]), float(self.knots[len(self.poles)])

    def walked(self, t: Array) -> tuple[Array, Array]:
        q, d = self.along(t)
        lo, hi = self.span
        still = fv.norm(d, axis=1) * (hi - lo) < _STILL
        if still.any():
            on = np.clip(t[still], lo, hi)
            d = np.array(d)
            d[still] = self.along(on + np.where(on - lo > hi - on, -1e-3, 1e-3) * (hi - lo))[1]
        return q, d

    @cached_property
    def _net(self) -> Array:
        """Its poles, with their weights (each times its weight, then the weight itself) where it is rational."""
        if self.weights is None:
            return self.poles
        return np.concatenate([self.poles * self.weights[:, None], self.weights[:, None]], axis=1)

    @cached_property
    def _differences(self) -> Array:
        """The net of its derivative."""
        p, n = self.degree, len(self.poles)
        over = self.knots[p + 1 : p + n] - self.knots[1:n]
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(over > 0.0, p / over, 0.0)
        return np.asarray(np.diff(self._net, axis=0) * rate[:, None])

    def along(self, t: Array) -> tuple[Array, Array]:
        lo, hi = self.span
        t = np.clip(t, lo, hi)
        q, d = compiled.spline_curve(self.knots, self.degree, (self._net, self._differences), t) or (
            _summed(self.knots, self.degree, self._net, t), _summed(self.knots[1:-1], self.degree - 1, self._differences, t))
        if self.weights is None:
            return q, d
        w, dw = q[:, -1:], d[:, -1:]
        p = q[:, :-1] / w
        return p, (d[:, :-1] - p * dw) / w

    @cached_property
    def _samples(self) -> tuple[Array, Array]:
        t = _places(self.knots[self.degree : len(self.poles) + 1], self.among, 2 * self.degree + 3)
        return t, self.points(t)

    @cached_property
    def _closed(self) -> bool:
        ends = self.points(np.array(self.span))
        return float(fv.norm(ends[1] - ends[0])) < _SAME

    def params(self, p: Array) -> Array:
        t, q = self._samples
        found = _nearer(self, p, t[_nearest(p, q)])
        lo, hi = self.span
        if self.among is None and self._closed:
            # It closes on itself: of a foot at an end of it, one on past it is before its other end. (A mouth's rounded
            # rim, its last 0.004 mm an edge of its own: a fuzz's draft 200061.)
            ended = np.flatnonzero((found <= lo) | (found >= hi))
            if len(ended):
                other = _nearer(self, p[ended], np.where(found[ended] <= lo, hi, lo))
                gap = [fv.norm(self.points(x) - p[ended], axis=1) for x in (found[ended], other)]
                nearer = gap[1] < gap[0] - 1e-12
                found[ended[nearer]] = other[nearer]
        return found

    def steps(self, a: float, b: float, off: float) -> int:
        # A chord over a step h strays by its second derivative's greatest times h² / 8: read off the derivative's own
        # derivative's net (of a rational one, off its samples, with room).
        t, _ = self._samples
        t = t[(t >= min(a, b)) & (t <= max(a, b))]
        t = np.concatenate([[min(a, b)], t, [max(a, b)]])
        _, d = self.along(t)
        gaps = np.diff(t)
        real = gaps > 0.0
        bends = fv.norm(np.diff(d, axis=0), axis=1)[real] / gaps[real]
        most = 2.0 * float(bends.max(initial=0.0))
        return max(2, len(np.unique(self.knots)), math.ceil(abs(b - a) * math.sqrt(most / (8.0 * off))))


def _summed(knots: Array, degree: int, net: Array, t: Array) -> Array:
    first, values = _basis(knots, degree, t, len(net))
    found = values[:, 0, None] * net[first]
    for j in range(1, degree + 1):
        found = found + values[:, j, None] * net[first + j]
    return np.asarray(found)


def _places(knots: Array, among: tuple[float, float] | None, each: int) -> Array:
    """So many places between each two of a B-spline's knots, of what is ``among`` those asked for."""
    spans = np.unique(knots)
    if among is not None:
        lo, hi = max(among[0], float(spans[0])), min(among[1], float(spans[-1]))
        if lo < hi:
            spans = np.concatenate([[lo], spans[(spans > lo) & (spans < hi)], [hi]])
    return np.unique(np.concatenate([np.linspace(a, b, each) for a, b in pairwise(spans)]))


def _nearest(p: Array, q: Array) -> NDArray[np.int64]:
    """The row of ``q`` nearest each of ``p``."""
    found = np.empty(len(p), dtype=np.int64)
    each = max(1, 4_000_000 // max(len(q), 1))
    for k in range(0, len(p), each):
        gap = p[k : k + each, None, :] - q[None, :, :]
        found[k : k + each] = np.argmin(fv.dot(gap, gap), axis=1)
    return found


# ----------------------------------------------------------------------
# Surfaces
# ----------------------------------------------------------------------
class Surface:
    """A surface: ``around`` its first and second parameters' periods, where it closes on itself that way."""

    kind = "other"
    around: tuple[float | None, float | None] = (None, None)

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        """The points at these parameters, and the derivatives along each: their cross product is the surface's normal."""
        raise NotImplementedError

    def params(self, p: Array) -> tuple[Array, Array]:
        """The parameters of each point's foot (each near it)."""
        raise NotImplementedError

    def feet(self, p: Array) -> tuple[tuple[Array, Array], ...]:
        """The parameters of each point's feet, where it may have more than one: a face may hold any of them alone."""
        return (self.params(p),)

    def over(self, around: tuple[tuple[float, float], tuple[float, float]]) -> Surface:
        """It, asked only for feet a face going so far along its parameters may hold: a B-spline's are found from the
        nearest of its places looked at, and the nearest of all may be off the face."""
        return self

    def facts(self) -> tuple[float, ...]:
        """What makes it, as numbers."""
        return ()


def _nearest_of(surface: Surface, p: Array, feet: tuple[tuple[Array, Array], ...]) -> tuple[Array, Array]:
    """Of several feet of each point, the nearest."""
    u, v = feet[0]
    if len(feet) == 1:
        return u, v
    gap = fv.norm(surface.along(u, v)[0] - p, axis=1)
    for a, b in feet[1:]:
        far = fv.norm(surface.along(a, b)[0] - p, axis=1)
        nearer = far < gap
        u, v, gap = np.where(nearer, a, u), np.where(nearer, b, v), np.where(nearer, far, gap)
    return u, v


@dataclass(frozen=True, eq=False)
class _Placed(Surface):
    at: Placement

    def facts(self) -> tuple[float, ...]:
        return tuple(float(x) for x in (*self.at.o, *self.at.z))


@dataclass(frozen=True, eq=False)
class Plane(_Placed):
    kind = "plane"

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        shape = (len(u), 3)
        return self.at.points(u, v, 0.0), np.broadcast_to(self.at.x, shape), np.broadcast_to(self.at.y, shape)

    def params(self, p: Array) -> tuple[Array, Array]:
        x, y, _ = self.at.local(p)
        return x, y


@dataclass(frozen=True, eq=False)
class Cylinder(_Placed):
    r: float
    kind = "cylinder"
    around = (_TURN, None)

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        s, c = fv.sincos(u)
        return (self.at.points(self.r * c, self.r * s, v), self.at.ways(-self.r * s, self.r * c, 0.0),
                np.broadcast_to(self.at.z, (len(u), 3)))  # fmt: skip

    def params(self, p: Array) -> tuple[Array, Array]:
        x, y, z = self.at.local(p)
        return fv.arctan2(y, x), z

    def facts(self) -> tuple[float, ...]:
        return (*super().facts(), self.r)


@dataclass(frozen=True, eq=False)
class Cone(_Placed):
    """CONICAL_SURFACE: ``r`` across its axis at its placement, its side ``slope`` more for each mm along it (``half`` its
    half angle)."""

    r: float
    half: float
    kind = "cone"
    around = (_TURN, None)

    @cached_property
    def slope(self) -> float:
        return float(fv.tan(np.array([self.half]))[0])

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        s, c = fv.sincos(u)
        r = self.r + v * self.slope
        return (self.at.points(r * c, r * s, v), self.at.ways(-r * s, r * c, 0.0),
                self.at.ways(self.slope * c, self.slope * s, 1.0))  # fmt: skip

    def params(self, p: Array) -> tuple[Array, Array]:
        x, y, z = self.at.local(p)
        across = fv.hypot(x, y)
        # On the side of the half-plane through the axis: its foot along the slant.
        v = (z + (across - self.r) * self.slope) / (1.0 + self.slope * self.slope)
        return fv.arctan2(y, x), np.asarray(v)

    def facts(self) -> tuple[float, ...]:
        return (*super().facts(), self.r, self.half)


@dataclass(frozen=True, eq=False)
class Sphere(_Placed):
    r: float
    kind = "sphere"
    around = (_TURN, None)

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        (su, cu), (sv, cv) = fv.sincos(u), fv.sincos(v)
        r = self.r
        return (self.at.points(r * cv * cu, r * cv * su, r * sv), self.at.ways(-r * cv * su, r * cv * cu, 0.0),
                self.at.ways(-r * sv * cu, -r * sv * su, r * cv))  # fmt: skip

    def params(self, p: Array) -> tuple[Array, Array]:
        x, y, z = self.at.local(p)
        return fv.arctan2(y, x), fv.arctan2(z, fv.hypot(x, y))

    def facts(self) -> tuple[float, ...]:
        return (*(float(x) for x in self.at.o), self.r)


@dataclass(frozen=True, eq=False)
class Torus(_Placed):
    """TOROIDAL_SURFACE: ``big`` from its axis to its tube's middle, the tube ``r``. A tube wider than that crosses the
    axis, and is a skin outside (an apple's) and one inside it (a lemon's): a point has a foot on each."""

    big: float
    r: float
    kind = "torus"
    around = (_TURN, _TURN)

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        (su, cu), (sv, cv) = fv.sincos(u), fv.sincos(v)
        out = self.big + self.r * cv
        return (self.at.points(out * cu, out * su, self.r * sv), self.at.ways(-out * su, out * cu, 0.0),
                self.at.ways(-self.r * sv * cu, -self.r * sv * su, self.r * cv))  # fmt: skip

    def params(self, p: Array) -> tuple[Array, Array]:
        return _nearest_of(self, p, self.feet(p))

    def feet(self, p: Array) -> tuple[tuple[Array, Array], ...]:
        x, y, z = self.at.local(p)
        u, far = fv.arctan2(y, x), fv.hypot(x, y)
        outer = u, fv.arctan2(z, far - self.big)
        return (outer, (u + math.pi, fv.arctan2(z, -far - self.big))) if self.r > self.big else (outer,)

    def facts(self) -> tuple[float, ...]:
        return (*super().facts(), self.big, self.r)


@dataclass(frozen=True, eq=False)
class Swept(Surface):
    """SURFACE_OF_LINEAR_EXTRUSION: a curve carried along a vector, the curve's parameter first."""

    curve: Curve
    d: Array

    @property
    def around(self) -> tuple[float | None, float | None]:  # type: ignore[override]
        return self.curve.period, None

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        p, du = self.curve.walked(u)
        return np.asarray(p + v[:, None] * self.d), du, np.broadcast_to(self.d, (len(u), 3))

    @cached_property
    def _flat(self) -> Curve:
        """Its curve seen along the vector it is carried by: laid in the plane square to it."""
        w = _unit(self.d)

        def laid(p: Array) -> Array:
            return np.asarray(p - fv.matmul(p, w)[:, None] * w)

        c = self.curve
        if isinstance(c, Spline):
            return replace(c, poles=laid(c.poles))
        if isinstance(c, Line):
            return Line(laid(c.p[None, :])[0], laid(c.d[None, :])[0])
        if isinstance(c, Circle | Hyperbola | Parabola) and float(fv.norm(np.cross(c.at.z, w))) < 1e-9:
            return replace(c, at=Placement(laid(c.at.o[None, :])[0], c.at.x, c.at.y, c.at.z))
        raise StepUnreadError(f"a {type(c).__name__.lower()} carried along a vector isn't read")

    def over(self, around: tuple[tuple[float, float], tuple[float, float]]) -> Swept:
        return replace(self, curve=replace(self.curve, among=around[0])) if isinstance(self.curve, Spline) else self

    def params(self, p: Array) -> tuple[Array, Array]:
        w = _unit(self.d)
        u = self._flat.params(np.asarray(p - fv.matmul(p, w)[:, None] * w))
        v = fv.matmul(p - self.curve.points(u), self.d) / float(fv.matmul(self.d, self.d))
        return u, np.asarray(v)


@dataclass(frozen=True, eq=False)
class Revolved(Surface):
    """SURFACE_OF_REVOLUTION: a curve turned about an axis (from ``o`` along ``z``), the turn's angle first, then the
    curve's parameter. The curve is in a plane through the axis: another isn't read."""

    o: Array
    z: Array
    curve: Curve

    @property
    def around(self) -> tuple[float | None, float | None]:  # type: ignore[override]
        return _TURN, self.curve.period

    def __post_init__(self) -> None:
        _ = self._meridian

    def _split(self, d: Array) -> tuple[Array, Array]:
        """Vectors' parts along the axis, and square to it."""
        up = fv.matmul(d, self.z)
        return up, np.asarray(d - up[:, None] * self.z)

    @cached_property
    def _meridian(self) -> tuple[Array, bool]:
        """The way out from the axis its curve is in the plane of, and whether it goes past the axis too."""
        lo, hi = self.curve.span or ((0.0, self.curve.period) if self.curve.period else (0.0, 1.0))
        _, out = self._split(self.curve.points(np.linspace(lo, hi, 33)) - self.o)
        far = fv.norm(out, axis=1)
        k = int(np.argmax(far))
        if not far[k] > 0.0:
            raise ValueError("a surface of revolution's curve isn't its axis")
        way = np.asarray(out[k] / far[k])
        if float(fv.norm(np.cross(out, way), axis=1).max()) > 1e-7:
            raise StepUnreadError("a surface of revolution whose curve isn't in a plane with its axis isn't read")
        return way, bool(fv.matmul(out, way).min() < -1e-7)

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        p, d = self.curve.walked(v)
        s, c = (x[:, None] for x in fv.sincos(u))
        up, out = self._split(p - self.o)
        rise, spread = self._split(d)
        side, turned = np.cross(self.z, out), np.cross(self.z, spread)
        return (np.asarray(self.o + up[:, None] * self.z + c * out + s * side), np.asarray(c * side - s * out),
                np.asarray(rise[:, None] * self.z + c * spread + s * turned))  # fmt: skip

    def over(self, around: tuple[tuple[float, float], tuple[float, float]]) -> Revolved:
        return replace(self, curve=replace(self.curve, among=around[1])) if isinstance(self.curve, Spline) else self

    def params(self, p: Array) -> tuple[Array, Array]:
        return _nearest_of(self, p, self.feet(p))

    def feet(self, p: Array) -> tuple[tuple[Array, Array], ...]:
        way, past = self._meridian
        up, out = self._split(p - self.o)
        u = fv.arctan2(fv.matmul(out, np.asarray(np.cross(self.z, way))), fv.matmul(out, way))
        far = fv.norm(out, axis=1)

        def foot(turn: float, sign: float) -> tuple[Array, Array]:
            return u + turn, self.curve.params(np.asarray(self.o + up[:, None] * self.z + (sign * far)[:, None] * way))

        return (foot(0.0, 1.0), foot(math.pi, -1.0)) if past else (foot(0.0, 1.0),)


@dataclass(frozen=True, eq=False)
class SplineSurface(Surface):
    """B_SPLINE_SURFACE_WITH_KNOTS, and rational: poles (n, m, 3) with their weights."""

    degrees: tuple[int, int]
    knots: tuple[Array, Array]
    poles: Array
    weights: Array | None = None
    #: What of its two parameters its feet are looked for in; None: all.
    among: tuple[tuple[float, float], tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        for k in (0, 1):
            _checked(self.knots[k], self.degrees[k], self.poles.shape[k])
        if self.weights is not None and not bool(np.all(self.weights > 0.0)):
            raise ValueError("a B-spline's weights are more than nought")

    @property
    def spans(self) -> tuple[tuple[float, float], tuple[float, float]]:
        (a, b), (p, q) = self.knots, self.degrees
        return (float(a[p]), float(a[self.poles.shape[0]])), (float(b[q]), float(b[self.poles.shape[1]]))

    @cached_property
    def _nets(self) -> tuple[Array, Array, Array]:
        """The net of its poles (with their weights, as a curve's), of its derivative along the first way, and along the
        second."""
        net = self.poles if self.weights is None else np.concatenate(
            [self.poles * self.weights[:, :, None], self.weights[:, :, None]], axis=2)  # fmt: skip
        found = [net]
        for k in (0, 1):
            knots, p, n = self.knots[k], self.degrees[k], self.poles.shape[k]
            over = knots[p + 1 : p + n] - knots[1:n]
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.where(over > 0.0, p / over, 0.0)
            found.append(np.diff(net, axis=k) * (rate[:, None, None] if k == 0 else rate[None, :, None]))
        return found[0], found[1], found[2]

    def _summed(self, u: Array, v: Array) -> Sequence[Array]:
        """The nets of its poles and of its two derivatives, each summed with its basis at each place."""
        told = compiled.spline_surface(self.knots, self.degrees, self._nets, u, v)
        if told is not None:
            return told
        (a, b), (p, q), (n, m) = self.knots, self.degrees, self.poles.shape[:2]
        in_u, less_u = _basis(a, p, u, n), _basis(a[1:-1], p - 1, u, n - 1)
        in_v, less_v = _basis(b, q, v, m), _basis(b[1:-1], q - 1, v, m - 1)
        all_found = []
        for net, (i, along_u), (j, along_v) in zip(self._nets, (in_u, less_u, in_u), (in_v, in_v, less_v), strict=True):
            wide = net.shape[1]
            flat = net.reshape(-1, net.shape[2])
            found = np.zeros((len(u), net.shape[2]))
            for k in range(along_u.shape[1]):
                at = (i + k) * wide + j
                for m_ in range(along_v.shape[1]):
                    found += (along_u[:, k] * along_v[:, m_])[:, None] * flat[at + m_]
            all_found.append(found)
        return all_found

    def along(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        (u0, u1), (v0, v1) = self.spans
        u, v = np.clip(u, u0, u1), np.clip(v, v0, v1)
        p, du, dv = self._summed(u, v)
        if self.weights is None:
            return p, du, dv
        w = p[:, -1:]
        q = p[:, :-1] / w
        return q, (du[:, :-1] - q * du[:, -1:]) / w, (dv[:, :-1] - q * dv[:, -1:]) / w

    @cached_property
    def _samples(self) -> tuple[Array, Array, Array]:
        ways = []
        for k in (0, 1):
            knots, p, n = self.knots[k], self.degrees[k], self.poles.shape[k]
            ways.append(_places(knots[p : n + 1], self.among[k] if self.among else None, p + 3))
        u, v = (w.ravel() for w in np.meshgrid(*ways, indexing="ij"))
        return u, v, self.along(u, v)[0]

    def over(self, around: tuple[tuple[float, float], tuple[float, float]]) -> SplineSurface:
        return replace(self, among=around)

    def params(self, p: Array) -> tuple[Array, Array]:
        u, v, q = self._samples
        k = _nearest(p, q)
        return self.settled(p, u[k], v[k])

    def settled(self, p: Array, u: Array, v: Array) -> tuple[Array, Array]:
        """The parameters of each point's foot, from those of a place by it."""

        def along(x: Array) -> tuple[Array, tuple[Array, ...]]:
            q, du, dv = self.along(x[:, 0], x[:, 1])
            return q, (du, dv)

        ends = np.array(self.spans)
        found = _foot(along, p, np.stack([u, v], axis=1), ends[:, 0], ends[:, 1])
        for k in (0, 1):
            if not self.closed[k]:
                continue
            # At an end where it closes on itself, a foot may lie on past it: from the other end, then.
            ended = np.flatnonzero((found[:, k] <= ends[k, 0]) | (found[:, k] >= ends[k, 1]))
            if len(ended):
                start = found[ended].copy()
                start[:, k] = np.where(start[:, k] <= ends[k, 0], ends[k, 1], ends[k, 0])
                other = _foot(along, p[ended], start, ends[:, 0], ends[:, 1])
                gap = [fv.norm(along(x)[0] - p[ended], axis=1) for x in (found[ended], other)]
                nearer = gap[1] < gap[0] - 1e-12
                found[ended[nearer]] = other[nearer]
        return found[:, 0], found[:, 1]

    @cached_property
    def closed(self) -> tuple[bool, bool]:
        """Whether it closes on itself, along each of its two parameters."""
        (u0, u1), (v0, v1) = self.spans
        u, v = np.linspace(u0, u1, 9), np.linspace(v0, v1, 9)
        apart = (self.along(np.full(9, u0), v)[0] - self.along(np.full(9, u1), v)[0],
                 self.along(u, np.full(9, v0))[0] - self.along(u, np.full(9, v1))[0])  # fmt: skip
        return bool(fv.norm(apart[0], axis=1).max() < _SAME), bool(fv.norm(apart[1], axis=1).max() < _SAME)

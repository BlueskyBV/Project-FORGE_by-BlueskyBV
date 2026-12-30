"""An ellipse, and what a ball rolled round one leaves: the solids a leaning round item's joint is made of
(docs/V2-stage4b-0d1.md, 6).

A rod leaning on a flat face meets it in an ellipse, and the angle between
the two changes all round it. The centre of the ball that rounds the corner
there keeps its radius ``r`` from both: it runs where the rod grown by ``r``
meets the face's plane raised by ``r``, an ellipse again. So the round's
surface is that of a **pipe**, every point within ``r`` of that ellipse
(:class:`Pipe`), and what the ball leaves of the corner lies within the
upright wall over the curve it touches the face along (a prism of the same
ellipse: :class:`Oval`), under a plane through the curve it touches the rod
along.

Everything here is read from one closed question, the point of an ellipse
nearest a point of its plane (:func:`nearest_on_oval`), solved by Newton's
method on a function that is convex and falls all the way to its root, from
the side it can't step past: its steps shrink from the first, and it stops
where they do no more. Only sums, products, quotients and square roots: the
same numbers on every machine (ADR-0037).

>>> import numpy as np
>>> x, y = nearest_on_oval(np.array([10.0, 0.0, 1.0]), np.array([0.0, 7.0, 0.0]), 5.0, 3.0)
>>> x.tolist(), y.tolist()
([5.0, 0.0, 1.5625], [0.0, 3.0, 2.8497532787944992])
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .shapes import ON, Frame, Locals, Patch, Shape2D, Solid, _box_of, _quadratic

__all__ = ["Oval", "OvalPatch", "Pipe", "PipePatch", "nearest_on_oval"]

Array = NDArray[np.float64]
Vec = tuple[float, float, float]

#: More steps than Newton's method takes here: from a point whose nearest is found slowest (one on the ellipse's evolute, its
#: root far from where the search starts) each step still grows what is left by half.
_STEPS = 200


def nearest_on_oval(x: Array, y: Array, a: float, b: float) -> tuple[Array, Array]:
    """The point of the ellipse ``(x/a)² + (y/b)² = 1`` (``a >= b > 0``) nearest each point.

    By symmetry in the quarter ``x, y >= 0``. The nearest point ``(p, q)``
    has ``x = p (1 + t/a²)`` and ``y = q (1 + t/b²)`` for one ``t > -b²``
    (the way to the point is square to the ellipse), where
    ``g(t) = (a x/(t + a²))² + (b y/(t + b²))² = 1``; ``g`` falls, convex,
    from ``t = -b² + b y``, where it is at least 1 (``s = t + b²`` is what is
    looked for: a point a hair off the long axis has it that small). With ``y = 0`` and the
    point nearer the middle than the ellipse's own centre of curvature
    there, the nearest is off the long axis: ``p = a² x/(a² - b²)``.
    """
    if not (math.isfinite(a) and a >= b > 0):
        raise ValueError(f"an ellipse is as long as it is wide, or longer: {a}, {b}")
    sx, sy = np.where(np.signbit(x), -1.0, 1.0), np.where(np.signbit(y), -1.0, 1.0)
    u, v = np.abs(np.asarray(x, dtype=np.float64)), np.abs(np.asarray(y, dtype=np.float64))
    a2, b2 = a * a, b * b
    if a == b:
        away = fv.hypot(u, v)
        safe = away > 0
        far = np.where(safe, away, 1.0)
        return sx * np.where(safe, a * u / far, a), sy * np.where(safe, a * v / far, 0.0)
    p, q = np.zeros(u.shape), np.zeros(u.shape)
    # On the long axis: the end of it, or, nearer the middle, off it.
    level = v == 0.0
    inner = level & (u * a < a2 - b2)
    p[level & ~inner], q[level & ~inner] = a, 0.0
    p[inner] = a2 * u[inner] / (a2 - b2)
    q[inner] = b * np.sqrt(np.maximum(1.0 - fv.sq(p[inner] / a), 0.0))
    rows = np.flatnonzero(~level)
    ax, by = a * u[rows], b * v[rows]
    s = np.array(by)
    active = np.arange(len(rows))
    for _ in range(_STEPS):
        if not len(active):
            break
        now, one, two = s[active], ax[active], by[active]
        c = now + (a2 - b2)
        m, n = one / c, two / now
        value = m * m + n * n - 1.0
        slope = -2.0 * (m * m / c + n * n / now)
        after = now - value / slope
        moved = after > now  # it can only step on; where rounding stops it, it is there
        s[active] = np.where(moved, after, now)
        active = active[moved]
    p[rows] = np.minimum(a * ax / (s + (a2 - b2)), a)
    q[rows] = np.minimum(b * by / s, b)
    # On the ellipse to the last digits: the smaller coordinate's share (of a, of b) from the other's.
    share_p, share_q = p[rows] / a, q[rows] / b
    steep = share_p > share_q
    p[rows] = np.where(steep, a * np.sqrt(np.maximum(1.0 - share_q * share_q, 0.0)), p[rows])
    q[rows] = np.where(steep, q[rows], b * np.sqrt(np.maximum(1.0 - share_p * share_p, 0.0)))
    return sx * p, sy * q


def _outward(p: Array, q: Array, a: float, b: float) -> tuple[Array, Array]:
    """The unit normal out of an ellipse at points of it."""
    n, m = p / (a * a), q / (b * b)
    size = fv.hypot(n, m)
    return n / size, m / size


@dataclass(frozen=True)
class Oval(Shape2D):
    """An ellipse about the origin, ``a`` either way along the first axis and ``b`` along the second (``a >= b``)."""

    a: float
    b: float
    lo: tuple[float, float] = field(init=False)
    hi: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.a) and self.a >= self.b > 0):
            raise ValueError(f"an ellipse is as long as it is wide, or longer: {self.a}, {self.b}")
        object.__setattr__(self, "lo", (-self.a, -self.b))
        object.__setattr__(self, "hi", (self.a, self.b))

    def inside(self, a: Array, b: Array) -> NDArray[np.bool_]:
        return np.asarray(fv.sq(a / self.a) + fv.sq(b / self.b) <= 1.0)

    def pieces(self) -> list[tuple[str, tuple[float, ...]]]:
        return [("oval", (self.a, self.b))]

    def edge(self, a: Array, b: Array) -> tuple[Array, Array, Array, Array, Array]:
        p, q = nearest_on_oval(a, b, self.a, self.b)
        n, m = _outward(p, q, self.a, self.b)
        return fv.hypot(a - p, b - q), p, q, n, m

    def distance(self, a: Array, b: Array) -> Array:
        return self.edge(a, b)[0]

    def facet_normals(self, a: Array, b: Array, eps: float) -> Array:
        d, _, _, n, m = self.edge(a, b)
        found = np.stack([n, m], axis=1)[:, None, :]
        found[d > eps] = np.nan
        return np.asarray(found)

    def implicit(self, a: Array, b: Array) -> Array:
        """Its edge's own polynomial, of degree 2: below 0 inside it."""
        return np.asarray(fv.sq(a / self.a) + fv.sq(b / self.b) - 1.0)

    def side(self, solid: Solid, frame: Frame, t0: float, t1: float) -> Patch:
        return OvalPatch(solid, frame, self.a, self.b, t0, t1)

    def meets(self, a: Array, b: Array, da: Array, db: Array) -> Array:
        (x, y), (dx, dy) = (a / self.a, b / self.b), (da / self.a, db / self.b)
        return _quadratic(dx * dx + dy * dy, 2 * (x * dx + y * dy), x * x + y * y - 1.0)


@dataclass(frozen=True)
class Pipe(Solid):
    """Everything within ``r`` of the ellipse about the frame's origin in its (a, b) plane, ``a`` along the first axis
    and ``b`` along the second (``a >= b``), narrower than it anywhere bends (``r < b²/a``): its surface is smooth, and
    every point of it ``r`` from one of the ellipse's alone."""

    frame: Frame
    a: float
    b: float
    r: float
    lo: Vec = field(init=False)
    hi: Vec = field(init=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.a) and self.a >= self.b > 0 and 0 < self.r < self.b * self.b / self.a):
            raise ValueError(f"a pipe is narrower than its ellipse bends: {self.a}, {self.b}, {self.r}")
        lo, hi = _box_of(self.frame, (-self.a - self.r, -self.b - self.r), (self.a + self.r, self.b + self.r),
                         -self.r, self.r)  # fmt: skip
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    def _from_middle(self, points: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Each point's nearest on the ellipse, the way from there to it (in the frame) and how far it is."""
        x, y, z = self.frame.local(points)
        p, q = nearest_on_oval(x, y, self.a, self.b)
        dx, dy = x - p, y - q
        return p, q, dx, dy, z, fv.hypot(fv.hypot(dx, dy), z)

    def signed_distance(self, points: Array) -> Array:
        return np.asarray(self._from_middle(points)[5] - self.r)

    def nearest(self, points: Array) -> tuple[Array, Array]:
        p, q, dx, dy, z, away = self._from_middle(points)
        # At the ellipse itself, any way square to it: along the frame's third axis.
        safe = away > 0
        far = np.where(safe, away, 1.0)
        n, m, w = np.where(safe, dx / far, 0.0), np.where(safe, dy / far, 0.0), np.where(safe, z / far, 1.0)
        return self.frame.world(p + self.r * n, q + self.r * m, self.r * w), self.frame.turn(n, m, w)

    @property
    def bends(self) -> float:
        """The most its ellipse bends anywhere: one over its least radius of curvature, at the ends of its long axis."""
        return self.a / (self.b * self.b)

    @property
    def about(self) -> tuple[Vec, float]:
        """A ball about all of it: its middle and radius."""
        lo, hi = np.asarray(self.lo), np.asarray(self.hi)
        x, y, z = ((lo + hi) / 2).tolist()
        return (x, y, z), float(fv.norm(hi - lo)) / 2

    def _candidates(self, origins: Array, directions: Array) -> Array:
        """Every place each line may meet the surface, by halving: a stretch of a line farther from the surface at its
        middle than its half length holds none (the distance changes no faster than the way along a line). What is left
        at :data:`_FINE` is given by its middle, to be polished (:meth:`~.shapes.Solid.crossings`). Each line by itself:
        what the others are changes nothing."""
        middle, reach = self.about
        to = np.asarray(middle) - origins
        at = fv.dot(to, directions)
        off2 = fv.dot(to, to) - at * at
        rows = np.flatnonzero(off2 <= reach * reach)
        half = np.sqrt(reach * reach - np.maximum(off2[rows], 0.0))
        # In equal stretches first, about as long as it is wide.
        parts = max(4, math.ceil(reach / self.r))
        step = half / parts
        line = np.repeat(rows, parts)
        mid = (at[rows, None] - half[:, None] + (2 * np.arange(parts) + 1)[None, :] * step[:, None]).reshape(-1)
        wide = np.repeat(step, parts)
        lines, middles = [], []
        while len(line):
            gap = np.abs(self.signed_distance(origins[line] + mid[:, None] * directions[line]))
            near = gap <= wide * (1.0 + 1e-9) + 1e-12
            fine = near & (wide <= _FINE)
            lines.append(line[fine])
            middles.append(mid[fine])
            near &= ~fine
            wide = np.repeat(wide[near] / 2, 2)
            line = np.repeat(line[near], 2)
            mid = np.repeat(mid[near], 2) + np.tile([-1.0, 1.0], int(near.sum())) * wide
        line = np.concatenate([np.zeros(0, dtype=line.dtype), *lines])
        mid = np.concatenate([np.zeros(0), *middles])
        found = np.full((len(origins), 1), np.nan)
        if len(line):
            order = np.lexsort((mid, line))
            line, mid = line[order], mid[order]
            first = np.flatnonzero(np.concatenate([[True], line[1:] != line[:-1]]))
            count = np.diff(np.append(first, len(line)))
            place = np.arange(len(line)) - np.repeat(first, count)
            found = np.full((len(origins), int(count.max())), np.nan)
            found[line, place] = mid
        return found

    def circle_crossings(self, centre: Array, u: Array, v: Array, radius: float) -> Array:
        """:meth:`~.shapes.Solid.circle_crossings`, by halving, as a line's (:meth:`_candidates`)."""
        centre, u, v = (np.asarray(x, dtype=np.float64) for x in (centre, u, v))

        def at(angle: Array) -> Array:
            return np.asarray(centre + radius * (fv.cos(angle)[:, None] * u + fv.sin(angle)[:, None] * v))

        parts = max(8, math.ceil(2 * math.pi * radius / self.r))
        wide = math.pi / parts
        mid: Array = (2 * np.arange(parts, dtype=np.float64) + 1.0) * wide
        while len(mid):
            mid = mid[np.abs(self.signed_distance(at(mid))) <= radius * wide * (1.0 + 1e-9) + 1e-12]
            if radius * wide <= _FINE:
                break
            wide /= 2
            mid = np.repeat(mid, 2) + np.tile([-wide, wide], len(mid))
        for _ in range(3):  # onto it, by its slope there
            points = at(mid)
            _, normal = self.nearest(points)
            way = -fv.sin(mid)[:, None] * u + fv.cos(mid)[:, None] * v
            rate = fv.dot(normal, way) * radius
            steep = np.abs(rate) > 1e-3 * radius
            step = np.where(steep, self.signed_distance(points) / np.where(steep, rate, 1.0), 0.0)
            mid = mid - np.clip(step, -4 * _FINE / radius, 4 * _FINE / radius)
        found = np.sort(np.mod(mid[np.abs(self.signed_distance(at(mid))) <= 1e-6], 2 * math.pi))
        # Several stretches' ends, one place.
        return found[np.concatenate([[True], np.diff(found) > 1e-12])] if len(found) else found

    def _implicit(self, points: Array) -> tuple[Array, tuple[int, ...]]:
        raise NotImplementedError("a pipe round an ellipse is asked by halving, not by its polynomial (of degree 8)")

    def locals(self, points: Array, eps: float = ON) -> Locals:
        return self._smooth(points, eps)

    def apart(self, centres: Array, normals: Array, reach: Array, bend: Array) -> NDArray[np.bool_]:
        """Whether its surface surely misses each cell (:func:`~.oracle._apart`): a point of a cell is within ``reach``
        of its middle, and within ``bend`` of the flat cell through it, square to its normal.

        Its distance ``d`` from the ellipse curves down, along the ellipse
        alone and there no more than ``k/(1 - d k)``, with ``k`` the most the
        ellipse bends (as far from it as its centre of curvature, the
        distance has a crease). So outside, a step ``δ`` from the middle
        leaves at least ``d`` less its slope along the cell times ``|δ|``,
        less that much times ``|δ|²/2``: a flat face the pipe is tangent to is
        missed beside where they touch, which its distance alone doesn't
        tell. Inside, ``d`` rises no faster than the way."""
        gap = self.signed_distance(centres)
        _, slope = self.nearest(centres)
        along = slope - fv.dot(slope, normals)[:, None] * normals
        room = 1.0 / self.bends - (np.maximum(gap, 0.0) + self.r + reach)
        curve = np.where(room > 0.0, 1.0 / np.where(room > 0.0, room, 1.0), np.inf)
        least = gap - fv.norm(along, axis=1) * reach - bend - curve * reach * reach / 2.0
        return np.asarray((gap > ON) & (least > ON) | (gap + reach < -ON))

    def own_patches(self) -> list[Patch] | None:
        return [PipePatch(self)]


#: How short a stretch of a line is halved to before its middle is polished onto a pipe (mm): within what
#: :meth:`~.shapes.Solid.crossings` polishes.
_FINE = 5e-5


def _speed(a: float, b: float, r: float) -> float:
    """The most a point of a pipe moves for each radian of its ellipse's parameter: where the ellipse's own point moves
    ``s`` (from ``b``, at the ends of its long axis, to ``a``), its normal turns by ``ab/s²``, and ``s + r ab/s²`` is
    convex in ``s``: at its most at one end or the other."""
    return max(b + r * a / b, a + r * b / a)


@dataclass(frozen=True)
class OvalPatch(Patch):
    """The side of an ellipse's prism, from ``t0`` to ``t1`` along ``w``: ``u`` round it (its parameter, at the most it
    moves for each radian of it), ``v`` along it."""

    owner: Solid
    frame: Frame
    a: float
    b: float
    t0: float
    t1: float
    size: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", (2 * math.pi * self.a, self.t1 - self.t0))

    def at(self, u: Array, v: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
        turn = u / self.a
        p, q = self.a * fv.cos(turn), self.b * fv.sin(turn)
        n, m = _outward(p, q, self.a, self.b)
        return self.frame.world(p, q, self.t0 + v), self.frame.turn(n, m, np.zeros_like(n)), np.ones(len(u), dtype=bool)

    def foot(self, x: Array) -> Array:
        a, b, c = self.frame.local(np.asarray(x, dtype=np.float64)[None, :])
        p, q = nearest_on_oval(a, b, self.a, self.b)
        return np.asarray(self.frame.world(p, q, np.clip(c, self.t0, self.t1))[0])

    def bend(self, size_u: Array, size_v: Array) -> Array:
        """How far a cell strays from flat (:func:`~.oracle._bend`): an ellipse's arc, swept along its axis. In ``u`` its
        point's second derivative is at most ``1/a``."""
        sag = np.asarray(size_u * size_u / (8 * self.a))
        return np.stack([sag, sag], axis=1)


@dataclass(frozen=True)
class PipePatch(Patch):
    """A pipe's surface: ``u`` round its ellipse (its parameter, at the most a point of the surface moves for each radian
    of it), ``v`` round its tube, from the frame's third axis outward."""

    owner: Pipe
    size: tuple[float, float] = field(init=False)
    speed: float = field(init=False)
    #: How fast it curves along its ellipse, and across the two (:meth:`bend`).
    bow: tuple[float, float] = field(init=False)

    def __post_init__(self) -> None:
        pipe = self.owner
        once, twice = _turning(pipe.a, pipe.b)
        object.__setattr__(self, "speed", _speed(pipe.a, pipe.b, pipe.r))
        object.__setattr__(self, "size", (2 * math.pi * self.speed, 2 * math.pi * pipe.r))
        object.__setattr__(self, "bow", ((pipe.a + pipe.r * twice) / (self.speed * self.speed), once / self.speed))

    def at(self, u: Array, v: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
        pipe = self.owner
        turn, round_it = u / self.speed, v / pipe.r
        p, q = pipe.a * fv.cos(turn), pipe.b * fv.sin(turn)
        n, m = _outward(p, q, pipe.a, pipe.b)
        out, up = fv.sin(round_it), fv.cos(round_it)
        n, m = out * n, out * m
        return (pipe.frame.world(p + pipe.r * n, q + pipe.r * m, pipe.r * up), pipe.frame.turn(n, m, up),
                np.ones(len(u), dtype=bool))  # fmt: skip

    def foot(self, x: Array) -> Array:
        return np.asarray(self.owner.nearest(np.asarray(x, dtype=np.float64)[None, :])[0][0])

    def bend(self, size_u: Array, size_v: Array) -> Array:
        """How far a cell strays from flat (:func:`~.oracle._bend`): its second derivatives, by the radian of the ellipse's
        parameter, are at most ``a (1 + r x)`` with ``x`` what its normal's are (:func:`_turning`), and across the two
        ``speed - a``; by the tube's own length ``1/r``."""
        along, across = self.bow
        bow = np.asarray(size_u * size_u * along / 8 + size_u * size_v * across / 4 + size_v * size_v / (8 * self.owner.r))
        return np.stack([bow, bow], axis=1)


def _turning(a: float, b: float) -> tuple[float, float]:
    """The most an ellipse's normal's first and second derivatives by its parameter are: it turns by the angle ``φ`` with
    ``tan φ = (a/b) tan t``, so ``φ' = ab / (a² sin² t + b² cos² t)``, at most ``a/b``, and ``φ''``, ``φ'`` times
    ``(a² - b²) sin 2t`` over the same, at most ``a/b (a² - b²)/b²``; the normal's second derivative is
    ``φ'' `` one way and ``φ'²`` the other."""
    k = a / b
    first = k
    second = k * (k * k - 1.0)
    return first, second + first * first

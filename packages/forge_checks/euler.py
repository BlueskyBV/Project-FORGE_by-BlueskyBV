"""How many through-holes the spec's own shape has, counted without building it (docs/V2-stage4b-0d1.md, 15; ADR-0035).

Of a body ``S``, its Euler number ``χ(S)`` is how many pieces it is in, less
its through-holes (counting each way round a pillar in a sealed hollow, too),
plus its sealed hollows. Counted with what is cut open left open (``χ`` with
compact supports), it adds up: over a room cut into open cells, their faces,
edges and corners, ``χ(S)`` is the sum of each cell's share. And a cell's share
is told where the surface passes through it **one way**:

    where, in an open box, every place of the part's surface faces some way
    ``v`` (its normal out of the material along ``v``, however little), a line
    along ``v`` passes from material into air there once, or not at all. So the
    material in the box is lines, each open at one end and closed at the other,
    which count nothing, and those that run right through it, which count -1
    each: its share is less that of the material on the faces, the edges and
    the corner the box is left by along ``v``. Those are open cells of fewer
    dimensions, told the same way.

A cell wholly in the material counts 1, -1, 1, -1 by its dimensions (0 to 3); in
the air, nothing. Any other is cut in two, and the face between: down to where
each is told. The part's own box is cut so until nothing is left.

**Which way the surface faces in a cell** is known of all of it, not of points
of it. The part is made by adding and taking away the oracle's exact solids,
each of those the common part of a few **sides**: planes, round, slanting, ball
and ring surfaces, a letter's outline. How far the cell's middle is from each
side says which may pass through it, and how each side's normal turns over so
small a distance is bounded. What is the part, of all the ways of being in and
out of those sides, is tried whole: a side the part doesn't depend on there (a
boss's foot, on the face it stands on) isn't its surface; one it does, faces
the way that leaves the part. Two sides on one surface are one side.

It settles nothing by points tried, so no passage is too small for it. Where it
can't tell (a point where walls meet that face every way, two surfaces
touching along a line), it says so, and the through-holes aren't counted.

The count is compiled (``native/forge_numeric_native/src/euler.rs``), a cell at a time and some eighty times as fast;
this says what it does, computes it where no library is, and is held to it (``tests/test_v2_checks_euler.py``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from . import compiled
from .csg import Inter, Minus, Node, Union
from .letters import Letters2D, _left_of, _to_quads
from .ovals import Oval, Pipe
from .shapes import (
    Ball,
    Complement,
    Disc,
    Frame,
    Frustum,
    Halfspace,
    Polygon,
    Prism,
    Revolved,
    Round,
    RoundRect,
    Solid,
    Torus,
)

__all__ = ["NotToldError", "TouchingError", "counted", "euler"]

Array = NDArray[np.float64]
Index = NDArray[np.int64]

#: A side this near a cell's end (mm) may pass through it: far above rounding.
_ROOM = 1e-9
#: Two sides whose places differ by less than this (mm), and whose ways by less than this, are one.
_ONE = 1e-8
#: The smallest cell cut in two (mm, half its longest side), and the most cells looked at.
_SMALLEST, _MOST = 1e-7, 1_500_000
#: How many cells are looked at at once (what is worked out for each takes room).
_AT_ONCE = 40_000
#: Past how many cells, or how small (of the size they are looked at alone from), the smallest are asked whether two
#: surfaces touch in them, which no cutting tells apart.
_MANY, _FINE = 60_000, 0.02
#: The most sides through one cell whose ways of being in and out of are all tried.
_SIDES = 10
#: The most sides, not all flat, that a corner is told of.
_CORNERED = 6
#: The least volume three sides' ways make at a corner for it to be told by them.
_APART = 0.005
#: How little of a way along ``v`` a normal must have, and in how many steps such a ``v`` is looked for.
_LEAST, _STEPS = 1e-6, 12
#: Where in a cell two sides are held to each other (of its half lengths from its middle).
_TRIED = np.array([(0.0, 0.0, 0.0), (0.9, 0.3, -0.7), (-0.8, 0.6, 0.2), (0.4, -0.9, 0.5), (-0.3, -0.5, -0.8), (0.7, 0.8, 0.9),
                   (-0.9, -0.2, 0.6), (0.1, 0.7, -0.4), (0.5, -0.6, -0.1)])  # fmt: skip
#: How much wider than the part the first cell is, each way (of its size): two tries.
_ROUND = ((0.0371, 0.0413, 0.0337), (0.0293, 0.0231, 0.0457))
#: Where cells are cut: not in halves, so that no cut lies in a part's own plane of symmetry.
_CUT = 0.4871
#: The share of the part's size under which a cell is looked at for what holds in it alone.
_NEAR = 0.0015
#: And how much larger a one is looked at for which of its sides run beside another.
_WIDE = 8.0
#: The most ways the sides face in a cell for a way along them all to be looked for whole.
_MOST_WAYS = 24
#: A turn that isn't bounded: a normal any way at all.
_ANY = 2.0
#: The sine of half the widest fan of ways round an axis held by three; and eight ways that hold every way round one.
_FAN = 0.98
_ROUND_IT = [(math.sqrt(4.0 - 2.0 * math.sqrt(2.0)) * x, math.sqrt(4.0 - 2.0 * math.sqrt(2.0)) * y) for x, y in (
    (1.0, 0.0), (math.sqrt(0.5), math.sqrt(0.5)), (0.0, 1.0), (-math.sqrt(0.5), math.sqrt(0.5)),
    (-1.0, 0.0), (-math.sqrt(0.5), -math.sqrt(0.5)), (0.0, -1.0), (math.sqrt(0.5), -math.sqrt(0.5)))]  # fmt: skip


class NotToldError(Exception):
    """The through-holes aren't told, and why."""


class TouchingError(NotToldError):
    """Two of the part's surfaces touch: wherever the cells are cut from, it isn't told."""


# ----------------------------------------------------------------------
# Sides
# ----------------------------------------------------------------------
#: The ways a side may face in a cell: which cell, a way (not unit), and how far from it any of them is.
Ways = tuple[Index, Array, Array]


class _Side:
    """One surface with an inside: ``gap`` a distance from it (exact in sign, no faster than the way), less than nought
    inside; ``ways`` every way it may face within ``half`` a cell (each way) of its middle."""

    def key(self) -> tuple[float, ...] | None:
        """What makes it the same surface as another; None: none is."""
        return None

    def gap(self, points: Array) -> Array:
        raise NotImplementedError

    def reach(self, half: Array) -> Array:
        """How much the gap can change, at most, from a cell's middle to anywhere in it."""
        return np.asarray(fv.norm(half, axis=1))

    def ways(self, points: Array, half: Array) -> Ways:
        raise NotImplementedError

    def turns(self) -> Array:
        """How much, at most, cutting a cell along each axis helps tell which way it faces."""
        return np.ones(3)

    def write(self, w: compiled.Writer) -> None:
        """As the compiled count reads it (``native/forge_numeric_native/src/euler.rs``)."""
        raise NotImplementedError


def _across(half: Array, way: Array) -> Array:
    """How far a cell reaches from its middle square to a unit way: its corner that lies the least along it."""
    a, b, c = half[:, 0] * way[0], half[:, 1] * way[1], half[:, 2] * way[2]
    least = np.minimum.reduce([np.abs(a + b + c), np.abs(a + b - c), np.abs(a - b + c), np.abs(b + c - a)])
    return np.asarray(np.sqrt(np.maximum(fv.dot(half, half) - least * least, 0.0)))


def _chord(sine: Array) -> Array:
    """How far apart two unit ways are, at most, whose angle's sine is this (or any two, where it isn't below 1)."""
    ok = sine < 1.0
    s = np.where(ok, sine, 0.0)
    return np.where(ok, np.sqrt(2.0 * (1.0 - np.sqrt(1.0 - s * s))) + 1e-12, _ANY)


@dataclass(frozen=True)
class _Flat(_Side):
    n: Array
    d: float

    def key(self) -> tuple[float, ...]:
        return (0.0, *self.n.tolist(), self.d)

    def gap(self, points: Array) -> Array:
        return np.asarray(fv.matmul(points, self.n) - self.d)

    def reach(self, half: Array) -> Array:
        return np.asarray(fv.matmul(half, np.abs(self.n)))

    def ways(self, points: Array, half: Array) -> Ways:
        return np.arange(len(points)), np.broadcast_to(self.n, points.shape), np.zeros(len(points))

    def turns(self) -> Array:
        return np.abs(self.n)

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(0)
        w.put(*self.n, self.d)


@dataclass(frozen=True)
class _Turned(_Side):
    """What a line ``nr r + nz z = c`` sweeps round a frame's third axis: a round side (``nz`` 0), or a cone's."""

    frame: Frame
    nr: float
    nz: float
    c: float

    def key(self) -> tuple[float, ...]:
        w, o = np.asarray(self.frame.w), np.asarray(self.frame.origin)
        k = int(np.argmax(np.abs(w)))
        sign = 1.0 if w[k] > 0.0 else -1.0
        # The axis's own place nearest the origin, and the line's as from there.
        along = float(fv.matmul(o, w))
        foot = o - along * w
        return (1.0, *(sign * w).tolist(), *foot.tolist(), self.nr, sign * self.nz, self.c + self.nz * along)

    def _polar(self, points: Array) -> tuple[Array, Array, Array]:
        a, b, z = self.frame.local(points)
        rho = fv.hypot(a, b)
        far = np.where(rho > 0.0, rho, 1.0)
        return rho, z, np.stack([np.where(rho > 0.0, a / far, 1.0), np.where(rho > 0.0, b / far, 0.0)], axis=1)

    def gap(self, points: Array) -> Array:
        rho, z, _ = self._polar(points)
        return np.asarray(self.nr * rho + self.nz * z - self.c)

    def reach(self, half: Array) -> Array:
        w = np.abs(np.asarray(self.frame.w))
        return np.asarray(self.nr * _across(half, w) + abs(self.nz) * fv.matmul(half, w))

    def ways(self, points: Array, half: Array) -> Ways:
        rho, _, out = self._polar(points)
        sine = _across(half, np.asarray(self.frame.w)) / np.where(rho > 0.0, rho, 1e-300)
        some, every = np.flatnonzero(sine < _FAN), np.flatnonzero(~(sine < _FAN))
        # A fan of ways round the axis is held between its two ends' and the one where the two's tangents meet.
        s, x, y = sine[some], out[some, 0], out[some, 1]
        c = np.sqrt(1.0 - s * s)
        a = [x * c - y * s, x * c + y * s, x / c]
        b = [y * c + x * s, y * c - x * s, y / c]
        rows = [some, some, some]
        for u, v in _ROUND_IT:  # every way round it
            a.append(np.full(len(every), u))
            b.append(np.full(len(every), v))
            rows.append(every)
        row = np.concatenate(rows)
        up = np.full(len(row), self.nz)
        return row, self.frame.turn(self.nr * np.concatenate(a), self.nr * np.concatenate(b), up), np.zeros(len(row))

    def turns(self) -> Array:
        w = np.asarray(self.frame.w)
        return np.asarray(np.sqrt(np.maximum(1.0 - w * w, 0.0)) + abs(self.nz) * np.abs(w))

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(1)
        w.frame(self.frame)
        w.put(self.nr, self.nz, self.c)


@dataclass(frozen=True)
class _Sphere(_Side):
    solid: Ball

    def key(self) -> tuple[float, ...]:
        return (2.0, *self.solid.centre, self.solid.r)

    def gap(self, points: Array) -> Array:
        return self.solid.signed_distance(points)

    def ways(self, points: Array, half: Array) -> Ways:
        d = points - np.asarray(self.solid.centre)
        far = fv.norm(d, axis=1)
        safe = np.where(far > 0.0, far, 1e-300)
        return np.arange(len(points)), d / safe[:, None], _chord(fv.norm(half, axis=1) / safe)

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(2)
        w.solid(self.solid)


@dataclass(frozen=True)
class _Ring(_Side):
    """A torus, whichever way its tube lies to its axis."""

    solid: Torus

    def key(self) -> tuple[float, ...]:
        w = np.asarray(self.solid.frame.w)
        sign = 1.0 if w[int(np.argmax(np.abs(w)))] > 0.0 else -1.0
        return (3.0, *(sign * w).tolist(), *self.solid.frame.origin, self.solid.big, self.solid.r)

    def gap(self, points: Array) -> Array:
        return self.solid.signed_distance(points)

    def ways(self, points: Array, half: Array) -> Ways:
        rho, z, ca, cb = self.solid._meridian(points)
        reach = fv.norm(half, axis=1)
        out, up = rho - self.solid.big, z
        far = fv.hypot(out, up)
        safe = np.where(far > 0.0, far, 1e-300)
        out, up = out / safe, up / safe
        tube = _chord(reach / safe)
        round_ = _chord(reach / np.where(rho > 0.0, rho, 1e-300))
        spread = tube + np.minimum(np.abs(out) + tube, 1.0) * round_
        n = self.solid.frame.turn(out * ca, out * cb, up)
        # Round the axis: as far from the axis's own way as it leans from it.
        w = np.asarray(self.solid.frame.w)
        about = tube + np.minimum(np.abs(out) + tube, 1.0)
        round_it = about < spread
        n[round_it] = up[round_it, None] * w
        return np.arange(len(points)), n, np.where(round_it, about, spread)

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(3)
        w.solid(self.solid)


@dataclass(frozen=True)
class _Smooth(_Side):
    """A surface that bends no more than ``most`` (1/mm) anywhere: an ellipse's cylinder, a pipe round one."""

    solid: Solid
    most: float

    def gap(self, points: Array) -> Array:
        return self.solid.signed_distance(points)

    def ways(self, points: Array, half: Array) -> Ways:
        # From the middle's foot to any place of it in the cell: twice as far as the cell reaches, at most, and along it
        # (it bends little over so far) a little more.
        turn = 2.2 * self.most * fv.norm(half, axis=1)
        return np.arange(len(points)), self.solid.nearest(points)[1], np.where(turn < 0.4, turn, _ANY)

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(4)
        w.solid(self.solid)
        w.put(self.most)


@dataclass(frozen=True)
class _OvalSide(_Side):
    frame: Frame
    shape: Oval

    def gap(self, points: Array) -> Array:
        a, b, _ = self.frame.local(points)
        return self.shape.sd(a, b)

    def reach(self, half: Array) -> Array:
        return _across(half, np.asarray(self.frame.w))

    def ways(self, points: Array, half: Array) -> Ways:
        a, b, _ = self.frame.local(points)
        _, _, _, n, m = self.shape.edge(a, b)
        turn = 2.2 * self.shape.a / (self.shape.b * self.shape.b) * self.reach(half)
        return np.arange(len(points)), self.frame.turn(n, m, np.zeros_like(n)), np.where(turn < 0.4, turn, _ANY)

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(5)
        w.frame(self.frame)
        w.shape(self.shape)


@dataclass(frozen=True)
class _Outline(_Side):
    """A line of letters' outline, pushed along a frame's third axis."""

    frame: Frame
    shape: Letters2D

    def gap(self, points: Array) -> Array:
        a, b, _ = self.frame.local(points)
        return self.shape.sd(a, b)

    def reach(self, half: Array) -> Array:
        return _across(half, np.asarray(self.frame.w))

    def ways(self, points: Array, half: Array) -> Ways:
        a, b, _ = self.frame.local(points)
        w = np.asarray(self.frame.w)
        reach = _across(half, w) + _ROOM
        row, edge = self.shape.ink._pairs_within(a, b, reach)
        p0, p1, p2 = self.shape.ink._edges[:3]
        far, t = _to_quads(p0[edge], p1[edge], p2[edge], a[row], b[row])
        near = far <= reach[row]
        row, edge, t = row[near], edge[near], t[near]
        # What of a stretch is in the cell is within twice as far of its place nearest the middle: over so much of its
        # parameter as its least pace along the way it goes there takes. Between the ends of that it faces every way.
        d0, d1 = 2.0 * (p1[edge] - p0[edge]), 2.0 * (p2[edge] - p1[edge])
        go = d0 + t[:, None] * (d1 - d0)
        go = go / np.maximum(fv.norm(go, axis=1), 1e-300)[:, None]
        pace = np.minimum(fv.dot(d0, go), fv.dot(d1, go))
        along = np.where(pace > 0.0, 2.0 * reach[row] / np.where(pace > 0.0, pace, 1.0), 1.0)
        side = self.shape.ink._edges[3][edge]
        ends = []
        for at in (np.maximum(t - along, 0.0), np.minimum(t + along, 1.0)):
            x, y = _left_of(p0[edge], p1[edge], p2[edge], at)
            ends.append(self.frame.turn(-side * x, -side * y, np.zeros(len(at))))
        first, last = ends
        # A straight one may miss the cell, near as it comes to its farthest corner.
        past = np.abs(fv.dot(first, points[row] - self.frame.world(p0[edge, 0], p0[edge, 1], np.zeros(len(edge)))))
        met = (fv.norm(first - last, axis=1) > 1e-12) | (past <= fv.dot(np.abs(first), half[row]) + _ROOM)
        row, first, last = row[met], first[met], last[met]
        return np.concatenate([row, row]).astype(np.int64), np.concatenate([first, last]), np.zeros(2 * len(row))

    def turns(self) -> Array:
        w = np.asarray(self.frame.w)
        return np.asarray(np.sqrt(np.maximum(1.0 - w * w, 0.0)))

    def write(self, w: compiled.Writer) -> None:
        w.ints.append(6)
        w.frame(self.frame)
        w.shape(self.shape)


# ----------------------------------------------------------------------
# The part, as a sum of sides
# ----------------------------------------------------------------------
#: A shape made of sides: a side's number, inside it (or outside, ``~number``); all of several; any of several; or known.
Made = int | tuple[str, tuple["Made", ...]] | bool


class _Sides:
    """The sides a part is made of, each surface once."""

    def __init__(self) -> None:
        self.each: list[_Side] = []
        self._known: dict[tuple[int, ...], list[tuple[Array, int, bool]]] = {}

    def of(self, side: _Side) -> int:
        """The side's number: one it is the same surface as, ``~`` of it where it faces the other way."""
        key = side.key()
        if key is None:
            self.each.append(side)
            return len(self.each) - 1
        row = np.array(key)
        flat = isinstance(side, _Flat)
        held = self._known.setdefault((int(key[0]), len(key)), [])
        for sign in (1.0, -1.0) if flat else (1.0,):
            turned = np.concatenate([row[:1], sign * row[1:]])
            for other, number, _ in held:
                if float(np.abs(other - turned).max()) <= _ONE * (1.0 + float(np.abs(other).max())):
                    return number if sign > 0.0 else ~number
        self.each.append(side)
        held.append((row, len(self.each) - 1, True))
        return len(self.each) - 1

    # --- each solid by its sides --------------------------------------------------------
    def made(self, node: Node) -> Made:
        if isinstance(node, Union):
            return _any([self.made(p) for p in node.parts])
        if isinstance(node, Inter):
            return _all([self.made(p) for p in node.parts])
        if isinstance(node, Minus):
            return _all([self.made(node.whole), _not(self.made(node.less))])
        if isinstance(node, Complement):
            return _not(self.made(node.of))
        return _all(list(self._solid(node)))

    def _flat(self, point: Array, normal: Array) -> Made:
        n = np.asarray(normal, dtype=np.float64)
        return self.of(_Flat(n, float(fv.matmul(np.asarray(point, dtype=np.float64), n))))

    def _swept(self, frame: Frame, r0: float, z0: float, r1: float, z1: float) -> Iterator[Made]:
        """The side a section's stretch sweeps round an axis, the material on its left as it runs."""
        o, w = np.asarray(frame.origin), np.asarray(frame.w)
        dr, dz = r1 - r0, z1 - z0
        long = math.sqrt(dr * dr + dz * dz)
        nr, nz = dz / long, -dr / long
        if abs(nr) < 1e-12:
            yield self._flat(o + z0 * w, w * math.copysign(1.0, nz))
        elif nr > 0.0:
            yield self.of(_Turned(frame, nr, nz, nr * r0 + nz * z0))
        else:
            yield _not(self.of(_Turned(frame, -nr, -nz, -(nr * r0 + nz * z0))))

    def _solid(self, solid: Solid) -> Iterator[Made]:
        if isinstance(solid, Halfspace):
            yield self._flat(np.asarray(solid.point), np.asarray(solid.normal))
        elif isinstance(solid, Round):
            yield self.of(_Turned(solid.frame, 1.0, 0.0, solid.r))
        elif isinstance(solid, Ball):
            yield self.of(_Sphere(solid))
        elif isinstance(solid, Torus):
            yield self.of(_Ring(solid))
        elif isinstance(solid, Pipe):
            yield self.of(_Smooth(solid, max(1.0 / solid.r, solid.bends / (1.0 - solid.r * solid.bends))))
        elif isinstance(solid, (Revolved, Frustum)):
            corners = solid.section.corners
            if isinstance(solid, Frustum):
                corners = ((0.0, solid.t0), (solid.r0, solid.t0), (solid.r1, solid.t1), (0.0, solid.t1))
            for k, (r0, z0) in enumerate(corners):
                r1, z1 = corners[(k + 1) % len(corners)]
                if (r0, z0) != (r1, z1) and not r0 == r1 == 0.0:
                    yield from self._swept(solid.frame, r0, z0, r1, z1)
        elif isinstance(solid, Prism):
            yield from self._prism(solid)
        else:
            raise NotToldError(f"a {type(solid).__name__} isn't one it has the sides of")

    def _prism(self, solid: Prism) -> Iterator[Made]:
        o, u, v, w = (np.asarray(x, dtype=np.float64) for x in (solid.frame.origin, solid.frame.u, solid.frame.v, solid.frame.w))
        yield self._flat(o + solid.t0 * w, -w)
        yield self._flat(o + solid.t1 * w, w)
        shape = solid.shape
        if isinstance(shape, Disc):
            yield self.of(_Turned(solid.frame, 1.0, 0.0, shape.r))
        elif isinstance(shape, Polygon):
            for k, (x0, y0) in enumerate(shape.corners):
                x1, y1 = shape.corners[(k + 1) % len(shape.corners)]
                n = (y1 - y0) * u - (x1 - x0) * v
                yield self._flat(o + x0 * u + y0 * v, n / float(fv.norm(n)))
        elif isinstance(shape, RoundRect):
            for h, a in ((shape.h1, u), (shape.h2, v)):
                yield self._flat(o + h * a, a)
                yield self._flat(o - h * a, -a)
            for k, (s1, s2) in enumerate(((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))):
                r = shape.corners[k]
                if r > 0.0:  # past the corner's middle both ways, within its round
                    at = o + s1 * (shape.h1 - r) * u + s2 * (shape.h2 - r) * v
                    round_ = Frame(tuple(at.tolist()), solid.frame.u, solid.frame.v, solid.frame.w)
                    yield _any([self._flat(at, s1 * u), self._flat(at, s2 * v), self.of(_Turned(round_, 1.0, 0.0, r))])
        elif isinstance(shape, Oval):
            yield self.of(_OvalSide(solid.frame, shape))
        elif isinstance(shape, Letters2D):
            yield self.of(_Outline(solid.frame, shape))
        else:
            raise NotToldError(f"an outline that is a {type(shape).__name__} isn't one it has the sides of")


def _not(made: Made) -> Made:
    if isinstance(made, bool):
        return not made
    if isinstance(made, int):
        return ~made
    name, parts = made
    return ("any" if name == "all" else "all", tuple(_not(p) for p in parts))


def _all(parts: Sequence[Made]) -> Made:
    return _joined("all", parts, False)


def _any(parts: Sequence[Made]) -> Made:
    return _joined("any", parts, True)


def _joined(name: str, parts: Sequence[Made], ends: bool) -> Made:
    """All (or any) of several, what is known of them left out: ``ends`` the word that settles it."""
    left: list[Made] = []
    for p in parts:
        if isinstance(p, bool):
            if p is ends:
                return ends
        elif not isinstance(p, int) and p[0] == name:
            left += p[1]
        else:
            left.append(p)
    if not left:
        return not ends
    return left[0] if len(left) == 1 else (name, tuple(left))


#: A part: whether all is material before its steps, and each step after: whether it adds, and what.
Steps = tuple[bool, tuple[tuple[bool, Made], ...]]


def _written(made: Made, w: compiled.Writer) -> None:
    """A shape as the compiled count reads it."""
    if isinstance(made, bool):
        w.ints += [3, int(made)]
    elif isinstance(made, int):
        w.ints += [0, made]
    else:
        w.ints += [1 if made[0] == "all" else 2, len(made[1])]
        for p in made[1]:
            _written(p, w)


def _known(made: Made, side: dict[int, int]) -> Made:
    """A shape where some sides are known: 1 inside, -1 outside."""
    if isinstance(made, bool):
        return made
    if isinstance(made, int):
        found = side.get(made if made >= 0 else ~made, 0)
        return made if found == 0 else (found > 0) is (made >= 0)
    name, parts = made
    return _joined(name, [_known(p, side) for p in parts], name == "any")


def _left(steps: Steps, side: dict[int, int]) -> Steps:
    base = steps[0]
    found: list[tuple[bool, Made]] = []
    for adds, made in steps[1]:
        now = _known(made, side)
        if now is True:
            base, found = adds, []
        elif now is not False and not (not found and base is adds):
            found.append((adds, now))
    return base, tuple(found)


def _named(made: Made) -> Iterator[int]:
    if isinstance(made, bool):
        return
    if isinstance(made, int):
        yield made if made >= 0 else ~made
        return
    for p in made[1]:
        yield from _named(p)


def _tried(made: Made, rows: dict[int, NDArray[np.bool_]]) -> NDArray[np.bool_]:
    assert not isinstance(made, bool)
    if isinstance(made, int):
        return rows[made] if made >= 0 else ~rows[~made]
    found = _tried(made[1][0], rows).copy()
    for p in made[1][1:]:
        if made[0] == "all":
            found &= _tried(p, rows)
        else:
            found |= _tried(p, rows)
    return found


#: The number that stands for a frame's axis among the sides turned round it.
_AXIS = -1
#: What holds of two or three sides in a cell alone, each by its number and whether inside it: ``"one"``, the last two are
#: one surface where they cross the first, a plane; or ``"none"``, there is no place of being in and out of them so.
Here = tuple[str, tuple[tuple[int, bool], ...]]


def _faces(steps: Steps, sides: Sequence[_Side], here: Sequence[Here] = ()) -> dict[int, int] | bool | None:
    """Of the sides a part is made of here, those it depends on: 1 where it is inside them, -1 outside, 0 where it is
    either by what else it is in. Where it depends on none, whether all is material; None: that isn't told."""
    names = sorted({n for _, made in steps[1] for n in _named(made)})
    count = 1 << len(names)
    rows = {n: (np.arange(count) >> k) & 1 == 1 for k, n in enumerate(names)}
    can = _can_be(rows, sides)
    for what, three in here:
        if what == "none":
            can &= ~np.logical_and.reduce([rows[n] if inside else ~rows[n] for n, inside in three])
    held = np.full(count, steps[0])
    for adds, made in steps[1]:
        now = _tried(made, rows)
        held = held | now if adds else held & ~now
    found = {}
    for n in names:
        inside = rows[n]
        real = can[inside] & can[~inside]
        for what, three in here:
            if what == "one" and three[0][0] == n:  # across the plane, both are inside or neither
                real &= (rows[three[1][0]] == rows[three[2][0]])[inside]
        a, b = held[inside][real], held[~inside][real]  # (in the same order: every other side as it is)
        only_in, only_out = bool((a & ~b).any()), bool((b & ~a).any())
        if only_in or only_out:
            found[n] = 0 if only_in and only_out else 1 if only_in else -1
    if found:
        return found
    # (No way from one of them to another crosses a side the part changes at, so all there are places of here are alike;
    # which, it takes them all being so to say.)
    alike = held[can]
    return bool(alike[0]) if len(alike) and (alike == alike[0]).all() else None


def _can_be(rows: dict[int, NDArray[np.bool_]], sides: Sequence[_Side]) -> NDArray[np.bool_]:
    """Which ways of being in and out of several sides there are places of. Three planes through one line, or a cone
    through where a rod's side meets its end, make six corners, not eight: the gap from one of them is so much of the
    others' added up, so nowhere is it outside while they are such as make it inside."""
    names = list(rows)
    can = np.ones(len(next(iter(rows.values()))), dtype=bool)
    flat = [n for n in names if isinstance(sides[n], _Flat)]
    turned = [n for n in names if isinstance(sides[n], _Turned)]
    families: list[list[tuple[int, Array]]] = [[(n, np.append(side.n, -side.d)) for n in flat if isinstance(side := sides[n], _Flat)]]
    while turned:
        first = sides[turned[0]]
        assert isinstance(first, _Turned)
        o, w = np.asarray(first.frame.origin), np.asarray(first.frame.w)
        family, rest = [], []
        for n in turned:
            side = sides[n]
            assert isinstance(side, _Turned)
            along = float(fv.matmul(np.asarray(side.frame.w), w))
            to = np.asarray(side.frame.origin) - o
            up = float(fv.matmul(to, w))
            if abs(abs(along) - 1.0) > _ONE or float(fv.norm(to - up * w)) > _ONE:
                rest.append(n)
                continue
            # Its line, as from the first's own place on the axis.
            family.append((n, np.array([side.nr, along * side.nz, -side.c - along * side.nz * up])))
        for n in flat:
            side = sides[n]
            assert isinstance(side, _Flat)
            along = float(fv.matmul(side.n, w))
            if abs(abs(along) - 1.0) <= _ONE:
                family.append((n, np.array([0.0, along, float(fv.matmul(o, side.n)) - side.d])))
        families.append([*family, (_AXIS, np.array([1.0, 0.0, 0.0]))])
        turned = rest
    rows = {**rows, _AXIS: np.zeros(len(can), dtype=bool)}  # (nowhere is nearer the axis than on it)
    for family in families:
        for some, times, number in _sums(family):
            more = [~rows[n] if k > 0.0 else rows[n] for n, k in zip(some, times, strict=True)]  # (outside: more than nought)
            if number <= 0.0:
                can &= ~np.logical_and.reduce(more)
            if number >= 0.0:
                can &= ~np.logical_and.reduce([~x for x in more])
    for a in names:
        for b in names:
            if a != b:
                least, most = _between(sides[a], sides[b])
                if most <= _ONE:  # all of the one is in the other (a rod standing with its side on its face's edge)
                    can &= ~(rows[a] & ~rows[b])
                if least >= -_ONE:
                    can &= ~(rows[a] & rows[b])
    return can


def _between(a: _Side, b: _Side) -> tuple[float, float]:
    """The least and the most that a side's gap is within another, as near as is told (never within them)."""
    none = (-math.inf, math.inf)
    if isinstance(b, _Flat):
        if isinstance(a, _Turned):  # a plane along its slope: as far from it as from the slope there, no farther elsewhere
            up = float(fv.matmul(b.n, np.asarray(a.frame.w)))
            at = float(fv.matmul(np.asarray(a.frame.origin), b.n)) - b.d
            return (at - a.c if abs(up + a.nz) <= _ONE else -math.inf, at + a.c if abs(up - a.nz) <= _ONE else math.inf)
        reach = _support(a, b.n)
        return none if reach is None else (reach[0] - reach[1] - b.d, reach[0] + reach[1] - b.d)
    if isinstance(b, _Turned):
        o, w = np.asarray(b.frame.origin), np.asarray(b.frame.w)

        def polar(x: Array) -> tuple[float, float]:
            up = float(fv.matmul(x - o, w))
            return float(fv.norm(x - o - up * w)), up

        if isinstance(a, _Sphere):
            rho, up = polar(np.asarray(a.solid.centre))
            middle = b.nr * rho + b.nz * up - b.c
            return middle - a.solid.r, middle + a.solid.r
        if isinstance(a, _Turned) and a.nz == 0.0 and b.nz == 0.0 and _along(a.frame, w):
            rho, _ = polar(np.asarray(a.frame.origin))
            return rho - a.c - b.c, rho + a.c - b.c
        if isinstance(a, _Ring) and _along(a.solid.frame, w):
            rho, up = polar(np.asarray(a.solid.frame.origin))
            if rho <= _ONE:
                middle = b.nr * a.solid.big + b.nz * up - b.c
                return middle - a.solid.r, middle + a.solid.r
        if isinstance(a, _Smooth) and isinstance(a.solid, Pipe):
            # Round where a leaning rod meets a plane, its middle runs as far from the rod's side all along.
            gaps = b.gap(_spine(a.solid))
            if float(gaps.max() - gaps.min()) <= _ONE:
                return float(gaps.min()) - a.solid.r, float(gaps.max()) + a.solid.r
    if isinstance(b, _Sphere):
        c, r = np.asarray(b.solid.centre), b.solid.r
        if isinstance(a, _Sphere):
            off = float(fv.norm(np.asarray(a.solid.centre) - c))
            return off - a.solid.r - r, off + a.solid.r - r
        if isinstance(a, _Ring):
            to = c - np.asarray(a.solid.frame.origin)
            up = float(fv.matmul(to, np.asarray(a.solid.frame.w)))
            if float(fv.norm(to - up * np.asarray(a.solid.frame.w))) <= _ONE:
                off = float(fv.hypot(np.float64(a.solid.big), np.float64(up)))
                return off - a.solid.r - r, off + a.solid.r - r
    return none


def _along(frame: Frame, way: Array) -> bool:
    return abs(abs(float(fv.matmul(np.asarray(frame.w), way))) - 1.0) <= _ONE


def _support(a: _Side, way: Array) -> tuple[float, float] | None:
    """Where a side's middle is along a way, and how far from there it reaches; None: without end."""
    if isinstance(a, _Sphere):
        return float(fv.matmul(np.asarray(a.solid.centre), way)), a.solid.r
    if isinstance(a, _Ring):
        up = float(fv.matmul(np.asarray(a.solid.frame.w), way))
        return (float(fv.matmul(np.asarray(a.solid.frame.origin), way)),
                abs(a.solid.big) * math.sqrt(max(1.0 - up * up, 0.0)) + a.solid.r)  # fmt: skip
    if isinstance(a, _Smooth) and isinstance(a.solid, Pipe):
        f = a.solid.frame
        x, y = a.solid.a * float(fv.matmul(np.asarray(f.u), way)), a.solid.b * float(fv.matmul(np.asarray(f.v), way))
        return float(fv.matmul(np.asarray(f.origin), way)), math.sqrt(x * x + y * y) + a.solid.r
    return None


def _spine(pipe: Pipe) -> Array:
    """Places all round the middle of a pipe."""
    t = 2.0 * math.pi * np.arange(24) / 24.0 + 0.1
    return pipe.frame.world(pipe.a * fv.cos(t), pipe.b * fv.sin(t), np.zeros(24))


def _sums(family: Sequence[tuple[int, Array]]) -> Iterator[tuple[list[int], list[float], float]]:
    """Every few of several gaps that, each so many times, add up to one number everywhere, and that number: a gap's row
    is how it grows along each way (a frame's three, or from an axis and along it), then what it is where they are from."""
    size = len(family[0][1]) - 1 if family else 0
    for count in range(2, size + 2):
        for picked in combinations(family, count):
            times = _balanced([row[:size].tolist() for _, row in picked])
            if times is None:
                continue
            number = sum(k * float(row[size]) for k, (_, row) in zip(times, picked, strict=True))
            yield [n for n, _ in picked], times, 0.0 if abs(number) <= 10.0 * _ONE else number


def _balanced(rows: list[list[float]]) -> list[float] | None:
    """How many times each of several rows add up to nought, the most of them 1: None where they don't, or where fewer
    of them do."""
    # Each row is taken off those after it (Gauss's elimination), with what of each was taken kept beside it.
    left = [([*row], [1.0 if i == j else 0.0 for j in range(len(rows))]) for i, row in enumerate(rows)]
    done = 0
    for k in range(len(rows[0])):
        most = max(range(done, len(left)), key=lambda i: abs(left[i][0][k]), default=None)
        if most is None or abs(left[most][0][k]) <= _ONE:
            continue
        left[done], left[most] = left[most], left[done]
        row, of = left[done]
        for i in range(done + 1, len(left)):
            share = left[i][0][k] / row[k]
            left[i] = ([x - share * y for x, y in zip(left[i][0], row, strict=True)],
                       [x - share * y for x, y in zip(left[i][1], of, strict=True)])  # fmt: skip
        done += 1
    if done != len(rows) - 1:
        return None
    times = left[-1][1]
    size = max(abs(x) for x in times)
    return None if min(abs(x) for x in times) <= 1e-7 * size else [x / size for x in times]


# ----------------------------------------------------------------------
# The count
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _Cells:
    """Open cells: where each begins and ends along each axis (at one place: it has no length along it), how often it is
    counted, and what the part is in it (its steps' number)."""

    lo: Array
    hi: Array
    times: Index
    steps: Index

    @property
    def middle(self) -> Array:
        return (self.lo + self.hi) / 2.0

    @property
    def half(self) -> Array:
        return (self.hi - self.lo) / 2.0

    @property
    def free(self) -> NDArray[np.bool_]:
        return np.asarray(self.hi > self.lo)

    def some(self, rows: Index | NDArray[np.bool_]) -> _Cells:
        return _Cells(self.lo[rows], self.hi[rows], self.times[rows], self.steps[rows])


def _all_of(parts: Sequence[_Cells]) -> _Cells:
    return _Cells(*(np.concatenate([getattr(p, name) for p in parts]) for name in ("lo", "hi", "times", "steps")))


class _Count:
    """What has been counted, and the cells still to be."""

    def __init__(self, sides: Sequence[_Side], size: float) -> None:
        self.sides = sides
        #: Under what half length a cell is looked at for what holds of its sides in it alone (:func:`_here`): the part is
        #: ``size`` long.
        self.near = _NEAR * size
        self.total = self.looked = 0
        #: The cells left, by how many axes they have a length along.
        self.left: list[list[_Cells]] = [[], [], [], []]
        #: What the part is in cells, each once; the sides it is made of there; and those it depends on (:func:`_faces`).
        self.steps: list[Steps] = []
        self.names: list[tuple[int, ...]] = []
        self._numbers: dict[Steps, int] = {}
        self._folded: dict[tuple[int, int, int], int] = {}
        self._faces: dict[tuple[int, tuple[Here, ...]], dict[int, int] | bool | None] = {}
        #: Two numbers for each side's being inside or outside, which added up tell one set of them from another.
        self._marks = fv.Draws(20261230).integers(1, 1 << 62, size=(len(sides) + 1, 2, 2), dtype=np.int64)

    def number(self, steps: Steps) -> int:
        found = self._numbers.get(steps)
        if found is None:
            found = self._numbers[steps] = len(self.steps)
            self.steps.append(steps)
            self.names.append(tuple(sorted({n for _, made in steps[1] for n in _named(made)})))
        return found

    def _by_side(self, steps: Index, of: Sequence[Sequence[tuple[int, int]]]) -> Iterator[tuple[int, Index, Array]]:
        """Each side, the cells asked about it, and the number given with it there: ``of``, for each of the steps' numbers,
        its sides and numbers."""
        if not len(steps):
            return
        order = np.argsort(steps, kind="stable")
        ranked = steps[order]
        starts = np.flatnonzero(np.concatenate([[True], ranked[1:] != ranked[:-1]]))
        by: dict[int, list[tuple[Index, int]]] = {}
        for a, b in zip(starts.tolist(), [*starts[1:].tolist(), len(order)], strict=True):
            for n, x in of[int(ranked[a])]:
                by.setdefault(n, []).append((order[a:b], x))
        for n, each in by.items():
            yield n, np.concatenate([rows for rows, _ in each]), np.repeat([float(x) for _, x in each], [len(rows) for rows, _ in each])

    # --- cells to count -------------------------------------------------------------------
    def add(self, cells: _Cells) -> None:
        """Counts the cells wholly in the material or out of it, and keeps the rest, each with what the part is there."""
        if not len(cells.lo):
            return
        middle, half = cells.middle, cells.half
        marks = np.zeros((len(middle), 2), dtype=np.int64)
        where: dict[int, tuple[Index, Array]] = {}
        for n, rows, _ in self._by_side(cells.steps, [[(n, 0) for n in names] for names in self.names]):
            gap, reach = self.sides[n].gap(middle[rows]), self.sides[n].reach(half[rows]) + _ROOM
            side = np.where(gap < -reach, 1, np.where(gap > reach, -1, 0))
            told = side != 0
            marks[rows[told]] += self._marks[n, (side[told] > 0).astype(np.int64)]
            where[n] = rows, side
        table = np.concatenate([cells.steps[:, None], marks], axis=1)
        order = np.lexsort(table.T)
        ranked = table[order]
        starts = np.flatnonzero(np.concatenate([[True], np.any(ranked[1:] != ranked[:-1], axis=1)]))
        firsts = order[starts]
        # Of each kind of cell, which side of each of its sides the first of them is on.
        kinds = [(int(a), int(b), int(c)) for a, b, c in table[firsts].tolist()]
        new = [k for k, kind in enumerate(kinds) if kind not in self._folded]
        if new:
            place = np.full(len(middle), -1, dtype=np.int64)
            place[firsts[new]] = np.arange(len(new))
            sides: list[dict[int, int]] = [{} for _ in new]
            for n, (rows, side) in where.items():
                mine = (place[rows] >= 0) & (side != 0)
                for k, x in zip(place[rows[mine]].tolist(), side[mine].tolist(), strict=True):
                    sides[k][n] = x
            for k, held in zip(new, sides, strict=True):
                self._folded[kinds[k]] = self.number(_left(self.steps[kinds[k][0]], held))
        number = np.empty(len(middle), dtype=np.int64)
        number[order] = np.repeat([self._folded[kind] for kind in kinds], np.diff(np.append(starts, len(order))))
        size = cells.free.sum(axis=1)
        known = np.array([not self.names[k] for k in range(len(self.steps))])[number]
        held = known & np.array([steps[0] for steps in self.steps])[number]
        self.total += int((np.where(size[held] % 2 == 0, 1, -1) * cells.times[held]).sum())
        for k in range(4):
            mine = np.flatnonzero(~known & (size == k))
            if len(mine):
                self.left[k].append(_Cells(cells.lo[mine], cells.hi[mine], cells.times[mine], number[mine]))

    def run(self) -> int:
        for size in (3, 2, 1, 0):
            while self.left[size]:  # (each cut leaves some of the same size)
                cells, self.left[size] = _once(_all_of(self.left[size])), []
                self.looked += len(cells.lo)
                if self.looked > _MOST:
                    raise _untold(2, np.zeros(3))
                for start in range(0, len(cells.lo), _AT_ONCE):
                    self.look(cells.some(np.arange(start, min(start + _AT_ONCE, len(cells.lo)))))
        return self.total

    def faces(self, number: int, here: tuple[Here, ...] = ()) -> dict[int, int] | bool | None:
        """The sides the part depends on in such cells, or whether all of them is material (:func:`_faces`); None: not
        told, or too many to try."""
        if (number, here) not in self._faces:
            few = len(self.names[number]) <= _SIDES
            self._faces[number, here] = _faces(self.steps[number], self.sides, here) if few else None
        return self._faces[number, here]

    def look(self, cells: _Cells) -> None:
        """Counts cells, or adds those to count instead of them."""
        if not cells.free[0].any():
            raise _untold(1, cells.lo[0])
        numbers = np.unique(cells.steps).tolist()
        faces: list[Sequence[tuple[int, int]]] = [()] * len(self.steps)
        done = np.zeros(len(cells.lo), dtype=bool)
        for number in numbers:
            found = self.faces(number)
            if isinstance(found, bool):  # the same whichever side of each it is on
                mine = np.flatnonzero(cells.steps == number)
                done[mine] = self.told(cells.some(mine), found)
            elif found is not None and all(found.values()):
                faces[number] = list(found.items())
        asked = np.flatnonzero(~done & np.array([bool(f) for f in faces])[cells.steps])
        some = cells.some(asked)
        way, sure = self.one_way(some, faces)
        done[asked[sure]] = True
        self._leave(some.some(sure), way[sure])
        size = cells.half.max(axis=1)
        for number in numbers:  # what holds of its sides in the cell alone may tell more
            found = self.faces(number)
            if not isinstance(found, dict) or len(found) < 2:
                continue
            many = len(self.names[number]) > 2 and (len(found) > 2 or not all(found.values()))
            for within, holds in ((_WIDE * self.near, _beside), (self.near, _here)):
                mine = np.flatnonzero(~done & (size < within) & (cells.steps == number))
                if len(mine) and (many or holds is _beside):
                    for here, rows in holds(cells.some(mine), self.names[number], self.sides).items():
                        told = self.faces(number, here)
                        if here and (isinstance(told, bool) or (told is not None and all(told.values()))):
                            done[mine[rows]] = self.told(cells.some(mine[rows]), told)
        for number in numbers:
            mine = np.flatnonzero(~done & (cells.steps == number))
            found = self.faces(number)
            if len(mine) and isinstance(found, dict) and cells.free[mine[0]].all():
                done[mine] = self.corner(cells.some(mine), list(found))
        left = cells.some(~done)
        if len(left.lo) and (self.looked > _MANY or float(left.half.max(axis=1).min()) < _FINE * self.near):
            self.touching(left)
        self._cut(left, faces)

    def touching(self, cells: _Cells) -> None:
        """Says so where two of the part's surfaces, facing each other's way, touch in one of the smallest of some cells
        (a rod lying on a face): cut however small, it isn't told."""
        half = cells.half.max(axis=1)
        for k in np.argsort(half, kind="stable")[:12].tolist():
            found = self.faces(int(cells.steps[k])) if half[k] < self.near else None
            whole = {n: s for n, s in found.items() if s and not isinstance(self.sides[n], _Outline)} if isinstance(found, dict) else {}
            for a, b in combinations(whole, 2):
                at = _touch(self.sides[a], self.sides[b], cells.middle[k], whole[a] * whole[b])
                if at is not None and np.all(np.abs(at - cells.middle[k]) <= 2.0 * cells.half[k] + _ROOM):
                    raise _untold(4, at)

    def told(self, cells: _Cells, found: dict[int, int] | bool) -> NDArray[np.bool_]:
        """Counts those of some cells alike whose material goes one way, by the sides it depends on there (or all of whose
        is material, or air); which they are."""
        if isinstance(found, bool):
            if found:
                self.total += int((np.where(cells.free.sum(axis=1) % 2 == 0, 1, -1) * cells.times).sum())
            return np.ones(len(cells.lo), dtype=bool)
        faces: list[Sequence[tuple[int, int]]] = [()] * len(self.steps)
        faces[int(cells.steps[0])] = list(found.items())
        way, sure = self.one_way(cells, faces)
        self._leave(cells.some(sure), way[sure])
        return sure

    def one_way(self, cells: _Cells, faces: Sequence[Sequence[tuple[int, int]]]) -> tuple[Array, NDArray[np.bool_]]:
        """A way every side of the part faces along, in each cell, and whether there is one found: ``faces``, by the steps'
        numbers, the sides it depends on."""
        middle, half, free = cells.middle, cells.half, cells.free.astype(np.float64)
        count = len(middle)
        v, sure = np.zeros((count, 3)), np.zeros(count, dtype=bool)
        found = []
        for n, rows, sign in self._by_side(cells.steps, faces):
            row, way, spread = self.sides[n].ways(middle[rows], half[rows])
            found.append((rows[row], sign[row, None] * way * free[rows[row]], spread))
        if not found:
            return v, sure
        row, way, spread = (np.concatenate([f[k] for f in found]) for k in range(3))
        size = fv.norm(way, axis=1)
        real = size > 1e-9
        spread = np.where(real, spread / np.where(real, size, 1.0), 1.0)
        way = way / np.where(real, size, 1.0)[:, None]
        order = np.argsort(row, kind="stable")
        row, way, spread = row[order], way[order], spread[order]
        v = np.stack([np.bincount(row, weights=way[:, k], minlength=count) for k in range(3)], axis=1)
        sure[:] = True
        sure[row] = False
        hopeless = np.zeros(count, dtype=bool)
        hopeless[row[spread >= 1.0]] = True
        left = ~hopeless[row]
        every = row[left], way[left], spread[left]
        for _ in range(_STEPS):
            row, way, spread = row[left], way[left], spread[left]
            if not len(row):
                break
            starts = np.flatnonzero(np.concatenate([[True], row[1:] != row[:-1]]))
            mine = row[starts]
            long = fv.norm(v[mine], axis=1)
            v[mine] = np.where(long[:, None] > 1e-9, v[mine] / np.where(long > 1e-9, long, 1.0)[:, None], free[mine] / math.sqrt(3.0))
            along = fv.dot(way, v[row]) - spread
            least = np.minimum.reduceat(along, starts)
            ok = least > _LEAST
            sure[mine[ok]] = True
            # Towards the one it faces along the least, as far as that takes (the perceptron's step).
            many = np.diff(np.append(starts, len(row)))
            at = np.flatnonzero(along == np.repeat(least, many))
            first = at[np.concatenate([[True], row[at][1:] != row[at][:-1]])]
            v[mine[~ok]] += ((0.02 - least)[:, None] * way[first])[~ok]
            left = ~np.repeat(ok, many)
        left = ~sure[every[0]]
        if left.any():
            _narrow(v, sure, free, every[0][left], every[1][left], every[2][left])
        return v, sure

    def _leave(self, cells: _Cells, way: Array) -> None:
        """Adds the faces, edges and corner cells are left by, going each its way, each counted against."""
        ends, free = np.where(way >= 0.0, cells.hi, cells.lo), cells.free
        found = []
        for pick in range(1, 8):
            gone = np.array([(pick >> k) & 1 == 1 for k in range(3)])
            mine = np.flatnonzero(np.all(free | ~gone, axis=1))
            if len(mine):
                found.append(_Cells(np.where(gone, ends[mine], cells.lo[mine]), np.where(gone, ends[mine], cells.hi[mine]),
                                    -cells.times[mine], cells.steps[mine]))  # fmt: skip
        if found:
            self.add(_all_of(found))

    def _cut(self, cells: _Cells, faces: Sequence[Sequence[tuple[int, int]]]) -> None:
        """Adds cells each cut in two along the axis that helps most, and the face between."""
        if not len(cells.lo):
            return
        half = cells.half
        if float(half.max(axis=1).min()) < _SMALLEST:
            raise _untold(3, cells.middle[int(np.argmin(half.max(axis=1)))])
        helps = np.full(half.shape, 1e-3)
        of = [f or [(n, 1) for n in self.names[k]] for k, f in enumerate(faces)]  # (more steps have been numbered since)
        for n, rows, _ in self._by_side(cells.steps, of):
            helps[rows] = np.maximum(helps[rows], self.sides[n].turns() + 1e-3)
        axis = np.argmax(half * helps, axis=1)
        at = np.zeros(half.shape, dtype=bool)
        at[np.arange(len(axis)), axis] = True
        cut = cells.lo + _CUT * (cells.hi - cells.lo)
        below, above = np.where(at, cut, cells.hi), np.where(at, cut, cells.lo)
        self.add(_all_of([_Cells(cells.lo, below, cells.times, cells.steps), _Cells(above, cells.hi, cells.times, cells.steps),
                          _Cells(above, below, cells.times, cells.steps)]))  # fmt: skip

    def corner(self, cells: _Cells, names: Sequence[int]) -> NDArray[np.bool_]:
        """Counts those of some cells alike that a corner of the part is in (:func:`_corners`), by the sides it depends on
        there; which they are.

        All of a corner's rays from its point stay on their side of every wall: it counts one, for the point, less what
        the cell's own faces, edges and corners hold of it."""
        at, places = _corners(cells, [self.sides[n] for n in names])
        done = at.copy()
        if len(names) > 3 and not all(isinstance(self.sides[n], _Flat) for n in names):
            for k in np.flatnonzero(at).tolist():
                held = self._round_it(cells.some(np.array([k])), places[k], names)
                if held != {False, True}:  # no corner of the part's: not told, or all of it alike
                    at[k] = False
                    done[k] = len(held) == 1 and bool(self.told(cells.some(np.array([k])), held.pop())[0])
        if at.any():
            some = cells.some(at)
            self.total += int(some.times.sum())
            found = []
            for which in range(1, 27):
                ends = np.array([which % 3, which // 3 % 3, which // 9])  # along each axis: between its ends, or at one
                found.append(_Cells(np.where(ends == 2, some.hi, some.lo), np.where(ends == 1, some.lo, some.hi),
                                    -some.times, some.steps))  # fmt: skip
            self.add(_all_of(found))
        return done

    def _round_it(self, cell: _Cells, at: Array, names: Sequence[int]) -> set[bool]:
        """What there is round a place several sides meet in: material, air or both; nothing where that isn't told."""
        number = int(cell.steps[0])
        gaps = {n: float(self.sides[n].gap(at[None, :])[0]) for n in self.names[number]}
        by = [n for n, gap in gaps.items() if abs(gap) <= _ONE]
        if {*by} != {*names} and not bool(_corners(cell, [self.sides[n] for n in by])[0][0]):
            return set()
        normals = np.stack([self.sides[n].ways(at[None, :], np.zeros((1, 3)))[1][0] for n in by])
        away = {n: 1 if gap < 0.0 else -1 for n, gap in gaps.items() if n not in by}
        return {_left(self.steps[number], {**away, **{n: 1 if inside else -1 for n, inside in zip(by, row, strict=True)}})[0]
                for row in _round_a_point(normals)}  # fmt: skip


def euler(steps: Sequence[tuple[Node, bool]], lo: Sequence[float], hi: Sequence[float]) -> int:
    """The Euler number of what these steps make in order (a solid, whether it is added or taken away), all of it within
    a box; raises :class:`NotToldError` where it can't be told."""
    return counted(steps, lo, hi)[0]


def counted(steps: Sequence[tuple[Node, bool]], lo: Sequence[float], hi: Sequence[float]) -> tuple[int, int]:
    """:func:`euler`, and how many cells it took: by the library where there is one, by NumPy as it is written here
    otherwise, the same either way."""
    sides = _Sides()
    found = tuple((adds, sides.made(node)) for node, adds in steps)
    a, b = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    size = float((b - a).max())

    def write(w: compiled.Writer) -> None:
        w.ints.append(len(sides.each))
        for side in sides.each:
            side.write(w)
        w.ints.append(len(found))
        for adds, made in found:
            w.ints.append(int(adds))
            _written(made, w)

    why = NotToldError("nothing was tried")
    for more in _ROUND:  # (cut from elsewhere, no corner of its cells lies where one did)
        room = np.array(more) * size + 0.01
        ends = a - room, b + room * 1.0179
        said = compiled.cells(write, ends, size, _MOST)
        try:
            if said is not None:
                if said[0]:
                    raise _untold(said[0], said[3])
                return said[1], said[2]
            count = _Count(sides.each, size)
            one = np.ones(1, dtype=np.int64)
            count.add(_Cells(ends[0][None, :], ends[1][None, :], one, one * count.number(_left((False, found), {}))))
            return count.run(), count.looked
        except TouchingError:
            raise
        except NotToldError as error:
            why = error
    raise why


def _untold(kind: int, at: Array) -> NotToldError:
    """Why a count isn't told, and where: the ways the library numbers."""
    if kind == 1:
        return NotToldError(f"a corner of its cells lies on the part's surface, at {_said(at)}")
    if kind == 2:
        return NotToldError(f"its shape is too fine for its size: more than {_MOST:,} cells")
    if kind == 3:
        return NotToldError(f"what meets at {_said(at)} isn't told")
    return TouchingError(f"two of its surfaces touch at {_said(at)}")


def _narrow(v: Array, sure: NDArray[np.bool_], free: Array, row: Index, way: Array, spread: Array) -> None:
    """The same looked for whole, where a few steps haven't found it, and put in ``v`` and ``sure``: the ways that go
    along none of a cell's against it are a cone, whose edges are each square to two of them (or, in a flat cell, to one
    and out of it); its middle is as far along all as any."""
    starts = np.flatnonzero(np.concatenate([[True], row[1:] != row[:-1]]))
    many = np.diff(np.append(starts, len(row)))
    flat = free[row[starts]].sum(axis=1) == 2.0
    for count in np.unique(many).tolist():
        for thin in (False, True):
            mine = starts[(many == count) & (flat == thin)]
            if not len(mine) or count > _MOST_WAYS or (free[row[mine]].sum(axis=1) < 2.0).all():
                continue
            at = mine[:, None] + np.arange(count)
            n, off = way[at], spread[at]
            if thin:
                out = 1.0 - free[row[mine]]
                edges = np.cross(n, out[:, None, :])
            else:
                i, j = np.triu_indices(count, 1)
                edges = np.cross(n[:, i], n[:, j])
            edges = np.concatenate([edges, -edges], axis=1)
            long = fv.norm(edges, axis=2)
            edges = edges / np.where(long > 1e-9, long, 1.0)[:, :, None]
            along = fv.matmul(edges, np.swapaxes(n, 1, 2))
            held = (long > 1e-9) & np.all(along >= -1e-9, axis=2)
            middle = (edges * held[:, :, None]).sum(axis=1)
            size = fv.norm(middle, axis=1)
            middle = middle / np.where(size > 1e-9, size, 1.0)[:, None]
            least = (fv.matmul(n, middle[:, :, None])[:, :, 0] - off).min(axis=1)
            ok = least > _LEAST
            v[row[mine[ok]]], sure[row[mine[ok]]] = middle[ok], True


def _once(cells: _Cells) -> _Cells:
    """Each cell once, its times added up; none counted no times."""
    keys = [*cells.lo.T, *cells.hi.T, cells.steps]
    order = np.lexsort(keys)
    new = np.zeros(len(order), dtype=bool)
    new[0] = True
    for key in keys:
        ranked = key[order]
        new[1:] |= ranked[1:] != ranked[:-1]
    starts = np.flatnonzero(new)
    times = np.add.reduceat(cells.times[order], starts)
    kept = times != 0
    found = cells.some(order[starts[kept]])
    return _Cells(found.lo, found.hi, times[kept], found.steps)


def _said(at: Array) -> str:
    return "(" + ", ".join(f"{x:.4g}" for x in at.tolist()) + ")"


def _beside(cells: _Cells, names: Sequence[int], sides: Sequence[_Side]) -> dict[tuple[Here, ...], Index]:
    """Cells alike by which of their sides run beside another all over them, and which cells (:data:`Here`). Where a gap is
    more than another's in a cell's middle by more than the two can come nearer by in it, no place in the cell is inside
    the first and outside the other."""
    middle, half = cells.middle, cells.half
    long = fv.norm(half, axis=1)
    of = [(n, sides[n].gap(middle), *_one_of(sides[n], middle, half)) for n in names if not isinstance(sides[n], _Outline)]
    found: list[tuple[Here, NDArray[np.bool_]]] = []
    for (a, p, u, r), (b, q, v, s) in combinations(of, 2):
        for turn in (1.0, -1.0):
            apart = p - turn * q
            most = (fv.norm(u - turn * v, axis=1) + r + s) * long + _ROOM
            found.append((("none", ((a, True), (b, turn < 0.0))), apart > most))
            found.append((("none", ((a, False), (b, turn > 0.0))), apart < -most))
    return _alike(found, len(middle))


def _here(cells: _Cells, names: Sequence[int], sides: Sequence[_Side]) -> dict[tuple[Here, ...], Index]:
    """Cells alike by what holds of their sides there alone (:data:`Here`), and which cells."""
    middle, half = cells.middle, cells.half
    curved = [n for n in names if not isinstance(sides[n], _Flat)]
    found: list[tuple[Here, NDArray[np.bool_]]] = []
    for k in names:
        side = sides[k]
        if not isinstance(side, _Flat) or len(curved) < 2:
            continue
        gaps: dict[int, list[Array]] = {n: [] for n in curved}
        for way in _TRIED:  # places on the plane in and by the cell
            x = middle + way * half
            x = x - side.gap(x)[:, None] * side.n
            for n in curved:
                gaps[n].append(sides[n].gap(x))
        for a, b in combinations(curved, 2):  # (a round run on by a ring's tube, on either side of a plane)
            found.append((("one", ((k, True), (a, True), (b, True))), np.max(np.abs(np.stack(gaps[a]) - np.stack(gaps[b])), axis=0) <= _ONE))
    of = {n: _one_of(sides[n], middle, half) for n in names if not isinstance(sides[n], _Outline)}
    for three in combinations(of, 3):
        if any(n in curved for n in three):
            found += _through_one([sides[n] for n in three], three, [of[n] for n in three], middle, half)
    return _alike(found, len(middle))


def _alike(found: list[tuple[Here, NDArray[np.bool_]]], count: int) -> dict[tuple[Here, ...], Index]:
    """So many cells by which of several things hold in them."""
    found = [(each, held) for each, held in found if held.any()]
    if not found:
        return {(): np.arange(count)}
    table = np.stack([held for _, held in found], axis=1)
    by: dict[tuple[Here, ...], Index] = {}
    for row in np.unique(table, axis=0):
        held = tuple(each for (each, _), has in zip(found, row.tolist(), strict=True) if has)
        by[held] = np.flatnonzero(np.all(table == row, axis=1))
    return by


def _one_of(side: _Side, middle: Array, half: Array) -> tuple[Array, Array]:
    """One of the ways a side faces in each cell, and how far from it any other of them is (:data:`_ANY`: any way)."""
    row, way, off = side.ways(middle, half)
    order = np.argsort(row, kind="stable")
    first = order[np.flatnonzero(np.concatenate([[True], np.diff(row[order]) != 0]))] if len(row) else order
    one, spread = np.zeros(middle.shape), np.full(len(middle), _ANY)
    one[row[first]], spread[row[first]] = way[first], 0.0
    np.maximum.at(spread, row, fv.norm(way - one[row], axis=1) + off)
    return one, spread


def _through_one(sides: Sequence[_Side], names: Sequence[int], ways: Sequence[tuple[Array, Array]], middle: Array,
                 half: Array) -> list[tuple[Here, NDArray[np.bool_]]]:  # fmt: skip
    """Where three sides pass through one line, straight or round, each square enough to another: as with planes
    (:func:`_can_be`), two of the ways of being in and out of them there is no place of, so near the line."""
    (a, sa), (b, sb), (c, sc) = ways
    along = _cross(a, b)
    square = fv.norm(along, axis=1)
    good = np.flatnonzero((square > 0.05) & (np.maximum(np.maximum(sa, sb), sc) < 0.2))
    none: list[tuple[Here, NDArray[np.bool_]]] = []
    for share in (0.0, 0.8, -0.8):  # onto the first two, and whether the third is there
        if not len(good):
            return none
        t, size = along[good], square[good]
        x = middle[good] + (share * fv.norm(half[good], axis=1) / size)[:, None] * t
        u, w = _cross(b[good], t) / fv.sq(size)[:, None], _cross(a[good], t) / fv.sq(size)[:, None]
        for _ in range(14):
            p, q = sides[0].gap(x), sides[1].gap(x)
            if float(np.maximum(np.abs(p), np.abs(q)).max()) <= 1e-13:
                break
            x = x - (p[:, None] * u - q[:, None] * w)
        good = good[(np.maximum(np.abs(p), np.abs(q)) <= _ONE) & (np.abs(sides[2].gap(x)) <= 3.0 * _ONE)]
    if not len(good):
        return none
    a, b, c, along, square = a[good], b[good], c[good], along[good], square[good]
    held = np.ones(len(good), dtype=bool)
    # How much of the first two's ways the third's is.
    k = np.asarray(fv.dot(_cross(c, b), along) / fv.sq(square))
    m = np.asarray(fv.dot(_cross(a, c), along) / fv.sq(square))
    off = np.abs(k) * sa[good] + np.abs(m) * sb[good] + sc[good]
    held &= 4.0 * off < square * np.minimum(np.minimum(np.abs(k), np.abs(m)), 1.0)
    for i, j in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
        rows = held & (k * i > 0.0) & (m * j > 0.0)
        if rows.any():
            whole = np.zeros(len(middle), dtype=bool)
            whole[good[rows]] = True
            # The first so far outside (or inside) and the second so far, the third is outside: not inside; and the other way about.
            one = ((names[0], i < 0.0), (names[1], j < 0.0), (names[2], True))
            none += [(("none", one), whole), (("none", tuple((n, not inside) for n, inside in one)), whole)]
    return none


def _round_a_point(normals: Array) -> set[tuple[bool, ...]]:
    """Every way of being inside or outside some planes through one point that there is a place of: by each line two of them
    cross in, both ways along it, all round it."""
    found: set[tuple[bool, ...]] = set()
    for i, j in combinations(range(len(normals)), 2):
        line = np.cross(normals[i], normals[j])
        size = float(fv.norm(line))
        if size <= 1e-6:
            continue
        for ray in (line / size, -line / size):
            along = fv.matmul(normals, ray)
            on = np.flatnonzero(np.abs(along) <= 1e-6)
            e = normals[i] / float(fv.norm(normals[i]))
            f = np.cross(ray, e)
            # Where each side through the line leaves it, and half way between each and the next.
            turn = np.sort(np.concatenate([fv.arctan2(-fv.matmul(normals[on], e), fv.matmul(normals[on], f)) + way for way in (0.0, math.pi)])
                           % (2.0 * math.pi))  # fmt: skip
            for t in ((turn + np.append(turn[1:], turn[0] + 2.0 * math.pi)) / 2.0).tolist():
                way = float(fv.cos(np.array([t]))[0]) * e + float(fv.sin(np.array([t]))[0]) * f
                inside = along < 0.0
                inside[on] = fv.matmul(normals[on], way) < 0.0
                found.add(tuple(inside.tolist()))
    return found


def _corners(cells: _Cells, sides: Sequence[_Side]) -> tuple[NDArray[np.bool_], Array]:
    """The cells where some sides all meet in one point, square enough to each other for how much they bend there, and
    where: any number of planes through it; or a few sides, any three of them so, or all through one line
    (:func:`_through_one`)."""
    count = len(cells.lo)
    found, places = np.zeros(count, dtype=bool), np.zeros((count, 3))
    flat = [side for side in sides if isinstance(side, _Flat)]
    if len(sides) < 3 or (len(flat) != len(sides) and len(sides) > _CORNERED):
        return found, places
    if len(flat) == len(sides):
        n, d = np.stack([side.n for side in flat]), np.array([side.d for side in flat])
        most = max(combinations(range(len(flat)), 3), key=lambda picked: abs(_square(n[list(picked)])))
        if abs(_square(n[list(most)])) < _APART:
            return found, places
        at = _meeting(n[list(most)], d[list(most)])
        if float(np.abs(fv.matmul(n, at) - d).max()) <= _ONE:
            found = np.all((at > cells.lo + _ROOM) & (at < cells.hi - _ROOM), axis=1)
        return found, places + at
    middle, half = cells.middle, cells.half
    each = [_one_of(side, middle, half) for side in sides]
    threes = list(combinations(range(len(sides)), 3))
    size = np.stack([np.abs(fv.dot(_cross(each[i][0], each[j][0]), each[k][0])) for i, j, k in threes], axis=1)
    spread = np.stack([np.max([each[n][1] for n in three], axis=0) for three in threes], axis=1)
    square = (size > _APART) & (spread < 0.05 * size)
    best = np.argmax(np.where(square, size, -1.0), axis=1)
    for t, three in enumerate(threes):
        good = np.flatnonzero(square[:, t] & (best == t))
        if not len(good):
            continue
        ways = np.stack([each[n][0][good] for n in three], axis=1)
        x = middle[good].copy()
        for _ in range(12):
            gaps = np.stack([sides[n].gap(x) for n in three], axis=1)
            x -= np.stack([_meeting(ways[j], gaps[j]) for j in range(len(good))])
        places[good] = x
        gaps = np.abs(np.stack([side.gap(x) for side in sides], axis=1)).max(axis=1)
        found[good] = (gaps <= _ONE) & np.all(np.abs(x - middle[good]) < half[good] - 10.0 * _ONE, axis=1)
    for t, three in enumerate(threes):
        rest = np.flatnonzero(found & ~square[:, t])
        if len(rest):
            some = [(each[n][0][rest], each[n][1][rest]) for n in three]
            held = _through_one([sides[n] for n in three], three, some, middle[rest], half[rest])
            found[rest] = np.any([rows for _, rows in held], axis=0) if held else False
    return found, places


def _touch(a: _Side, b: _Side, near: Array, alike: int) -> Array | None:
    """Where two sides touch near a place, facing against each other (``alike``: 1 where the part is inside both or
    outside both, -1 where it is inside one of them); None: they don't, or it isn't found. (A rounding's and its wall's
    touch too, running on into each other.)
    From place to place on the first, along how the gap from the other grows over it, by how that changes. (Neither is a
    letter's outline, which has no one way it faces.)"""
    none = np.zeros((1, 3))

    def on(x: Array) -> Array:
        for _ in range(3):
            x = x - a.gap(x)[:, None] * a.ways(x, none)[1][:1]
        return x

    def grows(x: Array) -> Array:
        n, m = a.ways(x, none)[1][:1], b.ways(x, none)[1][:1]
        return np.asarray(m - fv.dot(m, n)[:, None] * n)

    x = on(near[None, :])
    slope = grows(x)
    for _ in range(12):
        size = float(fv.norm(slope[0]))
        if size <= 1e-9:
            break
        way = slope / size
        step = 1e-3 * min(1.0, 100.0 * size)
        rate = (size - float(fv.dot(grows(on(x - step * way)), way)[0])) / step
        if abs(rate) <= 1e-9 or size / abs(rate) > 1.0:
            return None
        x = on(x - (size / rate) * way)
        slope = grows(x)
    if float(np.abs(a.gap(x))[0]) > _ONE or float(np.abs(b.gap(x))[0]) > _ONE or float(fv.norm(slope[0])) > 1e-6:
        return None
    if alike * float(fv.dot(a.ways(x, none)[1][:1], b.ways(x, none)[1][:1])[0]) > 0.0:
        return None
    return np.asarray(x[0])


def _cross(a: Array, b: Array) -> Array:
    """Each row's cross product with the other's (NumPy's own, without its set-up)."""
    (x, y, z), (u, v, w) = a.T, b.T
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], axis=1)


def _square(rows: Array) -> float:
    """The volume three ways make: none where they lie in a plane."""
    return float(fv.matmul(np.cross(rows[0], rows[1]), rows[2]))


def _meeting(n: Array, d: Array) -> Array:
    """Where three planes ``n x = d`` meet."""
    return np.asarray((d[0] * np.cross(n[1], n[2]) + d[1] * np.cross(n[2], n[0]) + d[2] * np.cross(n[0], n[1])) / _square(n))

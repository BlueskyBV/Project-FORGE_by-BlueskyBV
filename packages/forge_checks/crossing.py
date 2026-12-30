"""Where a rounding or a bevel runs along an edge on a curved face (V2-stage4b-0d1.md, 8): a boss's joint with a rod's side,
a hole's mouth on a ball. The oracle bounds what it leaves there by a zone round the edge and doesn't make its surface;
this finds where that surface is, at places all along the edge, for the check that measures it.

The edge is where two of the spec's own surfaces cross, each known exactly:
the face's (a rod's side, a bore's, a ball, a cone) and one of the item's own.
At a place on it, square to it:

- **rounded**, the ball that touches both: its middle as far from each as its
  radius, on the side the corner opens to (found by Newton's method on the two
  surfaces' own signed distances). What it leaves of the corner starts where
  the line from the edge to its middle leaves the ball;
- **bevelled**, the straight line between the two places ``size`` from the edge
  along each face.

Left out: a place where the item's own surface has a corner of its own (a
post's, where the walls either side are each rounded to the other); where
what is asked doesn't end on both faces (a mouth in a tube's wall thinner than
the ball reaches down); and one the spec's part says something else of (another
item is there).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .csg import Node, bound, leaves
from .csg import box as csg_box
from .place import RoundBall, RoundCone, RoundSide
from .shapes import Ball, Complement, Frame, Frustum, Round, Solid, patches
from .view import Side

__all__ = ["Crossed", "Section", "material", "sections"]

Array = NDArray[np.float64]
Vec = tuple[float, float, float]

#: How far apart the item's surface is tried for the edge, at most, in the box round where it may be: so many places each way.
_TRIED = 60
#: How near a place found on both surfaces is to each (mm), and in how many of Newton's steps.
_ON, _NEWTON = 1e-9, 12
#: The angle between the two faces, at least, and short of flat (its sine): less, and where the ball rests is ill told.
_OPEN = 0.15
#: How far along the edge, either way, the item's own surface is asked for a corner of its own, in how far the rounding
#: reaches along a face, at how many places; and how much its way out turns from one to the next at a corner, at least
#: (one round a third of the reach turns so too).
_BESIDE, _PLACES, _TURNS = 3.0, 30, 0.35
#: How much farther than where the roundings either side of a corner meet a place is from it.
_CLEAR = 1.1


class Classifies(Protocol):
    """What says which side of a part points are on: the oracle's (:meth:`.oracle.Oracle.classify`)."""

    def classify(self, points: Array) -> NDArray[np.int8]: ...


@dataclass(frozen=True)
class Crossed:
    """A rounding (``fillet``) or a bevel along where a copy's own solid (``own``) crosses a curved face, ``host`` the
    material behind that face; filling the corner outside both (a joint, ``fill``), or taking what is in the material
    outside the item (a cut's mouth). ``before``: the part made so far, without it. ``about``:
    the copy's point, and the way it goes."""

    item: str
    copy: int
    host: Solid
    own: Node
    size: float
    fillet: bool
    fill: bool
    before: Classifies
    about: tuple[Vec, Vec]


@dataclass(frozen=True)
class Section:
    """A place on the edge (``at``), and the way from it, square to it, along which the rounding's surface is met
    ``far`` on, ``rate`` more for each millimetre of its size, before ``end`` (the ball's middle, or as far past the
    bevel); on the way, first the side the rounding is on."""

    at: Vec
    way: Vec
    far: float
    rate: float
    end: float


def material(face: RoundSide | RoundBall | RoundCone) -> Solid:
    """The material behind a round side, a ball's surface or a cone's side, on past the face's ends."""
    at = face.placed_frame
    if isinstance(face, RoundBall):
        return Ball(at.origin, face.radius)
    axis = Frame.along(at.origin, at.n)
    if isinstance(face, RoundCone):
        return Frustum(axis, 0.0, face.length, face.start_radius, face.end_radius)
    solid = Round(axis, face.radius)
    return solid if face.outward else Complement(solid)


def _met(points: Array, solids: Sequence[Solid], levels: Sequence[float]) -> tuple[Array, Array]:
    """Points moved to where each of two solids is its level away (Newton's method, across the two), and how far off
    each ends."""
    x = points.copy()
    for _ in range(_NEWTON):
        gaps = np.stack([s.signed_distance(x) - level for s, level in zip(solids, levels, strict=True)], axis=1)
        if float(np.abs(gaps).max(initial=0.0)) <= _ON / 10:
            break
        n1, n2 = (s.nearest(x)[1] for s in solids)
        c = fv.dot(n1, n2)
        sine2 = np.maximum(1.0 - c * c, 1e-6)
        a = (gaps[:, 0] - c * gaps[:, 1]) / sine2
        b = (gaps[:, 1] - c * gaps[:, 0]) / sine2
        x = x - a[:, None] * n1 - b[:, None] * n2
    off = np.max([np.abs(s.signed_distance(x) - level) for s, level in zip(solids, levels, strict=True)], axis=0)
    return x, np.asarray(off)


def _edge(crossed: Crossed, box: tuple[Vec, Vec]) -> Iterator[Array]:
    """Places along the edge, those each of the item's own solids makes together."""
    lo, hi = (np.asarray(v) for v in box)
    step = float(fv.norm(hi - lo)) / _TRIED
    point, way = (np.asarray(v, dtype=np.float64) for v in crossed.about)
    for leaf in leaves(crossed.own):
        found = []
        for patch in patches(leaf, box[0], box[1]):
            counts = [min(_TRIED, max(9, math.ceil(size / step))) if math.isfinite(size) else 0 for size in patch.size]
            if not all(counts):
                continue
            u, v = np.meshgrid(*((np.arange(n) + 0.5) / n * size for n, size in zip(counts, patch.size, strict=True)))
            x, _, valid = patch.at(u.ravel(), v.ravel())
            reach = 1.5 * max(size / n for n, size in zip(counts, patch.size, strict=True))
            found.append(x[valid & (np.abs(crossed.host.signed_distance(x)) <= reach)
                           & np.all((x >= lo - reach) & (x <= hi + reach), axis=1)])  # fmt: skip
        near = np.concatenate(found) if found else np.zeros((0, 3))
        if not len(near):
            continue
        near, off = _met(near, (crossed.host, leaf), (0.0, 0.0))
        near = near[(off <= _ON) & (np.abs(bound(crossed.own, near)) <= 1e-7) & np.all((near >= lo) & (near <= hi), axis=1)]
        # Facing away from its axis: a tube's joint is round its outside, not its bore.
        away = near - point
        away = away - fv.matmul(away, way)[:, None] * way
        near = near[fv.dot(away, leaf.nearest(near)[1]) > 0.0]
        if len(near):
            yield near


class _Own(Solid):
    """An item's own solid, as one surface: the distance from it, and the way out of it, are its nearest part's."""

    def __init__(self, node: Node) -> None:
        self.node, self.parts = node, tuple(leaves(node))
        self.lo, self.hi = csg_box(node)

    def signed_distance(self, points: Array) -> Array:
        return bound(self.node, points)

    def nearest(self, points: Array) -> tuple[Array, Array]:
        d = bound(self.node, points)
        foot, way, unsaid = points.copy(), np.zeros_like(points), np.ones(len(points), dtype=bool)
        for part in self.parts:
            own = part.signed_distance(points)
            for sign in (1.0, -1.0):  # (what is taken away from it, inside out)
                rows = np.flatnonzero(unsaid & (np.abs(sign * own - d) <= 1e-12 + 1e-12 * np.abs(d)))
                if len(rows):
                    x, n = part.nearest(points[rows])
                    foot[rows], way[rows], unsaid[rows] = x, sign * n, False
        return foot, way


def _smooth(crossed: Crossed, own: Solid, x: Array, along: Array, reach: Array) -> NDArray[np.bool_]:
    """Whether a place is far enough along the edge from a corner of the item's own that the rounding there is its own:
    the rounding of the edge past a corner that turns by ``t`` meets this one's as far from it as they reach times
    ``tan(t/2)``. And whether the part made before the rounding has the edge there."""
    good = np.ones(len(x), dtype=bool)
    here = own.nearest(x)[1]
    for way in (-1.0, 1.0):
        last, turned = here, np.zeros(len(x), dtype=bool)
        for k in range(1, _PLACES + 1):
            far = _BESIDE * k / _PLACES
            now = own.nearest(x + (way * far * reach)[:, None] * along)[1]
            turned |= fv.norm(now - last, axis=1) > _TURNS
            half = np.minimum(fv.norm(now - here, axis=1) / 2, 0.999)  # the sine of half of what it turned
            good &= ~turned | (far - _BESIDE / _PLACES >= _CLEAR * half / np.sqrt(1.0 - half * half))
            last = now
    return np.asarray(good & (crossed.before.classify(x) == Side.ON))


def _surface(crossed: Crossed, own: Solid, x: Array, size: float) -> tuple[Array, Array, Array, Array, NDArray[np.bool_]]:
    """At places on the edge, for a rounding of this size: the way across it, how far along it its surface is met, how
    far on to ask, how far along a face it reaches, and whether it is there."""
    solids = (crossed.host, own)
    n1, n2 = (s.nearest(x)[1] for s in solids)
    c = fv.dot(n1, n2)
    # The corner opens out of the item, and out of the host's material (a joint) or into it (a mouth).
    open_ = 1.0 if crossed.fill else -1.0
    if crossed.fillet:
        levels = (open_ * size, size)
        sine2 = np.maximum(1.0 - c * c, 1e-6)
        a, b = (levels[0] - c * levels[1]) / sine2, (levels[1] - c * levels[0]) / sine2
        middle, off = _met(x + a[:, None] * n1 + b[:, None] * n2, solids, levels)
        way = middle - x
        far = np.asarray(fv.norm(way, axis=1))
        ends = [solid.nearest(middle)[0] for solid in solids]
        reach = np.maximum(*(fv.norm(end - x, axis=1) for end in ends))
        there = (off <= 1e-7) & (far > size)
        return way / np.maximum(far, 1e-12)[:, None], far - size, far, reach, there & _held(crossed, ends)
    # Along each face, square to the edge, from it: out of the other.
    edge = np.asarray(np.cross(n1, n2))
    edge = edge / np.maximum(fv.norm(edge, axis=1), 1e-12)[:, None]
    ends = []
    for solid, other, side in ((crossed.host, n2, 1.0), (own, n1, open_)):
        out = other - fv.dot(other, edge)[:, None] * edge
        up = solid.nearest(x)[1]
        along = side * (out - fv.dot(out, up)[:, None] * up)
        ends.append(_beside(solid, x, along / np.maximum(fv.norm(along, axis=1), 1e-12)[:, None], edge, size))
    middle = (ends[0] + ends[1]) / 2
    way = middle - x
    far = np.asarray(fv.norm(way, axis=1))
    return (way / np.maximum(far, 1e-12)[:, None], far, 2 * far, np.full(len(x), size),
            _held(crossed, ends) & (far > 1e-9))  # fmt: skip


def _held(crossed: Crossed, ends: Sequence[Array]) -> NDArray[np.bool_]:
    """Whether what rounds the edge ends on both faces, at places the part made before has them: a wall less deep than
    a ball reaches down it leaves the ball nothing to rest on there, and nothing says where it goes."""
    return np.asarray(np.logical_and.reduce([crossed.before.classify(end) == Side.ON for end in ends]))


def _beside(solid: Solid, x: Array, along: Array, edge: Array, size: float) -> Array:
    """The place of a solid's surface ``size`` from each place on it, square to the edge there, on the side of a way."""
    end = x + size * along
    for _ in range(_NEWTON):
        foot, _ = solid.nearest(end)
        way = foot - x
        way = way - fv.dot(way, edge)[:, None] * edge
        end = x + size * way / np.maximum(fv.norm(way, axis=1), 1e-12)[:, None]
    return np.asarray(end)


def sections(crossed: Crossed, box: tuple[Vec, Vec], keep: int) -> Iterator[Section]:
    """Up to ``keep`` places along the edge within a box, spread out, each with where the spec's rounding is met."""
    from .telling import spread

    found = []
    own = _Own(crossed.own)
    for x in _edge(crossed, box):
        n1, n2 = crossed.host.nearest(x)[1], own.nearest(x)[1]
        along = np.asarray(np.cross(n1, n2))
        sine = np.asarray(fv.norm(along, axis=1))
        good = np.flatnonzero(sine >= _OPEN)
        x, along = x[good], along[good] / sine[good][:, None]
        if not len(x):
            continue
        way, far, end, reach, there = _surface(crossed, own, x, crossed.size)
        more = 1e-3 * crossed.size
        far1, far2 = (_surface(crossed, own, x, crossed.size + by)[1] for by in (-more, more))
        rate = (far2 - far1) / (2 * more)
        there &= rate > 0.05
        there &= _smooth(crossed, own, x, along, reach)
        found.append(np.concatenate([x, way, np.stack([far, rate, end], axis=1)], axis=1)[there])
    every = np.concatenate(found) if found else np.zeros((0, 9))
    every = every[np.unique(np.round(every[:, :3], 6), axis=0, return_index=True)[1]]
    for row in every[spread(every[:, :3], keep)].tolist() if len(every) else ():
        yield Section((row[0], row[1], row[2]), (row[3], row[4], row[5]), row[6], row[7], row[8])

"""The judge's view of a STEP file read by Forge's own code (:mod:`~forge_checks.stepfile`).

It answers what the faces say, evaluated by :mod:`~forge_checks.stepgeom`:
points all over them, their normals out of the material, whether points are
near them, what they hold. It asks nothing of OpenCascade, so what
OpenCascade's writer and reader both had wrong shows here.

**A face** is the part of its surface within its loops. Each loop is
followed in space, its chords within :data:`_OFF` of its curves, each place
put down on the surface: how far the farthest is from it is how loosely the
face is held (``loose``). The loops are then drawn on a flat **chart** of the
surface where they close, whichever way the surface closes on itself: a plane
as it is; a cylinder's and a torus's tube's wall as a ring; a cone seen along
its axis; a ball from a point of it that isn't in the face
(stereographically); a B-spline by its own parameters. A place is in the face
where a line across the chart from it crosses the loops an odd number of
times. The loops run anticlockwise seen from outside the material: the area
they go round says so, and a face whose loops run the other way is refused.

**Refused**, with the reason (:class:`~forge_checks.part21.StepTextError`): a
file with another number of solids than one; a shell some edge of which isn't
used twice, once each way, or some corner of which isn't gone round by one ring
of faces; an edge farther from a face it bounds than the file says edges may
be; a loop round a B-spline surface or a torus's tube that closes on itself.

It doesn't say which side of the part a point is on, nor whether the surface
meets itself (:data:`~forge_checks.capabilities.QUESTIONS`): OpenCascade's
view of the file says both, and where every place of these faces is on the
spec's surface, and every place of the spec's on these (face accounting), the
surface is the spec's.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from forge_units import Interval
from numpy.typing import NDArray

from .part21 import StepTextError, StepUnreadError, about
from .stepfile import Edge, Face, Shell, Solid, Use, parts
from .stepgeom import (
    Circle,
    Cone,
    Cylinder,
    Placement,
    Plane,
    Revolved,
    Sphere,
    Spline,
    SplineSurface,
    Surface,
    Swept,
    Torus,
)
from .view import (
    Box,
    Capability,
    Coverage,
    Crossings,
    EdgeFacts,
    FaceFacts,
    Joins,
    Side,
    Topology,
)

__all__ = ["StepView", "open_step"]

Array = NDArray[np.float64]
Index = NDArray[np.int64]

#: How far a loop's chords may stray from its curves (mm).
_OFF = 2e-5
#: How far a B-spline's surface may be from what the spec means (mm): a rounding along a curved edge, or a bevel there, is
#: fitted, and no nearer to it than the program that made it came (Forge asks for 0.00001 mm, and holds the exact part to
#: what each of its faces came to; the file doesn't say. OpenCascade's, by a corner where two roundings meet on a cone,
#: dips 0.000024 mm into it).
_FITTED = 5e-5
#: The most chords an edge is followed by.
_MOST_CHORDS = 40_000
#: How far beyond what the file says an edge may be from a face it bounds (mm): what its numbers' last digits lose.
_ROUNDED = 1e-7
#: How far a place moved may be from where it should be (mm): the rounding of the motion's own sums.
_TURNED = 1e-11
#: The shares of a coverage's radius: a cell's half diagonal; how near a loop a cell's middle is left out; how far apart
#: the loops' own points are.
_CELL, _BESIDE, _ALONG = 0.55, 0.05, 0.4
#: Nearer to an edge than this (mm), a point's side isn't told by it: its chords stray from it.
_TOO_NEAR = 1e-3
#: How square to an edge's two normals together a point may be and its side be told by them.
_UNSURE = 0.02
#: Cells of a face looked at together first: so many each way.
_BLOCK = 16
#: Between how many and how many places along an edge its faces are looked at beside it, and how far into a face how it
#: curves is told by its normals (mm).
_LEAST, _MOST, _NEXT = 8, 64, 1e-5


def open_step(data: bytes, name: str | None = None) -> StepView:
    """The view of the one solid a file writes (of the part of this name, where it has several)."""
    found = parts(data)
    if name is None:
        if len(found) != 1:
            raise StepTextError(f"the file has {len(found)} parts: {sorted(found)}")
        name = next(iter(found))
    if name not in found:
        raise StepTextError(f"the file has no part {name!r}: {sorted(found)}")
    solids = found[name]
    if len(solids) != 1:
        raise StepTextError(f"{name!r} is {len(solids)} solids, not one")
    return StepView(solids[0])


class StepView:
    """One solid as its file writes it (see the module's docstring)."""

    source = "step-text"
    capabilities = frozenset({Capability.CLASSIFY, Capability.COVERAGE, Capability.DISTANCE, Capability.VOLUME, Capability.JOINS})

    def __init__(self, solid: Solid) -> None:
        self.solid = solid
        for shell in solid.shells:
            _whole(shell)
        self._sides = [_Side(face, solid.uncertainty + _ROUNDED) for face in solid.faces]

    # --- what it doesn't say ------------------------------------------------------------
    def crossings(self, origins: Array, directions: Array) -> Crossings:
        raise NotImplementedError("a STEP file's own reading casts no rays")

    def topology(self) -> Topology:
        raise NotImplementedError("a STEP file's own reading doesn't say whether its surface meets itself")

    def faces(self) -> Sequence[FaceFacts]:
        raise NotImplementedError("a STEP file's own reading gives no faces' facts")

    def edges(self) -> Sequence[EdgeFacts]:
        raise NotImplementedError("a STEP file's own reading gives no edges' facts")

    def moved(self, rows: tuple[tuple[float, float, float], ...], shift: tuple[float, float, float]) -> _Moved:
        """The same moved by the rigid motion ``p -> R p + shift`` (the part turned back as it was drafted)."""
        return _Moved(self, np.array(rows, dtype=np.float64), np.array(shift, dtype=np.float64))

    # --- what it does ---------------------------------------------------------------------
    def bounds(self) -> Box:
        return self.box_along(np.eye(3), np.zeros(3))

    def box_along(self, ways: Array, shift: Array) -> Box:
        """How far it reaches along three square unit ways, each ``shift`` further."""
        found = [side.reaches(ways) for side in self._sides]
        lo, hi = np.min([a for a, _ in found], axis=0), np.max([b for _, b in found], axis=0)
        return Box(_t3(lo + shift), _t3(hi + shift))

    def coverage(self, radius: float, within: Box | None = None) -> Coverage:
        lo, hi = (None, None) if within is None else (np.asarray(within.lo) - radius, np.asarray(within.hi) + radius)
        met = [k for k, side in enumerate(self._sides)
               if lo is None or hi is None or bool(np.all(side.lo - side.room <= hi) and np.all(side.hi + side.room >= lo))]
        if not met:
            none = np.zeros((0, 3))
            return Coverage(none, none, np.zeros(0, dtype=np.int64), np.zeros(0), float(radius))
        found = [self._sides[k].cover(radius, within) for k in met]
        patch = np.repeat(np.array(met, dtype=np.int64), [len(p) for p, _, _ in found])
        return Coverage(np.concatenate([p for p, _, _ in found]), np.concatenate([n for _, n, _ in found]), patch,
                        np.concatenate([t for _, _, t in found]), float(radius))  # fmt: skip

    def near(self, points: Array, tolerances: Array) -> NDArray[np.bool_]:
        """Whether each point is within its tolerance of the surface."""
        left = np.arange(len(points), dtype=np.int64)
        found = np.zeros(len(points), dtype=bool)
        for side in self._sides:
            most = float(tolerances[left].max(initial=0.0))
            some = left[fv.in_box(points[left], side.lo - most - side.room, side.hi + most + side.room)]
            if len(some):
                found[some] = side.near(points[some], tolerances[some])
                left = left[~found[left]]
        return found

    def distance(self, points: Array) -> Array:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return self._nearest(points)[0]

    def classify(self, points: Array) -> NDArray[np.int8]:
        """Each point's side, by the surface's nearest place to it (:meth:`_nearest`).

        Where that is a corner, or the edge of a cusp, it says nothing sure of the side. But no point nearer to this one
        than that place is on the other side: so one of the points round it, nine tenths as far off, whose own nearest
        place is another, is asked instead. What is out of the box all of it is in is out of it."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        found = np.full(len(points), Side.OUT, dtype=np.int8)
        lo, hi = (f([getattr(s, a) + sign * (s.room + 1e-3) for s in self._sides], axis=0)
                  for f, a, sign in ((np.min, "lo", -1.0), (np.max, "hi", 1.0)))  # fmt: skip
        some = fv.in_box(points, lo, hi)
        found[some] = self._told(points[some], 2)
        return found

    def _told(self, points: Array, again: int) -> NDArray[np.int8]:
        gap, found = self._nearest(points)
        for ways in (_WAYS[:6], _WAYS[6:]) if again else ():  # (most are told the first way tried)
            left = np.flatnonzero((found == Side.UNKNOWN) & (gap > _TOO_NEAR))
            if not len(left):
                break
            round_ = (points[left, None, :] + 0.9 * gap[left, None, None] * ways[None, :, :]).reshape(-1, 3)
            said = self._told(round_, again - 1).reshape(len(left), len(ways))
            sure = (said == Side.IN) | (said == Side.OUT)
            some = sure.any(axis=1)
            found[left[some]] = said[some, np.argmax(sure[some], axis=1)]
        return found

    @cached_property
    def _rims(self) -> list[_Rim]:
        """Every edge once, followed, with the two faces' normals out of the material along it, added up."""
        found: dict[int, tuple[Array, Array]] = {}
        for side in self._sides:
            for loop, uses in zip(side.loops, side.face.loops, strict=True):
                normals = side.normals(loop.u, loop.v)
                for use, (a, b) in zip(uses, pairwise((*loop.starts, len(loop.points))), strict=True):
                    row = np.arange(a, b + 1) % len(loop.points)
                    row = row if use.forward else row[::-1]
                    points, out = found.get(use.edge.number, (loop.points[row], np.zeros((len(row), 3))))
                    found[use.edge.number] = points, out + normals[row]
        return [_Rim(points, out) for points, out in found.values()]

    def joins(self) -> Joins:
        """How the two faces of each edge meet, at from :data:`_LEAST` to :data:`_MOST` places along it."""
        return self._joins

    @cached_property
    def _joins(self) -> Joins:
        edges = {use.edge.number: use.edge for side in self._sides for loop in side.face.loops for use in loop}
        shares, places = {}, {}
        for number, edge in edges.items():
            count = min(max(edge.curve.steps(edge.first, edge.last, _OFF), _LEAST), _MOST)
            shares[number] = np.arange(count + 1) / count
            places[number] = (edge.curve.points(edge.at(shares[number])), _going(edge, shares[number]))
        #: At each edge, each of its faces' normals, ways into it and bends.
        found: dict[int, list[tuple[Array, Array, Array]]] = defaultdict(list)
        for side in self._sides:
            for loop in side.face.loops:
                for use in loop:
                    points, way = places[use.edge.number]
                    found[use.edge.number].append(side.beside(use, points, way if use.forward else -way, shares[use.edge.number]))
        out: list[tuple[Array, ...]] = []
        for number, ((n, into, bend), (m, _, other)) in found.items():
            points = places[number][0]
            # Going into the one face from an inside corner is going out from the other.
            turn = 2.0 * fv.arctan2(fv.norm(n - m, axis=1), fv.norm(n + m, axis=1))
            turn = np.where(fv.dot(into, m) > 0.0, -turn, turn)
            out.append((points, np.full(len(points), number, dtype=np.int64), np.stack([n, m], axis=1), turn, np.stack([bend, other], axis=1)))
        return Joins(*(np.concatenate(each) for each in zip(*out, strict=True)))

    def _nearest(self, points: Array) -> tuple[Array, NDArray[np.int8]]:
        """How far each point is from the surface, and which side of it the point is on where its nearest place says so.

        In a face, the face's normal there says so; on an edge, the sum of its two faces' normals (the point is off the
        edge between the two, or past it from the wedge of air between them); on an edge's end nothing does."""
        gap = np.full(len(points), math.inf)
        found = np.full(len(points), Side.UNKNOWN, dtype=np.int8)
        asked: list[tuple[_Side | _Rim, Array, Array]] = [
            *((s, s.lo - s.room, s.hi + s.room) for s in self._sides), *((r, r.lo, r.hi) for r in self._rims)]  # fmt: skip
        lo, hi = np.stack([a for _, a, _ in asked]), np.stack([b for _, _, b in asked])
        each = max(1, 4_000_000 // len(asked))
        for start in range(0, len(points), each):
            p = points[start : start + each]
            low, high = _from_boxes(p, lo, hi)
            # Some place of the surface is in each box: none need be asked farther off than the box all of whose places
            # are nearest.
            best = high.min(axis=1) + 1e-9
            said = found[start : start + each]
            for k, (part, _, _) in enumerate(asked):
                some = np.flatnonzero(low[:, k] < best)
                if not len(some):
                    continue
                far, side = part.nearest(p[some])
                nearer = far < best[some]
                best[some[nearer]], said[some[nearer]] = far[nearer], side[nearer]
            gap[start : start + each] = best
        return gap, found

    def volume(self) -> Interval:
        """What its faces go round: the divergence theorem's sum over them (:meth:`_Side.swept_from`)."""
        return self._volume

    @cached_property
    def _volume(self) -> Interval:
        box = self.bounds()
        middle = (np.asarray(box.lo) + np.asarray(box.hi)) / 2.0
        found = [side.swept_from(middle) for side in self._sides]
        total, off = sum(v for v, _ in found), sum(o for _, o in found)
        return Interval(total - off, total + off)


class _Moved:
    """A view moved: what is asked is asked of it where it was."""

    source = StepView.source
    capabilities = StepView.capabilities

    def __init__(self, view: StepView, rows: Array, shift: Array) -> None:
        self.view, self.rows, self.shift = view, rows, shift

    def moved(self, rows: tuple[tuple[float, float, float], ...], shift: tuple[float, float, float]) -> _Moved:
        turn = np.array(rows, dtype=np.float64)
        return _Moved(self.view, np.asarray(fv.matmul(turn, self.rows)), np.asarray(fv.matmul(turn, self.shift) + np.array(shift)))

    def _back(self, points: Array) -> Array:
        return np.asarray(fv.matmul(np.asarray(points, dtype=np.float64).reshape(-1, 3) - self.shift, self.rows))

    def _on(self, points: Array) -> Array:
        return np.asarray(fv.matmul(points, self.rows.T))

    crossings, topology, faces, edges = StepView.crossings, StepView.topology, StepView.faces, StepView.edges

    def joins(self) -> Joins:
        found = self.view.joins()
        normals = self._on(found.normals.reshape(-1, 3))
        length = fv.norm(normals, axis=1)[:, None]
        return Joins(self._on(found.points) + self.shift, found.edge,
                     np.where(length > 0.0, normals / np.where(length > 0.0, length, 1.0), 0.0).reshape(-1, 2, 3),
                     found.turn, found.bends)  # fmt: skip

    def bounds(self) -> Box:
        return self.view.box_along(self.rows, self.shift)

    def volume(self) -> Interval:
        return self.view.volume()

    def classify(self, points: Array) -> NDArray[np.int8]:
        return self.view.classify(self._back(points))

    def distance(self, points: Array) -> Array:
        return self.view.distance(self._back(points))

    def near(self, points: Array, tolerances: Array) -> NDArray[np.bool_]:
        return self.view.near(self._back(points), tolerances)

    def coverage(self, radius: float, within: Box | None = None) -> Coverage:
        there = None
        if within is not None:  # what holds the box where it was
            a, b = np.asarray(within.lo), np.asarray(within.hi)
            corners = self._back(np.array([[(a, b)[i][0], (a, b)[j][1], (a, b)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]))
            there = Box(_t3(corners.min(axis=0)), _t3(corners.max(axis=0)))
        found = self.view.coverage(radius, there)
        points = self._on(found.points) + self.shift
        some = np.arange(len(points)) if within is None else fv.in_box(
            points, np.asarray(within.lo) - 2.0 * radius, np.asarray(within.hi) + 2.0 * radius)  # fmt: skip
        normals = self._on(found.normals[some])
        return Coverage(points[some], normals / fv.norm(normals, axis=1)[:, None], found.patch[some],
                        found.tolerance[some] + _TURNED, found.radius)  # fmt: skip


@dataclass(frozen=True, eq=False)
class _Rim:
    """An edge followed: its points, and the normals out of the material of its two faces there, added up."""

    points: Array
    out: Array

    @cached_property
    def lo(self) -> Array:
        return np.asarray(self.points.min(axis=0))

    @cached_property
    def hi(self) -> Array:
        return np.asarray(self.points.max(axis=0))

    def nearest(self, points: Array) -> tuple[Array, NDArray[np.int8]]:
        """How far each point is from it, and the side of the material that says (:meth:`StepView._nearest`)."""
        a, d = self.points[:-1], np.diff(self.points, axis=0)
        gap, k, t = _to_chords(points, a, d)
        off = points - a[k] - t[:, None] * d[k]
        up = fv.dot(off, self.out[k] + t[:, None] * (self.out[k + 1] - self.out[k]))
        side = np.where(up > 0.0, np.int8(Side.OUT), np.int8(Side.IN))
        ends = ((k == 0) & (t <= 0.0)) | ((k == len(a) - 1) & (t >= 1.0))
        side[ends | (np.abs(up) <= _UNSURE * gap) | (gap <= _TOO_NEAR)] = Side.UNKNOWN
        return gap, side


def _to_chords(points: Array, a: Array, d: Array) -> tuple[Array, Index, Array]:
    """How far each point is from the nearest of these chords, which that is, and what share of the way along it."""
    gap, which, share = np.full(len(points), math.inf), np.zeros(len(points), dtype=np.int64), np.zeros(len(points))
    long = np.maximum(fv.dot(d, d), 1e-300)
    each = max(1, 2_000_000 // len(a))
    for k in range(0, len(points), each):
        to = points[k : k + each, None, :] - a[None, :, :]
        t = np.clip(fv.dot(to, d[None, :, :]) / long, 0.0, 1.0)
        left = to - t[:, :, None] * d[None, :, :]
        far = fv.dot(left, left)
        row = np.argmin(far, axis=1)
        at = np.arange(len(row))
        gap[k : k + each], which[k : k + each], share[k : k + each] = np.sqrt(far[at, row]), row, t[at, row]
    return gap, which, share


def _from_boxes(p: Array, lo: Array, hi: Array) -> tuple[Array, Array]:
    """From each point, how far each box's nearest place is, and its farthest."""
    near, far = np.zeros((len(p), len(lo))), np.zeros((len(p), len(lo)))
    for k in range(3):
        below, above = lo[None, :, k] - p[:, None, k], p[:, None, k] - hi[None, :, k]
        near += fv.sq(np.maximum(np.maximum(below, above), 0.0))
        far += fv.sq(np.maximum(np.abs(below), np.abs(above)))
    return np.sqrt(near), np.sqrt(far)


def _t3(a: Array) -> tuple[float, float, float]:
    return float(a[0]), float(a[1]), float(a[2])


def _whole(shell: Shell) -> None:
    """That a shell is closed: each edge used twice, once each way, and each corner gone round by one ring of faces (or
    by several that a face is in each of: two of its loops touch there)."""
    uses: dict[int, list[bool]] = defaultdict(list)
    #: At each corner, the edges its faces come in by and go out by, as each of its loops passes it, and which face.
    passed: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for face in shell.faces:
        for loop in face.loops:
            for one, after in zip(loop, (*loop[1:], *loop[:1]), strict=True):
                uses[one.edge.number].append(one.forward)
                passed[one.end.one.number].append((2 * one.edge.number + one.forward, 2 * after.edge.number + (not after.forward), face.number))
    for number, ways in uses.items():
        if sorted(ways) != [False, True]:
            raise StepTextError(f"#{number}: an edge of #{shell.number} is used {len(ways)} times, not once each way")
    for number, turns in passed.items():
        # An edge's end at a corner is where one face comes in by it and its neighbour goes out by it: followed from
        # face to face, all of them must be one ring. (An edge's end: twice its number, and one more where the edge runs
        # into the corner.)
        left = {come: (go, on) for come, go, on in turns}
        rings: list[set[int]] = []
        while left:
            first, (at, on) = left.popitem()
            ring = {on}
            while at != first and at in left:
                at, on = left.pop(at)
                ring.add(on)
            if at != first:
                raise StepTextError(f"#{number}: the faces round a corner of #{shell.number} don't make a ring")
            for other in [r for r in rings if r & ring]:
                rings.remove(other)
                ring |= other
            rings.append(ring)
        if len(rings) != 1:
            raise StepTextError(f"#{number}: the faces round a corner of #{shell.number} make {len(rings)} rings, not one")


def _followed(edge: Edge) -> Array:
    """Points along an edge from its start to its end, chords between them within :data:`_OFF` of it."""
    count = min(edge.curve.steps(edge.first, edge.last, _OFF), _MOST_CHORDS)
    points = edge.curve.points(edge.at(np.arange(count + 1) / count))
    points[0], points[-1] = edge.start.at, edge.end.at
    return points


def _farthest(edge: Edge, ways: Array) -> Array:
    """Where a round edge reaches farthest along some ways, where that is on it."""
    curve = edge.curve
    if not isinstance(curve, Circle):
        return np.zeros((0, 3))
    a, b = curve.a * fv.matmul(ways, curve.at.x), curve.b * fv.matmul(ways, curve.at.y)
    t = np.concatenate([fv.arctan2(b, a), fv.arctan2(-b, -a)])
    lo, hi = sorted((edge.first, edge.last))
    t = lo + (t - lo) % (2.0 * math.pi)
    return curve.points(t[t <= hi])


# ----------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------
class _Chart:
    """Where a face's places are on a flat chart of its surface (see the module's docstring); the way round the chart
    that is anticlockwise seen along the surface's normal from its tip (1, or -1 where it is clockwise); and how many
    times as far as a loop's chords stray from its curves in space they may stray on the chart, measured in space."""

    turned = 1.0
    strays = 1.0

    def __call__(self, p: Array, u: Array, v: Array) -> tuple[Array, Array]:
        return u, v


class _Ring(_Chart):
    """A surface that closes on itself round an axis, its angle ``u``: a ring, ``v`` its way out."""

    turned = -1.0

    def __init__(self, r: float, lo: float, strays: float) -> None:
        self.r, self.lo, self.strays = r, lo, strays

    def __call__(self, p: Array, u: Array, v: Array) -> tuple[Array, Array]:
        s, c = fv.sincos(u)
        out = np.maximum(self.r + v - self.lo, 0.0)  # (farther back than the ring's middle: none of it is there)
        return out * c, out * s


class _Seen(_Chart):
    """A cone, seen along its axis: what is past its point, on its other half, behind all of it."""

    def __init__(self, cone: Cone, r: float) -> None:
        self.cone, self.half = cone, math.copysign(1.0, r)
        self.strays = math.sqrt(1.0 + 1.0 / (cone.slope * cone.slope))  # (along its side, for so much across its axis)
        # Out from the axis its height grows with its slope: the ring's way, turned where it is wider lower down; and
        # where the face is past the cone's point, its other half.
        self.turned = -1.0 if (cone.slope > 0.0) == (r > 0.0) else 1.0

    def __call__(self, p: Array, u: Array, v: Array) -> tuple[Array, Array]:
        x, y, _ = self.cone.at.local(p)
        there = (self.cone.r + v * self.cone.slope) * self.half < -1e-7
        return np.where(there, 1e9, x), np.where(there, 1e9, y)


class _Globe(_Chart):
    """A ball, from a point of it ``pole`` (a unit vector from its middle): each place where the line from the pole through
    it meets the plane across the middle. The loops are ``clear`` of the pole by so much of the ball's radius."""

    turned = -1.0

    def __init__(self, ball: Sphere, pole: Array, clear: float) -> None:
        self.at, self.r = Placement.of(ball.at.o, pole, None), ball.r
        # A straight line of the chart is a circle of the ball through the pole: no smaller across than its chord there.
        self.strays = 1.0 + 2.0 / max(clear, 1e-3)

    def __call__(self, p: Array, u: Array, v: Array) -> tuple[Array, Array]:
        x, y, z = self.at.local(p)
        there = self.r - z <= 1e-9 * self.r  # the pole itself: as far out as there is
        over = 1.0 / np.where(there, 1.0, self.r - z)
        return np.where(there, 1e9, x * over), np.where(there, 1e9, y * over)


_NONE = np.zeros(0)
_TURN = 2.0 * math.pi
#: The ways a point's side is asked round it: along the axes first, then between two of them, and three.
_WAYS = np.array(sorted(((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if a or b or c),
                        key=lambda way: sum(map(abs, way))), dtype=np.float64)  # fmt: skip
_WAYS /= fv.norm(_WAYS, axis=1)[:, None]
#: How many places round a ball, and from pole to pole, are looked at for how far a face of it goes.
_BALL = (48, 25)
#: The points of a ball its chart is tried from, in turn: until one isn't in the face, the farthest from its loops first.
_POLES = np.array([(a, b, c) for a in range(-3, 4) for b in range(-3, 4) for c in range(-3, 4) if max(abs(a), abs(b), abs(c)) == 3],
                  dtype=np.float64)  # fmt: skip


class _Loops:
    """Closed polygons on a chart: which places they go round."""

    def __init__(self, polygons: Sequence[tuple[Array, Array]]) -> None:
        self.a0 = np.concatenate([a for a, _ in polygons])
        self.b0 = np.concatenate([b for _, b in polygons])
        self.a1 = np.concatenate([np.roll(a, -1) for a, _ in polygons])
        self.b1 = np.concatenate([np.roll(b, -1) for _, b in polygons])

    @property
    def area(self) -> float:
        """What they go round anticlockwise."""
        return float((self.a0 * self.b1 - self.a1 * self.b0).sum()) / 2.0

    def hold(self, a: Array, b: Array) -> NDArray[np.bool_]:
        """Whether a line from each place along the first way crosses them an odd number of times."""
        order = np.argsort(b, kind="stable")
        ranked = b[order]
        lo, hi = np.minimum(self.b0, self.b1), np.maximum(self.b0, self.b1)
        first, last = np.searchsorted(ranked, lo, "left"), np.searchsorted(ranked, hi, "left")
        odd = np.zeros(len(a), dtype=np.int64)
        many = last - first
        ends = np.cumsum(many)
        start = 0
        while start < len(many):  # some sides at a time: each against every place level with it
            done = int(ends[start - 1]) if start else 0
            stop = max(int(np.searchsorted(ends, done + 4_000_000, "right")), start + 1)
            count = many[start:stop]
            side = np.repeat(np.arange(start, stop), count)
            row = np.repeat(first[start:stop], count) + np.arange(len(side)) - np.repeat(np.cumsum(count) - count, count)
            at = order[row]
            share = (b[at] - self.b0[side]) / (self.b1[side] - self.b0[side])
            beyond = self.a0[side] + share * (self.a1[side] - self.a0[side]) > a[at]
            odd += np.bincount(at[beyond], minlength=len(a))
            start = stop
        return np.asarray(odd % 2 == 1)


# ----------------------------------------------------------------------
# A face
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class _Loop:
    """A loop followed: its points (the last joined to the first), their feet's parameters on the surface, and which of
    them each of its edges starts at."""

    points: Array
    u: Array
    v: Array
    starts: tuple[int, ...]
    #: Each point's place along its edge's curve, and the next's along the same.
    t: Array
    to: Array


class _Side:
    """A face, as it is asked about."""

    def __init__(self, face: Face, allowed: float) -> None:
        self.face = face
        self.surface = face.surface
        self.sign, self.allowed = 1.0 if face.same else -1.0, allowed
        self.loops = [self._loop(loop) for loop in face.loops]
        points = np.concatenate([loop.points for loop in self.loops])
        feet = np.concatenate([self.surface.along(loop.u, loop.v)[0] for loop in self.loops])
        #: How far its loops are from its surface.
        self.loose = float(fv.norm(points - feet, axis=1).max())
        if not self.loose <= allowed:
            raise StepTextError(f"#{face.number}: an edge is {self.loose:.3g} mm from the {self.surface.kind} it bounds, "
                                f"where the file says {allowed - _ROUNDED:.3g} at most")  # fmt: skip
        for place in face.places:
            at = place.at[None, :]
            if not float(fv.norm(self.surface.along(*self.surface.params(at))[0] - at, axis=1)[0]) <= allowed:
                raise StepTextError(f"#{place.number}: a place said to be in #{face.number} isn't on its {self.surface.kind}")
        self.around: list[tuple[float, float]] = []
        for k in (0, 1):
            self.around.append(self._range(k))
        try:
            self.chart, self.held = self._charted()
        except ValueError as error:
            raise about(face.number, error) from None
        self._widen()
        self.surface = self.surface.over((self.around[0], self.around[1]))
        self.lo, self.hi = self.reaches(np.eye(3))
        self._fitted = isinstance(self.surface, SplineSurface) or (
            isinstance(self.surface, Revolved) and isinstance(self.surface.curve, Spline))  # fmt: skip
        #: How far beyond that box a place of it may be: its loops' curves stray from their chords, and a B-spline's
        #: middle's farthest is only looked for.
        self.room = 1e-3 + float((self.hi - self.lo).max()) / 100.0 if isinstance(self.surface, _LOOKED_FOR) else _OFF

    def reaches(self, ways: Array) -> tuple[Array, Array]:
        """How far along each of some square unit ways it reaches: the least, and the most."""
        points = np.concatenate([loop.points for loop in self.loops])
        size = float((points.max(axis=0) - points.min(axis=0)).max())
        reached = np.concatenate([points, self._beyond_its_loops(size, ways),
                                  *(_farthest(use.edge, ways) for loop in self.face.loops for use in loop)])  # fmt: skip
        along = fv.matmul(reached, ways.T)
        return np.asarray(along.min(axis=0)), np.asarray(along.max(axis=0))

    def _loop(self, uses: Sequence[Use]) -> _Loop:
        points, us, vs, ts, tos = [], [], [], [], []
        found = []
        for use in uses:
            p, *feet = _along_edge(use.edge, self.face.on, self.surface)
            found.append((p, feet) if use.forward else (p[::-1], [(u[::-1], v[::-1]) for u, v in feet]))
        for k, (use, (p, feet)) in enumerate(zip(uses, found, strict=True)):
            t = use.edge.at(np.arange(len(p)) / (len(p) - 1))
            t = t if use.forward else t[::-1]
            u, v = feet[0]
            if len(feet) > 1:  # where its surface closes on itself: at the end of it the edge before comes from, or after goes on to
                beside = [(found[k - 1][1], -1, 0), (found[(k + 1) % len(found)][1], 0, -1)]
                near = next(((n, a, b) for n, a, b in beside if len(n) == 1), None)
                if near is None:
                    raise StepUnreadError(f"#{self.face.number}: a face closed both ways on a B-spline surface isn't read")
                (((x, y),), a, b) = near
                u, v = min(feet, key=lambda f: abs(float(f[0][b] - x[a])) + abs(float(f[1][b] - y[a])))
            points.append(p[:-1])
            us.append(u[:-1])
            vs.append(v[:-1])
            ts.append(t[:-1])
            tos.append(t[1:])
        starts = np.cumsum([0, *(len(p) for p in points[:-1])]).tolist()
        return _Loop(np.concatenate(points), np.concatenate(us), np.concatenate(vs), tuple(starts), np.concatenate(ts),
                     np.concatenate(tos))  # fmt: skip

    def _beyond_its_loops(self, size: float, ways: Array) -> Array:
        """Its places that may reach farther along some ways than its loops do. Of a face straight one way (a
        plane's, a cylinder's, a cone's, an extrusion's) none does: along each straight line of it the farthest is an
        end, on a loop."""
        surface = self.surface
        if isinstance(surface, Sphere | Torus):
            ways = np.concatenate([ways, -ways])
            x, y, z = (fv.matmul(ways, a) for a in (surface.at.x, surface.at.y, surface.at.z))
            u, across = fv.arctan2(y, x), fv.hypot(x, y)
            if isinstance(surface, Sphere):
                v = fv.arctan2(z, across)
            else:  # where its normal runs that way: on its far side, and on its near one
                u, v = np.concatenate([u, u + math.pi]), np.concatenate([fv.arctan2(z, across), fv.arctan2(z, -across)])
        elif isinstance(surface, _LOOKED_FOR):
            u, v = self._cells(max(size / 100.0, 1e-3), None)
        else:
            return np.zeros((0, 3))
        u, v = self._round(u, 0), self._round(v, 1)
        p = surface.along(u, v)[0]
        return p[self.holds(p, u, v)]

    # --- how far its parameters go, and its chart ------------------------------------------
    def _range(self, k: int, more: Array = _NONE, room: float = 0.0) -> tuple[float, float]:
        """From where to where its loops' parameter goes (and some ``more`` of its places', ``room`` round each): round,
        all but the widest gap between their places."""
        period = self.surface.around[k]
        values = np.concatenate([*(loop.u if k == 0 else loop.v for loop in self.loops), more - room, more + room])
        if period is None:
            return float(values.min()), float(values.max())
        ranked = np.sort(values % period)
        gaps = np.append(np.diff(ranked), ranked[0] + period - ranked[-1])
        widest = int(np.argmax(gaps))
        start = float(ranked[(widest + 1) % len(ranked)])
        return start, start + period - float(gaps[widest])

    def _widen(self) -> None:
        """Its parameters' ranges, where it goes on past its loops' places: all the way round, where it closes; and on a
        ball, whose loops needn't go round the poles it holds, nor say which side of them it is, as far as it is found."""
        surface = self.surface
        if not isinstance(surface, Sphere):
            for k in (0, 1):
                period = surface.around[k]
                if period is not None and self._closes(k):
                    self.around[k] = self.around[k][0], self.around[k][0] + period
            return
        across, up = _BALL
        u, v = (w.ravel() for w in np.meshgrid(np.arange(across) * _TURN / across, np.linspace(-_TURN / 4, _TURN / 4, up),
                                               indexing="ij"))  # fmt: skip
        held = self.holds(surface.along(u, v)[0], u, v)
        self.around[0] = self._range(0, u[held], _TURN / across)
        self.around[1] = self._range(1, v[held], _TURN / 2.0 / (up - 1))

    def _closes(self, k: int) -> bool:
        """Whether it may go all round its surface: its loops' places leave no gap round it wider than between two next
        to each other."""
        period = float(self.surface.around[k] or 0.0)
        lo, hi = self.around[k]
        widest = 0.0
        for loop in self.loops:
            x = loop.u if k == 0 else loop.v
            widest = max(widest, float(np.abs((np.roll(x, -1) - x + period / 2.0) % period - period / 2.0).max()))
        return lo + period - hi <= 1.5 * widest + 1e-9

    def _params(self, p: Array) -> tuple[Array, Array]:
        """The parameters of each point's foot, each round to where the face's go from."""
        u, v = self.surface.params(p)
        return self._round(u, 0), self._round(v, 1)

    def _feet(self, p: Array) -> list[tuple[Array, Array]]:
        """The same of each of its feet, where the surface has more than one."""
        return [(self._round(u, 0), self._round(v, 1)) for u, v in self.surface.feet(p)]

    def _round(self, x: Array, k: int) -> Array:
        period = self.surface.around[k]
        if period is None:
            return x
        lo, hi = self.around[k]
        middle = (lo + hi) / 2.0  # each within half a turn of the middle of the face's
        return np.asarray(middle + (x - middle + period / 2.0) % period - period / 2.0)

    def _charted(self) -> tuple[_Chart, _Loops]:
        surface = self.surface
        if isinstance(surface, Sphere):
            return self._globe(surface)
        chart: _Chart
        if isinstance(surface, Cone) and self._pointed():
            v = np.concatenate([loop.v for loop in self.loops])
            across = surface.r + v * surface.slope
            chart = _Seen(surface, float(across[int(np.argmax(np.abs(across)))]))
        else:
            if surface.around[1] is not None and self._closes(1):
                raise StepUnreadError("a face all round a torus's tube isn't read")
            chart = _Chart()
            if surface.around[0] is not None and self._closes(0):
                fast, slow, _ = self._speeds()
                lo, hi = self.around[1]
                # A chord of a circle round it strays from it as its radius is: on the ring that grows with v, on a
                # torus or a cone it may not (a dome's rounded foot, 1.5 mm from its axis less at the ring's far edge).
                u, v = (w.ravel() for w in np.meshgrid(np.linspace(*self.around[0], 17), np.linspace(lo, hi, 65), indexing="ij"))
                wide = fv.norm(surface.along(u, v)[1], axis=1)
                over = (fast + slow * (v - lo)) / np.maximum(wide, 1e-3 * fast)
                chart = _Ring(fast / slow, lo, 1.02 * max(1.0, float(over.max())))
        loops = self._drawn(chart)
        if not loops.area * chart.turned * self.sign > 0.0:
            raise ValueError("its loops run round it the wrong way")
        return chart, loops

    def _pointed(self) -> bool:
        """Whether a cone's face holds its point: a loop runs to it, or they go round it one more time one way than the
        other."""
        surface = self.surface
        assert isinstance(surface, Cone)
        across = np.abs(surface.r + np.concatenate([loop.v for loop in self.loops]) * surface.slope)
        turns = [(np.roll(loop.u, -1) - loop.u + _TURN / 2.0) % _TURN - _TURN / 2.0 for loop in self.loops]
        round_ = sum(float(t.sum()) for t in turns)
        return bool(across.min() <= 1e-6 * across.max()) or abs(round_) > _TURN / 2.0

    def _drawn(self, chart: _Chart) -> _Loops:
        return _Loops([chart(loop.points, self._round(loop.u, 0), self._round(loop.v, 1)) for loop in self.loops])

    def _globe(self, ball: Sphere) -> tuple[_Chart, _Loops]:
        points = np.concatenate([loop.points for loop in self.loops])
        out = (points - ball.at.o) / ball.r
        poles = _POLES / fv.norm(_POLES, axis=1)[:, None]
        clear = np.array([float((1.0 - fv.matmul(out, pole)).min()) for pole in poles])
        for k in np.argsort(-clear, kind="stable").tolist():
            chart = _Globe(ball, poles[k], math.sqrt(2.0 * max(float(clear[k]), 0.0)))
            loops = self._drawn(chart)
            # From a point of the face itself, what the loops go round is the rest of the ball, the other way.
            if clear[k] > 1e-6 and loops.area * chart.turned * self.sign > 0.0:
                return chart, loops
        raise ValueError("its loops run round it the wrong way")

    def holds(self, p: Array, u: Array, v: Array) -> NDArray[np.bool_]:
        """Whether each place of the surface (its point, its parameters) is in the face."""
        return self.held.hold(*self.chart(p, u, v))

    # --- points all over it -----------------------------------------------------------------
    def _speeds(self) -> tuple[float, float, bool]:
        """At most how far a place moves for its parameters' change, each way, in the face; and whether the two ways are
        square to each other."""
        (u0, u1), (v0, v1) = self.around
        surface = self.surface
        if isinstance(surface, Plane):
            return 1.0, 1.0, True
        if isinstance(surface, Cylinder):
            return surface.r, 1.0, True
        if isinstance(surface, Cone):
            across = max(abs(surface.r + v * surface.slope) for v in (v0, v1))
            return across, math.sqrt(1.0 + surface.slope * surface.slope), True
        if isinstance(surface, Torus):
            return surface.big + surface.r, surface.r, True
        if isinstance(surface, SplineSurface):
            net_u, net_v = surface._nets[1], surface._nets[2]
            if surface.weights is None:
                return float(fv.norm(net_u, axis=2).max()), float(fv.norm(net_v, axis=2).max()), False
        u, v = (w.ravel() for w in np.meshgrid(np.linspace(u0, u1, 65), np.linspace(v0, v1, 65), indexing="ij"))
        _, du, dv = surface.along(u, v)
        return 1.25 * float(fv.norm(du, axis=1).max()), 1.25 * float(fv.norm(dv, axis=1).max()), False

    def _cells(self, radius: float, within: Box | None) -> tuple[Array, Array]:
        """The middles of cells over the face's parameters, no place of a cell farther from its middle than
        :data:`_CELL` of the radius: those in the face."""
        (u0, u1), (v0, v1) = self.around
        fast_u, fast_v, square = self._speeds()
        wide = 2.0 * _CELL * radius * (math.sqrt(0.5) if square else 0.5)
        nu = max(1, math.ceil((u1 - u0) * fast_u / wide))
        nv = max(1, math.ceil((v1 - v0) * fast_v / wide))
        du, dv = (u1 - u0) / nu, (v1 - v0) / nv
        found: list[tuple[Array, Array]] = []
        for i, j in self._blocks(nu, nv, du, dv, within):
            u, v = u0 + (i + 0.5) * du, v0 + (j + 0.5) * dv
            held = self.holds(self.surface.along(u, v)[0], u, v)
            found.append((u[held], v[held]))
        if not found:
            return np.zeros(0), np.zeros(0)
        return np.concatenate([u for u, _ in found]), np.concatenate([v for _, v in found])

    def _blocks(self, nu: int, nv: int, du: float, dv: float, within: Box | None) -> Iterator[tuple[Array, Array]]:
        """Cells by their places along each way, some at a time: only those of blocks that may come near ``within``."""
        i, j = (w.ravel() for w in np.meshgrid(np.arange(0, nu, _BLOCK), np.arange(0, nv, _BLOCK), indexing="ij"))
        if within is not None:
            (u0, _), (v0, _) = self.around
            fast_u, fast_v, _ = self._speeds()
            wide, tall = np.minimum(_BLOCK, nu - i) * du, np.minimum(_BLOCK, nv - j) * dv
            middle = self.surface.along(u0 + i * du + wide / 2.0, v0 + j * dv + tall / 2.0)[0]
            reach = (wide * fast_u + tall * fast_v) / 2.0
            gap = np.maximum(np.maximum(np.asarray(within.lo) - middle, middle - np.asarray(within.hi)), 0.0)
            near = fv.norm(gap, axis=1) <= reach
            i, j = i[near], j[near]
        each = 4096
        for k in range(0, len(i), each):
            a = (i[k : k + each, None, None] + np.arange(_BLOCK)[None, :, None]) + np.zeros((1, 1, _BLOCK), dtype=np.int64)
            b = (j[k : k + each, None, None] + np.arange(_BLOCK)[None, None, :]) + np.zeros((1, _BLOCK, 1), dtype=np.int64)
            real = (a < nu) & (b < nv)
            yield a[real].astype(np.float64), b[real].astype(np.float64)

    def cover(self, radius: float, within: Box | None) -> tuple[Array, Array, Array]:
        """Points such that every place of it (near ``within``) is within ``radius`` of one; the normals out of the material
        there; and how far each may be from the true surface."""
        u, v = self._cells(radius, within)
        p, du, dv = self.surface.along(u, v)
        beside, bu, bv = self._bounding(_ALONG * radius)
        if within is not None:
            some = fv.in_box(p, np.asarray(within.lo) - radius, np.asarray(within.hi) + radius)
            p, u, v, du, dv = p[some], u[some], v[some], du[some], dv[some]
            # (Farther out than its places: each of those is told by what of its edges is near it.)
            some = fv.in_box(beside, np.asarray(within.lo) - 2.0 * radius, np.asarray(within.hi) + 2.0 * radius)
            beside, bu, bv = beside[some], bu[some], bv[some]
        clear = ~_close(p, beside, _BESIDE * radius)
        # Between two of those a place may be nearer an edge than its chords are: on their side of it, and not the face's.
        by = np.flatnonzero(clear & _close(p, beside, _ALONG * radius))
        clear[by] = self._well_within(u[by], v[by], du[by], dv[by])
        q, qu, qv = self.surface.along(bu, bv)
        points = np.concatenate([p[clear], q])
        normals = self._unit(np.concatenate([du[clear], qu]), np.concatenate([dv[clear], qv]))
        real = normals.any(axis=1)
        # An edge may be as far from where its faces meet as the file says, along them too.
        loose = np.maximum(fv.norm(beside - q, axis=1), self.allowed)
        near = max(_FITTED, self.allowed) if self._fitted else 1e-9
        held = np.concatenate([np.full(int(clear.sum()), near), np.maximum(loose, near) + 1e-9])
        return points[real], normals[real], held[real]

    def _well_within(self, u: Array, v: Array, du: Array, dv: Array) -> NDArray[np.bool_]:
        """Whether places of the face, with the surface's ways there, are farther from its edges than its chords stray."""
        found = np.ones(len(u), dtype=bool)
        far = 2.0 * _OFF * self.chart.strays
        step_u, step_v = (far / np.maximum(fv.norm(way, axis=1), 1e-9) for way in (du, dv))
        for i, j in ((-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)):
            at = u + i * step_u, v + j * step_v
            found &= self.holds(self.surface.along(*at)[0], *at)
        return found

    def _unit(self, du: Array, dv: Array) -> Array:
        """The normal out of the material, from the surface's two ways at each place: none at a cone's point or a ball's
        pole."""
        normals = np.cross(du, dv)
        long = fv.norm(normals, axis=1)
        real = long > 1e-12 * max(float(long.max(initial=0.0)), 1e-300)
        return np.asarray(np.where(real[:, None], self.sign * normals / np.where(real, long, 1.0)[:, None], 0.0))

    def normals(self, u: Array, v: Array) -> Array:
        """The normal out of the material at each place."""
        _, du, dv = self.surface.along(u, v)
        return self._unit(du, dv)

    def beside(self, use: Use, points: Array, way: Array, shares: Array) -> tuple[Array, Array, Array]:
        """At places along one of its edges, gone along the ``way`` it goes round the face: its normal out of the
        material, the way square to the edge into it, and how it curves going that way (:class:`~.view.Joins`)."""
        feet = _feet_along(use.edge, self.face.on, self.surface, points, shares)[0]
        u, v = self._round(feet[0], 0), self._round(feet[1], 1)
        _, du, dv = self.surface.along(u, v)
        n = self._unit(du, dv)
        into = np.cross(n, way)  # (its loops run anticlockwise seen from outside)
        long = fv.norm(into, axis=1)
        into = np.where(long[:, None] > 0.5, into / np.where(long > 0.5, long, 1.0)[:, None], 0.0)
        # The step along each of the surface's two ways that makes one of _NEXT that way.
        a, b, c = fv.dot(du, du), fv.dot(du, dv), fv.dot(dv, dv)
        p, q, over = fv.dot(into, du), fv.dot(into, dv), a * c - b * b
        real = over > 1e-12 * a * c
        over = np.where(real, over, 1.0)
        su, sv = (np.where(real, _NEXT * x / over, 0.0) for x in (c * p - b * q, a * q - b * p))
        one, two = (self.normals(u + k * su, v + k * sv) for k in (1.0, 2.0))
        bend = fv.dot((4.0 * one - two - 3.0 * n) / (2.0 * _NEXT), into)
        return n, into, np.where(real, bend, 0.0)

    def _bounding(self, apart: float) -> tuple[Array, Array, Array]:
        """Its loops' points, no two next to each other farther than ``apart``, and their feet's parameters."""
        points, us, vs = [], [], []
        for loop, uses in zip(self.loops, self.face.loops, strict=True):
            p, u, v = loop.points, self._round(loop.u, 0), self._round(loop.v, 1)
            gaps = fv.norm(np.roll(p, -1, axis=0) - p, axis=1)
            along = np.concatenate([[0.0], np.cumsum(gaps)])
            count = max(3, math.ceil(float(along[-1]) / (apart / 2.0)))
            # Of the points it is followed by, the first past each step; where those are farther apart, more between.
            wanted = np.arange(count) * (float(along[-1]) / count)
            row = np.unique(np.minimum(np.searchsorted(along, wanted), len(p) - 1))
            points.append(p[row])
            us.append(u[row])
            vs.append(v[row])
            far = np.flatnonzero(gaps > apart / 2.0)
            if len(far):
                many = np.ceil(gaps[far] / (apart / 2.0)).astype(np.int64)
                which = np.repeat(far, many)
                share = (np.arange(len(which)) - np.repeat(np.cumsum(many) - many, many)) / np.repeat(many, many)
                t = loop.t[which] + share * (loop.to[which] - loop.t[which])
                # Each on its edge's own curve, and its foot found from there.
                more = np.zeros((len(which), 3))
                starts = np.array(loop.starts)
                of = np.searchsorted(starts, which, side="right") - 1
                for k in np.unique(of).tolist():
                    more[of == k] = uses[k].edge.curve.points(t[of == k])
                mu, mv = self._params(more)
                points.append(more)
                us.append(mu)
                vs.append(mv)
        return np.concatenate(points), np.concatenate(us), np.concatenate(vs)

    # --- whether points are near it -----------------------------------------------------------
    def near(self, points: Array, tolerances: Array) -> NDArray[np.bool_]:
        found = np.zeros(len(points), dtype=bool)
        by = np.zeros(len(points), dtype=bool)
        for u, v in self._feet(points):
            feet = self.surface.along(u, v)[0]
            gap = fv.norm(points - feet, axis=1)
            # Its loops are on its surface but for how loosely they are held: a point farther off than that is near
            # neither.
            some = np.flatnonzero(gap <= tolerances + self.loose)
            by[some] = True
            found[some[self.holds(feet[some], u[some], v[some]) & (gap[some] <= tolerances[some])]] = True
        rest = np.flatnonzero(by & ~found)
        if len(rest):  # beside a loop, whose chords stray from it by so much, on the chart to its other side
            found[rest] = self._from_loops(points[rest]) <= tolerances[rest] + self.allowed + _OFF * (1.0 + self.chart.strays)
        return found

    def nearest(self, points: Array) -> tuple[Array, NDArray[np.int8]]:
        """How far each point is from its foot where that is in the face (else no nearer than anything), and which side
        of the face the point is on there."""
        best, said = np.full(len(points), math.inf), np.full(len(points), Side.UNKNOWN, dtype=np.int8)
        for u, v in self._feet(points):
            feet, du, dv = self.surface.along(u, v)
            off = points - feet
            gap = fv.norm(off, axis=1)
            up = fv.dot(off, self._unit(du, dv))
            # (A foot on a B-spline surface's own end is no foot: the way to it isn't square to the surface.)
            square = np.abs(up) >= (1.0 - 1e-6) * gap
            some = np.flatnonzero((square | (gap <= self.allowed)) & (gap < best))
            some = some[self.holds(feet[some], u[some], v[some])]
            best[some] = gap[some]
            said[some] = np.where(gap[some] <= self.allowed, Side.ON, np.where(up[some] > 0.0, Side.OUT, Side.IN))
        return best, said

    def _from_loops(self, points: Array) -> Array:
        """How far each point is from its loops' chords."""
        a = np.concatenate([loop.points for loop in self.loops])
        d = np.concatenate([np.roll(loop.points, -1, axis=0) for loop in self.loops]) - a
        return _to_chords(points, a, d)[0]

    # --- what it holds -------------------------------------------------------------------------
    def swept_from(self, origin: Array) -> tuple[float, float]:
        """What the solid between a point and the face holds (less than nought where the face looks towards the point):
        their sum over a closed shell is what it goes round, whatever the point (the divergence theorem). And at most
        how far off that is.

        A third of its places' ``x . n`` summed over it: taken along its loops alone, by Green's and Stokes's theorems.
        The vector area is half the sum of ``x`` crossed with its change; what a round face adds to that has no part
        along one of its parameters, so its sum over the other is read off a loop's places as they pass.
        """
        surface = self.surface
        area = np.zeros(3)
        along = 0.0
        length = 0.0
        for loop in self.loops:
            p = loop.points - origin
            q = np.roll(p, -1, axis=0)
            area += np.cross(p, q).sum(axis=0) / 2.0
            length += float(fv.norm(q - p, axis=1).sum())
            along += self._round_the_loop(loop, origin)
        at = surface.at.o - origin if isinstance(surface, _PLACED) else np.zeros(3)
        if isinstance(surface, Revolved):
            at = surface.o - origin
        if isinstance(surface, Cone):
            at = at - surface.r / surface.slope * surface.at.z  # its point: every place's way from it lies in it
        reach = float(np.max(np.abs(np.stack([self.lo, self.hi]) - origin)))
        off = 2.0 * (reach + float(fv.norm(at))) * length * (_OFF * self.chart.strays + self.loose)
        return (float(fv.matmul(at, area)) + along) / 3.0, off / 3.0

    def _round_the_loop(self, loop: _Loop, origin: Array) -> float:
        surface = self.surface
        if isinstance(surface, Plane | Cone):
            return 0.0
        if isinstance(surface, Sphere):
            a, b = self.chart(loop.points, loop.u, loop.v)
            a1, b1 = np.roll(a, -1), np.roll(b, -1)
            # A place of the ball is seen from its pole (4 r² / (1 + a² + b²)²) times as large as on the chart.
            over = 2.0 / (1.0 + fv.sq((a + a1) / 2.0) + fv.sq((b + b1) / 2.0))
            return surface.r * surface.r * surface.r * self.chart.turned * float((over * (a * b1 - a1 * b)).sum())
        if isinstance(surface, SplineSurface):
            u, v = loop.u, loop.v
            return float((self._up_to((u + np.roll(u, -1)) / 2.0, (v + np.roll(v, -1)) / 2.0, origin) * (np.roll(v, -1) - v)).sum())
        u, v = loop.u, (loop.v + np.roll(loop.v, -1)) / 2.0
        du = np.roll(u, -1) - u
        if isinstance(surface, Swept):
            c, d = surface.curve.along(u + du / 2.0)
            return -float((v * fv.dot(c - origin, np.cross(d, surface.d)) * du).sum())
        du = (du + math.pi) % (2.0 * math.pi) - math.pi
        if isinstance(surface, Cylinder):
            return -surface.r * surface.r * float((v * du).sum())
        v = self._round(v, 1)
        if isinstance(surface, Revolved):
            # What a place adds, seen from the axis, is the same all the way round it: summed along the curve first.
            start = self.around[1][0]
            wide = (v - start) / (2.0 * _PANELS)
            whole = np.zeros(len(v))
            for panel in range(_PANELS):
                for x, w in _GAUSS:
                    p, pu, pv = surface.along(np.zeros(len(v)), start + wide * (2.0 * panel + 1.0 + x))
                    whole += w * wide * fv.dot(p - surface.o, np.cross(pu, pv))
            return -float((whole * du).sum())
        assert isinstance(surface, Torus)
        big, r = surface.big, surface.r
        s, c = fv.sincos(v)
        whole = r * ((big * big + r * r) * s + big * r * (v / 2.0 + s * c / 2.0) + r * big * v)
        return -float((whole * du).sum())

    def _up_to(self, u: Array, v: Array, origin: Array) -> Array:
        """A B-spline's ``x . (Su x Sv)`` summed over its first parameter from where it starts to each ``u``, at each
        ``v``: by Gauss's five places in each of its knots' spans."""
        surface = self.surface
        assert isinstance(surface, SplineSurface)
        (lo, _), _ = surface.spans
        breaks = np.unique(surface.knots[0])
        found = np.zeros(len(u))
        for a, b in pairwise(breaks[breaks >= lo].tolist()):
            top = np.minimum(u, b)
            some = np.flatnonzero(top > a)
            wide = (top[some] - a) / 2.0
            for x, w in _GAUSS:
                p, su, sv = surface.along(a + wide * (1.0 + x), v[some])
                found[some] += w * wide * fv.dot(p - origin, np.cross(su, sv))
        return found


_PLACED = (Plane, Cylinder, Cone, Sphere, Torus)
#: The surfaces whose farthest places are looked for all over a face.
_LOOKED_FOR = (SplineSurface, Revolved)
#: Into how many stretches a turned curve is cut to be summed along.
_PANELS = 16
#: Gauss's five places between -1 and 1, and their weights.
_GAUSS = ((0.0, 128.0 / 225.0), (0.5384693101056831, 0.47862867049936647), (-0.5384693101056831, 0.47862867049936647),
          (0.906179845938664, 0.23692688505618908), (-0.906179845938664, 0.23692688505618908))  # fmt: skip


#: By how much a round curve's parameter may be another's: none, a turn on, a turn back.
_TURNS = (0.0, _TURN, -_TURN)


def _going(edge: Edge, shares: Array) -> Array:
    """Which way an edge goes from its start to its end, at these shares of it: unit."""
    _, way = edge.curve.walked(edge.at(shares))
    way = way * (1.0 if edge.last > edge.first else -1.0)
    return np.asarray(way / np.maximum(fv.norm(way, axis=1), 1e-300)[:, None])


def _along_edge(edge: Edge, on: int, surface: Surface) -> tuple[Any, ...]:
    """An edge followed from its start to its end, and the parameters of its feet on a surface (:func:`_feet_along`)."""
    points = _followed(edge)
    return points, *_feet_along(edge, on, surface, points, np.arange(len(points)) / (len(points) - 1))


def _feet_along(edge: Edge, on: int, surface: Surface, points: Array, shares: Array) -> list[tuple[Array, Array]]:
    """The parameters on a surface of the feet of an edge's points at these shares of the way from its start: once, or,
    where the surface closes on itself along it, at each end of it."""
    if isinstance(surface, SplineSurface):
        t = edge.at(shares)
        feet = []
        for flat in edge.flat.get(on, ()):
            # Its curve there goes along with the one in space, whose circle's parameter it may take a turn on or back.
            some = np.array([0, len(t) // 2, len(t) - 1])
            off = []
            for turn in _TURNS if edge.curve.period is not None else (0.0,):
                at = flat.points(t[some] + turn)
                off.append((float(fv.norm(surface.along(at[:, 0], at[:, 1])[0] - points[some], axis=1).max()), turn))
            at = flat.points(t + min(off, key=lambda o: o[0])[1])
            feet.append(surface.settled(points, at[:, 0], at[:, 1]))
        if feet:
            return feet
    return [surface.params(points)]


def _close(p: Array, q: Array, reach: float) -> NDArray[np.bool_]:
    """Whether some of ``q`` is within ``reach`` of each of ``p``; some up to twice as far away are said so too."""
    if not len(p) or not len(q):
        return np.zeros(len(p), dtype=bool)
    lo = np.minimum(p.min(axis=0), q.min(axis=0)) - 2.0 * reach
    many = np.floor((np.maximum(p.max(axis=0), q.max(axis=0)) - lo) / reach).astype(np.int64) + 3
    if float(many[0]) * float(many[1]) * float(many[2]) > 2.0 ** 62:
        raise ValueError("a face too large for how finely it is covered")
    cells = np.floor((q - lo) / reach).astype(np.int64)
    taken = np.unique((cells[:, 0] * many[1] + cells[:, 1]) * many[2] + cells[:, 2])
    mine = np.floor((p - lo) / reach).astype(np.int64)
    found = np.zeros(len(p), dtype=bool)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                key = ((mine[:, 0] + i) * many[1] + mine[:, 1] + j) * many[2] + mine[:, 2] + k
                row = np.minimum(np.searchsorted(taken, key), len(taken) - 1)
                found |= taken[row] == key
    return found

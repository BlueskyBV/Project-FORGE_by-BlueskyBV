"""The edges of the spec's own shape, found without building it (docs/V2-stage4b-0d1.md, 16).

A rule that names edges ("every outside edge of the top", "the edges round
the bore's mouth") is resolved on something built or drawn; the judge holds
it to the spec's own shape. This finds that shape's edges from the oracle's
exact solids: every one, each with the surfaces that meet in it, which way it
turns, its places in order, and the corners it ends at.

It starts as :mod:`.euler` does: the part's box is cut into cells until what
is in each is simple.

- No two of the part's surfaces meet in it: no edge. For two surfaces to meet
  in a cell, both must be at nought somewhere in it together; how far each is
  from the cell's middle, and how little its normal turns over the cell, say
  where that could be.
- Two of them meet, square enough to each other for how much they turn there:
  across the way they cross, the two are at nought together at one place at
  most, so one curve goes through. Any other surface of the part's in the cell
  goes along that curve too (a rounding and the wall it runs on into meet
  where the rounding's own bound does), or meets none of them there.
- Several meet in one point: a corner.

So no edge is missed, however short. Each curve is then followed from cell to
cell, each place found by Newton's method, until it closes or comes to a
corner; every cell it goes through is ticked off, and a cell left over starts
another. Round one place of each edge the part is asked which of the ways out
are material: less than half, an outside edge; more, an inside one; and where
the two faces there have one normal, a smooth one.

It is compiled (``native/forge_numeric_native/src/edges.rs``), a cell at a time and some hundred times as fast; this
says what it does, computes it where no library is, and is held to it (``tests/test_v2_checks_edges.py``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import combinations

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from . import compiled
from .csg import Node
from .euler import (
    _MOST,
    _ONE,
    _ROOM,
    _ROUND,
    _SMALLEST,
    Made,
    NotToldError,
    TouchingError,
    _beside,
    _Cells,
    _Count,
    _cross,
    _Flat,
    _here,
    _left,
    _meeting,
    _one_of,
    _Outline,
    _Side,
    _Sides,
    _square,
    _touch,
    _tried,
    _untold,
    _written,
)

__all__ = ["Corner", "Edge", "Edges", "edges"]

Array = NDArray[np.float64]
Index = NDArray[np.int64]
Rows = NDArray[np.bool_]

#: The least sine of the angle between two surfaces that are taken to cross, and how much of it their normals may turn by
#: in a cell for the curve there to be one.
_SQUARE, _TURNS = 1e-6, 0.3
#: Two faces whose normals along an edge differ by less than this (radians) run on smoothly into each other.
_SMOOTH = math.radians(0.01)
#: How many ways round an edge the part is asked, and round a corner for the curves that leave it.
_WAYS, _ROUND_IT = 720, 360
#: How near an edge, of how far off it may be asked.
_RINGS = (1.0, 0.1, 0.01, 0.001)
#: The least volume three normals make at a corner, and how much smaller than the cells looked at alone one may be that is
#: taken for a corner though they make less.
_CORNER, _TINY = 0.005, 1e-3
#: Surfaces that pass nearer than this (mm) to one place meet there.
_BAND = 1e-6
#: How many times as far from a corner as a way out of it is found it is asked again which surfaces go along it.
_ALONG = 4.0
#: How far from where two surfaces touch it is asked how the one turns from the other (mm).
_OFF = 1e-3
#: After how many cells one left is asked whether two surfaces touch along a line in it.
_LOOKED = 4000


@dataclass(frozen=True, eq=False)
class Corner:
    """Where edges end: a place, and the numbers of the surfaces through it."""

    at: Array
    sides: tuple[int, ...]


@dataclass(frozen=True, eq=False)
class Edge:
    """A curve two of the shape's faces meet in."""

    #: The numbers of the surfaces of its two faces (:attr:`Edges.sides`), and those of all that go along it.
    faces: tuple[int, int]
    through: tuple[int, ...]
    #: ``outside`` (less than half of what is round it is material), ``inside`` or ``smooth``; and the angle between its
    #: faces' normals half way along it (radians).
    turn: str
    angle: float
    #: Places along it, in order, each on both surfaces to 1e-9 mm; closed, the first follows the last.
    points: Array
    closed: bool
    #: The numbers of the corners it ends at (:attr:`Edges.corners`).
    ends: tuple[int, int] | None
    #: Of each of its two faces, whether its surface's own way out (:meth:`Edges.facing`) is out of the material there.
    out: tuple[bool, bool] = (True, True)

    @property
    def length(self) -> float:
        rows = np.concatenate([self.points, self.points[:1]]) if self.closed else self.points
        return float(fv.norm(rows[1:] - rows[:-1], axis=1).sum())


@dataclass(frozen=True, eq=False)
class Edges:
    """A shape's edges and corners, and its surfaces."""

    edges: tuple[Edge, ...]
    corners: tuple[Corner, ...]
    sides: tuple[_Side, ...]

    def facing(self, side: int, points: Array) -> Array:
        """The way one of the surfaces faces at places on it, of its own two."""
        return _facing(self.sides[side], points)


def edges(steps: Sequence[tuple[Node, bool]], lo: Sequence[float], hi: Sequence[float]) -> Edges:
    """The edges of what these steps make in order (a solid, whether it is added or taken away), all of it within a box;
    raises :class:`~.euler.NotToldError` where they can't be told."""
    sides = _Sides()
    made = tuple((adds, sides.made(node)) for node, adds in steps)
    a, b = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    size = float((b - a).max())
    every, folds = _folded(sides.each)
    write = partial(_put, every, len(sides.each), folds, made)
    why = NotToldError("nothing was tried")
    for more in _ROUND:
        room = np.array(more) * size + 0.01
        try:
            told = compiled.edges(write, (a - room, b + room * 1.0179, a - 1.0, b + 1.0), size, _MOST)
            if told is not None:
                if isinstance(told[0], int):
                    raise _why(told[0], told[1])
                return _read(told[0], told[1], every)
            cells = _Meets(sides.each, size)
            one = np.ones(1, dtype=np.int64)
            cells.add(_Cells((a - room)[None, :], (b + room * 1.0179)[None, :], one, one * cells.number(_left((False, made), {}))))
            cells.run()
            return _Walk(cells, made, a - 1.0, b + 1.0).edges()
        except TouchingError:
            raise
        except NotToldError as error:
            why = error
    raise why


#: Why the edges aren't told, by the numbers the library says it by (those below them are :func:`.euler._untold`'s).
_WHY = {
    5: "an edge goes on past the part from {}",
    6: "an edge at {} doesn't end where it is told to",
    7: "an edge by {} changes along its way",
    8: "two lines of letters cross at {}",
    9: "an edge isn't followed from the corner at {}",
    10: "an edge isn't followed on from {}",
    11: "an edge from {} never ends",
    12: "the part touches itself along an edge at {}",
    13: "what face is by an edge at {} isn't told",
}


def _why(kind: int, at: Array) -> NotToldError:
    return NotToldError(_WHY[kind].format(_place(at))) if kind in _WHY else _untold(kind, at)


def _folded(sides: Sequence[_Side]) -> tuple[list[_Side], dict[int, Array]]:
    """The sides, a plane across each corner of the letters' outlines among them after them, and where those corners are."""
    folds = {n: _folds(side) for n, side in enumerate(sides) if isinstance(side, _Outline)}
    return [*sides, *(fold for _, each in folds.values() for fold in each)], {n: at for n, (at, _) in folds.items()}


def _put(every: Sequence[_Side], own: int, folds: Mapping[int, Array], made: Sequence[tuple[bool, Made]],
         w: compiled.Writer) -> None:  # fmt: skip
    """The sides and the steps as the library reads them."""
    w.ints.append(len(every))
    for side in every:
        side.write(w)
    w.ints += [own, len(folds)]
    for n, at in folds.items():
        w.ints += [n, len(at)]
        w.put(*at.ravel().tolist())
    w.ints.append(len(made))
    for adds, of in made:
        w.ints.append(int(adds))
        _written(of, w)


def _read(ints: Index, floats: Array, every: Sequence[_Side]) -> Edges:
    """What the library found."""
    numbers, at = iter(ints.tolist()), 0

    def places(count: int) -> Array:
        nonlocal at
        at += 3 * count
        return floats[at - 3 * count : at].reshape(-1, 3)

    many, count = next(numbers), next(numbers)
    corners = []
    for _ in range(many):
        sides = tuple(next(numbers) for _ in range(next(numbers)))
        corners.append(Corner(places(1)[0], sides))
    found = []
    for _ in range(count):
        a, b, turn, closed, first, last, p, q, long, along = (next(numbers) for _ in range(10))
        through = tuple(next(numbers) for _ in range(along))
        angle = float(floats[at])
        at += 1
        found.append(Edge((a, b), through, ("smooth", "outside", "inside")[turn], angle, places(long), bool(closed),
                          None if first < 0 else (first, last), (bool(p), bool(q))))  # fmt: skip
    return Edges(tuple(found), tuple(corners), tuple(every))


# ----------------------------------------------------------------------
# What meets in each cell
# ----------------------------------------------------------------------
class _Meets(_Count):
    """The box cut into cells until what meets in each is simple: a curve, a corner, or nothing."""

    def __init__(self, sides: Sequence[_Side], size: float) -> None:
        every, folds = _folded(sides)
        super().__init__(every, size)
        #: By a letters' outline's number, where it turns a corner (in its frame, (n, 2)), and a plane across each corner's
        #: edge, which goes along no face of the part: the edge is where the outline crosses it.
        self.folds = folds
        #: By the surfaces along each: a place on it in every cell one goes through.
        self.curves: dict[tuple[int, ...], list[Array]] = {}
        self.corners: list[Corner] = []
        #: Those of them where two surfaces touch.
        self.touches: list[Corner] = []

    def add(self, cells: _Cells) -> None:
        super().add(cells.some(np.flatnonzero(cells.free.all(axis=1))))

    def look(self, cells: _Cells) -> None:
        done = np.zeros(len(cells.lo), dtype=bool)
        size = cells.half.max(axis=1)
        for number in np.unique(cells.steps).tolist():
            found = self.faces(number)
            if found is None:
                continue
            mine = np.flatnonzero(cells.steps == number)
            if isinstance(found, bool) or (len(found) < 2 and not any(n in self.folds for n in found)):
                done[mine] = True
                continue
            done[mine] = self.meet(cells.some(mine), list(found))
            for within, holds in ((8.0 * self.near, _beside), (self.near, _here)):
                left = mine[~done[mine] & (size[mine] < within)]
                if not len(left):
                    continue
                for here, rows in holds(cells.some(left), self.names[number], self.sides).items():
                    told = self.faces(number, here) if here else None
                    if told is None:
                        continue
                    if isinstance(told, bool) or (len(told) < 2 and not any(n in self.folds for n in told)):
                        done[left[rows]] = True
                    elif len(told) < len(found):
                        done[left[rows]] = self.meet(cells.some(left[rows]), list(told))
        rest = cells.some(~done)
        if len(rest.lo):
            if float(rest.half.max(axis=1).min()) < _SMALLEST:
                raise _untold(3, rest.middle[int(np.argmin(rest.half.max(axis=1)))])
            self._cut(rest, [()] * len(self.steps))

    def meet(self, cells: _Cells, names: list[int]) -> Rows:
        """Which of some cells alike are told, by the sides that may be the part's surface in them; what is in them kept."""
        for n in names:
            if n in self.folds:
                by = self._corners_by(cells, n)
                if by.any():  # (a letter's corner: its own edge, and what crosses that)
                    done = np.zeros(len(cells.lo), dtype=bool)
                    for row in np.flatnonzero(by).tolist():
                        done[row] = by[row] == 1 and self._at_corner(cells.some(np.array([row])), n, names)
                    plain = np.flatnonzero(by == 0)
                    if len(plain):
                        done[plain] = self.meet(cells.some(plain), names)
                    return done
        middle, half = cells.middle, cells.half
        count, long = len(middle), fv.norm(half, axis=1)
        sides = [self.sides[n] for n in names]
        if len(sides) < 2:
            return np.ones(count, dtype=bool)
        one = [_one_of(side, middle, half) for side in sides]
        gaps = [side.gap(middle) for side in sides]
        pairs = list(combinations(range(len(names)), 2))
        # For each two: whether they meet in the cell (1), don't (0), or it isn't told (2); how square; and where.
        state = np.zeros((count, len(pairs)), dtype=np.int8)
        square = np.zeros((count, len(pairs)))
        at = np.zeros((count, len(pairs), 3))
        for p, (i, j) in enumerate(pairs):
            (u, r), (v, s) = one[i], one[j]
            apart = np.zeros(count, dtype=bool)
            for turn in (1.0, -1.0):
                most = (fv.norm(u - turn * v, axis=1) + r + s) * long + _ROOM
                apart |= np.abs(gaps[i] - turn * gaps[j]) > most
            square[:, p] = fv.norm(_cross(u, v), axis=1)
            sure = (square[:, p] > _SQUARE) & (r + s < _TURNS * square[:, p])
            state[~apart & ~sure, p] = 2
            rows = np.flatnonzero(~apart & sure)
            if len(rows):
                x, held = _onto(sides[i], sides[j], u[rows], v[rows], middle[rows])
                at[rows, p] = x
                # Across the way the two cross they are at nought together once: from there it goes within the cell only as
                # far aside as their normals turn.
                aside = 1.0 + 2.0 * (r + s)[rows] / square[rows, p]
                far = fv.norm(x - middle[rows], axis=1) > long[rows] * aside + _ROOM
                state[rows, p] = np.where(far, 0, np.where(held, 1, 2))
        done = np.all(state == 0, axis=1)
        some = np.flatnonzero(np.any(state == 1, axis=1))
        if not len(some):
            return done
        best = np.argmax(np.where(state[some] == 1, square[some], -1.0), axis=1)
        for p in np.unique(best).tolist():
            i, j = pairs[p]
            rows = some[best == p]
            along = self._through(sides, i, j, one, at[rows, p], rows, long[rows])
            for kept in np.unique(along, axis=0):
                mine = rows[np.all(along == kept, axis=1)]
                # Every other side of the part's in the cell meets none of them there.
                clear = np.ones(len(mine), dtype=bool)
                for q, (a, b) in enumerate(pairs):
                    if not (kept[a] and kept[b]):
                        clear &= state[mine, q] == 0
                good = mine[clear]
                if len(good):
                    done[good] = True
                    key = tuple(sorted(names[k] for k in np.flatnonzero(kept).tolist()))
                    self.curves.setdefault(key, []).append(at[good, p])
        rest = np.flatnonzero(~done)
        if len(rest) and len(names) > 2:
            done[rest] = self._corner(cells.some(rest), names, [(w[rest], off[rest]) for w, off in one])
        for k in np.flatnonzero(~done & (half.max(axis=1) < self.near)).tolist():
            done[k] = self._touched(middle[k], half[k], names)
        if len(names) == 2 and self.looked > _LOOKED and not any(isinstance(side, _Outline) for side in sides):  # (cut smaller, no cell along such a line is told)
            for k in np.flatnonzero(~done).tolist():
                for alike in (1, -1):
                    place = _touch(sides[0], sides[1], middle[k], alike)
                    if place is not None and np.all(np.abs(place - middle[k]) <= half[k]) and _along_a_line(
                            sides[0], sides[1], place):  # fmt: skip
                        raise _untold(4, place)
        return done

    def _corners_by(self, cells: _Cells, n: int) -> Index:
        """How many corners of a letters' outline each cell may have the edge of."""
        side = self.sides[n]
        assert isinstance(side, _Outline)
        a, b, _ = side.frame.local(cells.middle)
        reach = side.reach(cells.half) + _ROOM
        at = self.folds[n]
        return np.asarray((fv.hypot(a[:, None] - at[None, :, 0], b[:, None] - at[None, :, 1]) <= reach[:, None]).sum(axis=1))

    def _at_corner(self, cell: _Cells, n: int, names: Sequence[int]) -> bool:
        """Whether a cell by one corner of a letters' outline is told: its edge goes through it alone, or ends in it, or is
        crossed there, at one place, by all else of the part's surface in the cell."""
        side = self.sides[n]
        assert isinstance(side, _Outline)
        middle, half = cell.middle, cell.half
        a, b, z = side.frame.local(middle)
        at = self.folds[n]
        x, y = at[int(np.argmin(fv.hypot(at[:, 0] - a, at[:, 1] - b)))]
        w = np.asarray(side.frame.w)
        place = side.frame.world(np.array([x]), np.array([y]), z)
        others = [self.sides[m] for m in names if m != n]
        if not others:
            self.curves.setdefault((n,), []).append(place)
            return True
        if len(side.ways(middle, half)[0]) != 4:  # (another stretch of theirs goes through too)
            return False
        ends = []
        for other in others:
            way, spread = _one_of(other, middle, half)
            across = float(fv.matmul(way[0], w))
            if isinstance(other, _Outline) or abs(across) < _SQUARE or float(spread[0]) > _TURNS * abs(across):
                return False
            p = place.copy()
            for _ in range(20):
                p = p - other.gap(p)[:, None] * w / across
            ends.append(p[0])
        if any(float(np.abs(p - ends[0]).max()) > _ONE for p in ends) or np.any(np.abs(ends[0] - middle[0]) > half[0] + _ONE):
            return False
        self.corners.append(Corner(ends[0], tuple(names)))
        return True

    def _touched(self, middle: Array, half: Array, names: Sequence[int]) -> bool:
        """Whether in a small cell two of some sides touch (two rods of one size, crossing), or one touches the curve two
        more cross in (a leaning hole's end, its rim on the face it comes out of), the others going through there too: a
        corner of theirs."""
        if any(n in self.folds for n in names):
            return False
        for corner in self.touches:
            off = np.abs(corner.at - middle)
            if {*names} <= {*corner.sides} and np.all(off <= 100.0 * half):  # (the same would be found again)
                return bool(np.all(off <= 2.0 * half + _ROOM))
        sides = [self.sides[n] for n in names]
        ways = [_facing(side, middle[None, :]) for side in sides]
        square = {(i, j): float(fv.norm(_cross(ways[i], ways[j])[0])) for i, j in combinations(range(len(names)), 2)}
        found = [_touch(sides[i], sides[j], middle, alike) for (i, j), size in square.items() if size <= 0.2 for alike in (1, -1)]
        if len(names) > 2:
            i, j = max(square, key=lambda ij: square[ij])
            if square[i, j] > 0.05:
                found += [_brushed(sides[i], sides[j], side, middle) for k, side in enumerate(sides) if k not in (i, j)]
        for at in found:
            if at is not None and np.all(np.abs(at - middle) <= 100.0 * half) and all(
                    abs(float(side.gap(at[None, :])[0])) <= _BAND for side in sides) and not _goes_on(sides, at, float(half.max())):  # fmt: skip
                if len(names) == 2 and _along_a_line(sides[0], sides[1], at):
                    raise _untold(4, at)
                self.touches.append(Corner(at, tuple(names)))
                self.corners.append(self.touches[-1])
                return bool(np.all(np.abs(at - middle) <= 2.0 * half + _ROOM))
        return False

    def _through(self, sides: Sequence[_Side], i: int, j: int, one: Sequence[tuple[Array, Array]], x: Array, rows: Index,
                 long: Array) -> Rows:  # fmt: skip
        """Which sides go along the curve two cross in, through ``x`` and as far as the cell goes either way."""
        u, v = one[i][0][rows], one[j][0][rows]
        way = _cross(u, v)
        way = way / fv.norm(way, axis=1)[:, None]
        held = np.ones((len(rows), len(sides)), dtype=bool)
        for share in (0.0, 0.8, -0.8):
            y, _ = _onto(sides[i], sides[j], u, v, x + (share * long)[:, None] * way)
            for k, side in enumerate(sides):
                if k not in (i, j):
                    held[:, k] &= np.abs(side.gap(y)) <= 3.0 * _ONE
        return held

    def _corner(self, cells: _Cells, names: Sequence[int], one: Sequence[tuple[Array, Array]]) -> Rows:
        """The cells where all the sides given meet in one point, square enough for how much they turn there."""
        middle, half = cells.middle, cells.half
        sides = [self.sides[n] for n in names]
        threes = list(combinations(range(len(sides)), 3))
        size = np.stack([np.abs(fv.dot(_cross(one[i][0], one[j][0]), one[k][0])) for i, j, k in threes], axis=1)
        best = np.argmax(size, axis=1)
        found = np.zeros(len(middle), dtype=bool)
        tiny = half.max(axis=1) < _TINY * self.near
        for t in np.unique(best).tolist():
            three = threes[t]
            spread = np.max([one[n][1] for n in three], axis=0)
            rows = np.flatnonzero((best == t) & (size[:, t] > _CORNER) & (spread < 0.05 * size[:, t]))
            if not len(rows):
                continue
            ways = np.stack([one[n][0][rows] for n in three], axis=1)
            x = middle[rows].copy()
            for _ in range(12):
                gaps = np.stack([sides[n].gap(x) for n in three], axis=1)
                x -= np.stack([_meeting(ways[k], gaps[k]) for k in range(len(rows))])
            gaps = np.abs(np.stack([side.gap(x) for side in sides], axis=1)).max(axis=1)
            inside = np.all(np.abs(x - middle[rows]) <= half[rows] + 10.0 * _ONE, axis=1)
            others = np.all((size[rows] > _CORNER) | tiny[rows, None], axis=1)
            for k in np.flatnonzero((gaps <= _ONE) & inside & others).tolist():
                found[rows[k]] = True
                self.corners.append(Corner(x[k], tuple(names)))
        return found


def _onto(a: _Side, b: _Side, u: Array, v: Array, x: Array) -> tuple[Array, Rows]:
    """Places moved onto the curve two sides cross in, square to it: their normals nearly ``u`` and ``v`` there; and
    whether they got there."""
    line = _cross(u, v)
    size = fv.sq(fv.norm(line, axis=1))[:, None]
    p, q = _cross(v, line) / size, _cross(line, u) / size
    for _ in range(16):
        g, h = a.gap(x), b.gap(x)
        if float(np.maximum(np.abs(g), np.abs(h)).max()) <= 1e-13:
            break
        x = x - (g[:, None] * p + h[:, None] * q)
    return x, np.maximum(np.abs(a.gap(x)), np.abs(b.gap(x))) <= 1e-9


def _folds(side: _Outline) -> tuple[Array, list[_Side]]:
    """Where a letters' outline turns a corner, and at each a plane through its edge, square to the way it goes there."""
    p0, p1, p2 = side.shape.ink._edges[:3]
    ends = [(p0, p1 - p0, p2 - p1), (p2, p2 - p1, p1 - p0)]
    ways = []
    for _, first, other in ends:
        way = np.where(fv.norm(first, axis=1)[:, None] > 1e-12, first, other)
        ways.append(way / fv.norm(way, axis=1)[:, None])
    at: list[Array] = []
    planes: list[_Side] = []
    for k, q in enumerate(p2):  # each stretch's end, and the one that begins there
        for j in np.flatnonzero(np.abs(p0 - q).max(axis=1) <= 1e-9).tolist():
            u, v = ways[1][k], ways[0][j]
            if float(fv.norm(u - v)) < _SMOOTH:
                continue
            way = u + v
            size = float(fv.norm(way))
            if size < 1e-3:
                raise NotToldError("a letter's outline turns back on itself")
            n = side.frame.turn(np.array([way[0] / size]), np.array([way[1] / size]), np.zeros(1))[0]
            at.append(q)
            planes.append(_Flat(n, float(fv.matmul(side.frame.world(q[:1], q[1:], np.zeros(1))[0], n))))
    return np.array(at).reshape(-1, 2), planes


def _goes_on(sides: Sequence[_Side], at: Array, far: float) -> bool:
    """Whether sides that all go through a place all go on through a curve there (a rounding, its wall, and the bound
    between them): no corner."""
    x = at[None, :]
    ways = [_facing(side, x) for side in sides]
    a, b = max(combinations(range(len(sides)), 2), key=lambda ij: float(fv.norm(_cross(ways[ij[0]], ways[ij[1]])[0])))
    line = _cross(ways[a], ways[b])
    size = float(fv.norm(line[0]))
    if size <= 1e-2:
        return False
    y, _ = _onto(sides[a], sides[b], ways[a], ways[b], x + np.array([[far], [-far]]) * line / size)
    return all(float(np.abs(side.gap(y)).max()) <= 3.0 * _ONE for side in sides)


def _along_a_line(a: _Side, b: _Side, at: Array) -> bool:
    """Whether two sides that touch at a place touch all along a line through it (a counterbore as wide as its plate is
    thick, the plate's face): what is an edge there isn't told. By how the one's way turns from the other's a little way
    off: along the line, not at all."""

    def on(x: Array) -> Array:
        for _ in range(3):
            x = x - a.gap(x)[:, None] * _facing(a, x)
        return x

    def turned(x: Array) -> Array:
        n, m = _facing(a, x), _facing(b, x)
        return np.asarray((m - fv.dot(m, n)[:, None] * n)[0])

    n = _facing(a, at[None, :])
    e = _cross(n, np.eye(3)[[int(np.argmin(np.abs(n[0])))]])
    e = e / float(fv.norm(e[0]))
    f = _cross(n, e)
    p, q = (turned(on(at + _OFF * way)) / _OFF for way in (e, f))
    (s, t), (u, v) = ((float(fv.matmul(way[0], x)) for way in (e, f)) for x in (p, q))
    most = max(abs(s), abs(t), abs(u), abs(v))
    if most > 1e-9 and abs(s * v - t * u) > 1e-5 * most * most:
        return False
    # Square to the way it turns the most.
    line = (-t * e + s * f) if max(abs(s), abs(t)) >= max(abs(u), abs(v)) else (-v * e + u * f)
    size = float(fv.norm(line[0]))
    y = on(at + 10.0 * _OFF * (line / size if size > 1e-9 else e))
    return abs(float(b.gap(y)[0])) <= 1e-9


def _brushed(a: _Side, b: _Side, c: _Side, near: Array) -> Array | None:
    """Where a side touches the curve two more cross in without going through it, near a place; None: it doesn't, or that
    isn't found. Along the curve, by how the side's gap grows along it and how that changes."""

    def on(x: Array) -> Array:
        return _onto(a, b, _facing(a, x), _facing(b, x), x)[0]

    def grows(x: Array) -> tuple[float, Array]:
        way = _cross(_facing(a, x), _facing(b, x))
        way = way / float(fv.norm(way[0]))
        return float(fv.dot(_facing(c, x), way)[0]), way

    x = on(near[None, :])
    for _ in range(12):
        slope, way = grows(x)
        if abs(slope) <= 1e-9:
            break
        step = 1e-3 * min(1.0, 100.0 * abs(slope))
        rate = (slope - grows(on(x - step * way))[0]) / step
        if abs(rate) <= 1e-9 or abs(slope / rate) > 1.0:
            return None
        x = on(x - (slope / rate) * way)
    return np.asarray(x[0]) if abs(grows(x)[0]) <= 1e-6 and abs(float(c.gap(x)[0])) <= _BAND else None


# ----------------------------------------------------------------------
# Following each curve
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class _Start:
    """A way out of a corner along a curve: a place a little along it, the surfaces through it, and the way it goes."""

    at: Array
    key: tuple[int, ...]
    way: Array


class _Walk:
    """The curves followed, from corner to corner, and those that close."""

    def __init__(self, cells: _Meets, made: Sequence[tuple[bool, object]], lo: Array, hi: Array) -> None:
        self.sides, self.made, self.lo, self.hi = cells.sides, made, lo, hi
        #: The sides the part is made of (the rest are planes across letters' corners).
        self.own = range(len(cells.sides) - sum(len(at) for at in cells.folds.values()))
        #: By all the surfaces along them: a place on a curve in each cell one goes through, and which are left to be gone
        #: through.
        self.curves: dict[tuple[int, ...], tuple[Array, Rows]] = {}
        if cells.curves:
            at = np.concatenate([place for each in cells.curves.values() for place in each])
            by = np.stack([np.abs(side.gap(at)) <= 3.0 * _ONE for side in self.sides], axis=1)
            for row in np.unique(by, axis=0):
                mine = np.flatnonzero(np.all(by == row, axis=1))
                self.curves[tuple(np.flatnonzero(row).tolist())] = at[mine], np.ones(len(mine), dtype=bool)
        self.corners: list[Corner] = []
        for corner in cells.corners:
            exact = self._exact(corner)
            same = next((k for k, held in enumerate(self.corners) if self._same(held, exact)), None)
            if same is None:
                self.corners.append(exact)
            elif len(exact.sides) > len(self.corners[same].sides):
                self.corners[same] = exact
        at = np.array([c.at for c in self.corners]).reshape(-1, 3)
        self.at = at
        apart = min((float(fv.norm(at[k + 1 :] - at[k], axis=1).min()) for k in range(len(at) - 1)), default=math.inf)
        #: How far along a curve from a corner it is asked what it is.
        self.off = min(1e-2, 0.1 * apart)
        #: By side: which corners it goes through.
        self.on: dict[int, Rows] = {}

    @staticmethod
    def _same(a: Corner, b: Corner) -> bool:
        """Whether two places are one corner: one of them found where some of its surfaces touch, as near as that is told,
        and not by the others through it (a mitre's end, its two rounds touching the box's sides there)."""
        one, other = {*a.sides}, {*b.sides}
        return float(np.abs(a.at - b.at).max()) <= (1e-3 if one <= other or other <= one else 1e-6)

    def _exact(self, corner: Corner) -> Corner:
        """A corner, by the three of the surfaces through it that are the most square to each other, and all that go
        through it."""

        def through(at: Array) -> tuple[int, ...]:
            return tuple(n for n, side in enumerate(self.sides) if abs(float(side.gap(at[None, :])[0])) <= _BAND)

        sides, x = through(corner.at), corner.at.copy()
        ways = {n: _facing(self.sides[n], x[None, :])[0] for n in sides}
        threes = {three: abs(_square(np.stack([ways[n] for n in three]))) for three in combinations(sides, 3)}
        best = max(threes, key=lambda three: threes[three], default=None)
        if best is None or threes[best] < 1e-3:
            return Corner(x, sides)
        for _ in range(8):
            normals = np.stack([_facing(self.sides[n], x[None, :])[0] for n in best])
            x -= _meeting(normals, np.array([float(self.sides[n].gap(x[None, :])[0]) for n in best]))
        return Corner(x, through(x)) if float(fv.norm(x - corner.at)) <= 1e-3 else Corner(corner.at, sides)

    def edges(self) -> Edges:
        found: list[Edge] = []
        starts = [self._starts(k) for k in range(len(self.corners))]
        for k, each in enumerate(starts):
            while each:
                start = each.pop()
                told = self._turn(start.key, start.at, 0.05 * self.off)
                if told is None:
                    continue
                points, end = self._follow(start.key, start.at, start.way, None)
                points = np.concatenate([self.at[k][None, :], points])
                if end is None:
                    if self._turn(start.key, points[len(points) // 2], 1e-5) is None:  # (another runs beside it by the corner)
                        continue
                    raise _why(5, start.at)
                points = np.concatenate([points, self.at[end][None, :]])
                edge = self._edge(start.key, points, False, (k, end))
                if edge is None:  # (another runs beside it by the corner)
                    continue
                self._tick(start.key, points)
                # The way back along it from the other corner isn't another edge.
                back = points[-2] - self.at[end]
                same = [s for s in starts[end] if self._beside(s, start.key)]
                alike = [float(fv.dot(s.way, back / float(fv.norm(back)))) for s in same]
                if alike and max(alike) > 0.9:
                    starts[end].remove(same[alike.index(max(alike))])
                found.append(edge)
        for key, (at, left) in self.curves.items():
            left &= self._may(key, at)
            while left.any():
                k = int(np.argmax(left))
                left[k] = False
                if self._turn(key, at[k], 1e-4) is None:
                    continue
                points, end = self._follow(key, at[k], self._way(self._pair(key, at[k][None, :]), at[k][None, :])[2][0], at[k])
                if end != -1:  # (every edge that ends has been followed from its corners)
                    raise _why(6, at[k])
                self._tick(key, np.concatenate([points, points[:2]]))
                edge = self._edge(key, points, True, None)
                if edge is None:
                    raise _why(7, at[k])
                found.append(edge)
        return self._plain(found)

    def _may(self, key: tuple[int, ...], at: Array) -> Rows:
        """The places on a curve where being inside or outside its surfaces, the others as they are there, makes the part
        material or air: only there can an edge be."""
        rows = {n: self.sides[n].gap(at) < 0.0 for n in self.own}
        found = np.zeros(len(at), dtype=bool)
        first = None
        for which in range(1 << len(key)):
            held = self._held({**rows, **{n: np.full(len(at), (which >> k) & 1 == 1) for k, n in enumerate(key)}}, len(at))
            first = held if first is None else first
            found |= held != first
        return found

    def _plain(self, found: list[Edge]) -> Edges:
        """The edges, less the corners where only one goes through: two edges between the same two faces, the one going
        on as the other came (where another surface touched them)."""
        by: dict[int, list[int]] = {}
        for k, edge in enumerate(found):
            for end in edge.ends or ():
                by.setdefault(end, []).append(k)
        kept: dict[int, Edge] = dict(enumerate(found))
        name = {k: k for k in kept}  # what each has been joined into
        for corner, both in by.items():
            if len(both) != 2:
                continue
            i, j = (self._now(name, k) for k in both)
            a, b = kept[i], kept[j]
            if a.faces != b.faces or a.turn != b.turn:
                continue
            if i == j:  # (it comes back to where it began)
                if a.ends == (corner, corner):
                    kept[i] = replace(a, points=a.points[:-1], closed=True, ends=None)
                continue
            assert a.ends is not None and b.ends is not None
            first = a.points if a.ends[1] == corner else a.points[::-1]
            then = b.points if b.ends[0] == corner else b.points[::-1]
            here, on = first[-1] - first[-2], then[1] - then[0]
            if float(fv.norm(_cross(here[None, :], on[None, :])[0])) > 0.1 * float(fv.norm(here) * fv.norm(on)):
                continue
            starts, ends = [e for e in a.ends if e != corner] or [corner], [e for e in b.ends if e != corner] or [corner]
            kept[i] = replace(a, points=np.concatenate([first, then[1:]]), through=tuple(sorted({*a.through} & {*b.through})),
                              angle=max(a.angle, b.angle), ends=(starts[0], ends[0]))  # fmt: skip
            del kept[j]
            name[j] = i
        used = sorted({end for edge in kept.values() for end in edge.ends or ()})
        number = {old: new for new, old in enumerate(used)}
        edges = tuple(e if e.ends is None else replace(e, ends=(number[e.ends[0]], number[e.ends[1]])) for e in kept.values())
        return Edges(edges, tuple(self.corners[k] for k in used), tuple(self.sides))

    @staticmethod
    def _now(name: dict[int, int], k: int) -> int:
        while name[k] != k:
            k = name[k]
        return k

    def _starts(self, k: int) -> list[_Start]:
        """Each way out of a corner along a curve two of its sides cross in: where, a little way off all round it on the
        one, the other is come to and gone through (however slightly they cross in the corner itself)."""
        corner, at = self.corners[k], self.at[k]
        x, none = at[None, :], np.zeros((1, 3))
        turn = 2.0 * math.pi * (np.arange(_ROUND_IT) + 0.13) / _ROUND_IT
        found: list[_Start] = []
        for a, b in combinations(corner.sides, 2):
            one, other = self.sides[a], self.sides[b]
            if isinstance(one, _Outline):
                one, other = other, one
            if isinstance(one, _Outline):
                raise _why(8, at)
            n = one.ways(x, none)[1][:1]
            e = _cross(n, np.eye(3)[[int(np.argmin(np.abs(n[0])))]])
            e = e / float(fv.norm(e[0]))
            ring = x + self.off * (fv.cos(turn)[:, None] * e + fv.sin(turn)[:, None] * _cross(n, e))
            for _ in range(4):
                ring = ring - one.gap(ring)[:, None] * _facing(one, ring)
            gap = other.gap(ring)
            told = np.flatnonzero(np.abs(gap) > 1e-11)  # (one that only touches it has no side there but rounding's)
            for t, after in zip(told.tolist(), np.roll(told, -1).tolist(), strict=True):
                p, q = gap[t], gap[after]
                if (p < 0.0) == (q < 0.0):
                    continue
                y = (ring[t] + (p / (p - q)) * (ring[after] - ring[t]))[None, :]
                y, held = _onto(one, other, _facing(one, y), _facing(other, y), y)
                if not held[0]:
                    raise _why(9, at)
                # (Farther along, too: a ring's tube that runs on from the corner another way is as near a little way off.)
                on, far = _onto(one, other, _facing(one, y), _facing(other, y), at + _ALONG * (y - at))
                places = np.concatenate([y, on]) if far[0] else y
                # (the two it is come to by, however near it was: on surfaces nearly along each other)
                key = tuple(n for n in corner.sides if n in (a, b) or float(np.abs(self.sides[n].gap(places)).max()) <= 1e-10)
                # (Come to again round another of the surfaces along the same curve, a little nearer the corner or farther.)
                if any(float(fv.norm(start.at - y[0])) <= 2e-2 * self.off
                       and all(float(np.abs(self.sides[n].gap(places)).max()) <= 1e-9 for n in start.key) for start in found):  # fmt: skip
                    continue
                found.append(_Start(y[0], key, (y[0] - at) / float(fv.norm(y[0] - at))))
        return found

    def _beside(self, start: _Start, key: tuple[int, ...]) -> bool:
        """Whether a way out of a corner is along some surfaces."""
        return all(abs(float(self.sides[n].gap(start.at[None, :])[0])) <= 1e-7 for n in key)

    def _pair(self, key: tuple[int, ...], x: Array) -> tuple[_Side, _Side]:
        """The two of some sides along one curve that are the most square to each other."""
        if len(key) == 2:
            return self.sides[key[0]], self.sides[key[1]]
        ways = {n: _facing(self.sides[n], x) for n in key}
        a, b = max(combinations(key, 2), key=lambda ab: float(fv.norm(_cross(ways[ab[0]], ways[ab[1]])[0])))
        return self.sides[a], self.sides[b]

    @staticmethod
    def _way(pair: tuple[_Side, _Side], x: Array) -> tuple[Array, Array, Array]:
        """The normals of two sides along a curve, and the way it goes at a place on it."""
        u, v = (_facing(side, x) for side in pair)
        way = _cross(u, v)
        return u, v, way / float(fv.norm(way[0]))

    def _met(self, key: tuple[int, ...]) -> Index:
        """The corners on all of some sides."""
        for n in key:
            if n not in self.on:
                self.on[n] = np.abs(self.sides[n].gap(self.at)) <= 2.0 * _BAND if len(self.at) else np.zeros(0, dtype=bool)
        return np.flatnonzero(np.logical_and.reduce([self.on[n] for n in key]))

    def _follow(self, key: tuple[int, ...], start: Array, way: Array, back: Array | None) -> tuple[Array, int | None]:
        """The places of a curve from one on, up to the corner it comes to, and that corner's number; -1 where it comes
        ``back`` to where it began; None where it leaves the part's box. No stretch turns by more than 0.06 radians, so
        none is farther from its chord than a hundredth of that is long."""
        stops = self._met(key)
        ends, numbers = self.at[stops], stops.tolist()
        if back is not None:
            ends, numbers = np.concatenate([ends, back[None, :]]), [*numbers, -1]
        x, points = start[None, :], [start]
        now = way[None, :]
        pair = self._pair(key, x)
        step = self.off
        while len(points) < 100_000:
            u, v, line = self._way(pair, x)
            now = line if float(fv.dot(line, now)[0]) > 0.0 else -line
            y, held = _onto(*pair, u, v, x + step * now)
            gone = y[0] - x[0]
            long = float(fv.norm(gone))
            if held[0] and long > 0.0:
                after = self._way(pair, y)[2]
                turned = float(fv.norm(_cross(after, now)[0]))
                ahead = float(fv.dot(gone[None, :], now)[0]) / long
            if not held[0] or long == 0.0 or turned > 0.06 or ahead < 0.99 or not 0.5 * step < long < 1.5 * step:
                # (Past a letter's corner its outline doesn't go on.)
                to = ends - x[0]
                along = fv.matmul(to, now[0])
                aside = fv.norm(to - along[:, None] * now, axis=1)
                there = _first(along, aside, (along > 1e-9) & (along <= step), 1e-3 * along, 0.03 * along)
                if there is not None:
                    return np.array(points), numbers[there]
                step /= 2.0
                if step < 1e-9:
                    raise _why(10, x[0])
                continue
            to = ends - x[0]
            along = fv.matmul(to, gone) / long
            aside = fv.norm(to - along[:, None] * (gone / long), axis=1)
            ahead_of_it = (along > (1e-9 if len(points) > 1 or back is None else 0.5 * step)) & (along <= 1.02 * long)
            there = _first(along, aside, ahead_of_it, np.full(len(along), 0.5 * turned * long), np.full(len(along), 0.05 * long))
            if there is not None:
                return np.array(points), numbers[there]
            if np.any(y[0] < self.lo) or np.any(y[0] > self.hi):
                return np.array(points), None
            points.append(y[0])
            x = y
            step *= 1.6 if turned < 0.03 else 1.0
        raise _why(11, start)

    def _tick(self, key: tuple[int, ...], points: Array) -> None:
        """Ticks off the cells a curve followed goes through."""
        a, way = points[:-1], points[1:] - points[:-1]
        long = fv.norm(way, axis=1)
        way = way / long[:, None]
        # How far each stretch may be from its chord, by how the chords turn beside it.
        turn = fv.norm(way[1:] - way[:-1], axis=1) if len(way) > 1 else np.zeros(0)
        turn = np.maximum(np.concatenate([turn[:1], turn]), np.concatenate([turn, turn[-1:]])) if len(turn) else np.zeros(1)
        slack = 0.3 * long * turn + 1e-7
        for other, (at, left) in self.curves.items():
            if len({*other} & {*key}) < 2:
                continue
            for k in np.flatnonzero(left).tolist():
                to = at[k] - a
                along = fv.dot(to, way)
                aside = fv.norm(to - along[:, None] * way, axis=1)
                if np.any((along >= -slack) & (along <= long + slack) & (aside <= slack)):
                    left[k] = False

    def _edge(self, key: tuple[int, ...], points: Array, closed: bool, ends: tuple[int, int] | None) -> Edge | None:
        """The edge along places followed; None: nowhere along them is there one."""
        count = len(points)
        near = [k for k in sorted({count // 2, count // 3, 2 * count // 3}) if closed or 0 < k < count - 1]
        told = [self._turn(key, points[k], min(1e-4, 0.05 * min((float(fv.norm(points[k] - points[e])) for e in (0, -1)), default=1.0))
                           if not closed else 1e-4) for k in near]  # fmt: skip
        first = told[0]
        if all(t is None for t in told):
            return None
        if first is None or any(t is None or t[:2] != first[:2] for t in told[1:]):
            raise _why(7, points[count // 2])
        return Edge(first[1], key, first[0], max(t[2] for t in told if t), points, closed, ends, first[3])

    def _turn(self, key: tuple[int, ...], at: Array, most: float) -> tuple[str, tuple[int, int], float, tuple[bool, bool]] | None:
        """How the part lies round a place on a curve, no farther off than ``most``: which way its edge turns there, its
        two faces' surfaces, the angle between their normals, and whether each surface's own way out is the material's;
        None: it is no edge there."""
        x = at[None, :]
        _, _, way = self._way(self._pair(key, x), x)
        across = _cross(way, np.eye(3)[[int(np.argmin(np.abs(way[0])))]])
        across = across / float(fv.norm(across[0]))
        other = _cross(way, across)
        angle = 2.0 * math.pi * (np.arange(_WAYS) + 0.5) / _WAYS
        circle = fv.cos(angle)[:, None] * across + fv.sin(angle)[:, None] * other
        for nearer in _RINGS:  # (where another surface comes by)
            ring = x + max(most * nearer, 1e-8) * circle
            inside = self._inside(ring)
            turns = np.flatnonzero(inside != np.roll(inside, -1)).tolist()
            if not turns:
                return None
            real = [self._changes(ring[[t, (t + 1) % _WAYS]]) for t in turns] if len(turns) == 2 else []
            if real and all(n in key for n in real):
                return self._between(at, way, [(n, ring[t], bool(inside[t])) for n, t in zip(real, turns, strict=True)])
        if len(turns) != 2:
            raise _why(12, at)
        if all(n >= 0 for n in real):  # (its face there is another's, which has edges of its own)
            return None
        raise _why(13, at)

    def _changes(self, ends: Array) -> int:
        """The surface the part changes at between two places near each other: of several gone through by there (a rounding
        by the wall it runs on into), in the order they are come to. -1: that isn't told."""
        gaps = {n: self.sides[n].gap(ends) for n in self.own}
        crossed = sorted((n for n, g in gaps.items() if (g[0] < 0.0) != (g[1] < 0.0)), key=lambda n: float(gaps[n][0] / (gaps[n][0] - gaps[n][1])))
        rows = {n: g[:1] < 0.0 for n, g in gaps.items()}
        real = []
        for n in crossed:
            before = bool(self._held(rows, 1)[0])
            rows[n] = ~rows[n]
            if bool(self._held(rows, 1)[0]) != before:
                real.append(n)
        return real[0] if len(real) == 1 else -1

    def _between(self, at: Array, way: Array,
                 by: Sequence[tuple[int, Array, bool]]) -> tuple[str, tuple[int, int], float, tuple[bool, bool]] | None:  # fmt: skip
        """Which way an edge turns between its two faces, each with a place just off the edge by it, and whether that is in
        the material."""
        normals, into, out = [], [], []
        for n, place, held in by:
            side, to = self.sides[n], place - at
            near = at + 1e-8 / float(fv.norm(to)) * to if isinstance(side, _Outline) else at  # (on its own side of a corner)
            outward = 1.0 if bool(side.gap(place[None, :])[0] < 0.0) == held else -1.0
            out.append(outward > 0.0)
            normals.append(outward * _facing(side, near[None, :])[0])
            along = _cross(way, normals[-1][None, :])[0]
            into.append(along if float(fv.matmul(along, to)) > 0.0 else -along)
        size = float(fv.norm(normals[0] - normals[1]))
        between = 2.0 * float(fv.arcsin(np.array([min(size / 2.0, 1.0)]))[0])
        two = (min(by[0][0], by[1][0]), max(by[0][0], by[1][0]))
        outs = (out[0], out[1]) if by[0][0] == two[0] else (out[1], out[0])
        if between < _SMOOTH:  # (one surface goes on past where another only touches it)
            return None if two[0] == two[1] else ("smooth", two, between, outs)
        return ("outside" if float(fv.matmul(into[0], normals[1])) < 0.0 else "inside"), two, between, outs

    def _inside(self, points: Array) -> Rows:
        """Which places are in the material."""
        return self._held({n: self.sides[n].gap(points) < 0.0 for n in self.own}, len(points))

    def _held(self, rows: dict[int, Rows], count: int) -> Rows:
        """Which places are in the material, by the sides each is inside."""
        held = np.zeros(count, dtype=bool)
        for adds, made in self.made:
            now = np.full(count, made) if isinstance(made, bool) else _tried(made, rows)  # type: ignore[arg-type]
            held = held | now if adds else held & ~now
        return held


def _first(along: Array, aside: Array, ahead: Rows, near: Array, far: Array) -> int | None:
    """The first of some corners a curve comes to, ``along`` its way so far and ``aside`` of it: of those as near it as it
    turns lets them be, where any is (another curve may run close beside it to a corner of its own); else of the others."""
    for most in (near, far):
        there = np.flatnonzero(ahead & (aside <= most + 2.0 * _BAND))
        if len(there):
            return int(there[np.argmin(along[there])])
    return None


def _facing(side: _Side, points: Array) -> Array:
    """The way a side faces at places on it, or by it."""
    if isinstance(side, _Outline):
        a, b, _ = side.frame.local(points)
        _, _, _, n, m = side.shape.edge(a, b)
        return side.frame.turn(n, m, np.zeros(len(points)))
    row, way, _ = side.ways(points, np.zeros((len(points), 3)))
    order = np.argsort(row, kind="stable")
    first = np.concatenate([[True], row[order][1:] != row[order][:-1]])
    return np.asarray(way[order[first]])


def _place(at: Array) -> str:
    return "(" + ", ".join(f"{x:.4g}" for x in at.tolist()) + ")"

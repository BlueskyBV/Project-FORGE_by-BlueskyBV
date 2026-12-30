"""A face cut into triangles by its edges' own nodes, where OpenCascade's mesher leaves it without any.

The mesher gives up on a face whose edges touch one another: a cup's
wall with a drain hole in it whose lowest line is its floor's, the hole's
edge and the floor's touching at one point (docs/V2-stage4b-0c.md 3.5,
revision 28, step 4's eighty-eighth part). So its region is cut here, in
its surface's own parameters. All the nodes of its rings are joined into
triangles, taken from one side to the other; each side two triangles share
is turned to their other two corners' while that is better (Delaunay's
rule); the rings' own sides that aren't among the triangles' are brought
in, by turning those across each; and what is outside the rings, the outer
one anticlockwise and its holes clockwise, is dropped. Where a triangle is
still too far from the surface a node is put at its middle, and the sides
round it turned again.

Which side of a line a node is on is worked out exactly
(:mod:`forge_checks.predicates`); what comes out is the region's own area or
nothing does.

>>> import numpy as np
>>> square = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
>>> hole = np.array([[2.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 1.0]])  # touching the square's lower side at a node
>>> outer = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
>>> points, found = cut([outer, hole], [[0, 1, 2, 3, 4], [1, 5, 6, 7]])
>>> def area(corners):
...     a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
...     return float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2)
>>> len(found), area(points[found])
(7, 14.0)
>>> len(cut([square], [[0, 1, 2, 3]])[1])
2
>>> points, found = cut([square], [[0, 1, 2, 3]], lambda corners: np.array([area(c[None]) > 1.0 for c in corners]))
>>> len(points) > 8, round(area(points[found]), 9), max(area(c[None]) for c in points[found]) <= 1.0
(True, 16.0, True)
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from itertools import pairwise

import numpy as np
from forge_checks.predicates import orient2d, orient2d_one
from numpy.typing import NDArray

__all__ = ["CutError", "cut"]

Array = NDArray[np.float64]
Index = NDArray[np.int64]
Point = tuple[float, float]

#: How far the triangles' area may be from the region's, of the outer ring's box.
_AREA = 1e-9
#: How many more triangles than the rings alone make a face may be given, for each of those and in all.
_MORE, _MOST = 40, 40_000
#: How many rounds of them. (One may leave its neighbour a little too far, and so on right round a wall: the few left are
#: split on their own after.)
_FILLED = 40
#: More nodes than a face ever has; and more rounds than its sides are ever turned in.
_NODES, _ROUNDS = 2**31, 1000


class CutError(ValueError):
    """The rings bound no region that can be cut."""


def cut(rings: Sequence[Array], names: Sequence[Sequence[Hashable]],
        far: Callable[[Array], NDArray[np.bool_]] | None = None) -> tuple[Array, Index]:  # fmt: skip
    """The nodes, the rings' one after another and then those put inside, and the triangles of the region the rings (each (n, 2), in turn) bound, anticlockwise.

    ``names``: what each of the rings' nodes is: only of one name may two be
    at one place, where the rings touch. ``far``: which triangles, (n, 3, 2),
    want a node inside them; None: none do.
    """
    points = np.concatenate([np.asarray(r, dtype=np.float64) for r in rings])
    named = [name for ring in names for name in ring]
    first: dict[Point, int] = {}
    one = np.empty(len(points), dtype=np.int64)  # each node, as the first at its place
    for n, (x, y) in enumerate(points.tolist()):
        one[n] = first.setdefault((x, y), n)
        if named[one[n]] != named[n]:
            raise CutError("two corners at one place")
    net = _Net(points, _swept(points, np.unique(one)))
    net.turn()
    sides, start, area = [], 0, 0.0
    for ring in rings:
        nodes = one[start : start + len(ring)]
        after = np.roll(nodes, -1)
        sides.append(np.stack([nodes, after], axis=1)[nodes != after])
        area += float((points[nodes, 0] * points[after, 1] - points[nodes, 1] * points[after, 0]).sum()) / 2.0
        start += len(ring)
    net.bound(np.concatenate(sides))
    net.turn()
    if far is not None:
        net.fill(far)
    at = net.points[net.corners]
    a, b = at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]
    if abs(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) / 2.0 - area) > _AREA * float(np.prod(np.ptp(points, axis=0))):
        raise CutError("the triangles don't cover the region")
    return net.points, net.corners


def _side(p: Array, q: Array, r: Array) -> NDArray[np.int8]:
    """Which side of the line from ``p`` to ``q`` each ``r`` is on: 1 its left."""
    return np.asarray(orient2d(p, q, r))


def _turns(p: Point, q: Point, r: Point) -> int:
    """:func:`_side` for one."""
    a, b = (p[0] - r[0]) * (q[1] - r[1]), (p[1] - r[1]) * (q[0] - r[0])
    if abs(a - b) > 1e-15 * (abs(a) + abs(b)):
        return 1 if a > b else -1
    return orient2d_one(p, q, r)


def _swept(points: Array, nodes: Index) -> Index:
    """Triangles of all that some nodes, each at its own place, go round: joined one by one, from the one side to the
    other, each to the sides so far that it sees."""
    order = nodes[np.lexsort((points[nodes, 1], points[nodes, 0]))].tolist()
    at: dict[int, Point] = {n: (float(points[n, 0]), float(points[n, 1])) for n in order}
    # The first that aren't all on one line.
    k = 2
    while k < len(order) and _turns(at[order[0]], at[order[1]], at[order[k]]) == 0:
        k += 1
    if k >= len(order):
        raise CutError("all its corners on one line")
    line, tip = order[:k], order[k]
    if _turns(at[line[0]], at[line[1]], at[tip]) < 0:
        line.reverse()
    found = [(a, b, tip) for a, b in pairwise(line)]
    round_ = [*line, tip]
    after = dict(zip(round_, [*round_[1:], round_[0]], strict=True))
    before = {b: a for a, b in after.items()}
    last = tip
    for n in order[k + 1 :]:
        p = at[n]
        up = last
        while _turns(at[up], at[after[up]], p) < 0:
            found.append((after[up], up, n))
            up = after[up]
        down = last
        while _turns(at[before[down]], at[down], p) < 0:
            found.append((down, before[down], n))
            down = before[down]
        after[down], before[n], after[n], before[up] = n, down, up, n
        last = n
    return np.array(found, dtype=np.int64)


class _Net:
    """Triangles that share their sides, those of the region's edges (once they are told) never turned."""

    def __init__(self, points: Array, corners: Index) -> None:
        self.points, self.corners = points, corners
        #: The edges' sides, each both ways, as one number (more nodes come, but never on them), in their order.
        self.fixed = np.zeros(0, dtype=np.int64)

    def _shared(self) -> tuple[Index, Index, Index, Index]:
        """Each side two triangles share that isn't an edge's: the two, and which corner of each it comes after."""
        after = np.roll(self.corners, -1, axis=1)
        way = (self.corners * _NODES + after).ravel()  # corner k of triangle t: its side on to the next
        order = np.argsort(way, kind="stable")
        ranked = way[order]
        up = np.flatnonzero((self.corners < after).ravel())
        up = up[~_among(way[up], self.fixed)]
        back = (after * _NODES + self.corners).ravel()[up]
        row = np.minimum(np.searchsorted(ranked, back), len(ranked) - 1)
        both = ranked[row] == back
        up, other = up[both], order[row[both]]
        return up // 3, up % 3, other // 3, other % 3

    def bound(self, sides: Index) -> None:
        """The region's edges' sides told (each from a node to the next, the region on its left): those not among the
        triangles' brought in, and what isn't in the region dropped."""
        wanted = np.unique(sides[:, 0] * _NODES + sides[:, 1])
        after = np.roll(self.corners, -1, axis=1)
        way = np.sort((self.corners * _NODES + after).ravel())
        back = (wanted % _NODES) * _NODES + wanted // _NODES
        missing = wanted[~(_among(wanted, way) | _among(back, way))]
        if len(missing):
            self._brought(sorted({(min(a, b), max(a, b)) for a, b in zip((missing // _NODES).tolist(), (missing % _NODES).tolist(), strict=True)}))
        self.fixed = np.unique(np.concatenate([wanted, back]))
        # Inside: left of an edge's side, and what is beside that but not across one.
        way = (self.corners * _NODES + np.roll(self.corners, -1, axis=1)).ravel()
        inside = _among(way, wanted).reshape(-1, 3).any(axis=1)
        outside = (_among(way, self.fixed) & ~_among(way, wanted)).reshape(-1, 3).any(axis=1)
        s, _, t, _ = self._shared()
        while True:
            more = np.concatenate([t[inside[s] & ~inside[t]], s[inside[t] & ~inside[s]]])
            if not len(more):
                break
            inside[more] = True
        if bool(np.any(inside & outside)):
            raise CutError("its rings cross one another, or run round it the wrong way")
        self.corners = self.corners[inside]

    def _brought(self, missing: list[tuple[int, int]]) -> None:
        """Sides from one node to another that aren't among the triangles' made so: each across one of them turned, while
        there is one."""
        corners = [tuple(t) for t in self.corners.tolist()]
        at: list[Point] = [(x, y) for x, y in self.points.tolist()]
        beside: dict[tuple[int, int], int] = {}
        by: dict[int, set[int]] = {}

        def own(t: int) -> None:
            a, b, c = corners[t]
            beside[a, b] = beside[b, c] = beside[c, a] = t
            for n in (a, b, c):
                by.setdefault(n, set()).add(t)

        for t in range(len(corners)):
            own(t)
        done: set[frozenset[int]] = set()
        for a, b in missing:
            if (a, b) in beside or (b, a) in beside:  # brought in with another
                continue
            across = self._across(corners, at, beside, by, a, b)
            for _ in range(20 * len(across) * len(across) + 20):
                if not across:
                    break
                x, y = across.pop(0)
                if frozenset((x, y)) in done:
                    raise CutError("its edges cross one another")
                s, t = beside[x, y], beside[y, x]
                c = next(n for n in corners[s] if n not in (x, y))
                d = next(n for n in corners[t] if n not in (x, y))
                if _turns(at[x], at[d], at[c]) <= 0 or _turns(at[d], at[y], at[c]) <= 0:
                    across.append((x, y))  # not yet: the two aren't a convex four
                    continue
                del beside[x, y], beside[y, x]
                by[y].discard(s)
                by[x].discard(t)
                corners[s], corners[t] = (x, d, c), (d, y, c)
                own(s)
                own(t)
                if {c, d} != {a, b} and not {c, d} & {a, b} and _turns(at[a], at[b], at[c]) * _turns(at[a], at[b], at[d]) < 0:
                    across.append((c, d))
            if across:
                raise CutError("an edge that can't be brought in")
            done.add(frozenset((a, b)))
        self.corners = np.array(corners, dtype=np.int64)

    @staticmethod
    def _across(corners: list[tuple[int, ...]], at: list[Point], beside: dict[tuple[int, int], int], by: dict[int, set[int]],
                a: int, b: int) -> list[tuple[int, int]]:  # fmt: skip
        """The triangles' sides across the line from ``a`` to ``b``, in turn."""
        for t in sorted(by[a]):
            k = corners[t].index(a)
            x, y = corners[t][(k + 1) % 3], corners[t][(k + 2) % 3]
            if _turns(at[a], at[x], at[b]) > 0 and _turns(at[a], at[y], at[b]) < 0:
                break
        else:
            raise CutError("an edge that runs through a corner")
        found = [(x, y)]
        while True:
            t = beside[y, x]
            c = next(n for n in corners[t] if n not in (x, y))
            if c == b:
                return found
            side = _turns(at[a], at[b], at[c])
            if side == 0:
                raise CutError("an edge that runs through a corner")
            x, y = (x, c) if side > 0 else (c, y)
            found.append((x, y))

    def turn(self) -> None:
        """Each side two triangles share turned to the other two corners' while that is Delaunay's: at each round all that
        should be, but of those of one triangle one."""
        for _ in range(_ROUNDS):
            s, i, t, j = self._shared()
            a, b = self.corners[s, i], self.corners[s, (i + 1) % 3]
            c, d = self.corners[s, (i + 2) % 3], self.corners[t, (j + 2) % 3]
            some = np.flatnonzero(self._wrong(a, b, c, d))
            if not len(some):
                return
            s, t, a, b, c, d = s[some], t[some], a[some], b[some], c[some], d[some]
            rank = _shuffled(len(some))
            first = np.full(len(self.corners), len(some), dtype=np.int64)
            np.minimum.at(first, s, rank)
            np.minimum.at(first, t, rank)
            go = (first[s] == rank) & (first[t] == rank)
            self.corners[s[go]] = np.stack([a[go], d[go], c[go]], axis=1)
            self.corners[t[go]] = np.stack([d[go], b[go], c[go]], axis=1)

    def _wrong(self, a: Index, b: Index, c: Index, d: Index) -> NDArray[np.bool_]:
        """Whether ``d``, across the side from ``a`` to ``b`` of ``a, b, c``, is well inside the circle round them, and the line
        from ``c`` to ``d`` leaves two triangles that turn as they should."""
        p, q, r, o = (self.points[n] for n in (a, b, c, d))
        (px, py), (qx, qy), (rx, ry) = ((x - o).T for x in (p, q, r))
        lp, lq, lr = px * px + py * py, qx * qx + qy * qy, rx * rx + ry * ry
        inside = lp * (qx * ry - rx * qy) - lq * (px * ry - rx * py) + lr * (px * qy - qx * py)
        largest = np.maximum(np.maximum(lp, lq), lr)
        found = (inside > 1e-12 * largest * largest) & (c != d)
        some = np.flatnonzero(found)
        found[some] = (_side(p[some], o[some], r[some]) > 0) & (_side(o[some], q[some], r[some]) > 0)
        return np.asarray(found)

    def fill(self, far: Callable[[Array], NDArray[np.bool_]]) -> None:
        """A node put at the middle of each triangle that is ``far``, until none is, or there are too many: of two next to each
        other one first."""
        most = min(_MORE * len(self.corners) + 1000, _MOST)
        for _ in range(_FILLED):
            if len(self.corners) >= most:
                return
            at = self.points[self.corners]
            middle = at.sum(axis=1) / 3.0
            wanted = far(at)
            for k in range(3):  # (one may be too flat to hold one)
                wanted &= _side(at[:, k], at[:, (k + 1) % 3], middle) > 0
            s, _, t, _ = self._shared()
            rank = _shuffled(len(at))
            wanted[np.where(rank[s] < rank[t], s, t)[wanted[s] & wanted[t]]] = False
            new = np.flatnonzero(wanted)
            if not len(new):
                return
            n = len(self.points) + np.arange(len(new))
            a, b, c = self.corners[new].T
            self.points = np.concatenate([self.points, middle[new]])
            self.corners[new] = np.stack([a, b, n], axis=1)
            self.corners = np.concatenate([self.corners, np.stack([b, c, n], axis=1), np.stack([c, a, n], axis=1)])
            self.turn()


def _shuffled(count: int) -> Index:
    """So many numbers from 0 on, in no order: of what is next to one another, as many come first as may."""
    return np.asarray(np.argsort((np.arange(count) * 2_654_435_761) % 2**32, kind="stable"))


def _among(a: Index, ranked: Index) -> NDArray[np.bool_]:
    """Whether each is one of some numbers in their order."""
    if not len(ranked):
        return np.zeros(len(a), dtype=bool)
    return np.asarray(ranked[np.minimum(np.searchsorted(ranked, a), len(ranked) - 1)] == a)

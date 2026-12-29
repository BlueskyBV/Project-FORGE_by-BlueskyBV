"""A tree of boxes over a mesh's triangles: what every search through the mesh walks.

Each node's box holds whole the boxes of all the triangles under it, so a
triangle is found from anywhere it reaches, however large it is: a long CAD
triangle is never missed because its centre is far away. The tree is built by
halving: a node's triangles are sorted along the longest spread of their box
centres and split at the middle one, until a node holds at most :data:`LEAF`
(triangles all with one centre, as in a corrupt file of zeros, are halved by
number).
Halving by count, not by space, keeps the tree shallow where a mesh is dense
(a thread's flanks) and coarse where it is sparse (a plate's flat faces).

Searches go down the tree for many points or rays at once, as a frontier of
(query, node) pairs, so NumPy does the work:

- :meth:`Tree.nearest`: each point's nearest triangle, exactly, and of those
  as near the lowest-numbered: a first guess by walking down to the nearer
  child, then every node that could hold something as near;
- :meth:`Tree.within`: every triangle whose box is within a given distance
  of a point (what the mesh view uses to find near-ties);
- :meth:`Tree.along`: every triangle whose box a ray passes through or
  touches (boxes are widened a little first, so rounding never loses one);
- :meth:`Tree.touching`: every pair of triangles whose boxes touch.

The last two hand their pairs on in batches, so a million-triangle mesh never
needs them all in memory at once. The library, where a machine has it, builds
the tree and searches it for the nearest and the near (``triangles.rs``,
V2-stage4b-0d1.md): the same answers, as the tests hold.

>>> import numpy as np
>>> corners = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[5, 0, 0], [6, 0, 0], [5, 1, 0]]], float)
>>> tree = Tree.build(corners.min(axis=1), corners.max(axis=1))
>>> from forge_checks.triangles import unit_normals
>>> a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
>>> found = tree.nearest(np.array([[5.2, 0.2, 2.0]]), a, b, c, unit_normals(a, b, c))
>>> found.triangle.tolist(), found.distance.tolist()
([1], [2.0])
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .triangles import DISTANCE_ERROR, closest_points

__all__ = ["FEW", "LEAF", "Nearest", "Tree", "reached"]

#: The most triangles a leaf holds.
LEAF = 4
#: Queries searched together: enough for NumPy, few enough for memory.
_BATCH = 16384
#: (point, node) pairs opened at a time in the nearest search.
_OPEN = 16384
#: The most (point, node) pairs a nearest search keeps waiting before it
#: splits its points in two.
_POOL = 1 << 21
#: Rays walked together.
_RAYS = 2048
#: Candidate pairs handed on at a time.
_PAIRS = 1 << 20
#: So few boxes that every point is tried against each in turn, sooner than a walk down the tree (a part's steps).
FEW = 32

Array = NDArray[np.float64]
Index = NDArray[np.int64]


#: What the library says of a point's nearest triangle.
_FOUND = np.dtype([("d2", np.float64), ("point", np.float64, 3), ("triangle", np.int64), ("region", np.int64)])


def _rows(x: Array) -> Array:
    return np.ascontiguousarray(x, dtype=np.float64)


def _ranges(start: Index, count: Index) -> tuple[Index, Index]:
    """Every index in ``[start[i], start[i] + count[i])``, and which ``i`` it came from."""
    owner = np.repeat(np.arange(len(start), dtype=np.int64), count)
    first = np.cumsum(count) - count
    offset = np.arange(int(count.sum()), dtype=np.int64) - np.repeat(first, count)
    return np.repeat(start, count) + offset, owner


def _segment_reduce(
    values: Array, start: Index, end: Index, size: int
) -> tuple[Array, Array]:
    """The least and greatest row of ``values`` within each disjoint range ``[start, end)``."""
    cuts = fv.distinct(np.concatenate([start, end[end < size]]))
    least = np.minimum.reduceat(values, cuts, axis=0)
    most = np.maximum.reduceat(values, cuts, axis=0)
    at = np.searchsorted(cuts, start)
    return least[at], most[at]


@dataclass(frozen=True, eq=False)
class Nearest:
    """Each query point's nearest triangle, the point on it, and the feature it is on."""

    distance: Array
    triangle: Index
    point: Array
    region: NDArray[np.int8]


class _Search:
    """One nearest search: each point's best so far, and how to better it."""

    def __init__(
        self, points: Array, corners: tuple[Array, Array, Array, Array], tree: Tree, slack: Array
    ) -> None:
        self.points, self.corners, self.tree, self.slack = points, corners, tree, slack
        n = len(points)
        self.best = np.full(n, np.inf)
        #: How far each point is looked, squared: its best so far, and what rounding may take off a triangle's distance.
        self.reach2 = np.full(n, np.inf)
        self.triangle = np.full(n, -1, dtype=np.int64)
        self.point = np.full((n, 3), np.nan)
        self.region = np.full(n, -1, dtype=np.int8)

    def visit(self, query: Index, leaves: Index) -> None:
        """Measure each query against every triangle of its leaf; keep the nearer."""
        tree = self.tree
        where, owner = _ranges(tree.start[leaves], tree.count[leaves])
        tri = tree.order[where]
        who = query[owner]
        # A triangle whose own box is farther than the best so far can't be nearer.
        here = self.points[who]
        gap = np.maximum(
            np.maximum(tree.box_lo[tri] - here, here - tree.box_hi[tri]), 0.0
        )
        close = fv.dot(gap, gap) <= self.reach2[who]
        tri, who, here = tri[close], who[close], here[close]
        if not tri.size:
            return
        a, b, c, normal = self.corners
        q, r = closest_points(here, a[tri], b[tri], c[tri], normal[tri])
        gap = here - q
        d2 = fv.dot(gap, gap)
        # The nearest per query, the lowest-numbered triangle on a tie.
        names, slot = np.unique(who, return_inverse=True)
        least = np.full(len(names), np.inf)
        np.minimum.at(least, slot, d2)
        tied = d2 == least[slot]
        first = np.full(len(names), np.iinfo(np.int64).max)
        np.minimum.at(first, slot[tied], tri[tied])
        pick = np.flatnonzero(tied & (tri == first[slot]))
        winner = who[pick]
        nearer = (d2[pick] < self.best[winner]) | ((d2[pick] == self.best[winner]) & (tri[pick] < self.triangle[winner]))
        winner, pick = winner[nearer], pick[nearer]
        self.best[winner] = d2[pick]
        self.reach2[winner] = fv.sq(np.sqrt(d2[pick]) + self.slack[winner])
        self.triangle[winner] = tri[pick]
        self.point[winner] = q[pick]
        self.region[winner] = r[pick]

    def run(self, rows: Index) -> None:
        tree, points = self.tree, self.points
        # A first guess: down to the nearer child, to a leaf.
        node: Index = np.zeros(len(rows), dtype=np.int64)
        while True:
            inner = np.flatnonzero(tree.left[node] >= 0)
            if not inner.size:
                break
            left, right = tree.left[node[inner]], tree.right[node[inner]]
            here = points[rows[inner]]
            nearer_left = tree._box_distance2(here, left) <= tree._box_distance2(
                here, right
            )
            node[inner] = np.where(nearer_left, left, right)
        self.visit(rows, node)
        # Then every node whose box could hold something nearer, nearest first.
        query: Index = rows
        node = np.zeros(len(rows), dtype=np.int64)
        bound = tree._box_distance2(points[query], node)
        while query.size:
            keep = bound <= self.reach2[query]
            query, node, bound = query[keep], node[keep], bound[keep]
            if not query.size:
                break
            if query.size > _OPEN:
                now = np.argpartition(bound, _OPEN)[:_OPEN]
                later = np.ones(query.size, dtype=bool)
                later[now] = False
                q, nd = query[now], node[now]
                query, node, bound = query[later], node[later], bound[later]
            else:
                q, nd = query, node
                query, node, bound = query[:0], node[:0], bound[:0]
            leaf = tree.left[nd] < 0
            if leaf.any():
                self.visit(q[leaf], nd[leaf])
            q, nd = q[~leaf], nd[~leaf]
            q = np.concatenate([q, q])
            nd = np.concatenate([tree.left[nd], tree.right[nd]])
            query = np.concatenate([query, q])
            node = np.concatenate([node, nd])
            bound = np.concatenate([bound, tree._box_distance2(points[q], nd)])
            if query.size > _POOL and len(rows) > 1:
                # A crowd of near ties: finish half the points at a time. What
                # is found so far stands; each half starts again from the root.
                half = len(rows) // 2
                self.run(rows[:half])
                self.run(rows[half:])
                return


def reached(lo: Array, hi: Array, origins: Array, directions: Array, reach: Array) -> NDArray[np.bool_]:
    """Whether each ray may reach its box (``lo``, ``hi``: one for all of them, or one each) ahead of its origin, no
    farther along it than its ``reach``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - origins) / directions
        t2 = (hi - origins) / directions
    flat = directions == 0.0
    within = (lo <= origins) & (origins <= hi)
    near = np.where(flat, np.where(within, -np.inf, np.inf), np.minimum(t1, t2))
    far = np.where(flat, np.where(within, np.inf, -np.inf), np.maximum(t1, t2))
    enter, leave = near.max(axis=1), far.min(axis=1)
    return np.asarray((leave >= enter) & (leave >= 0.0) & (enter <= reach))


@dataclass(frozen=True, eq=False)
class Tree:
    """The nodes, as arrays: node 0 is the root; a leaf has no children (-1)."""

    lo: Array
    hi: Array
    left: Index
    right: Index
    start: Index
    count: Index
    #: The triangles, in the order the leaves' ranges index.
    order: Index
    #: Each triangle's own box.
    box_lo: Array
    box_hi: Array

    @classmethod
    def build(cls, lo: Array, hi: Array) -> Tree:
        """The tree over boxes ``lo``, ``hi`` (one row per triangle; none may be NaN)."""
        size = len(lo)
        lib = fv.library()
        if lib is not None and size and np.isfinite(lo).all() and np.isfinite(hi).all():
            lo, hi = _rows(lo), _rows(hi)
            corners = [np.empty((2 * size, 3)) for _ in range(2)]
            links = [np.empty(2 * size, dtype=np.int64) for _ in range(4)]
            order: Index = np.empty(size, dtype=np.int64)
            made = lib.ftri_build(lo.ctypes.data, hi.ctypes.data, size, LEAF, *(x.ctypes.data for x in (*corners, *links)),
                                  order.ctypes.data)  # fmt: skip
            nlo, nhi = (x[:made].copy() for x in corners)
            left, right, first, many = (x[:made].copy() for x in links)
            return cls(nlo, nhi, left, right, first, many, order, lo, hi)
        centre = (lo + hi) * 0.5
        order = np.arange(size, dtype=np.int64)
        node_lo: list[Array] = []
        node_hi: list[Array] = []
        node_left: list[Index] = []
        node_right: list[Index] = []
        node_start: list[Index] = []
        node_count: list[Index] = []
        start = np.array([0], dtype=np.int64)
        end = np.array([size], dtype=np.int64)
        made = 1
        while start.size:
            box_lo, _ = _segment_reduce(lo[order], start, end, size)
            _, box_hi = _segment_reduce(hi[order], start, end, size)
            c_lo, c_hi = _segment_reduce(centre[order], start, end, size)
            spread = c_hi - c_lo
            count = end - start
            # Boxes all with one centre are halved by number alone: no leaf grows past LEAF.
            split = count > LEAF
            children = np.full(len(start), -1, dtype=np.int64)
            parents = np.flatnonzero(split)
            children[parents] = made + 2 * np.arange(len(parents), dtype=np.int64)
            made += 2 * len(parents)
            node_lo.append(box_lo)
            node_hi.append(box_hi)
            node_left.append(children)
            node_right.append(np.where(children >= 0, children + 1, -1))
            node_start.append(start)
            node_count.append(count)
            if not len(parents):
                break
            s, e = start[parents], end[parents]
            axis = np.argmax(spread[parents], axis=1)
            where, owner = _ranges(s, e - s)
            key = centre[order[where], axis[owner]]
            ranked = np.lexsort((order[where], key, owner))
            order[where] = order[where[ranked]]
            middle = (s + e) // 2
            start = np.stack([s, middle], axis=1).reshape(-1)
            end = np.stack([middle, e], axis=1).reshape(-1)
        return cls(
            lo=np.concatenate(node_lo),
            hi=np.concatenate(node_hi),
            left=np.concatenate(node_left),
            right=np.concatenate(node_right),
            start=np.concatenate(node_start),
            count=np.concatenate(node_count),
            order=order,
            box_lo=lo,
            box_hi=hi,
        )

    def _held(self, *corners: Array) -> tuple[list[Any], NDArray[np.uintp]]:
        """The tree's arrays and the triangles' for the library: what keeps them, and where each is."""
        held = [_rows(self.lo), _rows(self.hi), *(np.ascontiguousarray(x, dtype=np.int64) for x in (
            self.left, self.right, self.start, self.count, self.order)), _rows(self.box_lo), _rows(self.box_hi),
            *(_rows(x) for x in corners)]  # fmt: skip
        return held, np.array([x.ctypes.data for x in held], dtype=np.uintp)

    def _box_distance2(self, points: Array, nodes: Index) -> Array:
        gap = np.maximum(
            np.maximum(self.lo[nodes] - points, points - self.hi[nodes]), 0.0
        )
        return np.asarray(fv.dot(gap, gap), dtype=np.float64)

    def nearest(
        self, points: Array, a: Array, b: Array, c: Array, normal: Array
    ) -> Nearest:
        """Each point's nearest triangle (corners ``a``, ``b``, ``c``, unit ``normal``).

        A first guess walks each point down to the nearer child at every level.
        Then the (point, node) pairs that could still hold something nearer are
        opened nearest first, :data:`_OPEN` at a time, so each point's best so
        far shrinks before far-off nodes are reached, and the pairs waiting are
        never more than the points times a few.
        """
        # Past the best so far, by as much as rounding may have a triangle nearer than its box.
        far = float(fv.norm(np.maximum(np.abs(self.lo[0]), np.abs(self.hi[0]))))
        slack = 2.0 * DISTANCE_ERROR * (np.sqrt(fv.dot(points, points)) + far)
        lib = fv.library()
        if lib is not None and len(points):
            out = np.empty(len(points), dtype=_FOUND)
            p, room = _rows(points), np.ascontiguousarray(slack)
            held, at = self._held(a, b, c, normal)
            lib.ftri_nearest(at.ctypes.data, len(self.left), len(self.order), p.ctypes.data, room.ctypes.data, len(p),
                             out.ctypes.data)  # fmt: skip
            del held
            return Nearest(np.sqrt(out["d2"]), out["triangle"].copy(), out["point"].copy(), out["region"].astype(np.int8))
        search = _Search(points, (a, b, c, normal), self, slack)
        for first in range(0, len(points), _BATCH):
            rows = np.arange(first, min(len(points), first + _BATCH), dtype=np.int64)
            search.run(rows)
        return Nearest(
            np.sqrt(search.best), search.triangle, search.point, search.region
        )

    def near(
        self,
        points: Array,
        tolerances: Array,
        a: Array,
        b: Array,
        c: Array,
        normal: Array,
    ) -> NDArray[np.bool_]:
        """Whether each point has a triangle within its tolerance: :meth:`nearest`'s distance ``<= tolerances``, exactly.

        Each triangle whose box is within the tolerance (:meth:`within`) is
        measured as :meth:`nearest` measures it, with the same rounding, so
        the answer is the nearest's; a point is asked no more once one is
        near enough. No best so far is kept, and nothing past the tolerance
        is searched: on a part's spec side, 2.3 times as fast (generated part
        30's STL, a million points: 21 s against 50).
        """
        out = np.zeros(len(points), dtype=bool)
        # Boxes are compared squared: a little wider, so that rounding leaves out no triangle the measure takes.
        reach = tolerances * (1.0 + 1e-9) + 1e-12
        lib = fv.library()
        if lib is not None and len(points):
            told = np.empty(len(points), dtype=np.uint8)
            p, r, t = _rows(points), np.ascontiguousarray(reach), np.ascontiguousarray(tolerances, dtype=np.float64)
            held, at = self._held(a, b, c, normal)
            lib.ftri_near(at.ctypes.data, len(self.left), len(self.order), p.ctypes.data, r.ctypes.data, t.ctypes.data,
                          len(p), told.ctypes.data)  # fmt: skip
            del held
            return told.astype(bool)
        for who, tri in self.within(points, reach):
            left = ~out[who]
            who, tri = who[left], tri[left]
            if not len(who):
                continue
            q, _ = closest_points(points[who], a[tri], b[tri], c[tri], normal[tri])
            gap = points[who] - q
            near = np.sqrt(fv.dot(gap, gap)) <= tolerances[who]
            out[who[near]] = True
        return out

    def within(self, points: Array, radius: Array) -> Iterator[tuple[Index, Index]]:
        """Every (point, triangle) pair whose triangle's box is within each point's ``radius``, in batches.

        The (point, node) pairs are walked depth first, at most :data:`_OPEN`
        at a time, so that a crowd of near ties (a point at the centre of a
        sphere is near every facet's box) stays bounded in memory.
        """
        if len(self.box_lo) <= FEW:
            yield from self._within_few(points, radius)
            return
        step = _PAIRS // (8 * LEAF)
        for first in range(0, len(points), _BATCH):
            rows = np.arange(first, min(len(points), first + _BATCH), dtype=np.int64)
            waiting: list[tuple[Index, Index]] = [
                (rows, np.zeros(len(rows), dtype=np.int64))
            ]
            while waiting:
                query, node = waiting.pop()
                if len(query) > _OPEN:
                    half = len(query) // 2
                    waiting += [
                        (query[half:], node[half:]),
                        (query[:half], node[:half]),
                    ]
                    continue
                keep = (
                    self._box_distance2(points[query], node)
                    <= radius[query] * radius[query]
                )
                query, node = query[keep], node[keep]
                leaf = self.left[node] < 0
                lq, ln = query[leaf], node[leaf]
                for part in range(0, len(lq), step):
                    where, owner = _ranges(self.start[ln[part : part + step]],
                                           self.count[ln[part : part + step]])  # fmt: skip
                    who, tri = lq[part : part + step][owner], self.order[where]
                    here = points[who]
                    gap = np.maximum(
                        np.maximum(self.box_lo[tri] - here, here - self.box_hi[tri]),
                        0.0,
                    )
                    close = fv.dot(gap, gap) <= radius[who] * radius[who]
                    yield who[close], tri[close]
                query, node = query[~leaf], node[~leaf]
                if query.size:
                    children = np.concatenate([self.left[node], self.right[node]])
                    waiting.append((np.concatenate([query, query]), children))

    def _within_few(
        self, points: Array, radius: Array
    ) -> Iterator[tuple[Index, Index]]:
        """:meth:`within` for a tree of :data:`FEW` boxes or fewer: each batch of points against each box."""
        for first in range(0, len(points), _BATCH):
            here = points[first : first + _BATCH]
            reach = fv.sq(radius[first : first + _BATCH])
            for k in range(len(self.box_lo)):
                gap = np.maximum(
                    np.maximum(self.box_lo[k] - here, here - self.box_hi[k]), 0.0
                )
                close = np.flatnonzero(fv.dot(gap, gap) <= reach)
                if len(close):
                    yield close + first, np.full(len(close), k, dtype=np.int64)

    def along(
        self,
        origins: Array,
        directions: Array,
        pad: float,
        lengths: Array | None = None,
    ) -> Iterator[tuple[Index, Index]]:
        """Every (ray, triangle) pair whose box the ray reaches ahead of its origin, in batches.

        Boxes are widened by ``pad`` on every side first, so that rounding in the
        slab test never loses a triangle the ray touches. With ``lengths``, each
        ray is a segment that long: a box it reaches only beyond its end is left
        out.
        """
        reach = (
            np.full(len(origins), np.inf)
            if lengths is None
            else np.asarray(lengths, dtype=float) + pad
        )
        lo, hi = self.lo - pad, self.hi + pad
        for first in range(0, len(origins), _RAYS):
            rays: list[Index] = []
            tris: list[Index] = []
            held = 0
            query: Index = np.arange(
                first, min(len(origins), first + _RAYS), dtype=np.int64
            )
            node: Index = np.zeros(len(query), dtype=np.int64)
            while query.size:
                keep = reached(lo[node], hi[node], origins[query], directions[query], reach[query])
                query, node = query[keep], node[keep]
                leaf = self.left[node] < 0
                if leaf.any():
                    where, owner = _ranges(
                        self.start[node[leaf]], self.count[node[leaf]]
                    )
                    rays.append(query[leaf][owner])
                    tris.append(self.order[where])
                    held += len(where)
                    if held >= _PAIRS:
                        yield np.concatenate(rays), np.concatenate(tris)
                        rays, tris, held = [], [], 0
                query, node = query[~leaf], node[~leaf]
                query = np.concatenate([query, query])
                node = np.concatenate([self.left[node], self.right[node]])
            if rays:
                yield np.concatenate(rays), np.concatenate(tris)

    def crossings(self, origins: Array, directions: Array, pad: float, a: Array, b: Array, c: Array,
                  shells: tuple[Index, Index] | None = None,
                  ) -> tuple[Index, Index, Array, NDArray[np.bool_], NDArray[np.bool_]] | None:  # fmt: skip
        """Every triangle (corners ``a``, ``b``, ``c``) each ray (a unit direction) crosses ahead of its origin, by the
        ray, then how far on, then the triangle: the ray, the triangle, how far on, and whether it meets the triangle's
        front; and which rays graze one (:func:`~.triangles.ray_hits`, of :meth:`along`'s pairs). ``shells``: each
        triangle's and each ray's, a ray's own left out. By the library alone: None without it."""
        lib = fv.library()
        if lib is None:
            return None
        held, at = self._held(a, b, c, c)
        starts, ways = _rows(origins), _rows(directions)
        own = None if shells is None else tuple(np.ascontiguousarray(x, dtype=np.int64) for x in shells)
        mine, whose = (None, None) if own is None else (x.ctypes.data for x in own)
        grazed = np.zeros(len(starts), dtype=np.uint8)
        room = 8 * len(starts) + 64
        while True:
            ray, tri = np.empty(room, dtype=np.int64), np.empty(room, dtype=np.int64)
            t, front = np.empty(room), np.empty(room, dtype=np.uint8)
            out = np.array([x.ctypes.data for x in (ray, tri, t, front)], dtype=np.uintp)
            found = lib.ftri_rays(at.ctypes.data, len(self.left), len(self.order), len(starts), starts.ctypes.data,
                                  ways.ctypes.data, float(pad), mine, whose, room, out.ctypes.data, grazed.ctypes.data)  # fmt: skip
            if found <= room:
                del held, own
                return ray[:found].copy(), tri[:found].copy(), t[:found].copy(), front[:found] != 0, grazed != 0
            room = found

    def open_pairs(self, vertices: Array, faces: Index, simple: NDArray[np.bool_]) -> tuple[Index, Index] | None:
        """The pairs ``i < j`` of triangles whose boxes touch that aren't surely apart but where they are joined, in
        order: what :func:`~.intersect.pairs_meet` has still to decide of :meth:`touching`'s. ``faces``: each triangle's
        corners among ``vertices``; ``simple``: the corners whose fans are proved. By the library alone: None without it."""
        lib = fv.library()
        if lib is None or not len(faces):
            return None
        held, at = self._held()
        known = np.append(at, np.uintp(len(self.left)))
        points, corners = _rows(vertices), np.ascontiguousarray(faces, dtype=np.int64)
        marked = np.ascontiguousarray(simple, dtype=np.uint8)
        room = 4096
        while True:
            pairs = np.empty((room, 2), dtype=np.int64)
            found = lib.ftri_open(known.ctypes.data, len(corners), points.ctypes.data, len(points), corners.ctypes.data,
                                  marked.ctypes.data, room, pairs.ctypes.data)  # fmt: skip
            if found <= room:
                del held
                return pairs[:found, 0].copy(), pairs[:found, 1].copy()
            room = found

    def touching(self, lo: Array, hi: Array) -> Iterator[tuple[Index, Index]]:
        """Every pair ``i < j`` of triangles whose boxes ``lo``, ``hi`` touch or overlap, in batches. The pairs of boxes
        still to open are kept in blocks of :data:`_PAIRS` at most, the last made opened first: a million triangles all by
        each other (a fuzz's ball under two cones' ends) had 43 million at once, and no memory left for them."""
        todo: list[tuple[Index, Index]] = [(np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64))]
        while todo:
            one, other = todo.pop()
            meet = np.all(
                (self.lo[one] <= self.hi[other]) & (self.lo[other] <= self.hi[one]),
                axis=1,
            )
            one, other = one[meet], other[meet]
            leaf_one, leaf_other = self.left[one] < 0, self.left[other] < 0
            both = np.flatnonzero(leaf_one & leaf_other)
            for start in range(0, len(both), _PAIRS // (LEAF * LEAF)):
                chosen = both[start : start + _PAIRS // (LEAF * LEAF)]
                i, j = self._leaf_pairs(one[chosen], other[chosen])
                close = np.all((lo[i] <= hi[j]) & (lo[j] <= hi[i]), axis=1)
                yield np.minimum(i, j)[close], np.maximum(i, j)[close]
            rest = ~(leaf_one & leaf_other)
            one, other = one[rest], other[rest]
            leaf_one, leaf_other = leaf_one[rest], leaf_other[rest]
            same = one == other
            # A node against itself: its children against themselves and each other.
            s = one[same]
            next_one = [self.left[s], self.left[s], self.right[s]]
            next_other = [self.left[s], self.right[s], self.right[s]]
            # Two nodes: open the one with more triangles (or the only one that opens).
            p, q = one[~same], other[~same]
            lp, lq = leaf_one[~same], leaf_other[~same]
            open_p = ~lp & (lq | (self.count[p] >= self.count[q]))
            fixed = np.where(open_p, q, p)
            opened = np.where(open_p, p, q)
            next_one += [self.left[opened], self.right[opened]]
            next_other += [fixed, fixed]
            one = np.concatenate(next_one)
            other = np.concatenate(next_other)
            todo += [(one[at : at + _PAIRS], other[at : at + _PAIRS]) for at in range(0, len(one), _PAIRS)]

    def _leaf_pairs(self, one: Index, other: Index) -> tuple[Index, Index]:
        """The triangle pairs of each pair of leaves: within a leaf, each pair once."""
        ca, cb = self.count[one], self.count[other]
        total = ca * cb
        pair = np.repeat(np.arange(len(one), dtype=np.int64), total)
        first = np.cumsum(total) - total
        k = np.arange(int(total.sum()), dtype=np.int64) - np.repeat(first, total)
        x, y = k // cb[pair], k % cb[pair]
        i = self.order[self.start[one][pair] + x]
        j = self.order[self.start[other][pair] + y]
        keep = (one[pair] != other[pair]) | (x < y)
        return i[keep], j[keep]

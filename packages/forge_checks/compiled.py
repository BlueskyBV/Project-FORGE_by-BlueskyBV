"""The oracle's steps and surface, compiled: many points asked of them at once by ``native/forge_numeric_native``'s
``solids.rs`` (V2-stage4b-0d1.md; ADR-0024, ADR-0037).

A part's steps are written once into two flat arrays (whole numbers and
floats: each solid's kind and its own sizes, each union's, intersection's and
difference's parts, their boxes), which the library reads into its own trees.
Every answer is the NumPy code's in :mod:`.oracle`, :mod:`.shapes`,
:mod:`.csg` and :mod:`.letters`, bit for bit: that code is the
specification, computes everything where no library is (or while
:func:`forge_numeric.vector.numpy_twin` is held), and is asked wherever this
one can't settle a point (one on a step's surface, whose first-order models
must say). ``tests/test_v2_checks_compiled.py`` holds the two to each other.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .csg import Inter, Node, Union
from .letters import LetterPrism, Letters2D, WallPatch
from .ovals import Oval, OvalPatch, Pipe, PipePatch
from .shapes import (
    Ball,
    Complement,
    ConePatch,
    Disc,
    FlatPatch,
    Flipped,
    Frame,
    Frustum,
    Halfspace,
    Patch,
    Polygon,
    Prism,
    Revolved,
    Round,
    RoundPatch,
    RoundRect,
    Shape2D,
    Solid,
    SpherePatch,
    Torus,
    TorusPatch,
)
from .tree import Tree

__all__ = ["ASK", "Patches", "Steps", "Writer", "cells", "patches_of", "radii", "spline_curve", "spline_surface", "steps_of", "threads"]

#: A side NumPy must say.
ASK = 3

Array = NDArray[np.float64]
Index = NDArray[np.int64]


#: The pieces of an outline's edge, as the library numbers them.
_EDGE_PIECES = {"seg": 0, "arc": 1, "oval": 2}


class _UnwrittenError(Exception):
    """A solid or a piece the library has no form for: the NumPy code computes the part whole."""


class Writer:
    """The two arrays a part is handed over in."""

    def __init__(self) -> None:
        self.ints: list[int] = []
        self.floats: list[float] = []

    def put(self, *values: float) -> None:
        self.floats += [float(v) for v in values]

    def frame(self, f: Frame) -> None:
        self.put(*f.origin, *f.u, *f.v, *f.w)

    def shape(self, shape: Shape2D, sides: Sequence[tuple[str, tuple[float, ...]]] | None = None) -> None:
        """An outline, and its edge's pieces (``sides``: those given, a revolved outline's off its axis)."""
        if isinstance(shape, Letters2D):
            self._letters(shape)
            return
        if isinstance(shape, Disc):
            self.ints.append(0)
            self.put(shape.r)
        elif isinstance(shape, RoundRect):
            self.ints.append(1)
            self.put(shape.h1, shape.h2, *shape.corners)
        elif isinstance(shape, Polygon):
            self.ints += [2, len(shape.corners)]
            for corner in shape.corners:
                self.put(*corner)
        elif isinstance(shape, Oval):
            self.ints.append(4)
            self.put(shape.a, shape.b)
        else:
            raise _UnwrittenError(type(shape).__name__)
        pieces = shape.pieces() if sides is None else sides
        self.ints.append(len(pieces))
        for kind, data in pieces:
            self.ints.append(_EDGE_PIECES[kind])
            self.put(*data)

    def _letters(self, shape: Letters2D) -> None:
        parts, edges = shape.ink.outline()
        self.ints += [3, len(parts)]
        self.put(*parts.ravel().tolist())
        self.ints.append(len(edges))
        self.put(*edges.ravel().tolist())
        self.ints.append(0)

    def solid(self, solid: Solid) -> None:
        if isinstance(solid, Prism):
            self.ints += [0, int(isinstance(solid, LetterPrism))]
            self.frame(solid.frame)
            self.shape(solid.shape)
            self.put(solid.t0, solid.t1)
        elif isinstance(solid, Frustum):
            self.ints += [1, 0]
            self.frame(solid.frame)
            self.shape(solid.section)
            points = [t for r, t in ((solid.r0, solid.t0), (solid.r1, solid.t1)) if r == 0]
            self.ints.append(len(points))
            self.put(*points)
            self.put(solid.t0, solid.t1, solid.r0, solid.r1)
        elif isinstance(solid, Revolved):
            self.ints += [1, 1]
            self.frame(solid.frame)
            self.shape(solid.section, solid.meridian.pieces())
            self.ints.append(len(solid.points))
            self.put(*solid.points)
            self.put(0.0, 0.0, 0.0, 0.0)
        elif isinstance(solid, Ball):
            self.ints.append(2)
            self.put(*solid.centre, solid.r)
        elif isinstance(solid, Torus):
            self.ints.append(3)
            self.frame(solid.frame)
            self.put(solid.big, solid.r)
        elif isinstance(solid, Round):
            self.ints.append(4)
            self.frame(solid.frame)
            self.put(solid.r)
        elif isinstance(solid, Halfspace):
            self.ints.append(5)
            self.put(*solid.point, *solid.normal)
        elif isinstance(solid, Complement):
            self.ints.append(6)
            self.solid(solid.of)
        elif isinstance(solid, Pipe):
            middle, reach = solid.about
            self.ints.append(7)
            self.frame(solid.frame)
            self.put(solid.a, solid.b, solid.r, *middle, reach)
        else:
            raise _UnwrittenError(type(solid).__name__)

    def node(self, node: Node) -> None:
        self.put(*node.lo, *node.hi)
        if isinstance(node, Solid):
            self.ints += [0, id(node)]
            self.solid(node)
        elif isinstance(node, (Union, Inter)):
            self.ints += [1 if isinstance(node, Union) else 2, len(node.parts)]
            for part in node.parts:
                self.node(part)
        else:
            self.ints.append(3)
            self.node(node.whole)
            self.node(node.less)

    def patch(self, patch: Patch) -> None:
        if isinstance(patch, FlatPatch):
            self.ints.append(0)
            self.put(*patch.origin, *patch.e1, *patch.e2, *patch.normal, *patch.shape.lo)
            self.shape(patch.shape)
        elif isinstance(patch, RoundPatch):
            self.ints.append(1)
            self.put(*patch.centre, *patch.e1, *patch.e2, *patch.w, patch.r, patch.start, patch.t0, patch.sign)
        elif isinstance(patch, ConePatch):
            self.ints.append(2)
            self.put(*patch.origin, *patch.e1, *patch.e2, *patch.w, patch.r0, patch.r1, patch.t0, patch.t1, patch.size[0])
        elif isinstance(patch, SpherePatch):
            self.ints.append(3)
            self.put(*patch.centre, *patch.e1, *patch.e2, *patch.w, patch.r)
        elif isinstance(patch, TorusPatch):
            self.ints.append(4)
            self.put(*patch.centre, *patch.e1, *patch.e2, *patch.w, patch.big, patch.r, patch.phi0)
        elif isinstance(patch, WallPatch):
            self.ints.append(5)
            self.frame(patch.owner.frame)
            self.put(*(c for p in patch.edge.q for c in p), patch.edge.side, patch.t0, patch.speed)
        elif isinstance(patch, Flipped):
            boxed = patch.lo is not None and patch.hi is not None
            self.ints += [6, int(boxed)]
            if patch.lo is not None and patch.hi is not None:
                self.put(*patch.lo, *patch.hi)
            self.patch(patch.of)
        elif isinstance(patch, OvalPatch):
            self.ints.append(7)
            self.frame(patch.frame)
            self.put(patch.a, patch.b, patch.t0)
        elif isinstance(patch, PipePatch):
            self.ints.append(8)
            self.frame(patch.owner.frame)
            self.put(patch.owner.a, patch.owner.b, patch.owner.r, patch.speed, *patch.bow)
        else:
            raise _UnwrittenError(type(patch).__name__)


def _library() -> Any | None:
    """The library in use now; None where NumPy computes."""
    return fv.library()


def _f(a: Any) -> Array:
    return np.ascontiguousarray(a, dtype=np.float64)


def _i(a: Any) -> Index:
    return np.ascontiguousarray(a, dtype=np.int64)


def _handle(lib: Any, make: str, write: Callable[[Writer], None]) -> int | None:
    """What the library made of what is written, by its handle; None where there is no form for some of it."""
    writer = Writer()
    try:
        write(writer)
    except _UnwrittenError:
        return None
    ints, floats = np.array(writer.ints, dtype=np.int64), np.array(writer.floats, dtype=np.float64)
    found = getattr(lib, make)(ints.ctypes.data, len(ints), floats.ctypes.data, len(floats))
    if not found:
        raise AssertionError("the compiled judge couldn't read what it was handed")
    return int(found)


class Steps:
    """A part's steps, held by the library (:func:`steps_of`)."""

    def __init__(self, lib: Any, handle: int) -> None:
        self._lib, self._at = lib, handle
        weakref.finalize(self, lib.fsol_free, handle)

    def __reduce__(self) -> Any:
        raise TypeError("a compiled part stays in its process")

    def bound(self, k: int, points: Array, enough: float = math.inf) -> Array:
        """:func:`.csg.bound` of the k-th step's solid."""
        p, out = _f(points), np.empty(len(points))
        self._lib.fsol_bound(self._at, k, p.ctypes.data, len(p), enough, out.ctypes.data)
        return out

    def fold(self, points: Array, outer: bool, reach: Array, enough: float) -> Array:
        """``oracle._fold``: of the outer form, or of the inner."""
        p, r, out = _f(points), _f(reach), np.empty(len(points))
        self._lib.fsol_fold(self._at, p.ctypes.data, len(p), 2 if outer else 1, r.ctypes.data, enough, out.ctypes.data)
        return out

    def sides(self, points: Array) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
        """``Oracle._replay``: each point's side of the inner form and of the outer (a :class:`~.view.Side`'s number),
        :data:`ASK` where NumPy must say (on a letter's edge)."""
        p = _f(points)
        inner, outer = np.empty(len(p), dtype=np.int8), np.empty(len(p), dtype=np.int8)
        self._lib.fsol_sides(self._at, p.ctypes.data, len(p), inner.ctypes.data, outer.ctypes.data)
        return inner, outer

    def faces(self, points: Array, normals: Array) -> NDArray[np.int8]:
        """Whether the part's surface is at each point: 1 facing along its normal, -1 against it, 0 not there, 2 where
        NumPy must say."""
        p, n, out = _f(points), _f(normals), np.empty(len(points), dtype=np.int8)
        self._lib.fsol_faces(self._at, p.ctypes.data, n.ctypes.data, len(p), out.ctypes.data)
        return out

    def near_other(self, centres: Array, corners: Array, normals: Array, reach: Array, owners: Index,
                   bend: Array, near: NDArray[np.int8]) -> NDArray[np.int8]:  # fmt: skip
        """``oracle._near_other``, ``near`` what is known of each cell already (its answers are put in it)."""
        given = [_f(centres), _f(corners), _f(normals), _f(reach), _i(owners), _f(bend)]
        out = np.ascontiguousarray(near, dtype=np.int8)
        self._lib.fsol_near_other(self._at, *(a.ctypes.data for a in given), len(out), out.ctypes.data)
        return out

    def places(self, origins: Array, directions: Array, lengths: Array) -> tuple[Index, Array]:
        """``oracle._places``: every place each segment meets a surface, in order along each: (segment, distance)."""
        given = [_f(origins), _f(directions), _f(lengths)]
        found = self._lib.fsol_places(self._at, *(a.ctypes.data for a in given), len(origins))
        counts = np.empty(len(origins), dtype=np.int64)
        at = np.empty(self._lib.fsol_places_many(found))
        self._lib.fsol_places_take(found, counts.ctypes.data, at.ctypes.data)
        return np.repeat(np.arange(len(origins), dtype=np.int64), counts), at

    def air(self, origins: Array, directions: Array, lengths: Array) -> NDArray[np.int8]:
        """``oracle._clear``: whether the part is air all along each segment (1), isn't (0), or NumPy must say (2)."""
        given = [_f(origins), _f(directions), _f(lengths)]
        out = np.empty(len(origins), dtype=np.int8)
        self._lib.fsol_air(self._at, *(a.ctypes.data for a in given), len(out), out.ctypes.data)
        return out

    def around(self, centre: Array, u: Array, v: Array, radius: float) -> Array:
        """``oracle._around``: the angles at which a circle meets a surface, in order."""
        given = [_f(centre), _f(u), _f(v)]
        out = np.empty(64)
        while True:
            many = int(self._lib.fsol_around(self._at, *(a.ctypes.data for a in given), radius, out.ctypes.data, len(out)))
            if many <= len(out):
                return out[:many].copy()
            out = np.empty(many)


class Patches:
    """The pieces of a part's surface, held by the library (:func:`patches_of`)."""

    def __init__(self, lib: Any, handle: int) -> None:
        self._lib, self._at = lib, handle
        weakref.finalize(self, lib.fsol_patches_free, handle)

    def __reduce__(self) -> Any:
        raise TypeError("a compiled part stays in its process")

    def on(self, which: Index, u: Array, v: Array, size_u: Array, size_v: Array) -> tuple[Array, NDArray[np.int8]]:
        """How far each cell reaches from its middle, and whether it is all on its piece (1), all off it (-1), or both (0)."""
        given = [_i(which), _f(u), _f(v), _f(size_u), _f(size_v)]
        reach, out = np.empty(len(u)), np.empty(len(u), dtype=np.int8)
        self._lib.fsol_cells_on(self._at, *(a.ctypes.data for a in given), len(u), reach.ctypes.data, out.ctypes.data)
        return reach, out

    def at(self, which: Index, u: Array, v: Array, size_u: Array, size_v: Array) -> tuple[
            Array, Array, NDArray[np.bool_], Array, Array]:  # fmt: skip
        """Each cell's middle, the outward normal there, whether it is on its piece; its four corners; and its bend."""
        given = [_i(which), _f(u), _f(v), _f(size_u), _f(size_v)]
        n = len(u)
        points, normals, corners, bend = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 4, 3)), np.empty((n, 2))
        valid = np.empty(n, dtype=np.uint8)
        self._lib.fsol_cells_at(self._at, *(a.ctypes.data for a in given), n, points.ctypes.data, normals.ctypes.data,
                                valid.ctypes.data, corners.ctypes.data, bend.ctypes.data)  # fmt: skip
        return points, normals, valid.astype(bool), corners, bend


def radii(points: Array, reach: Array, boxes: tuple[Array, Array, Array], radius: float) -> Array | None:
    """``Resolution.at``: the least radius within reach of each point, ``radius``'s and the finer ``boxes``' (their
    corners and radii); None where NumPy computes."""
    lib = _library()
    if lib is None:
        return None
    p, r = _f(points), _f(reach)
    lo, hi, finer = (_f(a) for a in boxes)
    out = np.empty(len(p))
    lib.fsol_radii(p.ctypes.data, r.ctypes.data, len(p), lo.ctypes.data, hi.ctypes.data, finer.ctypes.data, len(finer),
                   radius, out.ctypes.data)  # fmt: skip
    return out


def spline_curve(knots: Array, degree: int, nets: tuple[Array, Array], t: Array) -> tuple[Array, Array] | None:
    """A B-spline curve's net and its derivative's (``stepgeom.Spline``), summed with their bases at each parameter;
    None where NumPy computes."""
    lib = _library()
    if lib is None:
        return None
    wide = nets[0].shape[1]
    held = [_f(a) for a in nets]
    k, at, where = _f(knots), _f(t), _addresses(held)
    out = np.empty((len(at), wide)), np.empty((len(at), wide))
    done = lib.fspl_curve(k.ctypes.data, len(k), degree, where.ctypes.data, wide, at.ctypes.data, len(at),
                          out[0].ctypes.data, out[1].ctypes.data)  # fmt: skip
    return out if done else None


def spline_surface(knots: tuple[Array, Array], degrees: tuple[int, int], nets: tuple[Array, Array, Array], u: Array,
                   v: Array) -> tuple[Array, Array, Array] | None:  # fmt: skip
    """A B-spline surface's net and its two derivatives' (``stepgeom.SplineSurface``), summed with their bases at each
    place; None where NumPy computes."""
    lib = _library()
    if lib is None:
        return None
    wide = nets[0].shape[2]
    held, ways = [_f(a) for a in nets], [_f(a) for a in knots]
    a, b = _f(u), _f(v)
    out = [np.empty((len(a), 4)) for _ in nets]
    sizes, many = np.array([len(w) for w in ways], dtype=np.uintp), np.array(degrees, dtype=np.uintp)
    where = [_addresses(some) for some in (ways, held, out)]
    done = lib.fspl_surface(where[0].ctypes.data, sizes.ctypes.data, many.ctypes.data, where[1].ctypes.data, wide,
                            a.ctypes.data, b.ctypes.data, len(a), where[2].ctypes.data)  # fmt: skip
    return (out[0][:, :wide], out[1][:, :wide], out[2][:, :wide]) if done else None


def _addresses(arrays: Sequence[Array]) -> NDArray[np.uintp]:
    """Where some arrays are, as the library takes several."""
    return np.array([a.ctypes.data for a in arrays], dtype=np.uintp)


def cells(write: Callable[[Writer], None], ends: tuple[Array, Array], size: float, most: int) -> tuple[int, int, int, Array] | None:
    """One try of :func:`.euler.euler`'s count: how it ended (0: told), the number, how many cells were looked at, and
    where it isn't told; None where NumPy computes, or the library has no form for a side."""
    lib = _library()
    if lib is None:
        return None
    writer = Writer()
    try:
        write(writer)
    except _UnwrittenError:
        return None
    ints, floats, box = np.array(writer.ints, dtype=np.int64), np.array(writer.floats, dtype=np.float64), _f(np.stack(ends))
    found, at = np.zeros(2, dtype=np.int64), np.zeros(3)
    said = int(lib.feul_count(ints.ctypes.data, len(ints), floats.ctypes.data, len(floats), box.ctypes.data, size, most,
                              found.ctypes.data, at.ctypes.data))  # fmt: skip
    if said < 0:
        raise AssertionError("the compiled judge couldn't read what it was handed")
    return said, int(found[0]), int(found[1]), at


def edges(write: Callable[[Writer], None], ends: Sequence[Array], size: float, most: int) -> tuple[int, Array] | tuple[Index, Array] | None:
    """One try of :func:`.edges.edges`: what was found, as numbers and floats; or why it isn't told, as a number, and where;
    None where NumPy computes, or the library has no form for a side."""
    lib = _library()
    if lib is None:
        return None
    writer = Writer()
    try:
        write(writer)
    except _UnwrittenError:
        return None
    ints, floats, boxes = np.array(writer.ints, dtype=np.int64), np.array(writer.floats, dtype=np.float64), _f(np.stack(ends))
    said, at = np.zeros(2, dtype=np.int64), np.zeros(3)
    found = lib.fedg_find(ints.ctypes.data, len(ints), floats.ctypes.data, len(floats), boxes.ctypes.data, size, most,
                          said.ctypes.data, at.ctypes.data)  # fmt: skip
    if int(said[0]) < 0:
        raise AssertionError("the compiled judge couldn't read what it was handed")
    if not found:
        return int(said[0]), at
    lib.fedg_many(found, said.ctypes.data)
    numbers, places = np.zeros(int(said[0]), dtype=np.int64), np.zeros(int(said[1]))
    lib.fedg_take(found, numbers.ctypes.data, places.ctypes.data)
    return numbers, places


def threads(most: int) -> int:
    """How many threads each question is shared among from now on (1 at first), and how many before. The answers are the
    same: one part's judging alone on a machine may take them all, runs that keep a worker a core take one."""
    lib = _library()
    return 1 if lib is None else int(lib.fsol_threads(max(1, most)))


def steps_of(steps: Iterable[tuple[Node, bool, int]], tree: Tree) -> Steps | None:
    """A part's steps (each its solid, whether it adds it, and its form: 0 both, 1 the inner, 2 the outer) and the tree
    over their boxes in the library; None where NumPy computes, or the library has no form for one of them."""
    lib = _library()
    if lib is None:
        return None
    held = list(steps)

    def write(w: Writer) -> None:
        w.ints.append(len(held))
        for node, adds, form in held:
            w.ints += [int(adds), form]
            w.node(node)
        w.ints.append(len(tree.left))
        for k in range(len(tree.left)):
            w.put(*tree.lo[k].tolist(), *tree.hi[k].tolist())
            w.ints += [int(a[k]) for a in (tree.left, tree.right, tree.start, tree.count)]
        w.ints += [len(tree.order), *tree.order.tolist()]

    handle = _handle(lib, "fsol_make", write)
    return None if handle is None else Steps(lib, handle)


def patches_of(patches: Sequence[Patch]) -> Patches | None:
    """The pieces of a surface in the library; None where NumPy computes, or it has no form for one of them."""
    lib = _library()
    if lib is None:
        return None

    def write(w: Writer) -> None:
        w.ints.append(len(patches))
        for patch in patches:
            w.patch(patch)

    handle = _handle(lib, "fsol_patches", write)
    return None if handle is None else Patches(lib, handle)

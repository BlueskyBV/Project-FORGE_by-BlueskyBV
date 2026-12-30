"""The second kernel's fields, answered by compiled code: what it asks of a solid at many points, some tens of times as
fast.

The second kernel is Forge V1's, kept as it is, and nearly all the agreement
waits on (docs/V2-stage4b-0d1.md, 9) is its solids' signed distances: on every
corner of its grids, a million points at a time, some ten grids a part.
Its own arithmetic is NumPy's, a solid at a time over every point.
``native/forge_numeric_native``'s ``fields.rs`` says the same formulas a point
at a time, and leaves out what a point is too far from for its answer to
matter. The two agree to the last few bits of a sum
(tests/test_v2_occ_fields.py), as V1's own do from one machine's NumPy to
another's.

:func:`quick` gives a V1 solid that answers so, whatever asks it: each solid
of it is of its own V1 class still, with its own bounds, box and sizes, and
only its evaluation another. What the library has no form for (a loft, a
sweep, a rounded union) V1 evaluates as before, and what it is made of as
quickly as that goes; and where no library is, all of it.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import weakref
from typing import Any

import numpy as np
from forge_geom import sdf
from forge_geom.sdf import SDF
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from numpy.typing import NDArray

__all__ = ["Outline", "quick"]

Array = NDArray[np.float64]


class Outline(sdf.SketchProfile):
    """A V1 outline of straight sides, its distances the library's: the same sums in the same order, so its own to the
    last bit."""

    __slots__ = ()

    def distance(self, u: Array, v: Array) -> Array:
        lib = fv.library()
        if lib is None:
            return sdf.SketchProfile.distance(self, u, v)
        shape = np.broadcast(u, v).shape
        a, b = (np.ascontiguousarray(np.broadcast_to(np.asarray(w, dtype=np.float64), shape)).ravel() for w in (u, v))
        corners = np.array(self.vertices, dtype=np.float64)
        out = np.empty(len(a))
        lib.fout_signed(a.ctypes.data, b.ctypes.data, len(a), corners.ctypes.data, len(corners), out.ctypes.data)
        return out.reshape(shape)


class _UnwrittenError(Exception):
    """A solid the library has no form for."""


class _Field:
    """A field in the library, freed with the last of its solids."""

    def __init__(self, lib: Any, handle: int) -> None:
        self.lib, self.handle = lib, handle
        weakref.finalize(self, lib.ffield_free, handle)

    def at(self, k: int, points: Array) -> Array:
        p = np.ascontiguousarray(points, dtype=np.float64)
        out = np.empty(len(p))
        self.lib.ffield_at(self.handle, k, p.ctypes.data, len(p), out.ctypes.data)
        return out


class _Writer:
    """A solid's parts, each after what it is made of, in the two arrays the library reads."""

    def __init__(self) -> None:
        self.ints: list[int] = []
        self.floats: list[float] = []
        self.count = 0
        self.places: dict[int, int] = {}

    def put(self, *values: Any) -> None:
        for value in values:
            if isinstance(value, float | int):
                self.floats.append(float(value))
            else:
                self.put(*np.asarray(value, dtype=np.float64).ravel().tolist())

    def solid(self, s: SDF) -> int:
        """Where a solid is, written now if it wasn't."""
        if id(s) not in self.places:
            form = _FORMS.get(type(s))
            if form is None:
                raise _UnwrittenError(type(s).__name__)
            form(self, s)
            # A solid's field is no less, outside this box, than how far away it is (a common part's, its first's).
            box = s.operands[0].envelope if isinstance(s, sdf.Intersection) else s.envelope
            tapered = isinstance(s, sdf.ExtrusionSDF) and bool(s.taper)
            self.put(*((-math.inf,) * 3 if tapered else box.lo), *((math.inf,) * 3 if tapered else box.hi))
            self.places[id(s)] = self.count
            self.count += 1
        return self.places[id(s)]

    def made_of(self, kind: int, *parts: tuple[SDF, ...]) -> None:
        held = [[self.solid(s) for s in some] for some in parts]
        self.ints.append(kind)
        for some in held:
            self.ints += [len(some), *some]

    def profile(self, p: sdf.Profile2D) -> None:
        if isinstance(p, sdf.RectangleProfile):
            self.ints.append(0)
            self.put(p.centre, p.half_width, p.half_height, p.corner_radius, p.corner_chamfer)
        elif isinstance(p, sdf.CircleProfile):
            self.ints.append(1)
            self.put(p.centre, p.radius)
        elif isinstance(p, sdf.SlotProfile):
            self.ints.append(2)
            r = p.width / 2.0
            self.put(p.centre, max(0.0, p.length / 2.0 - r), r, fs.cos(-p.rotation), fs.sin(-p.rotation))
        elif isinstance(p, sdf.SketchProfile):
            self.ints += [3, len(p.vertices)]
            self.put(p.vertices)
        else:
            raise _UnwrittenError(type(p).__name__)


def _box(w: _Writer, s: Any) -> None:
    w.ints.append(0)
    w.put(s.centre, s.half_extent)


def _ball(w: _Writer, s: Any) -> None:
    w.ints.append(1)
    w.put(s.centre, s.radius)


def _rod(w: _Writer, s: Any) -> None:
    w.ints.append(2)
    w.put(s.base, s.unit_axis, s.radius, s.height)


def _cone(w: _Writer, s: Any) -> None:
    w.ints.append(3)
    w.put(s.base, s.unit_axis, s.bottom_radius, s.top_radius, s.height)


def _ring(w: _Writer, s: Any) -> None:
    w.ints.append(4)
    w.put(s.centre, s.unit_axis, s.radius, s.tube_radius)


def _half(w: _Writer, s: Any) -> None:
    w.ints.append(5)
    w.put(s.point, s.unit_normal)


def _pushed(w: _Writer, s: Any) -> None:
    w.ints.append(6)
    w.profile(s.profile)
    w.put(s.origin, s.u_axis, s.v_axis, s.w_axis, s.distance, s.offset, s.start_round, s.end_round, s.start_chamfer,
          s.end_chamfer, s.taper)  # fmt: skip


def _turned(w: _Writer, s: Any) -> None:
    axis = s.unit_axis
    whole = s.angle >= 2.0 * math.pi - 1e-9
    way = np.zeros(3)
    if not whole:
        reference = np.asarray(s.reference, dtype=np.float64)
        way = reference - axis * float(sum(a * b for a, b in zip(reference, axis, strict=True)))
        long = math.sqrt(float(sum(x * x for x in way)))
        if long < 1e-9:  # V1 takes any way across the axis, its own choice
            raise _UnwrittenError("a revolution whose reference is its axis")
        way = way / long
    w.ints.append(7)
    w.profile(s.profile)
    w.put(s.origin, axis, way, np.cross(axis, way))
    w.ints.append(0 if whole else 1)
    if not whole:
        w.put(fs.cos(s.angle), fs.sin(s.angle), 1.0 if s.angle <= math.pi else -1.0)


def _moved(w: _Writer, s: Any) -> None:
    w.made_of(8, (s.solid,))
    w.put(s.rotation, s.translation)


def _sharp(s: Any) -> None:
    if s.blend_radius > 0.0 or s.chamfer > 0.0:
        raise _UnwrittenError("a rounded join")


def _union(w: _Writer, s: Any) -> None:
    _sharp(s)
    w.made_of(9, s.operands)


def _common(w: _Writer, s: Any) -> None:
    _sharp(s)
    w.made_of(10, s.operands)


def _less(w: _Writer, s: Any) -> None:
    _sharp(s)
    w.made_of(11, (s.base,), s.tools)


#: How each of V1's solids the library has a form for is written.
_WRITERS: dict[type[SDF], Any] = {
    sdf.BoxSDF: _box, sdf.SphereSDF: _ball, sdf.CylinderSDF: _rod, sdf.ConeSDF: _cone, sdf.TorusSDF: _ring,
    sdf.HalfSpaceSDF: _half, sdf.ExtrusionSDF: _pushed, sdf.Revolve: _turned, sdf.Transform: _moved, sdf.Union: _union,
    sdf.Intersection: _common, sdf.Difference: _less,
}  # fmt: skip


def _answering(kind: type[SDF]) -> type[SDF]:
    """A V1 class whose solids' evaluation the library does: a solid of it, all else its own."""

    def evaluate(self: Any, points: Array) -> Array:
        field = getattr(self, "_field", None)
        if field is None or fv.library() is None:  # (none: one V1 made of this one, its sizes others)
            return np.asarray(kind._evaluate(self, points))
        return np.asarray(field[0].at(field[1], points))

    return type(f"Quick{kind.__name__}", (kind,), {"__slots__": ("_field",), "_evaluate": evaluate, "__module__": __name__})


_ANSWERING = {kind: _answering(kind) for kind in _WRITERS}
_FORMS = {**_WRITERS, **{_ANSWERING[kind]: write for kind, write in _WRITERS.items()}}


def quick(solid: SDF) -> SDF:
    """The same solid, its field answered by the library as far as it has a form for it."""
    if fv.library() is None:
        return solid
    made: SDF = _remade(solid)
    return made


def _remade(value: Any) -> Any:
    if type(value) is sdf.SketchProfile:
        return Outline(value.vertices)
    if type(value) is tuple:
        made = tuple(_remade(v) for v in value)
        return made if any(a is not b for a, b in zip(made, value, strict=True)) else value
    if not dataclasses.is_dataclass(value) or isinstance(value, type):
        return value
    changed = {f.name: _remade(getattr(value, f.name)) for f in dataclasses.fields(value)}
    kind = _ANSWERING.get(type(value)) if isinstance(value, SDF) else None
    held = copy.copy(value) if kind is None else object.__new__(kind)
    for name, v in changed.items():
        object.__setattr__(held, name, v)
    if kind is not None:
        object.__setattr__(held, "_field", _written(held))
    return held


def _written(solid: Any) -> tuple[_Field, int] | None:
    """A solid in the library, and which of the field's it is; None where it has no form there."""
    w = _Writer()
    try:
        k = w.solid(solid)
    except _UnwrittenError:
        return None
    ints, floats = np.array([w.count, *w.ints], dtype=np.int64), np.array(w.floats, dtype=np.float64)
    lib = fv.library()
    handle = None if lib is None else lib.ffield_make(ints.ctypes.data, len(ints), floats.ctypes.data, len(floats))
    return None if not handle else (_Field(lib, handle), k)

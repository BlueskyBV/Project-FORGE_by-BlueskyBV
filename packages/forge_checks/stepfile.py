"""Forge's own reading of the STEP files it ships: the solids a file writes, their faces, edges and corners.

OpenCascade writes Forge's STEP files, and OpenCascade read them back to be
judged: what its writer and its reader both had wrong showed nowhere. Here
the file is read again by Forge's own code, from its text
(:mod:`~forge_checks.part21`), as any other program reads it: each solid's
shells, each face's surface and which side of it the material is on, the
loops of edges round each face, each edge's curve in space and where it runs
from and to, each corner's point (:mod:`~forge_checks.stepgeom` evaluates
them). The judge's view of what is read is :mod:`~forge_checks.stepview`.

What is read: the shape representations of advanced B-reps, in millimetres
and radians, of closed shells, their faces on the surfaces and along the
curves Forge's parts have. Anything else is refused with its reason
(:class:`~forge_checks.part21.StepTextError`), never guessed at or passed
over: a face that would be missing is said.

An edge's curve is the one in space (a SURFACE_CURVE's or a SEAM_CURVE's
``curve_3d``), which every program can read; its curves in its faces'
parameters are taken only to start looking from on a B-spline surface, and
what is found is held to the curve in space.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .part21 import (
    Enum,
    Instance,
    StepText,
    StepTextError,
    StepUnreadError,
    about,
    read,
)
from .stepgeom import (
    Circle,
    Cone,
    Curve,
    Cylinder,
    Hyperbola,
    Line,
    Parabola,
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

__all__ = ["SCHEMAS", "Corner", "Edge", "Face", "Shell", "Solid", "Use", "parts"]

Array = NDArray[np.float64]

#: The schemas read: AP203, AP214 and AP242, their geometry written alike.
SCHEMAS = ("CONFIG_CONTROL_DESIGN", "AP203_CONFIGURATION_CONTROLLED_3D_DESIGN_OF_MECHANICAL_PARTS_AND_ASSEMBLIES_MIM_LF",
           "AUTOMOTIVE_DESIGN", "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF")  # fmt: skip
#: How far a corner may be from the end of its edge's curve (mm), and how much of the curve's length from its end a
#: B-spline that stops short of it may be asked at.
_AT_ITS_END = 1e-3


@dataclass(eq=False)
class Corner:
    """VERTEX_POINT: ``same``, another written at the very same place that it is, where a loop goes from the one to the
    other. (OpenCascade's writer gives each loop of a face that touches another its own, and leaves the loops of the
    faces beside it broken there: V2-stage4b-0d1.md, 10.)"""

    number: int
    at: Array
    same: Corner | None = None

    @property
    def one(self) -> Corner:
        found = self
        while found.same is not None:
            found = found.same
        return found


@dataclass(frozen=True, eq=False)
class Edge:
    """EDGE_CURVE: from ``start`` to ``end`` along its curve, whose parameter is ``first`` at the start and ``last`` at the
    end (less, where it runs against the curve)."""

    number: int
    start: Corner
    end: Corner
    curve: Curve
    first: float
    last: float
    #: Its curves in its faces' parameters, by the surface's number.
    flat: Mapping[int, tuple[Curve, ...]] = field(default_factory=dict)

    def at(self, share: Array) -> Array:
        """The curve's parameters at these shares of the way from its start."""
        return np.asarray(self.first + share * (self.last - self.first))

    @cached_property
    def loose(self) -> float:
        """How far its corners are from its curve's ends."""
        ends = self.curve.points(np.array([self.first, self.last]))
        return float(fv.norm(ends - np.stack([self.start.at, self.end.at]), axis=1).max())


@dataclass(frozen=True, eq=False)
class Use:
    """An edge as a face goes along it: the way it runs, or against it."""

    edge: Edge
    forward: bool

    @property
    def start(self) -> Corner:
        return self.edge.start if self.forward else self.edge.end

    @property
    def end(self) -> Corner:
        return self.edge.end if self.forward else self.edge.start


@dataclass(frozen=True, eq=False)
class Face:
    """ADVANCED_FACE: its surface (by its number too), whether it faces out of the material the way the surface's own
    normal does, its loops, each running anticlockwise seen from outside the material, and the places in it said to be
    bounds of it (VERTEX_LOOP: a ball's poles, which bound nothing)."""

    number: int
    surface: Surface
    on: int
    same: bool
    loops: tuple[tuple[Use, ...], ...]
    places: tuple[Corner, ...] = ()


@dataclass(frozen=True, eq=False)
class Shell:
    """CLOSED_SHELL, as the solid has it: every face's material on the solid's side."""

    number: int
    faces: tuple[Face, ...]


@dataclass(frozen=True, eq=False)
class Solid:
    """MANIFOLD_SOLID_BREP, and BREP_WITH_VOIDS: the shell round it, and those round its sealed hollows; how far its
    edges may be from its faces, as the file says (mm)."""

    number: int
    outer: Shell
    voids: tuple[Shell, ...]
    uncertainty: float

    @property
    def shells(self) -> tuple[Shell, ...]:
        return (self.outer, *self.voids)

    @property
    def faces(self) -> tuple[Face, ...]:
        return tuple(face for shell in self.shells for face in shell.faces)


def parts(data: bytes) -> dict[str, tuple[Solid, ...]]:
    """Each part's solids, by its product's name."""
    return _Reader(read(data)).parts()


class _Reader:
    """A file's solids, each instance made once."""

    def __init__(self, text: StepText) -> None:
        if text.schema.upper() not in SCHEMAS:
            raise StepUnreadError(f"its schema is {text.schema}, not one read here")
        self.text = text
        self._corners: dict[int, Corner] = {}
        self._edges: dict[int, Edge] = {}
        self._surfaces: dict[int, Surface] = {}

    # --- products -------------------------------------------------------------------
    def parts(self) -> dict[str, tuple[Solid, ...]]:
        found: dict[str, tuple[Solid, ...]] = {}
        held = 0
        for said in self.text.of("SHAPE_DEFINITION_REPRESENTATION"):
            shape = self.text.at(said.args[1])
            if "ADVANCED_BREP_SHAPE_REPRESENTATION" not in shape.types:
                continue  # (an assembly's own: where its parts go)
            name = self._product(said)
            if name in found:
                raise StepTextError(f"two parts are named {name!r}")
            found[name] = self._solids(shape)
            held += len(found[name])
        written = sum(1 for kind in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS") for _ in self.text.of(kind))
        if not found:
            raise StepTextError("it has no part written as a B-rep")
        if held != written:
            raise StepTextError(f"it writes {written} solids, {held} of them a part's")
        return found

    def _product(self, said: Instance) -> str:
        shape = self.text.at(said.args[0], "PRODUCT_DEFINITION_SHAPE")
        made = self.text.at(shape.args[2], "PRODUCT_DEFINITION")
        version = self.text.at(made.args[2], "PRODUCT_DEFINITION_FORMATION",
                               "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE")  # fmt: skip
        product = self.text.at(version.args[2], "PRODUCT")
        if not isinstance(product.args[1], str):
            raise StepTextError(f"#{product.number}: a product has a name")
        return product.args[1]

    def _solids(self, shape: Instance) -> tuple[Solid, ...]:
        uncertainty = self._units(self.text.at(shape.args[2]))
        found = []
        for value in self.text.many(shape.args[1]):
            item = self.text.at(value)
            if item.name == "AXIS2_PLACEMENT_3D":
                continue  # the frame it is written in: the file's own
            if item.name == "MANIFOLD_SOLID_BREP":
                found.append(Solid(item.number, self._shell(item.args[1]), (), uncertainty))
            elif item.name == "BREP_WITH_VOIDS":
                voids = tuple(self._shell(v) for v in self.text.many(item.args[2]))
                found.append(Solid(item.number, self._shell(item.args[1]), voids, uncertainty))
            else:
                raise StepUnreadError(f"#{item.number}: a {item.name} beside a part's solids isn't read")
        if not found:
            raise StepTextError(f"#{shape.number}: a part with no solid")
        return tuple(found)

    def _units(self, context: Instance) -> float:
        """That its lengths are millimetres and its angles radians; how far it says edges may be from faces (mm)."""
        kinds = {}
        for value in self.text.many(context.types.get("GLOBAL_UNIT_ASSIGNED_CONTEXT", ((),))[0]):
            unit = self.text.at(value)
            for kind in ("LENGTH_UNIT", "PLANE_ANGLE_UNIT"):
                if kind in unit.types:
                    kinds[kind] = unit.types.get("SI_UNIT")
        if kinds.get("LENGTH_UNIT") != (Enum("MILLI"), Enum("METRE")):
            raise StepTextError("its lengths aren't in millimetres")
        if kinds.get("PLANE_ANGLE_UNIT") != (None, Enum("RADIAN")):
            raise StepTextError("its angles aren't in radians")
        said = context.types.get("GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT", ((),))[0]
        found = [self.text.number(self.text.at(v, "UNCERTAINTY_MEASURE_WITH_UNIT").args[0]) for v in self.text.many(said)]
        if len(found) != 1 or not 0.0 < found[0] < 1.0:
            raise StepTextError("it doesn't say how far its edges may be from its faces")
        return found[0]

    # --- shells, faces, loops ---------------------------------------------------------
    def _shell(self, value: Any) -> Shell:
        item, turned = self.text.at(value, "CLOSED_SHELL", "ORIENTED_CLOSED_SHELL"), False
        if item.name == "ORIENTED_CLOSED_SHELL":
            turned = not self.text.yes(item.args[3])
            item = self.text.at(item.args[2], "CLOSED_SHELL")
        faces = tuple(self._face(v, turned) for v in self.text.many(item.args[1]))
        if not faces:
            raise StepTextError(f"#{item.number}: a shell with no face")
        return Shell(item.number, faces)

    def _face(self, value: Any, turned: bool) -> Face:
        item = self.text.at(value, "ADVANCED_FACE")
        surface = self.text.at(item.args[2])
        same = self.text.yes(item.args[3])
        loops, places = [], []
        for bound in self.text.many(item.args[1]):
            held = self.text.at(bound, "FACE_BOUND", "FACE_OUTER_BOUND")
            loop = self.text.at(held.args[1])
            if loop.name == "VERTEX_LOOP":
                places.append(self._corner(loop.args[1]))
                continue
            if loop.name != "EDGE_LOOP":
                raise StepUnreadError(f"#{item.number}: a face bounded by a {loop.name} isn't read")
            uses = tuple(self._use(v) for v in self.text.many(loop.args[1]))
            # A bound's loop runs anticlockwise about the face's own normal, or, said so, the other way.
            if self.text.yes(held.args[2]) == turned:
                uses = tuple(Use(use.edge, not use.forward) for use in reversed(uses))
            for one, after in zip(uses, (*uses[1:], *uses[:1]), strict=True):
                a, b = one.end.one, after.start.one
                if a is not b:
                    if not np.array_equal(a.at, b.at):
                        raise StepTextError(f"#{loop.number}: its edges don't follow on from one another")
                    b.same = a
            loops.append(uses)
        if not loops:
            raise StepUnreadError(f"#{item.number}: a face with no edge round it isn't read")
        return Face(item.number, self._surface(surface), surface.number, same != turned, tuple(loops), tuple(places))

    def _use(self, value: Any) -> Use:
        item = self.text.at(value, "ORIENTED_EDGE")
        return Use(self._edge(self.text.at(item.args[3], "EDGE_CURVE")), self.text.yes(item.args[4]))

    # --- edges and corners --------------------------------------------------------------
    def _corner(self, value: Any) -> Corner:
        item = self.text.at(value, "VERTEX_POINT")
        if item.number not in self._corners:
            self._corners[item.number] = Corner(item.number, self._point(item.args[1]))
        return self._corners[item.number]

    def _edge(self, item: Instance) -> Edge:
        if item.number not in self._edges:
            start, end = self._corner(item.args[1]), self._corner(item.args[2])
            curve, flat = self._curve_of_edge(self.text.at(item.args[3]))
            try:
                first, last = _ends(curve, start, end, self.text.yes(item.args[4]))
            except ValueError as error:
                raise about(item.number, error) from None
            edge = Edge(item.number, start, end, curve, first, last, flat)
            if not edge.loose <= _AT_ITS_END:
                raise StepTextError(f"#{item.number}: its corners are {edge.loose:.3g} mm off its curve's ends")
            self._edges[item.number] = edge
        return self._edges[item.number]

    def _curve_of_edge(self, item: Instance) -> tuple[Curve, dict[int, tuple[Curve, ...]]]:
        flat: dict[int, tuple[Curve, ...]] = {}
        if item.name in ("SURFACE_CURVE", "SEAM_CURVE"):
            for value in self.text.many(item.args[2]):
                also = self.text.at(value, "PCURVE", "PLANE")
                if also.name != "PCURVE":
                    continue
                on = self.text.at(also.args[1])
                if "B_SPLINE_SURFACE" not in on.name:
                    continue  # its feet there are closed forms
                shape = self.text.at(also.args[2], "DEFINITIONAL_REPRESENTATION")
                # (Two on one surface: where it closes on itself, one for each end of it.)
                flat[on.number] = (*flat.get(on.number, ()), self._curve(self.text.at(self.text.many(shape.args[1])[0]), 2))
            item = self.text.at(item.args[1])
        return self._curve(item, 3), flat

    # --- geometry ---------------------------------------------------------------------
    def _point(self, value: Any, dimension: int = 3) -> Array:
        return np.array(self.text.numbers(self.text.at(value, "CARTESIAN_POINT").args[1], dimension), dtype=np.float64)

    def _way(self, value: Any, dimension: int = 3) -> Array:
        return np.array(self.text.numbers(self.text.at(value, "DIRECTION").args[1], dimension), dtype=np.float64)

    def _placement(self, value: Any, dimension: int = 3) -> Placement:
        if dimension == 2:
            item = self.text.at(value, "AXIS2_PLACEMENT_2D")
            origin = np.append(self._point(item.args[1], 2), 0.0)
            x = None if item.args[2] is None else np.append(self._way(item.args[2], 2), 0.0)
            return Placement.of(origin, None, x)
        item = self.text.at(value, "AXIS2_PLACEMENT_3D")
        axis, reference = (None if item.args[k] is None else self._way(item.args[k]) for k in (2, 3))
        return Placement.of(self._point(item.args[1]), axis, reference)

    def _length(self, value: Any, what: str) -> float:
        found = self.text.number(value)
        if not found > 0.0:
            raise StepTextError(f"{what} is more than nought, not {found}")
        return found

    def _curve(self, item: Instance, dimension: int) -> Curve:
        try:
            if item.name == "LINE":
                along = self.text.at(item.args[2], "VECTOR")
                way = self._way(along.args[1], dimension)
                return Line(self._point(item.args[1], dimension),
                            way * (self._length(along.args[2], "a vector's length") / float(fv.norm(way))))  # fmt: skip
            if item.name in ("CIRCLE", "ELLIPSE"):
                a = self._length(item.args[2], "a circle's radius")
                b = a if item.name == "CIRCLE" else self._length(item.args[3], "an ellipse's half axis")
                return Circle(self._placement(item.args[1], dimension), a, b)
            if item.name == "HYPERBOLA":
                return Hyperbola(self._placement(item.args[1], dimension), self._length(item.args[2], "a hyperbola's half axis"),
                                 self._length(item.args[3], "a hyperbola's half axis"))  # fmt: skip
            if item.name == "PARABOLA":
                return Parabola(self._placement(item.args[1], dimension), self._length(item.args[2], "a parabola's focus"))
            if "B_SPLINE_CURVE" in item.types or item.name == "B_SPLINE_CURVE_WITH_KNOTS":
                return self._spline(item, dimension)
        except (ValueError, IndexError) as error:
            raise about(item.number, error) from None
        raise StepUnreadError(f"#{item.number}: a {item.name} isn't a curve read here")

    def _spline(self, item: Instance, dimension: int) -> Spline:
        if len(item.types) == 1:
            _, degree, poles, _, _, _, times, knots, _ = item.args
            weights = None
        else:
            degree, poles, _, _, _ = item.types["B_SPLINE_CURVE"]
            times, knots, _ = item.types["B_SPLINE_CURVE_WITH_KNOTS"]
            weights = np.array(self.text.numbers(item.types["RATIONAL_B_SPLINE_CURVE"][0]), dtype=np.float64)
        poles = np.stack([self._point(v, dimension) for v in self.text.many(poles)])
        if weights is not None and len(weights) != len(poles):
            raise ValueError("a weight for each pole")
        return Spline(_whole(degree), self._knots(times, knots), poles, weights)

    def _knots(self, times: Any, knots: Any) -> Array:
        return np.repeat(np.array(self.text.numbers(knots), dtype=np.float64),
                         np.array([_whole(t) for t in self.text.many(times)], dtype=np.int64))  # fmt: skip

    def _surface(self, item: Instance) -> Surface:
        if item.number not in self._surfaces:
            try:
                self._surfaces[item.number] = self._made(item)
            except (ValueError, IndexError) as error:
                raise about(item.number, error) from None
        return self._surfaces[item.number]

    def _made(self, item: Instance) -> Surface:
        name = item.name
        if name == "PLANE":
            return Plane(self._placement(item.args[1]))
        if name == "CYLINDRICAL_SURFACE":
            return Cylinder(self._placement(item.args[1]), self._length(item.args[2], "a cylinder's radius"))
        if name == "CONICAL_SURFACE":
            half = self.text.number(item.args[3])
            r = self.text.number(item.args[2])
            if not (r >= 0.0 and 0.0 < abs(half) < math.pi / 2.0):
                raise ValueError(f"a cone {r} across, its half angle {half}")
            return Cone(self._placement(item.args[1]), r, half)
        if name == "SPHERICAL_SURFACE":
            return Sphere(self._placement(item.args[1]), self._length(item.args[2], "a ball's radius"))
        if name in ("TOROIDAL_SURFACE", "DEGENERATE_TOROIDAL_SURFACE"):
            return Torus(self._placement(item.args[1]), self.text.number(item.args[2]),
                         self._length(item.args[3], "a torus's tube's radius"))  # fmt: skip
        if name == "SURFACE_OF_LINEAR_EXTRUSION":
            along = self.text.at(item.args[2], "VECTOR")
            way = self._way(along.args[1])
            return Swept(self._curve(self.text.at(item.args[1]), 3),
                         way * (self._length(along.args[2], "a vector's length") / float(fv.norm(way))))  # fmt: skip
        if name == "SURFACE_OF_REVOLUTION":
            axis = self.text.at(item.args[2], "AXIS1_PLACEMENT")
            z = np.array([0.0, 0.0, 1.0]) if axis.args[2] is None else self._way(axis.args[2])
            return Revolved(self._point(axis.args[1]), np.asarray(z / float(fv.norm(z))),
                            self._curve(self.text.at(item.args[1]), 3))  # fmt: skip
        if "B_SPLINE_SURFACE" in item.types or name == "B_SPLINE_SURFACE_WITH_KNOTS":
            return self._spline_surface(item)
        raise StepUnreadError(f"#{item.number}: a {name} isn't a surface read here")

    def _spline_surface(self, item: Instance) -> SplineSurface:
        weights = None
        if len(item.types) == 1:
            _, p, q, poles, _, _, _, _, times_u, times_v, knots_u, knots_v, _ = item.args
        else:
            p, q, poles, _, _, _, _ = item.types["B_SPLINE_SURFACE"]
            times_u, times_v, knots_u, knots_v, _ = item.types["B_SPLINE_SURFACE_WITH_KNOTS"]
            weights = np.array([self.text.numbers(row) for row in self.text.many(item.types["RATIONAL_B_SPLINE_SURFACE"][0])],
                               dtype=np.float64)  # fmt: skip
        net = np.array([[self._point(v) for v in self.text.many(row)] for row in self.text.many(poles)], dtype=np.float64)
        if weights is not None and weights.shape != net.shape[:2]:
            raise ValueError("a weight for each pole")
        return SplineSurface((_whole(p), _whole(q)), (self._knots(times_u, knots_u), self._knots(times_v, knots_v)), net,
                             weights)  # fmt: skip


def _whole(value: Any) -> int:
    if type(value) is not int or not 0 < value < 1000:
        raise ValueError(f"a whole number is asked, not {value!r}")
    return value


def _ends(curve: Curve, start: Corner, end: Corner, along: bool) -> tuple[float, float]:
    """The curve's parameters at an edge's start and end: ``along`` the curve, or against it; once round it where the
    edge starts and ends at one corner."""
    if curve.span is not None:  # it ends: at its corners, or beyond them
        lo, hi = curve.span
        if not along:
            start, end = end, start
        ends = curve.points(np.array([lo, hi]))
        off = fv.norm(ends - np.stack([start.at, end.at]), axis=1)
        if off[0] > _AT_ITS_END / 1e3:
            lo = float(curve.params(start.at[None, :])[0])
        if off[1] > _AT_ITS_END / 1e3:
            hi = float(curve.params(end.at[None, :])[0])
        if not lo < hi:
            raise ValueError("an edge runs along its curve from its start to its end")
        return (lo, hi) if along else (hi, lo)
    first, last = (float(x) for x in curve.params(np.stack([start.at, end.at])))
    if curve.period is None:
        if (last > first) is not along:
            raise ValueError("an edge runs along its line from its start to its end")
        return first, last
    turn = curve.period
    round_ = turn if start is end else (last - first if along else first - last) % turn
    return first, first + (round_ if along else -round_)

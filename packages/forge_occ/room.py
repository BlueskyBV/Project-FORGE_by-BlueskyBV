"""Whether a rounding (a bevel) OpenCascade refused has room: the part it is made on, measured round the edges it takes.

A round of radius ``r`` along an edge ends on each face beside it where the
ball rolling along the edge touches it, ``r / tan(φ / 2)`` in from the edge
where the faces meet at ``φ``; a bevel ends its size in on each. Where the
face has an edge of its own nearer than that (a hole's mouth, the foot of
something standing there, the face's far side), the definitions' rounding
has nothing to end on there: no kernel makes it, and what one made instead
would not be what was asked. The spec's checks ask about most such places
before anything is built (:func:`~forge_spec.items.checks._common.reached_into`
and the like), each from what it knows of two items; a part drawn wildly
enough gets past them, where a third item, or a corner two of them make, is
in the way. The ending is then the spec's (a CAN'T, with what is in the way
and what would fit), as a part that comes apart is
(:mod:`forge_occ.apart`), and not Forge's.

Measured on the exact part the refused step was given, never guessed: each
edge rounded, at :data:`_ALONG` places along it, how far in the round
reaches on the face either side, and how near the face's other edges come
to it there. Where everything is far enough, nothing is said, and the
refusal stands as OpenCascade's.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import (
    BRepAdaptor_Curve,
    BRepAdaptor_Curve2d,
    BRepAdaptor_Surface,
)
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedDataMapOfShapeListOfShape,
)
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS

from .backend import OccBackend
from .errors import OccError
from .occt import edges, plane_of, vertices
from .refs import RUNS_ON, resolve_reference

__all__ = ["NoEdge", "NoRoom", "no_room"]

Array = NDArray[np.float64]

#: Pieces each edge rounded is measured in: straight between them, a circle 50 mm in radius is 0.001 mm out.
_PIECES = 512
#: Places along each other edge of a face how near it comes is measured at.
_ASKED = 129
#: What cuts the edge rounded is in the round's way where it leans over the edge, as far from it as this much of the way
#: gone along it at the most (45°): one more upright only ends the round.
_LEANS = 0.7072
#: How little of a face left beside a round is as good as none (mm): what the spec's checks leave (``SLIVER``).
_LEFT = 0.01


@dataclass(frozen=True)
class NoRoom:
    """A rounding with no room: the item, what it rounds (its faces' item), how far it reaches there (``reach`` mm),
    whose edge is in the way (None: its own faces' far side), how near (``near`` mm), and the largest size that fits
    there, or None."""

    item: str
    bevel: bool
    size: float
    of: str | None
    by: str | None
    reach: float
    near: float
    fits: float | None
    #: Whether what is in the way is another edge it rounds, its round reaching in as well.
    both: bool = False

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        does = "bevel" if self.bevel else "round"
        where = f"on a face of {self.of}" if self.of else "on a face beside its edge"
        if self.both:
            fits = f"; less than {self.fits:.3g} mm fits there" if self.fits is not None and self.fits > 0.01 else ""
            return (f"{self.item} has no room: its {self.size:g} mm {does}s would reach {self.reach:.3g} mm in {where} "
                    f"from each of two edges {self.near:.3g} mm apart there{fits}")  # fmt: skip
        what = f"{self.by} meets that face" if self.by and self.by != self.of else "that face ends"
        fits = f"; less than {self.fits:.3g} mm fits there" if self.fits is not None and self.fits > 0.01 else ""
        return (f"{self.item} has no room: its {self.size:g} mm {does} would reach {self.reach:.3g} mm in {where}, and "
                f"{what} {self.near:.3g} mm from the edge it {does}s{fits}")  # fmt: skip


@dataclass(frozen=True)
class NoEdge:
    """A rounding none of whose edges is on the part it is made on: the item, and what it rounds."""

    item: str
    bevel: bool

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        return (f"{self.item} has no edge to {'bevel' if self.bevel else 'round'}: none of the edges it names is left on "
                "the part, each within another body or cut away")  # fmt: skip


def no_room(planned: Any, built: Any, judge: Any = None, *, backend: Any = None) -> NoRoom | NoEdge | None:
    """Why a refused rounding has no room (see the module), its tightest place: ``planned`` the plan, ``built`` what
    building it came to (a :class:`~forge_occ.planned.PlannedBuild` with a gap); None where every way it was refused
    isn't a rounding's, or it has room everywhere, or that can't be told.

    One with no gap, built but held by its judge: the first of its
    roundings with no room, where one has none (or no edge to round, where
    ``judge``, the spec's, is sure of none): made anyway, what it made
    isn't the definitions' (a fuzz's rod's end bevelled up to a ball's
    joint, rounded there before it: V2-stage4b-0c.md 3.5, revision 28, step
    4's seventy-eighth part).

    One refused because its edges run on smoothly into another rounding's (a
    post's upright edges, where its top's rounded ones meet over them), which
    has no room where it is made after it, as such are (4.7): that one's room
    (the eighty-second part)."""
    choice = dict(built.choice)
    if built.gap is not None:
        # As its definitions' order has it: nothing planned after it made before it (a post's upright edges bevelled on
        # its own tool, their bevels then in the way of its top's, which comes first).
        keys = [found.key for found in planned.items]
        at = max(n for n, found in enumerate(planned.items) if found.item == built.gap.item)
        choice = {key: way for key, way in choice.items() if keys.index(key) <= at}
    found = _no_room(planned, choice, None if built.gap is None else built.gap.item, judge, backend)
    if found is not None or built.gap is None or RUNS_ON not in built.gap.reason:
        return found
    for key, choice in {r.item: r.choice for r in built.refusals}.items():
        item = planned.planned(key).item
        if item != built.gap.item and planned.planned(key).kind == "fillet":  # (a bevel's mitres meet the edges at an angle)
            found = _no_room(planned, choice, item, None, backend)
            if isinstance(found, NoRoom):
                return found
    return None


def _no_room(planned: Any, choice: Mapping[str, int], gap: str | None, judge: Any,
             backend: Any) -> NoRoom | NoEdge | None:  # fmt: skip
    """:func:`no_room` of one build, made as ``choice`` says: where its ``gap`` (an item) is refused, or None."""
    written = planned.written(choice)
    products: dict[str, Any] = {}
    refused = None
    try:
        (backend or OccBackend()).build(written.document, "part", kept=products)
    except OccError as error:
        refused = str(error.detail.get("step", ""))
        owner = written.owners.get(refused)
        if gap is None or owner is None or planned.planned(owner).item != gap:
            return None
    else:
        if gap is not None:
            return None
    items = {key: planned.planned(k).item for key, k in written.owners.items()}
    for step in written.document.steps("part"):
        if step.op not in ("fillet", "chamfer") or (refused is not None and step.id != refused):
            continue
        bevel = step.op == "chamfer"
        size = _size(step, "distance" if bevel else "radius")
        if size is None or step.id not in items or not all(i in products for i in step.inputs):
            continue
        part = products[step.inputs[0]]
        try:
            chosen = resolve_reference(part, step.references["edges"], tangent=True).edges
        except OccError as error:
            sure = judge is not None and any(r.item == items[step.id] for r in judge.part.rounded)
            if refused is not None and judge is not None and not sure and _none_found(error):
                return NoEdge(items[step.id], bevel)
            continue
        found = _tightest(part, chosen, size, bevel, items[step.id], items)
        if found is not None:
            return found
    return None


def _none_found(error: OccError) -> bool:
    """Whether a reference found none of what it names (not too many, or another)."""
    return "found 0 edges" in str(error.message)


def _size(step: Any, name: str) -> float | None:
    """A step's length, where it is written as one (a plan's are)."""
    quantity = getattr(step.params.get(name), "quantity", None)
    return None if quantity is None else float(quantity.value_in("mm"))


@dataclass(frozen=True, eq=False)
class _Taken:
    """An edge rounded, on one of its two faces: its line in straight pieces, how far into the face the round reaches at
    each corner of it (mm), the way into the face there, and whether it closes on itself."""

    edge: Any
    face: Any
    line: Array
    reach: Array
    into: Array
    closed: bool

    def from_(self, points: Array, on_at: tuple[bool, bool] = (False, False)) -> tuple[Array, Array, NDArray[np.bool_]]:
        """How far each point is from the line, the reach where it is nearest, and whether that is on it: not past an
        end of it, but where the round goes on from that end round a corner (``on_at``: its start, its end), as far
        round it; and whether it is over the face from there, not behind the edge (across a thin rib's foot from it, a
        hole in the face)."""
        a, b = self.line[:-1], self.line[1:]
        ab = b - a
        long = np.maximum(fv.dot(ab, ab), 1e-300)
        far, reach, on = [], [], []
        for p in points:
            t = np.clip(fv.dot(p - a, ab) / long, 0.0, 1.0)
            d = a + t[:, None] * ab - p
            square = fv.dot(d, d)
            i = int(np.argmin(square))
            far.append(math.sqrt(float(square[i])))
            reach.append(float(self.reach[i] + t[i] * (self.reach[i + 1] - self.reach[i])))
            past = (i == 0 and t[i] <= 0.0 and not on_at[0]) or (i == len(t) - 1 and t[i] >= 1.0 and not on_at[1])
            ahead = float(fv.dot(p - (a[i] + t[i] * ab[i]), self.into[i] + self.into[i + 1])) > 0.0
            on.append(ahead and (self.closed or not past))
        return np.array(far), np.array(reach), np.array(on, dtype=bool)

    def meets(self, other: Any) -> bool:
        return any(v.IsSame(w) for v in vertices(self.edge) for w in vertices(other))


def _tightest(part: Any, chosen: Sequence[Any], size: float, bevel: bool, item: str,
              items: Mapping[str, str]) -> NoRoom | None:  # fmt: skip
    """The place a rounding of ``chosen`` has least room for its size, where it has none."""
    beside = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(part.shape, TopAbs_EDGE, TopAbs_FACE, beside)
    taken = [t for edge in chosen for t in _taken(edge, beside, size, bevel)]
    found: list[NoRoom] = []

    def say(t: _Taken, by: Any, near: float, reach: float, fits: float, both: bool = False) -> None:
        mine = _items_of(part, t.face, items)
        past = _items_across(part, t.edge, t.face, beside, items)
        of = next((i for i in mine if i in past), next(iter(mine), None))
        theirs = () if by is None else _items_across(part, by, t.face, beside, items)
        whose = next((i for i in theirs if i not in mine), next(iter(theirs), None))
        found.append(NoRoom(item, bevel, size, of, whose, reach, near, max(fits, 0.0), both))

    for t in taken:
        mine = [o for o in taken if o.face.IsSame(t.face)]
        ends = vertices(t.edge)
        corner = tuple(any(_at(v, p) and any(v.IsSame(w) for o in mine if not o.edge.IsSame(t.edge)
                                             for w in vertices(o.edge)) for v in ends)
                       for p in (t.line[0], t.line[-1]))  # fmt: skip
        for other in edges(t.face):
            if BRep_Tool.Degenerated_s(TopoDS.Edge(other)) or other.IsSame(t.edge):
                continue
            if all(TopoDS.Face(f).IsSame(t.face) for f in _faces_of(other, beside)):
                continue  # its own seam, the face on both sides of it (a ball's, its pole beside a joint): it goes on
            too = next((o for o in mine if o.edge.IsSame(other)), None)
            if t.meets(other) and (too is not None or not _another(part, other, t, beside, items)):
                continue  # a corner of the face: the rounds, or the round and the face beside, meet there
            points = _points(other)
            near, _, _ = t.from_(points, (corner[0], corner[1]))
            i = int(np.argmin(near))  # looked at closer where it comes nearest: its places are far apart on a long edge
            points = np.concatenate([points, _points(other, max(i - 1, 0), min(i + 1, len(points) - 1))])
            far, reach, on = t.from_(points, (corner[0], corner[1]))
            theirs = np.zeros(len(far)) if too is None else _along(too, points)
            if t.meets(other):  # what cuts the edge itself: where they part from each other, and it leans over the edge
                on &= (far > 0.25 * reach) & (far < _LEANS * _off(t, other, points))
            short = np.where(on, (far - _LEFT) / np.maximum(reach + theirs, 1e-300), math.inf)
            i = int(np.argmin(short))
            if short[i] < 1.0:
                say(t, other, float(far[i]), float(reach[i]), float(short[i]) * size, too is not None)
        # Its own far side: a round end narrower than the round all round it.
        if t.closed and plane_of(t.face) is not None:
            inner = t.line + t.into * t.reach[:, None]
            back, reach, _ = t.from_(inner)
            short = back / np.maximum(reach, 1e-300)
            i = int(np.argmin(short))
            if short[i] < 1.0 - 1e-3:
                across = float(back[i] + reach[i])
                say(t, None, across, float(reach[i]), size * (across / 2 - _LEFT) / float(reach[i]))
    return min(found, key=lambda n: n.fits if n.fits is not None else math.inf) if found else None


def _along(taken: _Taken, points: Array) -> Array:
    """The reach of an edge rounded at places of it."""
    return np.array([taken.reach[int(np.argmin(fv.dot(taken.line - p, taken.line - p)))] for p in points])


def _at(vertex: Any, p: Array) -> bool:
    return bool(BRep_Tool.Pnt_s(TopoDS.Vertex(vertex)).Distance(gp_Pnt(*(float(c) for c in p))) < 1e-6)


def _off(t: _Taken, other: Any, points: Array) -> Array:
    """How far each point is from the nearest corner another edge shares with the edge rounded (mm)."""
    shared = [BRep_Tool.Pnt_s(TopoDS.Vertex(v)) for v in vertices(other) if any(v.IsSame(w) for w in vertices(t.edge))]
    away = [points - np.array([p.X(), p.Y(), p.Z()]) for p in shared]
    return np.min([np.sqrt(fv.dot(d, d)) for d in away], axis=0) if away else np.full(len(points), math.inf)


def _another(part: Any, other: Any, t: _Taken, beside: Any, items: Mapping[str, str]) -> bool:
    """Whether an edge of a face is another item's (a hole's mouth that cuts the edge rounded): not the face's own
    item's, nor that of the face past the edge rounded, but where that is several items' as one, and the edge rounded
    one's of them alone (a dome's rim on a flat face its block's bottom goes on)."""
    mine = _items_of(part, t.face, items)
    past = _items_across(part, t.edge, t.face, beside, items)
    own = {*mine} if {*mine} & {*past} else {*mine, *past}
    by = _items_across(part, other, t.face, beside, items)
    return bool(by) and not own & {*by}


def _taken(edge: Any, beside: Any, size: float, bevel: bool) -> list[_Taken]:
    """An edge rounded, on each of its two faces; none where it isn't between two."""
    k = beside.FindIndex(edge)
    edge = TopoDS.Edge(edge)
    if k < 1 or BRep_Tool.Degenerated_s(edge):
        return []
    found: list[Any] = []
    for face in beside.FindFromIndex(k):
        if not any(face.IsSame(f) for f in found):
            found.append(TopoDS.Face(face))
    if len(found) != 2:
        return []
    curve = BRepAdaptor_Curve(edge)
    t0, t1 = curve.FirstParameter(), curve.LastParameter()
    pcurves = [BRepAdaptor_Curve2d(edge, f) for f in found]
    surfaces = [BRepAdaptor_Surface(f) for f in found]
    line, ways, normals = [], [], []
    for i in range(_PIECES + 1):
        t = t0 + (t1 - t0) * i / _PIECES
        p, d = gp_Pnt(), gp_Vec()
        curve.D1(t, p, d)
        if not d.Magnitude() > 0.0:
            continue
        pair: list[Array] = []
        for face, pcurve, surface in zip(found, pcurves, surfaces, strict=True):
            uv = pcurve.Value(t)
            local = BRepLProp_SLProps(surface, uv.X(), uv.Y(), 1, 1e-9)
            if not local.IsNormalDefined():
                break
            n = local.Normal()
            normal = np.array([n.X(), n.Y(), n.Z()])
            pair.append(-normal if face.Orientation() == TopAbs_REVERSED else normal)
        if len(pair) != 2:
            continue
        line.append((p.X(), p.Y(), p.Z()))
        ways.append(np.array([d.X(), d.Y(), d.Z()]) / d.Magnitude())
        normals.append(pair)
    if len(line) < 3:
        return []
    at, way = np.array(line), np.array(ways)
    # The faces turn by ω from one to the other: the ball of a round touches each r·tan(ω / 2) in from the edge.
    turn = [fs.acos(min(max(float(fv.dot(a, b)), -1.0), 1.0)) for a, b in normals]
    reach = np.array([size if bevel else size * fs.tan(min(w, math.pi - 1e-3) / 2) for w in turn])
    ends = at[0] - at[-1]
    closed = float(fv.dot(ends, ends)) < 1e-12
    out = []
    for j, face in enumerate(found):
        into = np.asarray(np.cross(np.array([n[j] for n in normals]), way), dtype=np.float64)
        into = into * _inward(face, at, into)
        out.append(_Taken(edge, face, at, reach, into, closed))
    return out


def _inward(face: Any, at: Array, into: Array) -> float:
    """1 where ``into`` points into the face at the edge's middle, -1 where out of it."""
    i = len(at) // 3
    step = 1e-3
    gaps = []
    for sign in (1.0, -1.0):
        q = at[i] + sign * step * into[i]
        meter = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(gp_Pnt(*(float(c) for c in q))).Vertex(), face)
        gaps.append(float(meter.Value()) if meter.IsDone() else math.inf)
    return 1.0 if gaps[0] <= gaps[1] else -1.0


def _faces_of(edge: Any, beside: Any) -> list[Any]:
    k = beside.FindIndex(edge)
    return [] if k < 1 else list(beside.FindFromIndex(k))


def _points(edge: Any, first: int = 0, last: int = _ASKED - 1) -> Array:
    """Places along an edge, :data:`_ASKED` of them, all along it, or from its ``first`` of those to its ``last``."""
    curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
    whole = curve.FirstParameter(), curve.LastParameter()
    t0, t1 = (whole[0] + (whole[1] - whole[0]) * k / (_ASKED - 1) for k in (first, last))
    found = [curve.Value(t0 + (t1 - t0) * i / (_ASKED - 1)) for i in range(_ASKED)]
    return np.array([[p.X(), p.Y(), p.Z()] for p in found])


def _items_of(part: Any, face: Any, items: Mapping[str, str]) -> tuple[str, ...]:
    """The items a face is of, in the order they are made: two flush faces made one are of both."""
    try:
        held = {items[n.step] for n in part.names.of(face) if n.step in items}
    except KeyError:
        return ()
    return tuple(i for i in dict.fromkeys(items.values()) if i in held)


def _items_across(part: Any, edge: Any, face: Any, beside: Any, items: Mapping[str, str]) -> tuple[str, ...]:
    """The items whose face meets ``face`` along ``edge``."""
    for other in _faces_of(edge, beside):
        if not TopoDS.Face(other).IsSame(face):
            return _items_of(part, TopoDS.Face(other), items)
    return ()

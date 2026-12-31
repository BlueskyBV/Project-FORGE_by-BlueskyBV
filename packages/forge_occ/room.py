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
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.collections import (
    IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as TopTools_IndexedDataMapOfShapeListOfShape,
)
from OCP.GeomAbs import GeomAbs_Circle
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS

from .backend import OccBackend
from .cache import StepCache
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
#: How many of the ways a rounding was refused its room is measured in.
_WAYS = 6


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
    #: What the rounds of a row of its edges leave nothing of: "edge", one ``near`` mm long between two others, or
    #: "corner", one rounded ``near`` mm, its round's middle nearer than they reach; or "mitre", the face itself, where
    #: they meet out from a corner it goes round (``reach`` mm out from it, the face's end ``near`` mm); "" where none.
    row: str = ""

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        does = "bevel" if self.bevel else "round"
        where = f"on a face of {self.of}" if self.of else "on a face beside its edge"
        if self.row == "mitre":
            fits = f"; less than {self.fits:.3g} mm fits there" if self.fits is not None and self.fits > 0.01 else ""
            whose = f"{self.by} meets it" if self.by and self.by != self.of else "it ends"
            return (f"{self.item} has no room: its {self.size:g} mm {does}s of two edges meet {self.reach:.3g} mm out from the "
                    f"corner between them {where}, and {whose} {self.near:.3g} mm out{fits}")  # fmt: skip
        if self.row == "corner":
            fits = f"; less than {self.fits:.3g} mm fits there" if self.fits is not None and self.fits > 0.01 else ""
            return (f"{self.item} has no room: its {self.size:g} mm {does} would reach {self.reach:.3g} mm in {where} from a "
                    f"corner rounded {self.near:.3g} mm, on past the middle of that round{fits}")  # fmt: skip
        if self.row:
            fits = f"; less than {self.fits:.3g} mm fits there" if self.fits is not None and self.fits > 0.01 else ""
            return (f"{self.item} has no room: its {self.size:g} mm {does}s of the edges either side of one {self.near:.3g} mm "
                    f"long {where} leave nothing of it {self.reach:.3g} mm in, where its own {does} would end{fits}")  # fmt: skip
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
    choice, cache = dict(built.choice), StepCache()
    if built.gap is not None:
        # As its definitions' order has it: nothing planned after it made before it (a post's upright edges bevelled on
        # its own tool, their bevels then in the way of its top's, which comes first).
        keys = [found.key for found in planned.items]
        at = max(n for n, found in enumerate(planned.items) if found.item == built.gap.item)
        choice = {key: way for key, way in choice.items() if keys.index(key) <= at}
    found = _no_room(planned, choice, None if built.gap is None else built.gap.item, judge, backend, cache)
    if found is None and built.gap is not None and choice != dict(built.choice):
        # Made after it, that one is refused where this one isn't (a block's bottom edges rounded 2.31 mm, its upright
        # ones then bevelled, their bevels running on into the rounds): what the two leave of an edge between two, made
        # whichever way, is nothing (V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-third part).
        found = _no_room(planned, dict(built.choice), built.gap.item, None, backend, cache)
        found = found if isinstance(found, NoRoom) and found.row else None
    if found is None and built.gap is None and built.unproven is not None:
        # Made a last way its judge held, every way that is surely the definition's refused: its room as those had it (a
        # fuzz's holes in a rod standing in a cone's side, their rims bevelled 1.5 mm, 0.2 mm from the cone).
        refused = next((r for r in built.refusals if planned.planned(r.item).item == built.unproven.item), None)
        found = None if refused is None else _no_room(planned, refused.choice, built.unproven.item, None, backend, cache)
    if found is None and built.gap is not None:
        # Made sooner, too, before what was made since took what it lacks room on (a block over the edge of an M20 rod's
        # end, its joint rounded 0.5 mm, 0.13 mm of the end left beside it, and that the thread's). Every way it was made,
        # the last first: one made in parts may have none of its later parts' edges left (edges by a rule, outside and
        # inside, a slot's mouth 0.135 mm from the block's edge).
        for sooner in [r.choice for r in reversed(built.refusals) if planned.planned(r.item).item == built.gap.item][:_WAYS]:
            found = found or _no_room(planned, sooner, built.gap.item, None, backend, cache)
        found = found if isinstance(found, NoRoom) else None
    if found is not None or built.gap is None or RUNS_ON not in built.gap.reason:
        return found
    for key, choice in {r.item: r.choice for r in built.refusals}.items():
        item = planned.planned(key).item
        if item != built.gap.item and planned.planned(key).kind == "fillet":  # (a bevel's mitres meet the edges at an angle)
            found = _no_room(planned, choice, item, None, backend, cache)
            if isinstance(found, NoRoom):
                return found
    return None


def _no_room(planned: Any, choice: Mapping[str, int], gap: str | None, judge: Any, backend: Any,
             cache: StepCache) -> NoRoom | NoEdge | None:  # fmt: skip
    """:func:`no_room` of one build, made as ``choice`` says: where its ``gap`` (an item) is refused, or None."""
    written = planned.written(choice)
    products: dict[str, Any] = {}
    refused = None
    try:
        (backend or OccBackend()).build(written.document, "part", kept=products, cache=cache)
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

    def say(t: _Taken, by: Any, near: float, reach: float, fits: float, both: bool = False, row: str = "") -> None:
        mine = _items_of(part, t.face, items)
        past = _items_across(part, t.edge, t.face, beside, items)
        of = next((i for i in mine if i in past), next(iter(mine), None))
        theirs = () if by is None else _items_across(part, by, t.face, beside, items)
        whose = next((i for i in theirs if i not in mine), next(iter(theirs), None))
        found.append(NoRoom(item, bevel, size, of, whose, reach, near, max(fits, 0.0), both, row))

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
            if t.meets(other) and too is not None:
                continue  # a corner of the face: the rounds meet there
            points = _points(other)
            near, _, _ = t.from_(points, (corner[0], corner[1]))
            i = int(np.argmin(near))  # looked at closer where it comes nearest: its places are far apart on a long edge
            points = np.concatenate([points, _points(other, max(i - 1, 0), min(i + 1, len(points) - 1))])
            far, reach, on = t.from_(points, (corner[0], corner[1]))
            theirs = np.zeros(len(far)) if too is None else _along(too, points)
            # What cuts the edge itself, or a corner of the face, where the round runs off it: where they part from each
            # other, and it leans over the edge (another item's, or the face's own far side, nothing wide where it meets
            # the edge: a countersink in a rod's side its hole's wall goes out past, the eighty-third part).
            if t.meets(other):
                on &= (far > 0.25 * reach) & (far < _LEANS * _off(t, other, points))
            short = np.where(on, (far - _LEFT) / np.maximum(reach + theirs, 1e-300), math.inf)
            i = int(np.argmin(short))
            if short[i] < 1.0:
                # Where it meets the edge itself they part from nothing: what is said to fit there is none.
                say(t, other, float(far[i]), float(reach[i]), 0.0 if t.meets(other) else float(short[i]) * size,
                    too is not None)
        # An edge between two others rounded, all straight: what their rounds leave of it where its own ends.
        long, taken_off = _row(t, mine)
        if long > 0.0 and long < taken_off + _LEFT:
            say(t, None, long, float(t.reach[0]), size * (long - _LEFT) / taken_off, row="edge")
        turned = _corner_round(t, mine)
        if turned is not None and turned < float(t.reach[0]) + _LEFT:
            say(t, None, turned, float(t.reach[0]), size * (turned - _LEFT) / float(t.reach[0]), row="corner")
        for out, ends_at, by in _mitres(t, mine):
            if ends_at < out + _LEFT:
                say(t, by, ends_at, out, size * (ends_at - _LEFT) / out, row="mitre")
        # Its own far side: a round end narrower than the round all round it.
        if t.closed and plane_of(t.face) is not None:
            inner = t.line + t.into * t.reach[:, None]
            back, reach, _ = t.from_(inner)
            short = back / np.maximum(reach, 1e-300)
            i = int(np.argmin(short))
            if short[i] < 1.0 - 1e-3:
                across = float(back[i] + reach[i])
                say(t, None, across, float(reach[i]), size * (across / 2 - _LEFT) / float(reach[i]))
    # An edge its neighbours' rounds leave nothing of before what those neighbours' own rounds, meeting past it, come to:
    # the least the one is made at is the more exactly said.
    return min(found, key=lambda n: (not n.row, n.fits if n.fits is not None else math.inf)) if found else None


def _row(t: _Taken, mine: Sequence[_Taken]) -> tuple[float, float]:
    """A straight edge's length and how much of it the rounds of the edges either side of it take where its own round
    ends, on their one flat face; (0, 0) where it isn't so.

    Where the outline turns by ω at a corner, the rounds of its two edges meet r·tan(ω / 2) along each, as far in as
    they reach."""
    if t.closed or plane_of(t.face) is None:
        return 0.0, 0.0
    way = t.line[-1] - t.line[0]
    long = math.sqrt(float(fv.dot(way, way)))
    middle = t.line[len(t.line) // 2] - (t.line[0] + t.line[-1]) / 2
    if long <= 0.0 or float(fv.dot(middle, middle)) > 1e-12:
        return 0.0, 0.0
    off = 0.0
    for at, out in ((t.line[0], -way / long), (t.line[-1], way / long)):
        beside = next((o for o in mine if not o.closed and not o.edge.IsSame(t.edge) and _ends_at(o, at) is not None), None)
        if beside is None:
            return 0.0, 0.0
        i = _ends_at(beside, at)
        assert i is not None
        on = beside.line[1] - beside.line[0] if i == 0 else beside.line[-2] - beside.line[-1]
        cos = float(fv.dot(on, out)) / math.sqrt(float(fv.dot(on, on)))
        if float(fv.dot(on, t.into[0])) <= 0.0:  # the outline turns out there: nothing of this edge is taken
            return 0.0, 0.0
        turn = fs.acos(min(max(cos, -1.0), 1.0))
        off += float(beside.reach[i]) * fs.tan(turn / 2)
    return long, off


def _corner_round(t: _Taken, mine: Sequence[_Taken]) -> float | None:
    """The radius of an edge that is an outline's rounded corner, between two others rounded with it, its middle on their
    one flat face's side; None where it isn't one."""
    curve = BRepAdaptor_Curve(t.edge)
    if t.closed or curve.GetType() != GeomAbs_Circle or plane_of(t.face) is None:
        return None
    middle = curve.Circle().Location()
    if float(fv.dot(np.array([middle.X(), middle.Y(), middle.Z()]) - t.line[0], t.into[0])) <= 0.0:
        return None
    if not all(any(not o.edge.IsSame(t.edge) and _ends_at(o, at) is not None for o in mine) for at in (t.line[0], t.line[-1])):
        return None
    return float(curve.Circle().Radius())


def _mitres(t: _Taken, mine: Sequence[_Taken]) -> list[tuple[float, float, Any]]:
    """Each corner of a flat face an edge rounded starts at with another, the face going round it (a post's foot's, their
    joint filled): how far out from it the two rounds meet, how far out the face goes that way, and the edge it ends at.

    A ball can't roll round such a corner touching both sides, so the two rounds run on past it until they meet, on the
    face at ``r (a + b) / (1 + a·b)`` from it, ``a`` and ``b`` square to the edges into the face (a fuzz's post
    turned on an end that bulges, 2.93 mm from its corner, its joint rounded 2.85 mm: they meet 4.03 mm out)."""
    if t.closed or plane_of(t.face) is None:
        return []
    found = []
    at = t.line[0]
    for other in mine:
        i = None if other.closed or other.edge.IsSame(t.edge) else _ends_at(other, at)
        if i is None:
            continue
        a, b = t.into[0], other.into[i]
        on = other.line[1] - at if i == 0 else other.line[-2] - at
        if float(fv.dot(on, a)) >= 0.0:
            continue  # the face is in the corner, not round it
        way = (a * other.reach[i] + b * t.reach[0]) / (1.0 + float(fv.dot(a, b)))
        out = math.sqrt(float(fv.dot(way, way)))
        if not math.isfinite(out) or out <= 0.0:
            continue
        ray = BRepBuilderAPI_MakeEdge(gp_Pnt(*(at + way * (1e-3 / out)).tolist()), gp_Pnt(*(at + 2.0 * way).tolist())).Edge()
        nearest: tuple[float, Any] = (math.inf, None)
        for edge in edges(t.face):
            meter = BRepExtrema_DistShapeShape(ray, edge)
            if meter.IsDone() and meter.Value() < 1e-6:
                p = meter.PointOnShape1(1)
                away = np.array([p.X(), p.Y(), p.Z()]) - at
                nearest = min(nearest, (math.sqrt(float(fv.dot(away, away))), edge), key=lambda n: n[0])
        if nearest[1] is not None:
            found.append((out, nearest[0], nearest[1]))
    return found


def _ends_at(t: _Taken, at: Array) -> int | None:
    """Which end of an edge's line a place is: 0 its first, -1 its last, None neither."""
    return next((i for i in (0, -1) if float(fv.dot(t.line[i] - at, t.line[i] - at)) < 1e-12), None)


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

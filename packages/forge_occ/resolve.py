"""The preview resolves what the shape decides: a cut's end (V2-stage4b-0c.md, 3.5; item 2b's second and third steps), and
the edges a rounding's rule comes to (V2-stage4b-0d2.md, 4; :mod:`.ruled`).

A cut **through the next face** (``{"through_next": true}``, schema 1.8)
goes on until it is out of the part all across its mouth for the first
time, as the shape says. Before the spec is confirmed, the preview finds
how deep that is, on what is made before the cut, built:

1. What is made before it, in the order the part is made (frame.md): the
   spec's items up to it, built through the build loop as the preview
   builds any draft (its roundings made last aren't made yet).
2. Its mouth, carried along its axis past all of that, taken in common with
   it: each solid of what is left lies across a stretch of depths along the
   axis, exactly (its bounds on the axis, from its own surfaces); where no
   stretch is, the mouth is out of the part all across. Where the stretches
   that begin at its face end is where it first comes out. Past there, the
   air under all its mouth is to be at least twice the planner's carry
   deep (0.1 mm): its tool is carried on into it, so that its end touches
   nothing (V2-stage4.md, 5.2; generated part 4944: a hole's end touching
   a flange's underside at a point, OpenCascade left a face across it).
3. Every copy must come out at the same depth (one depth is recorded); that
   depth is written into the draft as the cut's ``reaches``, which the
   person confirms with the rest, the solver and the planner build to, and
   the judge and the generator each check again on their own shapes.

:func:`resolve_draft` does it for a draft; nothing else here changes it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from forge_numeric import scalar as fs
from forge_plan.planner import Plan, _plan
from forge_plan.tools import CARRY
from forge_spec.draft import MOST_FOUND, Choice, EdgeRule, Item, PartSpec, read_draft
from forge_spec.ends import ThroughNext, end_of
from forge_spec.geometry import BallFace, ConeFace, FlatFace, SideFace
from forge_spec.items.solve import SOLVE
from forge_spec.orientation import upright
from forge_spec.outline import Arc, Line, Shape
from forge_spec.placement import Instance, Layout, curved_named, solve, turned_outline
from forge_spec.wire import found_to_wire
from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from .errors import OccError
from .occt import boundary, box_limits, solids, volume
from .planned import PlannedBuild, build_plan
from .ruled import CannotNameError, found_edges
from .spent import Spent, nothing_to_cut

__all__ = ["Resolved", "reaches", "resolve_draft"]

#: How close two stretches of material along a cut are taken to meet, and how close to its face one begins (mm).
_MEET = 1e-7
#: How many places a depth the preview finds is kept to (mm): the spec holds no float noise; and how close the
#: copies' depths are to be one.
_PLACES, _SAME = 6, 1e-6
#: How far past what is made before it a cut's mouth is carried to find where it comes out (mm).
_PAST = 10.0
#: The least volume a piece of material along a cut has, to be one (mm³): less is where its mouth only touches.
_SOLID = 1e-9


@dataclass(frozen=True)
class Resolved:
    """What resolving a draft came to: the draft (its cuts through the next face given how deep they go, and each
    rounding's rule the edges it comes to), what couldn't be found, each with the item it is about (``notes``: Forge can't find it yet), and what the draft itself
    leaves wrong there (``asked``: each item, the problem's kind, a question or a CAN'T, and what it says; 2b's
    fourth step: a cut through the next face with no material under its mouth is the brief's or the draft's, not a
    gap of Forge's; nor is a cut before it with nothing left to take, :mod:`.spent`)."""

    draft: dict[str, Any]
    notes: tuple[tuple[str, str], ...] = ()
    asked: tuple[tuple[str, str, str], ...] = ()


def resolve_draft(draft: Mapping[str, Any]) -> Resolved:
    """A draft with each cut through the next face given how deep it goes (``reaches``), as the preview finds it.

    A draft with none, or that doesn't read or place, is given back as it
    is. Each is found in turn, on what is made before it with those before
    it found. A cut whose depth can't be found (what is made before it doesn't
    build, it doesn't come out, its copies come out at different depths,
    OpenCascade refused a step of finding it) is left without one, and said.
    """
    out = copy.deepcopy(dict(draft))
    spec, problems = read_draft(out)
    if spec is None or problems.faults:
        return Resolved(out)
    through_next = [n for n, item in enumerate(spec.items) if isinstance(end_of(item), ThroughNext)]
    if not through_next:
        return _ruled(Resolved(out))
    layout = solve(spec)
    order = {name: k for k, name in enumerate(layout.order)}
    items = spec.items
    through_next.sort(key=lambda n: order.get(items[n].id, len(order)))  # as the part is made
    notes: list[tuple[str, str]] = []
    asked: list[tuple[str, str, str]] = []
    raw_items = out.get("items", [])
    for n in through_next:
        item = spec.items[n]
        if item.id in layout.unplaced or not layout.instances.get(item.id):
            continue
        try:
            found = reaches(spec, layout, item)
        except _AskedError as why:
            asked.append((item.id, why.kind, f"{item.id} goes through the next face, but {why}"))
            continue
        except _SpentError as why:
            asked.append((why.item, "cant", str(why)))
            continue
        except _UnresolvedError as why:  # what is made before it not placing is said by that item's own problem too
            notes.append((item.id, str(why)))
            continue
        except OccError as error:  # building what is made before it, or its mouth, refused: said, not raised
            notes.append((item.id, f"OpenCascade refused finding it ({error.message})"))
            continue
        depth = raw_items[n].get("depth") if n < len(raw_items) and isinstance(raw_items[n], dict) else None
        if isinstance(depth, dict):
            depth["reaches"] = found
            # What is made before the next is made with this one as deep as it goes now (generated part 1534: a hole
            # through the next face from a pocket's floor on a dome came out into an earlier one's way, made as deep
            # as the material under its mouth before it was found, 2.5 mm short of where it is).
            again, _ = read_draft(out)
            if again is not None:
                spec, layout = again, solve(again)
    return _ruled(Resolved(out, tuple(notes), tuple(asked)))


def _ruled(so_far: Resolved) -> Resolved:
    """A draft with each rounding's rule given the edges it comes to on what is made before it (``found``), each in the
    order they are made. One that comes to none is given none, which the spec's checks ask about."""
    spec, problems = read_draft(so_far.draft)
    if spec is None or problems.faults:
        return so_far
    by_rule = [n for n, item in enumerate(spec.items) if isinstance(item.get("edges"), EdgeRule)]
    if not by_rule:
        return so_far
    layout = solve(spec)
    order = {name: k for k, name in enumerate(layout.order)}
    notes, asked = list(so_far.notes), list(so_far.asked)
    raw_items = so_far.draft.get("items", [])
    items = {item.id: item for item in spec.items}
    for n in sorted(by_rule, key=lambda n: order.get(spec.items[n].id, len(order))):
        item = spec.items[n]
        rule = item.get("edges")
        given = raw_items[n].get("edges") if n < len(raw_items) and isinstance(raw_items[n], dict) else None
        if not isinstance(rule, EdgeRule) or not isinstance(given, dict):
            continue
        given.pop("found", None)
        if any(name in layout.unplaced for name in items if name != item.id):
            continue  # what it is asked of isn't settled: its own problems say so
        again, _ = read_draft(so_far.draft)  # with those before it found
        assert again is not None
        before = set(layout.order[: layout.order.index(item.id)]) if item.id in layout.order else set()
        if any(i.id in before and isinstance(edges := i.get("edges"), EdgeRule) and not edges.found for i in again.items):
            continue  # nor where one before it comes to no edge, or isn't told
        try:
            built, plan = _built_before(again, layout, item)
            chain = plan.written(built.choice).chain
            assert built.result is not None
            found = found_edges(built.result.shape, built.result.names, plan, chain, items, rule)
        except _SpentError as why:
            asked.append((why.item, "cant", str(why)))
            continue
        except (_UnresolvedError, CannotNameError) as why:
            notes.append((item.id, str(why)))
            continue
        except OccError as error:
            notes.append((item.id, f"OpenCascade refused finding them ({error.message})"))
            continue
        if len(found) > MOST_FOUND:
            notes.append((item.id, f"it comes to {len(found)} edges: more than {MOST_FOUND} aren't kept"))
            continue
        given["found"] = [found_to_wire(edge) for edge in found]
    return replace(so_far, notes=tuple(notes), asked=tuple(dict.fromkeys(asked)))


class _SpentError(Exception):
    """A cut made before what is looked for has nothing left to take, and says so (:mod:`.spent`)."""

    def __init__(self, spent: Spent) -> None:
        super().__init__(spent.message())
        self.item = spent.item


class _UnresolvedError(Exception):
    """A cut through the next face whose depth the preview can't find, and why."""


class _AskedError(_UnresolvedError):
    """A cut through the next face that, as drafted, has no depth to find: a question (no material under its mouth)
    or a CAN'T (it never comes out of what is made before it)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def reaches(spec: PartSpec, layout: Layout, item: Item) -> float:
    """How deep a cut through the next face goes, as the preview finds it on what is made before it (see the module):
    the same for every copy, to :data:`_PLACES` places."""
    made = _made_before(spec, layout, item)
    found: list[float] = []
    for instance in layout.instances[item.id]:
        found.append(_comes_out(made, item, instance, layout))
    if max(found) - min(found) > _SAME:
        raise _UnresolvedError(f"its copies come out at different depths: {min(found):g} to {max(found):g} mm")
    return round(found[0], _PLACES) + 0.0


def _made_before(spec: PartSpec, layout: Layout, item: Item) -> Any:
    """What is made before a cut, built."""
    built, _ = _built_before(spec, layout, item)
    assert built.result is not None
    return built.result.shape


def _built_before(spec: PartSpec, layout: Layout, item: Item) -> tuple[PlannedBuild, Plan]:
    """What is made before an item, built, and its plan: the spec's items made before it, in the order the part is made,
    through the build loop."""
    before = layout.order[: layout.order.index(item.id)]
    wanted = set(before)
    # As drafted, not turned (schema 1.12): the mouth is where the layout has it.
    prefix = replace(upright(spec), items=tuple(i for i in upright(spec).items if i.id in wanted))
    if not prefix.items:
        raise _UnresolvedError("nothing is made before it")
    solved = solve(prefix)
    if solved.issues:
        raise _UnresolvedError(f"what is made before it doesn't place: {solved.issues[0].message}")
    plan = _plan(prefix, solved, digest=None)
    built = build_plan(plan)
    if built.result is None or built.gap is not None:
        spent = nothing_to_cut(plan, built)
        if spent is not None:
            raise _SpentError(spent)
        earlier = f": {built.gap.item}, {built.gap.reason}" if built.gap is not None else ""
        raise _UnresolvedError(f"what is made before it doesn't build{earlier}")
    return built, plan


def _comes_out(made: Any, item: Item, instance: Instance, layout: Layout) -> float:
    """How deep one copy first comes out of ``made`` all across its mouth (see the module)."""
    host = instance.host
    face = layout.faces.get(host[:2], {}).get(host[2]) if host is not None else None
    if face is None or instance.direction is not None:
        raise _UnresolvedError("the preview finds how deep a cut goes square to its face only")
    n = tuple(float(x) for x in instance.normal)
    if isinstance(face, FlatFace):
        # Along its own u and v: turned in its plane, or moved with a turned or leaning item (2b's third step).
        frame = face.frame
        e1, e2 = tuple(float(x) for x in frame.u), tuple(float(x) for x in frame.v)
        outline = _mouth(item, layout, face.axes)
    elif isinstance(face, SideFace) and item.id not in layout.diameters:
        # A keyway or a pocket (revision 28, step 4): its outline on the plane touching the side along the line through
        # its point, its first axis round the side (named by the axis a slot running round it runs along), its second
        # along the side's axis (where it is: moved with what it stands on).
        axis = tuple(float(x) for x in face.frame.n)  # moved with it, where it is
        e1 = (axis[1] * n[2] - axis[2] * n[1], axis[2] * n[0] - axis[0] * n[2], axis[0] * n[1] - axis[1] * n[0])
        e2 = axis
        runs = item.get("along")
        first = runs.value if isinstance(runs, Choice) and runs.value != face.axis else face.reference[0]
        outline = _mouth(item, layout, (first, face.axis))
    elif item.id not in layout.diameters and instance.face_axes is not None \
            and instance.face_axes[0] != instance.face_axes[1]:  # fmt: skip
        # A pocket on a ball's surface or a cone's side (revision 28, step 4's twenty-third and twenty-fourth parts):
        # its outline along its own axes as placed at the ball's pole (the cone's frame axis), moved with it.
        way1, way2 = _unit(instance.face_axes[0]), _unit(instance.face_axes[1])
        motion = instance.frame
        if motion is not None:
            way1, way2 = motion.vector(way1), motion.vector(way2)
        e1, e2 = way1, way2
        # What a slot runs along there, named by the part's axes (slot.md: the pole's along its meridian, any other
        # round it), read as the solver and the judge read it (a fuzz's slot round a dome at 45 degrees, found to come
        # out where one down its meridian would).
        pole = face.up[1] if isinstance(face, BallFace) else face.axis if isinstance(face, ConeFace) else None
        runs_so = item if pole is None else curved_named(item, instance.face_axes, pole)
        outline = _mouth(runs_so, layout, instance.face_axes)
    else:  # round a side, on a ball's surface or a cone's side (item 2b's third step): a hole, its mouth a disc
        hole = layout.diameters.get(item.id)
        if hole is None:
            raise _UnresolvedError("the preview finds how deep a hole goes round a side, a ball or a cone")
        e1, e2 = _square_to(n)
        outline = Shape((Arc((0.0, 0.0), hole / 2, 0.0, 2 * math.pi),))
    with boundary("finding where a cut through the next face comes out"):
        lo, hi = _limits(made)
        corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        level = sum(instance.origin[k] * n[k] for k in range(3))
        far = max(level - sum(c[k] * n[k] for k in range(3)) for c in corners) + _PAST
        # On a curved face, from a millimetre out: its end then meets the face nowhere (a ball's touches it at its
        # middle, a cone's or a side's along a line, where a boolean may go wrong: generated part 2947). Inside a bore,
        # out towards its axis, no farther than halfway to it (item 2b's fourth step).
        lift = (0.0 if isinstance(face, FlatFace)
                else min(1.0, face.radius / 2) if isinstance(face, SideFace) and not face.outward else 1.0)  # fmt: skip
        begin = tuple(instance.origin[k] + lift * n[k] for k in range(3))
        prism = _prism(outline, begin, e1, e2, n, far + lift)
        common = BRepAlgoAPI_Common(made, prism)
        common.Build()
        if not common.IsDone():
            raise _UnresolvedError("the preview couldn't take its mouth in common with what is made before it")
        stretches = sorted(_along(piece, instance.origin, n) for piece in solids(common.Shape())
                           if volume(piece) > _SOLID)  # fmt: skip
    return _first_out(stretches, far)


def _first_out(stretches: Sequence[tuple[float, float]], far: float) -> float:
    """Where the stretches of material along a cut (each its depths, in order) that begin at its face end, ``far`` past
    all of them: and that the air past there is at least twice :data:`CARRY` deep, its tool carried on into it."""
    # What ends before its face is in front of a curved one, met by its mouth lifted off it: no material of its way (a
    # fuzz's pocket in a cone's side, the cone on a post under a wider end: found to come out 0.88 mm before its face).
    stretches = [(start, stop) for start, stop in stretches if stop > _MEET]
    if not stretches or stretches[0][0] > _MEET:
        raise _AskedError("question", "there is no material under its mouth: where is it to go?")
    end = stretches[0][1]
    for start, stop in stretches[1:]:
        if start > end + _MEET:
            break
        end = max(end, stop)
    if end >= far - _PAST / 2:
        raise _AskedError("cant", "it never comes out of what is made before it")
    room = min([start for start, _ in stretches if start > end + _MEET] or [far]) - end
    if room < 2 * CARRY:
        raise _UnresolvedError(f"where it first comes out, {end:.6g} mm in, there is only {room:.3g} mm of air past it "
                               f"under its mouth: Forge carries its end on into {2 * CARRY:g} mm of it")  # fmt: skip
    return end


def _mouth(item: Item, layout: Layout, axes: tuple[str, str]) -> Shape:
    """A cut's mouth on its face, about its point, along the face's axes: its turned outline, or its own."""
    turned = turned_outline(item, layout, axes)
    if turned is not None:
        return turned
    sizes = SOLVE[item.kind].turnable(item, layout, axes)
    if sizes is not None:
        h1, h2, r = sizes
        return Shape.rect((0.0, 0.0), (h1, h2), (r, r, r, r))
    # Its bore's, where it comes out: not its counterbore's (a fuzz's, 1.5 mm across on a bore of 1.25 out through a
    # cone's side, found 0.17 mm further out than it is: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).
    (part, *rest) = SOLVE[item.kind].far_outline(item, layout, axes)
    if rest or not part.disc:
        raise _UnresolvedError("the preview finds how deep a hole, a pocket or a slot goes")
    return Shape((Arc(part.centre, part.half[0], 0.0, 2 * math.pi),))


def _square_to(n: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Two ways square to ``n`` and to each other."""
    helper = (1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else (0.0, 1.0, 0.0)
    a = (helper[1] * n[2] - helper[2] * n[1], helper[2] * n[0] - helper[0] * n[2], helper[0] * n[1] - helper[1] * n[0])
    size = fs.hypot(a[0], a[1], a[2])
    e1 = (a[0] / size, a[1] / size, a[2] / size)
    e2 = (n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0])
    return e1, e2


def _unit(axis: str) -> tuple[float, float, float]:
    return tuple(1.0 if a == axis else 0.0 for a in "xyz")  # type: ignore[return-value]


def _prism(outline: Shape, origin: Sequence[float], e1: Sequence[float], e2: Sequence[float], n: Sequence[float],
           far: float) -> Any:  # fmt: skip
    """The mouth's outline on its face, carried in along the cut's axis ``far``."""

    def point(p: tuple[float, float]) -> gp_Pnt:
        return gp_Pnt(*(origin[k] + p[0] * e1[k] + p[1] * e2[k] for k in range(3)))

    wire = BRepBuilderAPI_MakeWire()
    for piece in outline.pieces:
        if isinstance(piece, Line):
            if fs.dist(piece.a, piece.b) > _MEET:
                wire.Add(BRepBuilderAPI_MakeEdge(point(piece.a), point(piece.b)).Edge())
        elif piece.radius <= _MEET:
            continue  # a sharp corner
        elif abs(abs(piece.sweep) - 2 * math.pi) < 1e-12:
            normal = gp_Dir(*(e1[(k + 1) % 3] * e2[(k + 2) % 3] - e1[(k + 2) % 3] * e2[(k + 1) % 3] for k in range(3)))
            circle = gp_Circ(gp_Ax2(point(piece.centre), normal, gp_Dir(*e1)), piece.radius)
            wire.Add(BRepBuilderAPI_MakeEdge(circle).Edge())
        else:
            arc = GC_MakeArcOfCircle(point(piece.at(0.0)), point(piece.at(0.5)), point(piece.at(1.0))).Value()
            wire.Add(BRepBuilderAPI_MakeEdge(arc).Edge())
    face = BRepBuilderAPI_MakeFace(wire.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*(-far * n[k] for k in range(3)))).Shape()


def _limits(shape: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    x0, y0, z0, x1, y1, z1 = box_limits(box)
    return (x0, y0, z0), (x1, y1, z1)


def _along(piece: Any, origin: Sequence[float], n: Sequence[float]) -> tuple[float, float]:
    """The stretch of depths, in from the cut's face along its axis, a piece of material lies across: exactly, from its
    bounds with the axis turned to be the third, face by face as a view takes them (``view._box_of``).

    OpenCascade's optimal box of a ball's face misses its extremes by as much as 0.002 mm: a hole through the next
    face from a dome's surface 3 degrees from its pole had no material under its mouth by it, its depth unfound, and
    was built only through the dome (generated part 8980; the spec, the judge and the truth took it on through the
    block the dome stands on, out of its floor)."""
    from .view import _box_of

    trsf = gp_Trsf()
    # Into the frame whose third axis is the cut's way in (against its face's normal), from its point.
    inward = gp_Dir(*(-x for x in n))
    trsf.SetTransformation(gp_Ax3(gp_Pnt(*origin), inward))
    moved = BRepBuilderAPI_Transform(piece, trsf, True).Shape()
    box = _box_of(moved, held=False)
    return box.lo[2], box.hi[2]

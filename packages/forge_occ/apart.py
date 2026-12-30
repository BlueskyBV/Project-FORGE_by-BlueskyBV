"""Whether a part as drafted comes apart: a cut that takes a standing item, or a piece of a body, off the part.

The build makes the part one step at a time and refuses a step after which
it is more than one solid (:func:`~forge_occ.planned._one_solid`): either
OpenCascade misread the step, or the step cut the part apart, which the
spec's own checks don't find (they read each item on its face, not what all
of them leave). Generated part 5468: two holes 10.9 mm across through
everything from a dome's surface, through its middle and out of its flat
face round a boss 6.2 mm across standing there, cut the boss off the part;
every way to build it was two solids, and the run ended UNABLE, as if Forge
couldn't make what can't be made.

So where a way to make the refused item was refused so (and none was
made), the part is
built once more, all of its steps and none refused, and judged as any build
is (:class:`~forge_checks.judge.Judge`): where the finished part is more
than one solid, a point well inside each lies in the part's material as the
spec defines it (its oracle, :mod:`forge_checks.oracle`), and the judge
holds the pieces for nothing but their count (every check passed, every
face accounted for on the spec's surfaces, the volume the spec's), the
pieces are the spec's own shape: the part as drafted comes apart. That is the brief's: a CAN'T, as no other way to
build it makes it one piece. Where any of that isn't so (the finished part one solid, a
later item joining the pieces again; a piece the spec has no material in,
OpenCascade's misreading) it is not said, and the build's own refusal
stands.

So too for a part built and held by its judge, OpenCascade having dropped what a
step cut off without a word (a fuzz's rod touching a dome only where its rim's
round takes the dome away): each way it was built again that left it in pieces
is asked the same (:func:`parted`).

A body at its own place is joined to what is made before it, which it must
meet (frame.md, "A body at its own place"). The solver asks that of their
boxes; where the boxes meet and the bodies don't (a fuzz's channel round the
end of a rib, 0.34 mm clear of all of it, joined to it by a body made after
both; a ball standing on the middle of a flat end, at a point: V2-stage4b-0c.md
3.5, revision 28, step 4's seventy-eighth part), the join leaves two solids
whichever way it is made. Told on the exact tool and the exact part it was
joined to: how far apart they are, or that they only touch, no point by
where they do within both.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from types import SimpleNamespace
from typing import Any

import numpy as np
from forge_checks.view import Side, ViewProxy
from forge_numeric import vector as fv
from forge_plan.items.plan import PLAN
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.gp import gp_Pnt
from OCP.TopAbs import TopAbs_IN
from OCP.TopoDS import TopoDS_Compound

from .aftercheck import hairs
from .backend import OccBackend
from .errors import InvalidResultError, OccError
from .occt import faces, shells, solids, volume
from .pinched import meets_itself
from .view import BrepView, _box_of

__all__ = ["Apart", "Unmet", "clear_of", "comes_apart", "meets_nothing", "parted", "split_refusal"]

#: Points a side of the grid in a piece's box asked for one well inside it.
_GRID = 7
#: The same, asked again where none of those is (a letter's strokes).
_FINE_GRID = 24
#: How many of a piece's points, the farthest inside it, the judge is asked of.
_POINTS = 12


@dataclass(frozen=True)
class Apart:
    """A part as drafted that comes apart: the item whose cut first left it in pieces, how many pieces, the items only
    the smaller pieces hold (cut off whole), and those a smaller piece shares with the largest (a piece of each cut
    off): each by its faces' owners, the cutting item left out."""

    item: str
    pieces: int
    off: tuple[str, ...]
    piece_of: tuple[str, ...] = ()

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        what = [*self.off, *(f"a piece of {owner}" for owner in self.piece_of)]
        cut = f"cut {_listed(what)} off the part" if what else "cut the part apart"
        return (f"{self.item} would {cut}: as drafted it comes apart into {self.pieces} pieces, and a part is one "
                "piece")  # fmt: skip


@dataclass(frozen=True)
class Unmet:
    """A body joined to a part it doesn't meet: the item, and how far clear of it the part made so far is (mm; 0: they
    only touch)."""

    item: str
    clear: float

    def message(self) -> str:
        """The CAN'T, in the person's terms."""
        how = (f"it is {self.clear:.3g} mm clear of the part made before it" if self.clear > 0.0
               else "it only touches the part made before it, with nothing of it in it")  # fmt: skip
        return (f"{self.item} doesn't meet what it is joined to: {how}. Place it so that it does, or put it after what "
                "joins the two")  # fmt: skip


#: How many of the ways that left a part in pieces are held to the spec, at most.
_ASKED = 2
#: How many refused items are left out of a spec, at most, to ask whether the rest of it comes apart.
_LEFT_OUT = 4
#: How near two solids are that only touch (mm), and how near where they do points are asked for one within both.
_TOUCHING, _BY = 1e-6, (0.003, 0.03, 0.3)


def meets_nothing(planned: Any, built: Any, *, backend: Any = None) -> Unmet | None:
    """Whether the refused item is a body that meets nothing of the part it is joined to (see the module): ``planned``
    the plan, ``built`` what building it came to (with a gap); None where it does, or that can't be told.

    Or one made before it whose join left the part in pieces some other way it was built, OpenCascade having made it
    one solid the last way without a word (a fuzz's turned outline on a ball, over a hole's mouth there, 3.9 mm clear
    of its walls: a bevel was refused after it): that is what is wrong first."""
    gap = built.gap
    if gap is None:
        return None
    mine = [r for r in built.refusals if r.item == gap.item]
    asked = {r.item for r in built.refusals if split_refusal(r.error)}
    # Or refused as no valid solid: a cone standing out from a turned outline's side, its base the plane the side only
    # touches, along a line (V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part).
    unsound = bool(mine) and all(r.error.get("code") == InvalidResultError.code for r in mine)
    if unsound:
        asked.add(gap.item)
    # As it was built last; and as one way of the refused item's left it in pieces, whatever the others came to (a ball
    # that only touches a shaft's side at a point: made askew, OpenCascade's union warned).
    ways = [built.choice, *(r.choice for r in mine if split_refusal(r.error))]
    for choice in ways[:_ASKED] if asked else ():
        found = _joined_to_nothing(planned, choice, asked, gap.item, unsound, backend)
        if found is not None:
            return found
    return None


def _joined_to_nothing(planned: Any, choice: Any, asked: set[str], refused: str, unsound: bool, backend: Any) -> Unmet | None:
    """:func:`meets_nothing`, of the part built one way: which of the items ``asked``, if any, its join leaves apart."""
    written = planned.written(choice)
    products: dict[str, Any] = {}
    with contextlib.suppress(OccError):
        (backend or OccBackend()).build(written.document, "part", kept=products)
    # The first join of its own that leaves more solids than the part had.
    for step in written.document.steps("part"):
        owner = written.owners.get(step.id)
        if step.op != "union" or owner not in asked or not all(i in products for i in step.inputs):
            continue
        if step.id not in products:
            if owner != refused or not unsound:
                continue
        elif owner == refused and not (len(solids(products[step.id].shape)) > 1 or hairs(products[step.id].shape)):
            continue
        part, *tools = (products[i].shape for i in step.inputs)
        if len(solids(part)) != 1:
            return None
        clear = [clear_of(part, tool) for tool in tools]
        found = [c for c in clear if c is not None]
        if found or owner == refused:
            return Unmet(owner, max(found)) if found else None
    return None


def clear_of(part: Any, tool: Any) -> float | None:
    """How far clear of the part a tool is (0: they only touch); None where some of it is in it."""
    meter = BRepExtrema_DistShapeShape(part, tool)
    if not meter.IsDone() or meter.InnerSolution():
        return None
    if meter.Value() > _TOUCHING:
        return float(meter.Value())
    ways = np.array([w for w in product((-1.0, -0.4, 0.0, 0.4, 1.0), repeat=3) if any(w)])
    for k in range(1, meter.NbSolution() + 1):
        at = meter.PointOnShape1(k)
        for by in _BY:
            for w in ways:
                p = gp_Pnt(at.X() + by * float(w[0]), at.Y() + by * float(w[1]), at.Z() + by * float(w[2]))
                if all(BRepClass3d_SolidClassifier(s, p, 1e-7).State() == TopAbs_IN for s in (part, tool)):
                    return None
    return 0.0


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def split_refusal(error: dict[str, Any]) -> bool:
    """Whether a refusal (an error's record) was the build's: the part more than one solid after the step."""
    detail = error.get("detail") or {}
    solids_found = detail.get("solids")
    return isinstance(solids_found, int) and solids_found > 1


def comes_apart(planned: Any, built: Any, judge: Any, seed: int = 1, *, backend: Any = None) -> Apart | None:
    """Whether the spec's part comes apart (see the module): ``planned`` the plan, ``built`` what building it came to
    (a :class:`~forge_occ.planned.PlannedBuild` with a gap), ``judge`` the spec's
    (:class:`~forge_checks.judge.Judge`), ``seed`` its fresh probes', ``backend`` what builds it (OpenCascade's);
    None where that isn't so, or can't be told."""
    gap = built.gap
    if gap is None:
        return None
    # One way that left it in pieces is enough, whatever OpenCascade made of the others: its pieces are held to the spec
    # (six holes round a ball, each right through it: made flush, OpenCascade's cut warned, V2-stage4b-0c.md 3.5,
    # revision 28, step 4's eighty-second part).
    choices: list[Any] = []
    for refusal in built.refusals:
        if refusal.item == gap.item and split_refusal(refusal.error):
            choice = refusal.choice  # (none of them another way than its first: an empty one)
            if choice not in choices:
                choices.append(choice)
    for choice in choices[:_ASKED]:
        found = _in_its_pieces(planned, choice, gap.item, judge, seed, backend)
        if found is not None:
            return found
    return None


def _in_its_pieces(planned: Any, choice: Any, cutter: str, judge: Any, seed: int, backend: Any) -> Apart | None:
    """The part built so, its steps none refused, where it is in pieces that are the spec's own: ``cutter``, the item that
    first left it so. A rounding, a thread or a cut made after that which is refused is left out of the spec first, and the
    rest asked: it joins no pieces (a fuzz's hole through a ball that hangs from a rod's end by 0.004 mm, its rim's rounding held
    too loosely whichever way: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-third part)."""

    def pared() -> Apart | None:
        """Asked without all that only rounds, threads or cuts after the cutter, which joins no pieces."""
        less = _without(planned, choice, [found.key for found in planned.items], cutter, judge)
        return None if less is None else _in_its_pieces(less[0], less[1], cutter, less[2], seed, backend)

    for _ in range(_LEFT_OUT + 1):
        try:
            written = planned.written(choice)
            result = (backend or OccBackend()).build(written.document, "part")
            break
        except OccError as error:
            refused = written.owners.get(str(error.detail.get("step", "")))
            less = None if refused is None else _without(planned, choice, [refused], cutter, judge)
            if less is None:
                return None
            planned, choice, judge = less
    else:
        return None
    pieces = solids(result.shape)
    if len(pieces) < 2:
        return None
    back = None if judge.turned is None else judge.turned.inverse()  # the part turned: asked of it as drafted
    for piece in pieces:
        inside = _well_inside(piece)
        if not inside:
            return None
        asked = np.array([p if back is None else back.point(p) for p in inside], dtype=np.float64)
        sides = {int(side) for side in judge.part.classify(asked)}
        if Side.OUT in sides:
            return None  # a piece where the spec has no material: OpenCascade's misreading, not the spec's part
        if Side.IN not in sides and not _of_a_thread(judge, asked):
            # Nothing known of it: all within a later rounding's zone (a fuzz's block 0.05 mm across cut through by a
            # pocket's rim).
            return pared()
    threads = {found.item for found in planned.items if PLAN[found.kind].threads}
    built = SimpleNamespace(result=result, choice=choice)
    if not _only_its_pieces(judge.view(ViewProxy(BrepView(result.shape)), "B-rep", seed), threads, pieces,
                            lambda: meets_itself(planned, built, judge) is not None):  # fmt: skip
        return pared()
    by_size = sorted(range(len(pieces)), key=lambda k: -volume(pieces[k]))
    largest = set(_owners(result.names, written.owners, pieces[by_size[0]], cutter))
    smaller = {owner for k in by_size[1:] for owner in _owners(result.names, written.owners, pieces[k], cutter)}
    entries = {found.item: PLAN[found.kind] for found in planned.items}
    solid = {i for i in smaller if not (entries[i].taken or entries[i].rounding or entries[i].lettered or entries[i].threads)}
    smaller = solid or smaller  # what is cut off is what has material, not what is cut into it or rounds it
    return Apart(cutter, len(pieces), tuple(sorted(smaller - largest)), tuple(sorted(smaller & largest)))


def _of_a_thread(judge: Any, points: np.ndarray) -> bool:
    """Whether a piece's points, none of them known to be in the spec's part, are in it but for its threads: what a
    thread leaves between its minor and major cylinders the spec's shape doesn't say (its helix may start anywhere round),
    and the thread's own checks hold it. A piece all of ridges, or of a sliver a groove cuts off (a boss's side beside a
    hole, a rod's between two: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fourth part), is so the part's own."""
    from forge_checks.oracle import oracle
    from forge_checks.place import place

    left = tuple(i for i in judge.spec.items if not PLAN[i.kind].threads)
    if len(left) == len(judge.spec.items):
        return False
    spec = replace(judge.spec, items=left)
    return Side.IN in {int(side) for side in oracle(spec, place(spec)).classify(points)}


def _without(planned: Any, choice: Any, keys: list[str], cutter: str, judge: Any) -> tuple[Any, Any, Any] | None:
    """The plan, its choice and the judge of the spec without those of some planned items made after the ``cutter`` that
    only take from the part or round it, and nothing left is of; None where there are none, or what is left doesn't
    place."""
    from forge_checks.judge import Judge
    from forge_plan.planner import _depends_on, _plan
    from forge_spec.placement import solve

    first = min(n for n, found in enumerate(planned.items) if found.item == cutter)
    after = [found for found in planned.items[first + 1:] if found.key in keys]
    left = list(judge.spec.items)
    for found in reversed(after):
        entry = PLAN[found.kind]
        if (entry.rounding or entry.threads or entry.taken) and not any(found.item in _depends_on(i) for i in left):
            left = [i for i in left if i.id != found.item]
    if len(left) == len(judge.spec.items):
        return None
    spec = replace(judge.spec, items=tuple(left))
    layout = solve(spec)
    if layout.issues:
        return None
    less = _plan(spec, layout, digest=None)
    if less.gaps:
        return None
    names = {found.key: [c.name for c in found.constructions] for found in less.items}
    chosen = {key: planned.planned(key).constructions[index].name for key, index in choice.items()}
    kept = {key: names[key].index(name) for key, name in chosen.items() if name in names.get(key, ())}
    return less, kept, Judge.of(spec)


def parted(planned: Any, built: Any, judge: Any, seed: int = 1, *, backend: Any = None) -> Apart | None:
    """Whether the spec's part comes apart, for one built, held by its judge and built again other ways, some of which
    left it in pieces (``built.parted``: see the module); or whose own building was refused so, some way, before one
    OpenCascade made one solid of without a word: those of the item no proven way was left for (``built.unproven``)
    first, then the others', :data:`_ASKED` of them (a fuzz's post, its upright edges rounded to all but a rod over a hole
    leaning in under its foot, which left it only its corners to stand on)."""
    ways = [(planned.planned(key).item, choice) for key, choice in built.parted]
    held = None if built.unproven is None else built.unproven.item
    split = [r for r in built.refusals if split_refusal(r.error)]
    asked: list[tuple[str, Any]] = []
    for refusal in sorted(split, key=lambda r: r.item != held):
        way = (refusal.item, refusal.choice)
        if way not in ways and way not in asked and (refusal.item == held or all(item != refusal.item for item, _ in asked)):
            asked.append(way)
    for item, choice in (*ways, *asked[:_ASKED]):
        found = _in_its_pieces(planned, choice, item, judge, seed, backend)
        if found is not None:
            return found
    return None


#: What differs in the topology of pieces that touch along a line or at a point: they share an edge or a corner there, or
#: only meet (a ball beside a rod, as far from it as both their radii).
_TOUCH = ("bad_edges", "bad_vertices", "self_intersections")


def _only_its_pieces(view: Any, threads: set[str], pieces: Sequence[Any], pinched: Callable[[], bool]) -> bool:
    """Whether the judge holds the part in pieces for nothing but how many solids it is (and so how many through-holes
    each has, where they add up to the spec's): every check, its faces accounted for, its volume and fresh probes
    passed. The pieces are then the spec's own shape. What of a thread (``threads``, the items) can't be told, too little of
    its groove being left (where it starts: a boss's, most of it in a hole), isn't held against them; nor is an edge or a
    corner two of the ``pieces`` share, each of them sound alone (two slots crossing a block to leave a wall standing on
    the edge of the rest: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fourth part), nor where one touches itself
    so and the spec's part does there (``pinched``: a row of holes side by side, a slot across them that cuts what is
    left between them off the rest)."""
    from forge_checks.topology import DEFECTS

    touch = {what for name, what in DEFECTS if name in _TOUCH}
    for found in view.held:
        untold = found.detector == "check" and found.item in threads and found.verdict.value == "inconclusive"
        if found.detector != "topology" and not untold:
            return False
    topology = view.topology
    for difference in topology.findings:
        if difference.what == "solids":
            continue
        if difference.what in touch and (all(BrepView(piece).topology().sound for piece in pieces) or pinched()):
            continue
        if difference.what == "through-holes" and sum(topology.built.genus) == sum(topology.expected.genus or ()):
            continue
        return False
    return True


def _owners(names: Any, owners: Any, piece: Any, cutter: str) -> tuple[str, ...]:
    """The items whose steps a piece's faces are named for (``owners``, step to item), but the cutting item."""
    found: set[str] = set()
    for face in faces(piece):
        try:
            held = names.of(face)
        except KeyError:
            continue
        for name in held:
            owner = owners.get(name.step)
            if owner is not None and owner != cutter:
                found.add(str(owner))
    return tuple(sorted(found))


def _well_inside(piece: Any) -> list[tuple[float, float, float]]:
    """Points inside a solid, the farthest from its surface of a grid's in its box, the farthest first (:data:`_POINTS`
    of them: one may lie where the spec's shape isn't known, in a rounding's zone); none if none is inside."""
    box = _box_of(piece, held=False)
    lo, hi = np.asarray(box.lo, dtype=np.float64), np.asarray(box.hi, dtype=np.float64)
    found: list[tuple[float, tuple[float, float, float]]] = []
    surface = TopoDS_Compound()  # its shells: from a solid itself a point inside is 0 away
    builder = BRep_Builder()
    builder.MakeCompound(surface)
    for shell in shells(piece):
        builder.Add(surface, shell)
    meter = BRepExtrema_DistShapeShape()
    meter.LoadS2(surface)
    for grid in (_GRID, _FINE_GRID):
        steps = (np.arange(grid) + 0.5) / grid
        for a, b, c in product(steps, repeat=3):
            p = lo + (hi - lo) * np.array([a, b, c])
            at = gp_Pnt(float(p[0]), float(p[1]), float(p[2]))
            if BRepClass3d_SolidClassifier(piece, at, 1e-7).State() != TopAbs_IN:
                continue
            meter.LoadS1(BRepBuilderAPI_MakeVertex(at).Vertex())
            meter.Perform()
            if meter.IsDone():
                found.append((float(meter.Value()), (float(p[0]), float(p[1]), float(p[2]))))
        if found:
            break
    enough = 1e-6 * float(fv.norm(hi - lo))
    found.sort(key=lambda f: -f[0])
    return [point for gap, point in found[:_POINTS] if gap > enough]

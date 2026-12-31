"""The OpenCascade operations every builder is made of, each with its flags read and its history kept.

docs/V2-stage3.md, sections 4 and 7.1: booleans run through the pave filler
and ``BOPAlgo_BOP`` (whose error and warning flags are bound), exact (fuzzy
value 0), single-threaded and non-destructive; faces on one surface are then
merged, with the merge's history; fillets and chamfers say which edges they
really rounded (OpenCascade runs on along tangent edges); every result is
validated by the caller's after-check.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from OCP.BOPAlgo import BOPAlgo_BOP, BOPAlgo_Operation, BOPAlgo_PaveFiller
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCP.BRepTools import BRepTools
from OCP.ChFi3d import ChFi3d_ChBuilder
from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as IndexedMap,
)
from OCP.Message import Message_Gravity
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_OUT
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Solid

from .errors import BooleanFlagError, OccError, OperationError
from .geom import Vector, vec
from .names import History
from .occt import (
    boundary,
    edges,
    faces,
    is_valid,
    loosest_tolerance,
    shape_list,
    shells,
    solids,
    tightened,
    volume,
)

__all__ = [
    "FUZZY",
    "Boolean",
    "Rounded",
    "boolean",
    "compound",
    "prism",
    "round_edges",
    "unify",
]

#: The fuzzy value every boolean runs with: exact, inside OpenCascade's own 1e-7 mm.
FUZZY = 0.0

#: Warnings a boolean may give and still be right, each with why. Any other fails the step.
ALLOWED_WARNINGS: dict[str, str] = {
    "BOPAlgo_AlertUnableToOrientTheShape": (
        "raised where one solid's face only touches the other at a point (a box's face "
        "tangent to a sphere at its pole); the result is still held to everything every "
        "result is: valid, each solid enclosing positive volume, the operation's volume "
        "bounds, and the second kernel's agreement"
    ),
}

#: A warning taken where every way to make an item gives it, what is made still held to all every result is, and by the
#: judge (:class:`~forge_occ.planned._Search`): two of a solid's own corners or edges found nearer each other than what
#: they are held to, where three faces all but meet at one point (a hole's end, a cone's side and an end across it, a
#: hundred thousandth of a millimetre apart: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part).
FORGIVEN = frozenset({"BOPAlgo_AlertAcquiredSelfIntersection"})

_OPERATIONS = {
    "union": BOPAlgo_Operation.BOPAlgo_FUSE,
    "subtract": BOPAlgo_Operation.BOPAlgo_CUT,
    "intersect": BOPAlgo_Operation.BOPAlgo_COMMON,
}


def _alerts(algorithm: Any, gravity: Any) -> list[str]:
    found = []
    for alert in algorithm.GetReport().GetAlerts(gravity):
        found.append(alert.DynamicType().Name())
    return found


@dataclass(frozen=True)
class Boolean:
    shape: Any
    history: History
    warnings: tuple[str, ...]
    #: What the solids share, where a cut was asked for that too; None where it wasn't, or can't be told by it.
    shared: Any = None


#: How a boolean's solids are remade where it is tried again: the pieces each face that closes on itself is parted in (0:
#: copied whole); and (:data:`TRIMMED`) each solid joined to the first trimmed to what of it is outside that, each taken
#: from it to what is within it.
TRIMMED = -1
#: Of copies OpenCascade may change as it goes (its ``NonDestructive`` off): it then moves the corners and edges it finds
#: nearly on each other onto each other in the solids themselves, and may do right what it does wrong on solids kept as
#: they are (a keyway's rim's flare, tangent to the rod all along its feet, taken from it).
FREELY = -2
REMADE = (0, FREELY, 2, 3, TRIMMED)


def boolean(
    kind: str,
    arguments: Sequence[Any],
    tools: Sequence[Any],
    *,
    remade: int | None = None,
    also_allowed: frozenset[str] = frozenset(),
    shared: bool = False,
    tried_again: bool = True,
) -> Boolean:
    """``union``, ``subtract`` or ``intersect`` of the arguments with the tools; flags read.

    ``also_allowed``: warnings the caller takes, besides :data:`ALLOWED_WARNINGS`,
    because it checks the result another way (a test's exact model of a
    generated part, held to that part's own membership); Forge's own
    building takes only the warnings shown to leave a result right, and
    :data:`FORGIVEN` as a last resort.

    ``shared``: what the solids share is made as well (:attr:`Boolean.shared`),
    of the same intersections: a thread's groove's of a rod take seven
    seconds, and what a cut takes was measured by intersecting the two again.

    One OpenCascade warns of, or can't do, is refused where the caller has
    another way (``tried_again`` False), or else tried again on the same solids
    remade (:data:`REMADE`): copied afresh, the copies then free to be changed
    (:data:`FREELY`), then with each face that closes
    on itself (a rod's side, a ball's face, round its seam) in two, then in
    three; the first it does without a warning is taken, its faces' history
    from the solids given. A fuzz's union of a tube and a block right round
    it, and its slot down through a dome across the dome's seam, were each
    made so (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth
    part). Last, a union is made of the first solid and what of each other
    is outside it, a cut of what of its tool is within it: a tube as wide as
    the block it goes through, touching its two sides from within along a
    line each, left those lines on them as edges of nothing.
    """
    if kind not in _OPERATIONS:
        raise OperationError("not a boolean", kind=kind)
    if remade is not None:
        return _on_remade(kind, arguments, tools, also_allowed, remade)
    unsound: Boolean | None = None
    refused: BooleanFlagError | None = None
    try:
        made = _boolean(kind, arguments, tools, also_allowed, shared=shared)
        if is_valid(made.shape):
            return made
        unsound = made  # without a warning (a cone's end across a turned outline's side as wide): as one warned of
    except BooleanFlagError as error:
        refused = error
    from . import bounded

    for parts in REMADE if tried_again else ():
        # Tried first where OpenCascade can't end the build with itself (forge_occ.bounded).
        if bounded.survived(kind, arguments, tools, also_allowed, parts) is not None:
            continue
        with contextlib.suppress(BooleanFlagError):
            again = _on_remade(kind, arguments, tools, also_allowed, parts)
            if unsound is None or is_valid(again.shape):
                return again
    if unsound is not None:
        return unsound
    assert refused is not None
    raise refused from None


def _on_remade(kind: str, arguments: Sequence[Any], tools: Sequence[Any], also_allowed: frozenset[str],
               parts: int) -> Boolean:  # fmt: skip
    """A boolean of its solids remade (:data:`REMADE`), its history from the solids given."""
    if parts == TRIMMED:
        if kind not in ("union", "subtract") or len(arguments) != 1:
            raise BooleanFlagError("only what is joined to or taken from one solid is trimmed to it")
        how = "subtract" if kind == "union" else "intersect"
        remade = [_as_it_is(arguments[0]), *(_trimmed(how, tool, arguments[0], also_allowed) for tool in tools)]
        remade = [made for made in remade if solids(made.shape)]
    else:
        remade = [_remade(shape, max(parts, 0)) for shape in (*arguments, *tools)]
    if parts > 0 and all(made.whole for made in remade):
        raise BooleanFlagError("no face of the solids closes on itself: none to part")
    shapes = [made.shape for made in remade]
    done = _boolean(kind, shapes[: len(arguments)], shapes[len(arguments):], also_allowed, freely=parts == FREELY)
    return Boolean(done.shape, History(_Remade(remade, done.history)), done.warnings)


@dataclass(frozen=True)
class _Again:
    """A solid remade for another try of a boolean: its shape, each of its faces' pieces in it (by the face's index in
    ``index``), and whether none of them was parted."""

    shape: Any
    index: Any
    pieces: tuple[tuple[Any, ...], ...]
    whole: bool


def _as_it_is(shape: Any) -> _Again:
    found = faces(shape)
    index = IndexedMap()
    for face in found:
        index.Add(face)
    return _Again(shape, index, tuple((face,) for face in found), True)


def _trimmed(how: str, tool: Any, first: Any, also_allowed: frozenset[str]) -> _Again:
    """What of a solid is outside another (``how`` subtract) or within it (intersect), its faces' pieces there."""
    cut = _boolean(how, [tool], [first], also_allowed)
    made = _as_it_is(tool)
    pieces = tuple(tuple(cut.history.modified(face)) or (() if cut.history.removed(face) else (face,))
                   for (face,) in made.pieces)  # fmt: skip
    return _Again(cut.shape, made.index, pieces, False)


def _remade(shape: Any, parts: int) -> _Again:
    """A solid copied, each face of it that closes on itself split in ``parts`` (0: none)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
    from OCP.BRepLib import BRepLib
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideClosed

    found = faces(shape)
    index = IndexedMap()
    for face in found:
        index.Add(face)
    with boundary("remaking a solid for a boolean"):
        copier = BRepBuilderAPI_Copy(shape, True, False)
        made = copier.Shape()
        pieces = [[copier.ModifiedShape(face)] for face in found]
        whole = True
        if parts:
            divider = ShapeUpgrade_ShapeDivideClosed(made)
            divider.SetNbSplitPoints(parts - 1)
            if divider.Perform():
                context = divider.GetContext()
                made = divider.Result()
                BRepLib.SameParameter_s(made, 1e-7, True)
                pieces = [faces(context.Apply(face)) for (face,) in pieces]
                whole = False
    return _Again(made, index, tuple(tuple(p) for p in pieces), whole)


class _Remade:
    """What a boolean on remade solids did to the faces of the solids given (``BRepTools_History``'s interface)."""

    def __init__(self, remade: Sequence[_Again], history: History) -> None:
        self._remade, self._history = remade, history

    def _pieces(self, face: Any) -> list[Any]:
        for made in self._remade:
            k = made.index.FindIndex(face)
            if k >= 1:
                return list(made.pieces[k - 1])
        return []

    def _became(self, piece: Any) -> list[Any]:
        found = self._history.modified(piece)
        return found if found or self._history.removed(piece) else [piece]

    def Modified(self, face: Any) -> list[Any]:  # noqa: N802 - OpenCascade's interface
        return [became for piece in self._pieces(face) for became in self._became(piece)]

    def IsRemoved(self, face: Any) -> bool:  # noqa: N802
        return not self.Modified(face)

    def Generated(self, shape: Any) -> list[Any]:  # noqa: N802
        return [made for piece in self._pieces(shape) for made in self._history.generated(piece)]


def _boolean(kind: str, arguments: Sequence[Any], tools: Sequence[Any], also_allowed: frozenset[str],
             freely: bool = False, shared: bool = False) -> Boolean:  # fmt: skip
    """One try of a boolean; ``freely``, of solids it may change (:data:`FREELY`: copies of the caller's)."""
    with boundary(f"a {kind}"):
        filler = BOPAlgo_PaveFiller()
        filler.SetArguments(shape_list([*arguments, *tools]))
        filler.SetRunParallel(False)
        filler.SetFuzzyValue(FUZZY)
        filler.SetNonDestructive(not freely)
        filler.Perform()
        if filler.HasErrors():
            raise BooleanFlagError(
                f"OpenCascade could not intersect the {kind}'s solids",
                errors=_alerts(filler, Message_Gravity.Message_Fail),
            )

        def performed(which: str) -> Any:
            op = BOPAlgo_BOP()
            for shape in arguments:
                op.AddArgument(shape)
            for shape in tools:
                op.AddTool(shape)
            op.SetOperation(_OPERATIONS[which])
            op.SetRunParallel(False)
            op.SetNonDestructive(not freely)
            op.PerformWithFiller(filler)
            return op

        op = performed(kind)
        if op.HasErrors():
            raise BooleanFlagError(
                f"OpenCascade's {kind} failed",
                errors=_alerts(op, Message_Gravity.Message_Fail),
            )
        warnings = tuple(
            _alerts(filler, Message_Gravity.Message_Warning)
            + _alerts(op, Message_Gravity.Message_Warning)
        )
        refused = sorted(
            {w for w in warnings if w not in ALLOWED_WARNINGS and w not in also_allowed}
        )
        if refused:
            raise BooleanFlagError(f"OpenCascade's {kind} warned", warnings=refused)
        made = op.Shape()
        # What a solid joined to another it touches from within leaves on its face, an edge of nothing (a rod in a block
        # as wide as it: a line down each of the block's two sides, and a shell open there by every check), goes: the
        # faces stay. Of a cut the line is where the part meets itself (two holes side by side: forge_occ.pinched), or
        # where a tool only touches a wall already there from the air's side.
        if kind == "union" or (kind == "subtract" and _touched_from_the_air(made)):
            BRepTools.RemoveInternals_s(made)
        history = History(op.History())
        clean = _specks_gone(made)
        if clean is not None:
            made, history = clean[0], History(_Twice(history, clean[1]))
        common = None
        if shared:
            also = performed("intersect")
            if not also.HasErrors() and not (
                    set(_alerts(also, Message_Gravity.Message_Warning)) - ALLOWED_WARNINGS.keys()):  # fmt: skip
                common = also.Shape()
        return Boolean(tightened(made), history, warnings, common)


#: How far behind a face what a line on it is of is asked (mm): :func:`_touched_from_the_air`.
_BEHIND = 1e-3


def _touched_from_the_air(made: Any) -> bool:
    """Whether a cut left lines on faces, edges of nothing, and each is where its tool only touched that face from the
    air's side, material behind it as before (a round pocket within a hexagonal hole, its wall just reaching the hole's
    top: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fourth part): they say nothing of the part. Where a tool
    comes up to a face from behind, the part is of no thickness there."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_INTERNAL

    lines = [(edge, face) for face in faces(made) for edge in _of_a_face(face) if edge.Orientation() == TopAbs_INTERNAL]
    if not lines:
        return False
    classifier = BRepClass3d_SolidClassifier(made)
    for edge, face in lines:
        first, last = BRep_Tool.Range_s(TopoDS.Edge(edge))
        flat = BRep_Tool.CurveOnSurface_s(TopoDS.Edge(edge), TopoDS.Face(face), 0.0, 0.0)
        if flat is None:
            return False
        for share in (0.25, 0.5, 0.75):
            uv, at, out = flat.Value(first + share * (last - first)), gp_Pnt(), gp_Vec()
            BRepGProp_Face(TopoDS.Face(face)).Normal(uv.X(), uv.Y(), at, out)
            if out.Magnitude() <= 0.0:
                return False
            classifier.Perform(at.Translated(out.Normalized().Multiplied(-_BEHIND)), 1e-7)
            if classifier.State() != TopAbs_IN:
                return False
    return True


def _of_a_face(face: Any) -> list[Any]:
    """A face's edges, each as often as it is in it and the way round it is there."""
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer

    found, explorer = [], TopExp_Explorer(face, TopAbs_EDGE)
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


#: A ring round a speck is no longer than this (mm): :func:`_specks_gone`.
_SPECK = 1e-4


def _specks_gone(made: Any) -> tuple[Any, History] | None:
    """A result less the specks OpenCascade left on it, each a face of nothing in a ring of nothing on another: where one
    solid only touches another's side from within, at a point (a ball in a block exactly as wide: 2e-13 mm² of the
    ball on the block's side, round which no mesh of the part is sound). The face goes, and the ring from the other;
    None where there is none."""
    from OCP.BRepTools import BRepTools_ReShape
    from OCP.GCPnts import GCPnts_AbscissaPoint

    from .occt import edges, is_valid, vertices, wires

    rings = [e for e in edges(made) if len(vertices(e)) == 1 and not BRep_Tool.Degenerated_s(TopoDS.Edge(e))
             and GCPnts_AbscissaPoint.Length_s(BRepAdaptor_Curve(TopoDS.Edge(e))) < _SPECK]  # fmt: skip
    if not rings:
        return None
    reshape = BRepTools_ReShape()
    for ring in rings:
        beside = [f for f in faces(made) if any(ring.IsSame(e) for e in edges(f))]
        specks = [f for f in beside if len(edges(f)) == 1]
        if len(beside) != 2 or len(specks) != 1:
            continue
        other = next(f for f in beside if not f.IsSame(specks[0]))
        round_ = [w for w in wires(other) if len(edges(w)) == 1 and edges(w)[0].IsSame(ring)]
        if len(round_) != 1 or len(wires(other)) < 2:
            continue
        reshape.Remove(specks[0])
        reshape.Remove(round_[0])
    clean = reshape.Apply(made)
    if clean.IsNull() or clean.IsSame(made) or not is_valid(clean):
        return None
    return clean, History(reshape.History())


@dataclass(frozen=True)
class Unified:
    shape: Any
    history: History


class _Unchanged:
    """The history of an operation that changed nothing."""

    def Modified(self, _shape: Any) -> list[Any]:  # noqa: N802 - OpenCascade's interface
        return []

    def IsRemoved(self, _shape: Any) -> bool:  # noqa: N802
        return False

    def Generated(self, _shape: Any) -> list[Any]:  # noqa: N802
        return []


def unify(shape: Any) -> Unified:
    """Faces (and edges) on one surface merged into one, with the merge's history.

    Merging only tidies the faces; where OpenCascade's merge would leave an
    invalid solid (it can, at a face that only touches another at a point), or
    one it holds loosely (a fuzz's ball joined to a block, touching the
    block's bottom from within: an arc merged with another, 12 mm off), or
    fails (a joint's bevel round a foot with rounded corners), the
    faces alone are merged, not their edges; and where that would too, the
    shape is kept as it was, valid, its faces unmerged.
    """
    from OCP.BRepLib import BRepLib

    from .aftercheck import too_loose

    for edges_too in (True, False):
        try:
            with boundary("merging faces on one surface"):
                merger = ShapeUpgrade_UnifySameDomain(shape, edges_too, True, False)
                merger.AllowInternalEdges(False)
                merger.Build()
                merged = tightened(merger.Shape())
        except OccError:
            continue
        if is_valid(merged) and not too_loose(loosest_tolerance(merged)):
            return Unified(merged, History(merger.History()))
        if too_loose(loosest_tolerance(shape)):  # it loosens the corners they share, in the shape given too
            with boundary("working out tolerances again"):
                BRepLib.UpdateTolerances_s(shape, True)
    return Unified(shape, History(_Unchanged()))


@dataclass(frozen=True)
class Prism:
    shape: Any
    first: Any  # the face it started from (at the low end)
    last: Any  # the face it ended at
    history: Any  # the maker, for Generated: edge → side face


def prism(face: Any, along: Vector) -> Prism:
    with boundary("extruding a profile"):
        maker = BRepPrimAPI_MakePrism(face, vec(along), True)
        maker.Build()
        if not maker.IsDone():
            raise OperationError("OpenCascade could not extrude the profile")
        return Prism(maker.Shape(), maker.FirstShape(), maker.LastShape(), maker)


@dataclass(frozen=True)
class Rounded:
    shape: Any
    history: History
    #: Every edge really rounded, the asked ones and those OpenCascade ran on to along tangents.
    rounded: tuple[Any, ...]
    #: The faces made, per contour.
    new_faces: tuple[Any, ...]
    #: The size each rounded edge was rounded by, in the order of ``rounded``.
    sizes: tuple[float, ...] = ()


#: A rounding's tolerances where OpenCascade's own leave it looser than the after-check takes
#: (:data:`~.aftercheck.TOLERANCE`), or make none: angular, spatial, 2d, then its surfaces' and curves' approximation
#: (3d and 2d) and its deflection (``ChFi3d_Builder::SetParams``; its own are 0.01, 1e-4, 1e-5, 1e-4, 1e-5 and 1e-6),
#: each tried in turn. Approximated to 1e-4 mm, a box's sides' joint with a ball it stands on, rounded round its
#: corners, left vertices there 2.9e-3 mm loose (1.4e-3 mm worked out again); approximated to 1e-8 mm, none loose
#: (V2-stage4b-0c.md 3.5, revision 28, step 4's thirtieth part). A post's joint with a rod or a ball bevelled, 9e-4 mm
#: and 1.9e-3 mm loose, approximated to 1e-8 mm makes none; to 1e-7 mm, 1.4e-7 mm and 1e-7 mm. And a post 27 mm
#: across, its joint with a ball rounded 5.6 mm: 1.9e-3 mm loose, 3.1e-4 at 1e-7, 1.9e-4 at 1e-8, 6.7e-5 at 1e-9, and
#: no looser than the post itself at 1e-10, its surfaces of no many more points and made as fast.
_CLOSER: tuple[tuple[float, float, float, float, float, float], ...] = (
    (1e-2, 1e-7, 1e-6, 1e-7, 1e-8, 1e-8),
    (1e-2, 1e-7, 1e-5, 1e-10, 1e-10, 1e-7),
    (1e-2, 1e-7, 1e-5, 1e-8, 1e-8, 1e-8),
)
#: A rounding holding what it makes no more loosely than this (mm), or than it held what it was given, is left at that.
#: OpenCascade's own bevel leaves two in five at just the 1e-4 mm the after-check takes, and the same bevel approximated
#: closer, in the same time, at 1e-7: the next operation on the first may be a hair looser yet, and refused (a fuzz's
#: post on a ball, its top bevelled and then its upright edges: 1.03e-4 mm).
_CLOSE = 1e-5


def _held_close(made: float, before: float) -> bool:
    return made <= max(_CLOSE, before * (1.0 + 1e-9))


#: Where a face a chamfer splits goes (``TopOpeBRepBuild_HBuilder``): each read, as ``BRepFilletAPI_MakeChamfer`` does.
_STATES = (TopAbs_OUT, TopAbs_IN, TopAbs_ON)


def _rounder(shape: Any, chosen: Sequence[Any], sizes: Sequence[float], bevel: bool,
             params: tuple[float, float, float, float, float, float] | None) -> Any:  # fmt: skip
    """OpenCascade's fillet (or chamfer) of ``chosen``, each by its size, built; with ``params``, its tolerances."""
    if bevel and params is not None:
        return _Chamfer(shape, chosen, sizes, params)
    maker: Any = (
        BRepFilletAPI_MakeChamfer(shape) if bevel else BRepFilletAPI_MakeFillet(shape)
    )
    if params is not None:
        maker.SetParams(*params)
    for edge, each in zip(chosen, sizes, strict=True):
        maker.Add(each, TopoDS.Edge(edge))
    maker.Build()
    return maker


class _Chamfer:
    """A chamfer made by OpenCascade's own chamfer builder (``ChFi3d_ChBuilder``), which ``BRepFilletAPI_MakeChamfer``
    wraps but gives no tolerances to: built with ``params``, and read as that wrapper reads it (its contours and their
    edges, the faces it splits, keeps or removes, and what each edge or vertex generates)."""

    def __init__(self, shape: Any, chosen: Sequence[Any], sizes: Sequence[float],
                 params: tuple[float, float, float, float, float, float]) -> None:  # fmt: skip
        self._built = ChFi3d_ChBuilder(shape)
        self._built.SetParams(*params)
        for edge, each in zip(chosen, sizes, strict=True):
            self._built.Add(each, TopoDS.Edge(edge))
        self._built.Compute()
        self._faces = IndexedMap()
        if self._built.IsDone():
            TopExp.MapShapes_s(self._built.Shape(), TopAbs_FACE, self._faces)

    def IsDone(self) -> bool:  # noqa: N802 - OpenCascade's names, as the wrapper's
        return bool(self._built.IsDone())

    def Shape(self) -> Any:  # noqa: N802
        return self._built.Shape()

    def NbContours(self) -> int:  # noqa: N802
        return int(self._built.NbElements())

    def NbEdges(self, contour: int) -> int:  # noqa: N802
        return int(self._built.Value(contour).NbEdges())

    def Edge(self, contour: int, index: int) -> Any:  # noqa: N802
        return self._built.Value(contour).Edges(index)

    def Generated(self, shape: Any) -> Any:  # noqa: N802
        return self._built.Generated(shape)

    def Modified(self, face: Any) -> list[Any]:  # noqa: N802
        split = self._built.Builder()
        return [
            made
            for state in _STATES
            if split.IsSplit(face, state)
            for made in split.Splits(face, state)
        ]

    def IsDeleted(self, face: Any) -> bool:  # noqa: N802
        split = self._built.Builder()
        return not self._faces.Contains(face) and not any(
            split.IsSplit(face, state) for state in _STATES
        )


def round_edges(
    shape: Any,
    chosen: Iterable[Any],
    size: float | Sequence[float],
    *,
    bevel: bool = False,
    alone: bool = False,
) -> Rounded:
    """A fillet of radius ``size`` (or a chamfer of distance ``size``) on ``chosen`` edges of ``shape``; one size, or one an edge.

    ``alone``: a last resort, where nothing sound is made of them together, each made on its own
    (:func:`_each_alone`); asked without it, the refusal says whether they may be (its detail's ``alone``)."""
    chosen = list(chosen)
    if not chosen:
        raise OperationError("no edges to round")
    sizes = (
        [float(size)] * len(chosen)
        if isinstance(size, int | float)
        else [float(s) for s in size]
    )
    if len(sizes) != len(chosen):
        raise OperationError("one size an edge", edges=len(chosen), sizes=len(sizes))
    from . import bounded
    from .aftercheck import too_loose
    from .crossing import fitted_faces, patches_cross
    from .sections import round_across

    what = "a chamfer" if bevel else "a fillet"
    before = loosest_tolerance(shape)
    with boundary(what, size=max(sizes)):
        # Tried first where it can neither hold the build up nor end it with itself (forge_occ.bounded).
        start = time.monotonic()
        first = bounded.tried(shape, chosen, sizes, bevel, None, bounded.FIRST)
        took = time.monotonic() - start
        maker: Any = None
        if first is None or first.done:
            start = time.monotonic()
            maker = _rounder(shape, chosen, sizes, bevel, None)
            took = time.monotonic() - start
            if not maker.IsDone():
                maker = None
        unsound = None  # one made, and no valid solid: only where nothing closer is made is it given, to be refused
        if maker is not None and not is_valid(maker.Shape()):
            maker, unsound = None, maker
        # Fitted, a surface is close to what the definitions say; by its section, where it has one, it is that itself: and
        # sooner than OpenCascade's own made again.
        # And OpenCascade measures a bevel's size on a round face straight from the edge; the definitions, along the face.
        fitted = [] if maker is None else fitted_faces(shape, maker.Shape())
        by_sections = (maker is None or bool(fitted) or too_loose(loosest_tolerance(maker.Shape()))
                       or (bevel and round_across(shape, chosen)))  # fmt: skip
        if by_sections:
            own = _by_sections(shape, chosen, sizes, bevel)
            if own is not None:
                return own
        cut_off = False
        for params in _CLOSER:
            if maker is not None and _held_close(loosest_tolerance(maker.Shape()), before):
                break
            # Made again with its surfaces and curves approximated closer, kept where that is done and holds the solid
            # closer (:data:`_CLOSE`): tried first where it can't hold the build up, and left out where it doesn't end in time, or
            # wouldn't be kept (forge_occ.bounded).
            trial = bounded.tried(shape, chosen, sizes, bevel, params, bounded.bound(took))
            cut_off = cut_off or (trial is not None and not trial.finished)
            if trial is not None and (not trial.finished or not trial.done or (
                    maker is not None and trial.tolerance >= loosest_tolerance(maker.Shape()))):  # fmt: skip
                continue
            closer = _rounder(shape, chosen, sizes, bevel, params)
            if closer.IsDone() and is_valid(closer.Shape()) and (maker is None
                                    or loosest_tolerance(closer.Shape()) < loosest_tolerance(maker.Shape())):  # fmt: skip
                maker = closer
        fitted = [] if maker is None else fitted_faces(shape, maker.Shape())
        if not by_sections and (maker is None or fitted or too_loose(loosest_tolerance(maker.Shape()))):
            own = _by_sections(shape, chosen, sizes, bevel)
            if own is not None:
                return own
        crossed = maker is not None and patches_cross(fitted, maker.Shape())
        if alone and (crossed or maker is None):
            own = _each_alone(shape, chosen, sizes, bevel)
            if own is not None:
                return own
        may_be = {"alone": True} if not alone and _two_at_most(chosen) else {}
        if crossed:
            raise OperationError(f"OpenCascade made {what} of {max(sizes):g} mm here with faces that run through each other",
                                 **may_be)  # fmt: skip
        maker = unsound if maker is None else maker
        if maker is None:
            why = ""
            if first is not None and not first.finished:
                why = " (it died making it)" if first.died else f" (it ran past {bounded.FIRST:g} s)"
            elif cut_off:
                why = f" (made closer, it ran past {bounded.bound(took):g} s)"
            raise OperationError(f"OpenCascade could not make {what} of {max(sizes):g} mm here{why}", **may_be)
        rounded: list[Any] = []
        each_size: list[float] = []
        new: list[Any] = []
        for contour in range(1, maker.NbContours() + 1):
            these = [
                maker.Edge(contour, index)
                for index in range(1, maker.NbEdges(contour) + 1)
            ]
            # A contour takes the size of the asked edge it runs through (the largest, if several).
            asked = [
                s
                for e, s in zip(chosen, sizes, strict=True)
                if any(e.IsSame(t) for t in these)
            ]
            rounded.extend(these)
            each_size.extend([max(asked, default=max(sizes))] * len(these))
            if not bevel:
                new.extend(maker.NewFaces(contour))
        return Rounded(
            _voids_kept(shape, maker.Shape()), History(maker), tuple(rounded), tuple(new), tuple(each_size)
        )


def _by_sections(shape: Any, chosen: Sequence[Any], sizes: Sequence[float], bevel: bool) -> Rounded | None:
    """The edges rounded by Forge's own sections taken along them (:mod:`forge_occ.sections`), where OpenCascade made
    nothing sound; None where they aren't edges it does, or what it made isn't sound either."""
    from .aftercheck import open_edges, too_loose
    from .sections import OUTS, edge_faces, is_inside, tools_along

    beside = edge_faces(shape)
    turned = [is_inside(edge, beside) for edge in chosen]
    if any(inside is None for inside in turned):
        return None
    ranked = [(e, s, bool(inside)) for e, s, inside in zip(chosen, sizes, turned, strict=True)]
    filled = [(e, s) for e, s, inside in ranked if inside]
    taken = [(e, s) for e, s, inside in ranked if not inside]
    for out in OUTS:
        made = shape
        history: History | None = None
        try:
            for kind, each in (("union", filled), ("subtract", taken)):
                now = each
                if history is not None:
                    # A stub of one a fill's end has gone past is an inside edge now: how they blend there isn't told.
                    after_ = edge_faces(made)
                    now = [(e, s) for e, s in _left_after(shape, made, history, filled, each) if not is_inside(e, after_)]
                if not now:
                    continue
                tools = tools_along(made, [e for e, _ in now], [s for _, s in now], bevel, out)
                if tools is None:
                    return None
                # All at once; or, where OpenCascade left one out without a word, or can't, one after another.
                for some in ([tools], [[tool] for tool in tools]) if len(tools) > 1 else ([tools],):
                    after = _joined_on(kind, made, some)
                    if after is not None and _took(after[0], [e for e, _ in now], kind == "union"):
                        break
                else:
                    raise OperationError("a rounding made by its sections left some of its edges as they were")
                made, history = after[0], after[1] if history is None else History(_Twice(history, after[1]))
        except OccError:
            continue
        if (history is not None and len(solids(made)) == len(solids(shape)) and is_valid(made)
                and not open_edges(made) and not too_loose(loosest_tolerance(made))):  # fmt: skip
            return Rounded(made, history, tuple(chosen), (), tuple(sizes))
    return None


def _joined_on(kind: str, made: Any, sets: Sequence[Sequence[Any]]) -> tuple[Any, History] | None:
    """Solids added to a part or taken from it, one set after another, and the history from the part given. Of several in
    one set, None where OpenCascade can't: each is then done by itself (four posts on a ball, every edge of them bevelled:
    96 solids at once were refused, and tried again on the solids remade five ways, minutes for nothing)."""
    history: History | None = None
    for some in sets:
        try:
            done = boolean(kind, [made], some, tried_again=len(some) == 1)
        except BooleanFlagError:
            if len(some) == 1:
                raise
            return None
        if len(some) > 1 and not is_valid(done.shape):
            return None
        # A fill ends flush with the face it ends at: one with it, their edge between them gone.
        merged = unify(done.shape)
        made, then = merged.shape, History(_Twice(done.history, merged.history))
        history = then if history is None else History(_Twice(history, then))
    assert history is not None
    return made, history


def _two_at_most(chosen: Sequence[Any]) -> bool:
    """Whether several edges are chosen, and no more than two of them meet at a corner."""
    corners: dict[int, int] = {}
    index = IndexedMap()
    for edge in chosen:
        for vertex in vertices_of(edge):
            at = index.Add(vertex)
            corners[at] = corners.get(at, 0) + 1
    return len(chosen) > 1 and max(corners.values(), default=0) < 3


def _each_alone(shape: Any, chosen: Sequence[Any], sizes: Sequence[float], bevel: bool) -> Rounded | None:
    """The edges rounded each on its own, and what every one of them takes (or fills) taken together: what the
    definitions say of two that meet at a corner. OpenCascade closes such a corner with a patch of its own, which may
    run through the rounds beside it or not be made at all (a hexagonal pocket's mouth in a rod's side: the table of
    plain combinations' 501443); an edge alone it runs on past its end, through what is there. None where three of them
    meet at a corner (a ball's, not theirs), where some are taken and some filled, or where it isn't sound either."""
    from . import bounded
    from .aftercheck import open_edges, too_loose
    from .crossing import fitted_faces, patches_cross

    if not _two_at_most(chosen):
        return None
    tools: list[Any] = []
    kinds: set[str] = set()
    left = list(zip(chosen, sizes, strict=True))
    try:
        while left:
            edge, size = left[0]
            trial = bounded.tried(shape, [edge], [size], bevel, None, bounded.FIRST)
            if trial is not None and not trial.done:
                return None
            maker = _rounder(shape, [edge], [size], bevel, None)
            if not maker.IsDone() or not is_valid(maker.Shape()):
                return None
            run = [maker.Edge(1, n) for n in range(1, maker.NbEdges(1) + 1)]  # it goes on along what is smooth with it
            if any(s != size and e.IsSame(x) for e, s in left for x in run):
                return None
            left = [(e, s) for e, s in left[1:] if not any(e.IsSame(x) for x in run)]
            kind = "union" if volume(maker.Shape()) > volume(shape) else "subtract"
            whole, less = (maker.Shape(), shape) if kind == "union" else (shape, maker.Shape())
            kinds.add(kind)
            tools += solids(boolean("subtract", [whole], [less]).shape)
        if len(kinds) != 1 or not tools:
            return None
        (kind,) = kinds
        done = boolean(kind, [shape], tools)
        merged = unify(done.shape)
        if not _took(merged.shape, chosen, kind == "union"):
            return None
    except OccError:
        return None
    made = merged.shape
    if (len(solids(made)) != len(solids(shape)) or not is_valid(made) or open_edges(made) or too_loose(loosest_tolerance(made))
            or patches_cross(fitted_faces(shape, made), made)):  # fmt: skip
        return None
    return Rounded(made, History(_Twice(done.history, merged.history)), tuple(chosen), (), tuple(sizes))


def _took(made: Any, rounded: Sequence[Any], inside: bool) -> bool:
    """Whether each edge rounded is gone, its middle in the material an inside one's fill put there, or in the air an
    outside one's cut left. OpenCascade's subtract of two arcs' rounds left one of them out without a word (the outer rim
    of a tube standing over a plate's side, their bottoms flush, its bore's rounded with it: V2-stage4b-0c.md 3.5,
    revision 28, step 4's eighty-fourth part)."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier

    classifier = BRepClass3d_SolidClassifier(made)
    for edge in rounded:
        curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
        classifier.Perform(curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2), 1e-7)
        if classifier.State() != (TopAbs_IN if inside else TopAbs_OUT):
            return False
    return True


def _left_after(shape: Any, made: Any, history: History, filled: Sequence[tuple[Any, float]],
                taken: Sequence[tuple[Any, float]]) -> list[tuple[Any, float]]:  # fmt: skip
    """The outside edges to round as the inside ones' fills left them, ``made`` of ``shape``; and, where a fill ends at a
    face between two of them (an outline's corner that turns in, rounded with its end's edges), its own edge there."""
    def now(old: Any) -> list[Any]:
        return history.modified(old) or ([] if history.removed(old) else [old])

    found = [(new, size) for edge, size in taken for new in now(edge)]
    kept = [new for face in faces(shape) for new in now(face)]
    index = IndexedMap()
    for face in kept:
        index.Add(face)
    ends = [v for edge, _ in filled for v in vertices_of(edge)]
    beside: dict[int, float] = {}  # the faces, as they are now, between two of the outside edges at a fill's end
    for face in faces(shape):
        mine = [(e, s) for e, s in taken if any(e.IsSame(x) for x in edges_of(face))]
        for v in ends:
            here = [s for e, s in mine if any(v.IsSame(w) for w in vertices_of(e))]
            if len(here) > 1:
                beside.update({index.FindIndex(new): max(here) for new in now(face)})
    new_edges = [e for face in faces(made) if index.FindIndex(face) < 1 for e in edges_of(face)]
    for edge in new_edges:
        for face in kept:
            size = beside.get(index.FindIndex(face))
            if size is not None and any(edge.IsSame(x) for x in edges_of(face)) and not any(edge.IsSame(e) for e, _ in found):
                found.append((edge, size))
    return found


@dataclass(frozen=True)
class _Twice:
    """The history of one operation made on another's result, in OpenCascade's terms."""

    first: History
    second: History

    def Modified(self, face: Any) -> list[Any]:  # noqa: N802 - OpenCascade's interface
        between = self.first.modified(face) or ([] if self.first.removed(face) else [face])
        found = [made for one in between
                 for made in (self.second.modified(one) or ([] if self.second.removed(one) else [one]))]  # fmt: skip
        return [] if len(found) == 1 and found[0].IsSame(face) else found

    def IsRemoved(self, face: Any) -> bool:  # noqa: N802
        between = self.first.modified(face) or ([] if self.first.removed(face) else [face])
        return all(not self.second.modified(one) and self.second.removed(one) for one in between)

    def Generated(self, _shape: Any) -> list[Any]:  # noqa: N802
        return []


def _voids_kept(before: Any, after: Any) -> Any:
    """``after``, a rounding of ``before``, with the hollows sealed in ``before`` (its inner shells) that it lost put
    back as they were. OpenCascade's fillet and chamfer builders rebuild the solid from the shell they round, and at
    times leave out the solid's other shells: a fuzz's hole in a tube's bore under a tab, sealed by its foot, was lost
    when the bore's rims were bevelled (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part). A rounding
    rounds the outside (the edges it is asked for are on it, or within a cut open to it), so a sealed hollow is the
    one it had."""
    from OCP.BRepClass3d import BRepClass3d

    old, new = solids(before), solids(after)
    if len(old) != 1 or len(new) != 1:
        return after
    outer = BRepClass3d.OuterShell_s(TopoDS.Solid(old[0]))
    kept = shells(new[0])
    lost = [s for s in shells(old[0]) if not s.IsSame(outer) and not any(s.IsSame(k) for k in kept)]
    if not lost or any(any(f.IsSame(g) for g in faces(after)) for s in lost for f in faces(s)):
        return after  # none lost, or its faces kept in another shell: rounded with the rest
    builder = BRep_Builder()
    made = TopoDS_Solid()
    builder.MakeSolid(made)
    for shell in [*kept, *lost]:
        builder.Add(made, shell)
    return made


@dataclass(frozen=True)
class Fitted:
    """Edges rounded each by as much of the size asked as it takes: the result, and each edge's size (0: left sharp)."""

    made: Rounded | None
    sizes: tuple[float, ...]
    #: The most each edge takes alone (an edge left sharp only because it won't round with the rest has one).
    alone: tuple[float, ...] = ()


#: How finely the most an edge takes is found: halving the interval this many times.
_FIT_STEPS = 10


def _takes(shape: Any, edge: Any, size: float, bevel: bool) -> bool:
    try:
        made = round_edges(shape, [edge], size, bevel=bevel)
    except OccError:
        return False
    return is_valid(made.shape)


def round_fitted(
    shape: Any, chosen: Sequence[Any], size: float, *, bevel: bool = False
) -> Fitted:
    """The edges rounded by ``size``; where OpenCascade can't, each edge by the most of ``size`` it takes alone.

    A blend asked of an edge whose face beside it is narrower than the size
    (a 3 mm root blend on an ear 2 mm from the plate's edge) can't be a
    fillet of that size: the ball rolls off the face. Each such edge is
    rounded by the largest size that fits it (found to a thousandth of the
    size), the edges that take none left sharp, and all are rounded at once;
    or, where edges meeting at a corner won't take different sizes, the least
    of them; or every edge the least of all; or, last, as many as will round
    together, the rest left sharp. Each edge's size is returned (0: sharp).
    """
    try:
        made = round_edges(shape, chosen, size, bevel=bevel)
        if is_valid(made.shape):
            return Fitted(made, (size,) * len(chosen))
    except OccError:
        pass
    sizes = []
    for edge in chosen:
        if _takes(shape, edge, size, bevel):
            sizes.append(size)
            continue
        lo, hi = 0.0, size
        for _ in range(_FIT_STEPS):
            middle = (lo + hi) / 2.0
            if _takes(shape, edge, middle, bevel):
                lo = middle
            else:
                hi = middle
        sizes.append(lo)
    # Edges meeting at a corner may not take different sizes together: then each set of edges joined
    # through corners takes the least of its sizes; then every edge the least of all.
    for attempt in (sizes, _least_per_cluster(chosen, sizes), [min((s for s in sizes if s > 0.0), default=0.0)
                                                                if s > 0.0 else 0.0 for s in sizes]):  # fmt: skip
        kept = [(e, s) for e, s in zip(chosen, attempt, strict=True) if s > 0.0]
        if not kept:
            return Fitted(None, tuple(attempt), tuple(sizes))
        try:
            made = round_edges(
                shape, [e for e, _ in kept], [s for _, s in kept], bevel=bevel
            )
        except OccError:
            continue
        if is_valid(made.shape):
            return Fitted(made, tuple(attempt), tuple(sizes))
    # Last, as many edges as round together, each by the most it takes: an edge that stops the rest
    # rounding (where three blends meet at a corner OpenCascade can't make) is left sharp. Each set of
    # edges joined through corners is settled alone (its largest subset that rounds), then all together; where
    # they won't, each set in turn by its largest that rounds with those before it (one Forge's own sections
    # round alone, beside one only OpenCascade rounds).
    picked: list[int] = []
    settled: list[list[int]] = []
    for cluster in _clusters(chosen):
        live = [k for k in cluster if sizes[k] > 0.0]
        for subset in _subsets(live, sizes):
            if _rounds(shape, chosen, sizes, subset, bevel) is not None:
                settled.append(subset)
                picked.extend(subset)
                break
    together = _rounds(shape, chosen, sizes, sorted(picked), bevel) if picked else None
    if together is None:
        picked = []
        for largest in sorted(settled, key=lambda s: (-len(s), -sum(sizes[k] for k in s))):
            for subset in _subsets(largest, sizes):
                found = _rounds(shape, chosen, sizes, sorted([*picked, *subset]), bevel)
                if found is not None:
                    picked, together = [*picked, *subset], found
                    break
    final = tuple(sizes[k] if k in picked else 0.0 for k in range(len(chosen)))
    return Fitted(together, final, tuple(sizes))


#: A set of corner-joined edges larger than this is settled by dropping its edges one at a time, not by trying every subset.
_SUBSETS_UP_TO = 8


def _subsets(live: Sequence[int], sizes: Sequence[float]) -> list[list[int]]:
    """Subsets of ``live`` to try, the most edges first (then the most rounding)."""
    from itertools import combinations

    if len(live) > _SUBSETS_UP_TO:
        by_size = sorted(live, key=lambda k: sizes[k])
        return [sorted(by_size[drop:]) for drop in range(len(by_size) + 1)]
    out = [list(c) for n in range(len(live), 0, -1) for c in combinations(live, n)]
    out.sort(key=lambda c: (-len(c), -sum(sizes[k] for k in c)))
    return out


def _rounds(shape: Any, chosen: Sequence[Any], sizes: Sequence[float], subset: Sequence[int],
            bevel: bool) -> Rounded | None:  # fmt: skip
    if not subset:
        return None
    try:
        made = round_edges(
            shape, [chosen[k] for k in subset], [sizes[k] for k in subset], bevel=bevel
        )
    except OccError:
        return None
    return made if is_valid(made.shape) else None


def _clusters(chosen: Sequence[Any]) -> list[list[int]]:
    """The edges in sets joined through shared corners."""
    parent = list(range(len(chosen)))

    def root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    corners = [vertices_of(e) for e in chosen]
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            if any(a.IsSame(b) for a in corners[i] for b in corners[j]):
                parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for k in range(len(chosen)):
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


def _least_per_cluster(chosen: Sequence[Any], sizes: Sequence[float]) -> list[float]:
    """Each edge's size the least of those of the edges joined to it through shared corners."""
    out = [0.0] * len(chosen)
    for cluster in _clusters(chosen):
        live = [sizes[k] for k in cluster if sizes[k] > 0.0]
        for k in cluster:
            out[k] = min(live) if live and sizes[k] > 0.0 else 0.0
    return out


def vertices_of(shape: Any) -> list[Any]:
    from .occt import vertices

    return vertices(shape)


def compound(shapes: Iterable[Any]) -> Any:
    out = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(out)
    for shape in shapes:
        builder.Add(out, shape)
    return out


def one_solid(shape: Any) -> Any:
    """The shape's only solid; a compound of one is that solid."""
    found = solids(shape)
    if len(found) == 1:
        return found[0]
    return shape


def edges_of(face: Any) -> list[Any]:
    return edges(face)


def face_count(shape: Any) -> int:
    return len(faces(shape))

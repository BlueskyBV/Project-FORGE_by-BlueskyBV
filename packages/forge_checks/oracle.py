"""The spec's own shape: every item made in order, from the definitions alone.

The oracle works out, from a confirmed spec and the judge's own placement
(:mod:`forge_checks.place`), the solid the spec describes: each item's exact
solids (:mod:`forge_checks.shapes`), added or taken away in the order the
part is made (docs/definitions/frame.md). It never sees how the part was
built, nor the solver's coordinates.

**Steps.** The part is a sequence of steps, each adding a solid to what is
made so far or taking one away: a body or a standing feature adds; a cut
takes away; a hollowed body adds itself less its hollow (the shell hollows
that body alone, never what stands on it). A feature standing round a side
is the solid its definition gives: its cross-section, out to its height,
on the open side of the side's round surface, so its foot follows the curve.

**Where the shape isn't known exactly** (docs/V2-stage2.md, section 5.2), a
step has two forms, an *inner* and an *outer*: what the made part must at
least hold there, and what it may hold at most. A point between them is
neither surely in nor surely out (:data:`~forge_checks.view.Side.UNKNOWN`):

- letters: inside the box round their line, cut in or standing out to their
  depth (their outlines come from the font, in stage 4);
- a region: its envelope (it is designed later, within it);
- a rounding's or a chamfer's zones: balls round where its edges meet at an
  angle, where it stops at something over its edge, where two of its runs
  end together, and along an edge on a round side (:mod:`forge_checks.rounds`);
- a thread: between its minor and major cylinders, over its length (where
  its helix starts round the axis is not the spec's to say; its profile is
  held by the thread's own check, at the turn the built thread has).

Roundings and chamfers are exact everywhere else.

Each is listed in :attr:`Oracle.unchecked`, with the reason.

**Classifying** a point replays the steps in order. Each solid says, from
its exact signed distance, whether the point is inside, outside, or within
:data:`~forge_checks.shapes.ON` of its surface. A point on no surface is
settled at once. A point on one or more surfaces (a post's foot on the plate
it stands on, a through hole's floor in the plate's far face, a hollow's
open face) is settled exactly from the first-order shape of every solid
there: the half-spaces of the facets it is on. Each cell of the sphere of
directions those facets' planes divide is tried once, from beside a corner
where the planes meet, and the steps replayed for it: a point every cell
puts inside is inside; every cell outside, outside; otherwise it is on the
part's surface. A cone's apex has no such model: a point there is UNKNOWN.

>>> from forge_spec.draft import read_draft
>>> plate = {"id": "plate", "kind": "block", "words": [0], "length": {"value": 80, "unit": "mm",
...          "from": {"assumed": "x"}}, "width": {"value": 50, "unit": "mm", "from": {"assumed": "x"}},
...          "height": {"value": 5, "unit": "mm", "from": {"assumed": "x"}}}
>>> hole = {"id": "h", "kind": "hole", "words": [0], "on": {"item": "plate", "face": "+z"},
...         "diameter": {"value": 6, "unit": "mm", "from": {"assumed": "x"}},
...         "depth": {"through": True, "from": {"assumed": "x"}}}
>>> spec, _ = read_draft({"spec_format": 1, "name": "p", "items": [plate, hole]})
>>> from forge_checks.place import place
>>> part = oracle(spec, place(spec))
>>> import numpy as np
>>> part.classify(np.array([[10, 0, 2.5], [0, 0, 2.5], [0, 0, 0], [3, 0, 2.5], [40, 0, 5]])).tolist()
[1, -1, -1, 0, 0]
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from forge_spec.draft import (
    EdgeRule,
    EdgeSet,
    Item,
    On,
    PartSpec,
    Text,
)
from forge_units import Interval
from numpy.typing import NDArray

from . import compiled, rounds
from .convex import Side as OutlineSide
from .convex import sides_in_turn
from .crossing import Crossed, material
from .csg import (
    Inter,
    Minus,
    Node,
    Union,
    bound,
    box,
    leaves,
    leaves_within,
    toward,
    toward_all,
)
from .csg import box as csg_box
from .euler import NotToldError, euler
from .items.oracle import ORACLE
from .items.oracle._shapes import (
    Array,
    OracleError,
    Vec,
    Vec3,
    _axis,
    _frame,
    _mm,
    _outline_boundary,
    _outline_chain,
    _unit2,
    _vec,
    round_band,
)
from .letters import LetterPrism, Letters2D
from .moved import moved_chain, moved_corner, moved_node, upright
from .outlines import Arc as OutlineArc
from .outlines import Outline
from .outlines import Segment as OutlineSegment
from .ovals import OvalPatch, Pipe, PipePatch
from .place import (
    Copy,
    FlatFace,
    Motion,
    Placed,
    RoundBall,
    RoundCone,
    RoundSide,
    body_edges,
    direction_of,
    opposite,
    section_of,
)
from .shapes import (
    INSIDE,
    ON,
    SINGULAR,
    SURFACE,
    Ball,
    Complement,
    ConePatch,
    Disc,
    FlatPatch,
    Flipped,
    Frame,
    Frustum,
    Halfspace,
    Local,
    Locals,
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
    patches,
)
from .tree import Tree, reached
from .view import Box, Resolution, Side

if TYPE_CHECKING:
    from .ruled import Shape as ShapeAsked

__all__ = [
    "BOTH",
    "COARSE_PITCH",
    "INNER",
    "OFF",
    "OUTER",
    "Along",
    "CannotMakeError",
    "ExpectedTopology",
    "Inter",
    "Minus",
    "Node",
    "Oracle",
    "OracleCoverage",
    "OracleError",
    "Rounded",
    "Step",
    "Surface",
    "Unchecked",
    "Union",
    "bound",
    "box",
    "oracle",
    "probes",
    "thread_pitch",
]


_INF = math.inf

#: Which form of the part a step belongs to.
BOTH, INNER, OUTER = "both", "inner", "outer"
_FORMS = {BOTH: 0, INNER: 1, OUTER: 2}  # as the compiled library is told them


# ----------------------------------------------------------------------
# The sphere of directions round a point on several surfaces
# ----------------------------------------------------------------------
_THROUGH = 1e-12


def _cross3(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit3(a: Vec3) -> Vec3:
    n = math.sqrt(_dot3(a, a))
    return (a[0] / n, a[1] / n, a[2] / n)


def probes(normals: Sequence[NDArray[np.float64]]) -> Array:
    """One direction inside every cell the planes through a point with these normals make.

    Each cell of the sphere is a spherical polygon whose corners are where
    two of the planes' great circles cross. Round each such corner the
    circles through it divide the directions into sectors; one direction a
    little way into each sector, less far than the nearest other circle, is
    in the cell that sector opens. With one circle, its two sides. (Worked
    in plain floats: a point is settled this way thousands of times a part,
    and a few planes' vectors cost numpy more to hold than to work.)
    """
    circles: list[Vec3] = []
    for n in normals:
        u = _unit3((float(n[0]), float(n[1]), float(n[2])))
        if not any(abs(_dot3(c, u)) > 1 - _THROUGH for c in circles):
            circles.append(u)
    if not circles:
        return np.eye(3)
    if len(circles) == 1:
        c = circles[0]
        return np.array([c, (-c[0], -c[1], -c[2])])
    found: list[Vec3] = []
    for i in range(len(circles)):
        for j in range(i + 1, len(circles)):
            w = _unit3(_cross3(circles[i], circles[j]))
            for corner in (w, (-w[0], -w[1], -w[2])):
                dots = [_dot3(c, corner) for c in circles]
                # The two circles that cross here are through it, however nearly they run together (two faces' normals
                # a hair apart: a corner found from their cross product is that far from square to each).
                on = [k in (i, j) or abs(d) <= _THROUGH for k, d in enumerate(dots)]
                through = [c for c, here in zip(circles, on, strict=True) if here]
                apart = [fs.asin(min(abs(d), 1.0)) for d, here in zip(dots, on, strict=True) if not here]
                step = 0.5 * min([*apart, 2e-3])
                tangents: list[Vec3] = []
                for c in through:
                    t = _unit3(_cross3(corner, c))
                    tangents += [t, (-t[0], -t[1], -t[2])]
                e1 = tangents[0]
                e2 = _cross3(corner, e1)
                angles = sorted(
                    (fs.atan2(_dot3(t, e2), _dot3(t, e1)) % (2 * math.pi), k)
                    for k, t in enumerate(tangents)
                )
                near, out = fs.cos(step), fs.sin(step)
                for k in range(len(angles)):
                    a0 = angles[k][0]
                    a1 = angles[(k + 1) % len(angles)][0] + (
                        2 * math.pi if k + 1 == len(angles) else 0.0
                    )
                    middle = (a0 + a1) / 2
                    cm, sm = fs.cos(middle), fs.sin(middle)
                    b = (
                        cm * e1[0] + sm * e2[0],
                        cm * e1[1] + sm * e2[1],
                        cm * e1[2] + sm * e2[2],
                    )
                    found.append((near * corner[0] + out * b[0], near * corner[1] + out * b[1],
                                  near * corner[2] + out * b[2]))  # fmt: skip
    return np.array(found)


# ----------------------------------------------------------------------
# Steps and the oracle
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    """Add a solid to what is made so far, or take one away; in both forms of the part, or one."""

    item: str
    copy: int
    adds: bool
    node: Node
    form: str = BOTH
    #: A rounding's or a chamfer's: made at the part's surface, never a passage or a hollow.
    finish: bool = False
    #: A shell's: a hollow, a sealed void where nothing opens it.
    hollow: bool = False
    #: What a rounding is only bounded within, each apart: how wide one is says nothing of the part.
    zones: tuple[Node, ...] = ()
    #: The items whose edges a rounding rounds, or the one a thread is on.
    of: frozenset[str] = frozenset()
    #: A rounding's exact solid as it would be with no zones: each of its runs on to its end, so that two meet in a mitre.
    #: What the edges a later rule comes to are asked of (:mod:`.ruled`), those in a zone left unsaid.
    drawn: Node | None = None
    lo: Vec = field(init=False)
    hi: Vec = field(init=False)

    def __post_init__(self) -> None:
        lo, hi = box(self.node)
        if not all(math.isfinite(v) for v in (*lo, *hi)):
            raise ValueError(f"{self.item}: a step's solid is bounded")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)


@dataclass(frozen=True)
class Rounded:
    """One stretch of an edge a rounding or a chamfer rounds exactly: its edge, from ``a`` to ``b`` along it.

    ``fill``: it fills an inside corner (else it takes an outside one away).
    The checks measure the rounding's surface along it.
    """

    item: str
    copy: int
    edge: rounds.Edge | rounds.OvalEdge
    a: float
    b: float
    size: float
    fillet: bool
    fill: bool


@dataclass(frozen=True)
class Unchecked:
    """What the oracle doesn't know exactly, and why: shown before building, and in the report."""

    item: str
    why: str


@dataclass(frozen=True)
class Oracle:
    """The spec's own shape."""

    steps: tuple[Step, ...]
    unchecked: tuple[Unchecked, ...]
    lo: Vec
    hi: Vec
    _tree: Tree = field(repr=False, compare=False)
    #: Every stretch of an edge a rounding rounds exactly, as the checks measure it.
    rounded: tuple[Rounded, ...] = ()
    #: Each edge on a curved face a rounding runs along, within a zone, and the box round that.
    crossed: tuple[tuple[Crossed, tuple[Vec, Vec]], ...] = ()

    # ------------------------------------------------------------------
    def classify(self, points: Array) -> NDArray[np.int8]:
        """Each point: IN, OUT, ON (within :data:`~forge_checks.shapes.ON` of the surface) or UNKNOWN.

        UNKNOWN where the shape isn't known exactly there (between its inner
        and outer forms), and at a cone's apex.
        """
        inner, outer = self._replay(np.asarray(points, dtype=np.float64))
        found = np.full(len(points), Side.UNKNOWN, dtype=np.int8)
        same = inner == outer
        found[same] = inner[same]
        found[(inner == Side.IN) & (outer != Side.UNKNOWN)] = Side.IN
        found[(outer == Side.OUT) & (inner != Side.UNKNOWN)] = Side.OUT
        return found

    def limits(self, points: Array) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
        """Each point's side of the part's inner form (what it must hold) and its outer form (all it may hold)."""
        return self._replay(np.asarray(points, dtype=np.float64))

    def surfaces(self) -> tuple[Surface, ...]:
        """Every smooth piece of every solid of every step: where the part's surface can be."""
        return _surfaces(self)

    @functools.cached_property
    def apexes(self) -> Array:
        """Every point where a cone of a step's solids comes to a point, (n, 3)."""
        found = {
            p
            for step in self.steps
            for leaf in leaves(step.node)
            for p in leaf.apexes()
        }
        return np.array(sorted(found), dtype=np.float64).reshape(-1, 3)

    def witness(self, points: Array, radius: float | Array, misses: int | None = None) -> NDArray[np.bool_]:
        """Whether a place the part's surface may be comes within ``radius`` of each point, shown by a point of it found there (see :func:`_witness`).

        ``misses``: once so many points have none for sure, the rest are no longer looked at closely and said to have
        none, for one who asks whether all do."""
        return _witness(self, np.asarray(points, dtype=np.float64), radius, misses)

    def coverage(
        self, radius: float | Resolution, finest: float | None = None
    ) -> OracleCoverage:
        """Points on the part's surface, every point of it within ``radius`` of one, or within the radius a :class:`~.view.Resolution` has there (see :class:`OracleCoverage`).

        ``finest``: a sixteenth of the radius everywhere unless given; in a
        finer box, a quarter of the radius there, if that is smaller. Made once for each radius and kept,
        read-only: every view of the part is accounted for against the same
        points.
        """
        resolution = (
            radius if isinstance(radius, Resolution) else Resolution(float(radius))
        )
        key = (resolution, float(resolution.radius / 16 if finest is None else finest))
        found = self._covered.get(key)
        if found is None:
            found = _coverage(self, *key)
            for array in (found.points, found.normals, found.surface):
                array.setflags(write=False)
            self._covered[key] = found
        return found

    @functools.cached_property
    def _covered(self) -> dict[tuple[Resolution, float], OracleCoverage]:
        return {}

    def volume(self, rel: float = 1e-3, budget: int = 4_000_000) -> Interval:
        """The part's volume: an interval that holds it, from both its forms (see :func:`_volume`)."""
        return _volume(self, rel, budget)

    def expected_topology(self, resolution: float | None = None) -> ExpectedTopology:
        """How many solids and sealed voids the part has (see :func:`_topology`)."""
        return _topology(self, resolution)

    def held(
        self, point: Array, ways: Array, finished: bool = True
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]] | None:
        """Whether the part holds the points just off ``point`` along each of ``ways``: in its inner form, and its outer.

        From the first-order shape of every step's solids at the point (as a
        point on surfaces is settled); None where that has no first-order
        shape (a cone's apex). ``finished``: with its roundings and chamfers
        (else as if they weren't made).
        """
        point = np.asarray(point, dtype=np.float64)
        ways = np.asarray(ways, dtype=np.float64)
        inner, outer, known = self.held_all(point[None, :], ways[None, :, :], finished)
        if not known[0]:
            return None
        return inner[0], outer[0]

    def held_all(
        self, points: Array, ways: Array, finished: bool = True
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
        """:meth:`held` for many points at once, each with its own ``ways`` (points, ways, 3): the inner and outer forms' answers (points, ways), and where they are known (not at a singular point).

        Each step's solids are asked about all the points near them
        together, their answers for each point's ways read off the models
        (:func:`toward_all`), and the steps folded in order: each point's own
        steps, as :meth:`held` folds them one point at a time.

        A way that runs along a facet of a solid at the point (square to its
        normal) is on that solid's surface to first order, so the models
        can't say what is just off along it: two solids sharing that facet
        (an outline's convex pieces, an item standing flush on another) hold
        it between them, one alone doesn't. Such a way is held where every
        way a hair to either side of each facet it runs along is
        (:data:`_GRAZE`, :data:`_NUDGE`).
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        ways = np.asarray(ways, dtype=np.float64).reshape(len(points), -1, 3)
        inner, outer, known, grazed = self._held_once(points, ways, finished)
        rows, cols = np.nonzero(np.any(np.any(grazed != 0.0, axis=3), axis=2))
        if not len(rows):
            return inner, outer, known
        at: list[Array] = []
        nudged: list[Array] = []
        owner: list[int] = []
        for n, (p, w) in enumerate(zip(rows, cols, strict=True)):
            facets = [m for m in grazed[p, w] if np.any(m != 0.0)]
            for signs in itertools.product((1.0, -1.0), repeat=len(facets)):
                way = ways[p, w] + _NUDGE * sum(
                    (s * m for s, m in zip(signs, facets, strict=True)), np.zeros(3)
                )
                at.append(points[p])
                nudged.append(way / fv.norm(way))
                owner.append(n)
        more_inner, more_outer, more_known, _ = self._held_once(
            np.asarray(at), np.asarray(nudged)[:, None, :], finished
        )
        mine = np.asarray(owner)
        for n, (p, w) in enumerate(zip(rows, cols, strict=True)):
            these = mine == n
            inner[p, w] = bool(np.all(more_inner[these, 0]))
            outer[p, w] = bool(np.all(more_outer[these, 0]))
            known[p] &= bool(np.all(more_known[these]))
        return inner, outer, known

    def _held_once(self, points: Array, ways: Array, finished: bool) -> tuple[
            NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_], Array]:  # fmt: skip
        """:meth:`held_all` from the models alone, and for each point's way the normals (up to two) of the facets it runs along (else 0)."""
        n, k = ways.shape[0], ways.shape[1]
        held = {
            INNER: np.zeros((n, k), dtype=bool),
            OUTER: np.zeros((n, k), dtype=bool),
        }
        known = np.ones(n, dtype=bool)
        grazed = np.zeros((n, k, 2, 3))
        if not n:
            return held[INNER], held[OUTER], known, grazed
        pairs_point: list[NDArray[np.int64]] = []
        pairs_step: list[NDArray[np.int64]] = []
        for p, s in self._tree.within(points, np.full(n, 2 * ON)):
            pairs_point.append(p)
            pairs_step.append(s)
        if not pairs_point:
            return held[INNER], held[OUTER], known, grazed
        point_of, step_of = np.concatenate(pairs_point), np.concatenate(pairs_step)
        order = np.lexsort((point_of, step_of))
        point_of, step_of = point_of[order], step_of[order]
        for index, first, last in _groups(step_of):
            rows = fv.distinct(point_of[first:last])
            step = self.steps[index]
            answers: list[NDArray[np.bool_]] = []
            for leaf in leaves(step.node):
                found = leaf.locals(points[rows])
                known[rows[found.where == SINGULAR]] = False
                normals = np.nan_to_num(found.normals.reshape(len(rows), -1, 3))
                unused = np.isnan(
                    found.normals.reshape(len(rows), -1, 3)[:, None, :, 0]
                )
                dots = fv.matmul(ways[rows], np.swapaxes(normals, 1, 2))
                on = found.held(dots, unused)
                on = ~on if found.inverted else on
                answers.append(
                    np.where(
                        (found.where == SURFACE)[:, None],
                        on,
                        (found.where == INSIDE)[:, None],
                    )
                )
                along = (
                    (found.where == SURFACE)[:, None, None]
                    & ~unused
                    & (np.abs(dots) <= _GRAZE)
                )
                for r, w, slot in zip(*np.nonzero(along), strict=True):
                    m = normals[r, slot]
                    seen = grazed[rows[r], w]
                    if any(
                        abs(float(fv.matmul(m, g))) > 1.0 - 1e-9
                        for g in seen
                        if np.any(g != 0.0)
                    ):
                        continue  # the same facet's plane, from another solid sharing it
                    free = [i for i in range(2) if not np.any(seen[i] != 0.0)]
                    if free:
                        grazed[rows[r], w, free[0]] = m
            here = toward_all(step.node, iter(answers))
            for form in (INNER, OUTER):
                if step.form not in (BOTH, form) or (step.finish and not finished):
                    continue
                held[form][rows] = (
                    held[form][rows] | here if step.adds else held[form][rows] & ~here
                )
        return held[INNER], held[OUTER], known, grazed

    def along(self, origins: Array, directions: Array, lengths: Array) -> Along:
        """The part along each segment ``origins[i] + t directions[i]``, ``0 <= t <= lengths[i]`` (see :func:`_along`)."""
        return _along(self, origins, directions, lengths)

    def around(self, centre: Array, u: Array, v: Array, radius: float) -> Array:
        """The places round the circle ``centre + radius (cos a u + sin a v)`` where the part can change: angles in [0, 2 pi) (see :func:`_around`)."""
        return _around(self, centre, u, v, radius)

    def bound(self, points: Array, form: str = OUTER, reach: float = 0.0) -> Array:
        """A function negative inside the part's form and positive outside, its steps' bounds folded in order: its sign exact, and its size, up to ``reach``, at most each point's distance from the form's surface.

        Only the steps whose boxes come within ``reach`` of a point are
        folded for it, so a size beyond ``reach`` says only that the surface
        is farther than ``reach``: ``abs(bound) >= reach`` is how a point is
        known to be at least ``reach`` from it.
        """
        return _fold(self, np.asarray(points, dtype=np.float64), form, reach)

    @functools.cached_property
    def _ranks(self) -> dict[int, int]:
        """Each solid of the steps (its ``id``), in the order they come: those whose whole surface is listed
        (:func:`_surfaces`), then the endless ones, cut to their steps' boxes."""
        every = {id(leaf): leaf for step in self.steps for leaf in leaves(step.node)}
        ends = [key for key, leaf in every.items() if not _bounded(leaf)]
        return {key: k for k, key in enumerate([key for key, leaf in every.items() if _bounded(leaf)] + ends)}

    @functools.cached_property
    def _covers(self) -> frozenset[int]:
        """The convex solids (their ``id``) whose surface is listed whole: a cell with its middle and its corners on one,
        and facing its way, lies all of it on it."""
        return frozenset(id(leaf) for step in self.steps for leaf in leaves(step.node)
                         if isinstance(leaf, (Prism, Frustum, Ball)) and not isinstance(leaf, LetterPrism) and _bounded(leaf))  # fmt: skip

    @functools.cached_property
    def _held(self) -> list[compiled.Steps | None]:
        return []

    @property
    def _compiled(self) -> compiled.Steps | None:
        """The steps in the compiled library (:mod:`.compiled`), handed over once; None where NumPy computes."""
        if fv.library() is None:
            return None
        if not self._held:
            self._held.append(compiled.steps_of(((s.node, s.adds, _FORMS[s.form]) for s in self.steps), self._tree))
        return self._held[0]

    # ------------------------------------------------------------------
    def _replay(self, points: Array) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
        """Each point's side of the inner form and the outer, :data:`AT_ONCE` points at a time (the models found alike shared between them)."""
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("points are finite, (n, 3)")
        known: dict[tuple[object, ...], int] = {}
        if len(points) <= AT_ONCE:
            return self._replay_some(points, known)
        parts = [
            self._replay_some(points[start : start + AT_ONCE], known)
            for start in range(0, len(points), AT_ONCE)
        ]
        return (
            np.concatenate([inner for inner, _ in parts]),
            np.concatenate([outer for _, outer in parts]),
        )

    def _replay_some(
        self, points: Array, known: dict[tuple[object, ...], int]
    ) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
        held_by = self._compiled
        if held_by is not None:
            inner, outer = held_by.sides(points)
            rows = np.flatnonzero((inner == compiled.ASK) | (outer == compiled.ASK))
            if len(rows):
                inner[rows], outer[rows] = self._replay_models(points[rows], known)
            return inner, outer
        return self._replay_models(points, known)

    def _replay_models(
        self, points: Array, known: dict[tuple[object, ...], int]
    ) -> tuple[NDArray[np.int8], NDArray[np.int8]]:
        """:meth:`_replay_some` in NumPy: the steps' bounds folded, and each point still on a surface by its models."""
        n = len(points)
        pairs_point: list[NDArray[np.int64]] = []
        pairs_step: list[NDArray[np.int64]] = []
        for p, s in self._tree.within(points, np.full(n, 2 * ON)):
            pairs_point.append(p)
            pairs_step.append(s)
        point_of = (
            np.concatenate(pairs_point) if pairs_point else np.zeros(0, dtype=np.int64)
        )
        step_of = (
            np.concatenate(pairs_step) if pairs_step else np.zeros(0, dtype=np.int64)
        )
        order = np.lexsort((point_of, step_of))
        point_of, step_of = point_of[order], step_of[order]
        held = {INNER: np.zeros(n, dtype=bool), OUTER: np.zeros(n, dtype=bool)}
        unsure = {INNER: np.zeros(n, dtype=bool), OUTER: np.zeros(n, dtype=bool)}
        cuts = np.flatnonzero(np.diff(step_of)) + 1
        for chunk in np.split(np.arange(len(step_of)), cuts):
            if not len(chunk):
                continue
            step = self.steps[int(step_of[chunk[0]])]
            rows = point_of[chunk]
            d = bound(step.node, points[rows], ON)
            inside, near = d < -ON, np.abs(d) <= ON
            for form in (INNER, OUTER):
                if step.form not in (BOTH, form):
                    continue
                if step.adds:
                    held[form][rows] |= inside
                else:
                    held[form][rows] &= ~inside
                unsure[form][rows] |= near
        # The few points on a surface: each one's steps, grouped by point once,
        # and each step's solids asked about all its points at once.
        either = unsure[INNER] | unsure[OUTER]
        chosen = either[point_of]
        rows_of_step = {
            int(step_of[chosen][start]): point_of[chosen][start:stop]
            for _, start, stop in _groups(step_of[chosen])
        }
        settle = _Settle(self, points, rows_of_step, known)
        result = []
        for form in (INNER, OUTER):
            side = np.where(held[form], Side.IN, Side.OUT).astype(np.int8)
            asked = np.flatnonzero(unsure[form])
            # On a solid's surface but off the form's (a ball's surface in the
            # air): the steps' bounds folded say which side, by more than ON.
            folded = _fold(self, points[asked], form, 2 * ON, ON)
            clear = np.abs(folded) > ON
            side[asked[clear]] = np.where(
                folded[clear] < 0, int(Side.IN), int(Side.OUT)
            )
            rows = asked[~clear]
            if len(rows):
                allowed = np.array([st.form in (BOTH, form) for st in self.steps])
                group, kept = _step_sets(point_of, step_of, rows, allowed, n)
                side[rows] = settle.many(rows, group, kept)
            result.append(side)
        return result[0], result[1]


_MIX = np.uint64(0xBF58476D1CE4E5B9)  # splitmix64's first multiplier
_SHIFT = np.uint64(31)


def _alike(table: Array) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The table's distinct rows: one row of each, and which one each row is.

    Rows are told apart by a hash of their bits (one pass over the columns,
    no sort of rows), then checked whole against the row they were taken
    for; should two different rows share a hash, the rows are sorted after
    all. Rows alike to the bit are alike here, so the answer is exact.
    """
    bits = np.ascontiguousarray(table).view(np.uint64)
    mixed = np.full(len(bits), 0xCBF29CE484222325, dtype=np.uint64)
    for column in bits.T:
        mixed = (mixed ^ column) * _MIX
        mixed ^= mixed >> _SHIFT  # high bits (signs) down, so they never cancel
    _, first, which = np.unique(mixed, return_index=True, return_inverse=True)
    which = which.reshape(-1)
    if not np.array_equal(bits, bits[first[which]]):
        _, first, which = np.unique(
            bits, axis=0, return_index=True, return_inverse=True
        )
        which = which.reshape(-1)
    return first.astype(np.int64), which.astype(np.int64)


#: Points a view's classification settles at a time: while it is settled, a point on a surface holds every
#: facet's normal of the solids round it, so a million of them at once would hold gigabytes.
AT_ONCE = 100_000


class _Settle:
    """Points on surfaces, settled exactly, many at a time.

    Each step's solids are asked about all the points near them at once
    (:meth:`~forge_checks.shapes.Solid.locals`). Points whose first-order
    models are the same (a hole's floor all across the plate's far face) are
    settled once: the directions round a point and the replay depend on
    nothing else. The models are compared as rows of one table, so finding
    the points alike costs no work point by point.
    """

    def __init__(
        self,
        part: Oracle,
        points: Array,
        rows_of_step: dict[int, NDArray[np.int64]],
        known: dict[tuple[object, ...], int],
    ) -> None:
        self.part = part
        self.models: dict[int, tuple[NDArray[np.int64], list[Locals]]] = {}
        for k, rows in rows_of_step.items():
            found = [leaf.locals(points[rows]) for leaf in leaves(part.steps[k].node)]
            position = np.full(len(points), -1, dtype=np.int64)
            position[rows] = np.arange(len(rows))
            self.models[k] = (position, found)
        #: Each set of models already replayed, and its answer: the same for points settled together or apart.
        self.known = known

    def many(
        self,
        rows: NDArray[np.int64],
        group: NDArray[np.int64],
        steps: list[tuple[int, ...]],
    ) -> NDArray[np.int8]:
        """Each point's side of a form: every cell of directions round it, its steps (``steps[group[i]]``, the form's only) replayed for each."""
        found = np.empty(len(rows), dtype=np.int8)
        order = np.argsort(group, kind="stable")
        for g, start, stop in _groups(group[order]):
            kept = steps[g]
            at = order[start:stop]
            r = rows[at]
            columns = []
            for k in kept:
                position, solids = self.models[k]
                p = position[r]
                for local in solids:
                    columns.append(local.where[p].astype(np.float64)[:, None])
                    columns.append(local.normals[p].reshape(len(p), -1))
            if not columns:
                found[at] = self._replay([])
                continue
            table = np.concatenate(columns, axis=1) + 0.0  # -0 as 0
            table = np.where(np.isnan(table), 9.0, table)  # no normal's part is 9
            first, which = _alike(table)
            sides = np.empty(len(first), dtype=np.int8)
            plain = self._plain(kept, r[first], sides)
            for u in np.flatnonzero(~plain).tolist():
                key = (kept, table[first[u]].tobytes())
                if key not in self.known:
                    row = int(r[first[u]])
                    models = []
                    for k in kept:
                        position, solids = self.models[k]
                        models.append(
                            (k, [local[int(position[row])] for local in solids])
                        )
                    self.known[key] = self._replay(models)
                sides[u] = self.known[key]
            found[at] = sides[which]
        return found

    def _plain(
        self, kept: tuple[int, ...], rows: NDArray[np.int64], sides: NDArray[np.int8]
    ) -> NDArray[np.bool_]:
        """Settle at once, into ``sides``, the points whose facets' normals lie along one line or two (on one smooth surface, or on an edge where two meet); which they were.

        Round such a point the planes through it with those normals cut the
        directions into two cells (``±n``) or four, one for each pair of
        signs ``(d·n1, d·n2)``: ``d = ±n1 ± n2`` is in each (``|n1·n2| < 1``),
        as :func:`probes`'s directions are. Each leaf's answer in every cell
        is read off its model for all the points together, and the steps are
        replayed on those answers as :meth:`_replay` replays them one by one.
        A point on three lines or more (a corner) is left to it.
        """
        wheres: list[NDArray[np.int8]] = []
        normals: list[Array] = []
        inverted: list[bool] = []
        grouped: list[NDArray[np.int64] | None] = []
        for k in kept:
            position, solids = self.models[k]
            p = position[rows]
            for local in solids:
                wheres.append(local.where[p])
                normals.append(local.normals[p].reshape(len(p), -1, 3))
                inverted.append(local.inverted)
                grouped.append(None if local.groups is None else local.groups[p])
        if not wheres:
            return np.zeros(len(rows), dtype=bool)
        singular = np.any(np.stack(wheres, axis=1) == SINGULAR, axis=1)
        facets = np.concatenate(
            [
                np.where((w == SURFACE)[:, None, None], n, np.nan)
                for w, n in zip(wheres, normals, strict=True)
            ],
            axis=1,
        )  # (points, facets, 3), NaN where unused
        used = ~np.isnan(facets[:, :, 0])
        lengths = np.where(used, fv.norm(np.nan_to_num(facets), axis=2), 1.0)
        normed = np.nan_to_num(facets) / lengths[:, :, None]
        everyone = np.arange(len(rows))
        # Each point's first normal's line (any when it has none), then its first normal off that line.
        first = normed[everyone, np.argmax(used, axis=1)]
        on_first = np.abs(fv.dot(normed, first[:, None, :])) > 1 - _THROUGH
        off = used & ~on_first
        two = off.any(axis=1)
        second = normed[everyone, np.argmax(off, axis=1)]
        on_second = np.abs(fv.dot(normed, second[:, None, :])) > 1 - _THROUGH
        plain: NDArray[np.bool_] = ~singular & np.all(
            ~used | on_first | (two[:, None] & on_second), axis=1
        )
        if not plain.any():
            return plain
        n1, n2, pair = first[plain], second[plain], two[plain][:, None]
        ways = np.stack(
            [
                np.where(pair, n1 + n2, n1),
                np.where(pair, n1 - n2, -n1),
                np.where(pair, -n1 + n2, n1),
                np.where(pair, -n1 - n2, -n1),
            ],
            axis=1,
        )  # (points, 4, 3): one direction in each cell
        answers: list[NDArray[np.bool_]] = []
        for w, n, flip, groups in zip(wheres, normals, inverted, grouped, strict=True):
            w, n = w[plain], n[plain]
            dots = fv.matmul(ways, np.swapaxes(np.nan_to_num(n), 1, 2))
            unused = np.isnan(n[:, None, :, 0])
            these = Locals(w, n, flip, None if groups is None else groups[plain])
            on = these.held(dots, unused)
            on = ~on if flip else on
            surface = (w == SURFACE)[:, None]
            answers.append(np.where(surface, on, (w == INSIDE)[:, None]))
        leaf = iter(answers)
        held: NDArray[np.bool_] = np.zeros((int(plain.sum()), 4), dtype=bool)
        for k in kept:
            step = self.part.steps[k]
            here = toward_all(step.node, leaf)
            held = held | here if step.adds else held & ~here
        sides[plain] = np.where(
            held.all(axis=1),
            int(Side.IN),
            np.where(held.any(axis=1), int(Side.ON), int(Side.OUT)),
        )
        return plain

    def _replay(self, models: list[tuple[int, list[Local]]]) -> int:
        normals: list[NDArray[np.float64]] = []
        for _, mine in models:
            for local in mine:
                if local.where == SINGULAR:
                    return int(Side.UNKNOWN)
                normals.extend(local.normals)
        directions = probes(normals)
        held: NDArray[np.bool_] = np.zeros(len(directions), dtype=bool)
        for k, mine in models:
            step = self.part.steps[k]
            here = toward(step.node, iter(mine), directions)
            held = held | here if step.adds else held & ~here
        if held.all():
            return int(Side.IN)
        return int(Side.OUT) if not held.any() else int(Side.ON)


def oracle(spec: PartSpec, placed: Placed) -> Oracle:
    """The spec's own shape, from the definitions' placement."""
    items = {item.id: item for item in spec.items}
    steps: list[Step] = []
    unchecked: list[Unchecked] = []
    making = _Making(items, placed, steps)
    for planned in placed.order:
        item = items[planned.item]
        entry = ORACLE[item.kind]
        steps += entry.steps(item, planned, making)
        why = entry.left_unchecked(item)
        if why is not None and placed.copies[item.id]:
            unchecked.append(Unchecked(item.id, why))
    if not steps:
        raise OracleError("the spec makes nothing")
    return _assemble(steps, unchecked, making.rounded, making.crossed)


def _assemble(
    steps: Sequence[Step],
    unchecked: Sequence[Unchecked] = (),
    rounded: Sequence[Rounded] = (),
    crossed: Sequence[tuple[Crossed, tuple[Vec, Vec]]] = (),
) -> Oracle:
    lo = np.array([s.lo for s in steps if s.adds]).min(axis=0)
    hi = np.array([s.hi for s in steps if s.adds]).max(axis=0)
    tree = Tree.build(np.array([s.lo for s in steps]), np.array([s.hi for s in steps]))
    return Oracle(
        tuple(steps), tuple(unchecked), _vec(lo), _vec(hi), tree, tuple(rounded), tuple(crossed)
    )


# ----------------------------------------------------------------------
# Roundings and chamfers (forge_checks.rounds), and the hollows that follow them
# ----------------------------------------------------------------------
class UntoldRuleError(OracleError):
    """Which edges a rounding's rule comes to isn't told, or it comes to one Forge doesn't round yet (an UNABLE)."""


class CannotMakeError(OracleError):
    """The spec's shape can't be made: a rounding none of whose edges are left, or that doesn't fit them (a CAN'T)."""


@dataclass
class _Making:
    """What is made so far, as roundings need it: each body copy's own solid, and a hollowed body's own roundings."""

    items: Mapping[str, Item]
    placed: Placed
    steps: list[Step]
    made: dict[tuple[str, int], Node] = field(default_factory=dict)
    own: dict[tuple[str, int], list[rounds.Made]] = field(default_factory=dict)
    hollowed: set[tuple[str, int]] = field(default_factory=set)
    #: A box-like body's edges a rounding made right up to an end of them: by their two faces and the face they end at
    #: there, ("fillet" or "chamfer", size).
    corners: dict[tuple[str, int], dict[tuple[frozenset[str], str], tuple[str, float]]] = field(
        default_factory=dict
    )
    #: An outline's body's edges along it rounded (bevelled) all of them up to an end of it (+1 its +end, -1 its -end):
    #: the size, and whether it was rounded.
    outlined: dict[tuple[str, int], dict[int, dict[int, tuple[float, bool]]]] = field(default_factory=dict)
    #: Every stretch of an edge rounded exactly, for the checks; and every edge on a curved face, with the zone round it.
    rounded: list[Rounded] = field(default_factory=list)
    crossed: list[tuple[Crossed, tuple[Vec, Vec]]] = field(default_factory=list)

    def corners_at(self, key: tuple[str, int], face: str) -> dict[frozenset[str], tuple[str, float]]:
        """The corners a box-like body's face has now, where roundings of the edges that end at it have made them."""
        return {pair: made for (pair, end), made in self.corners.get(key, {}).items() if end == face}

    def step(
        self, item: Item, copy: Copy, adds: bool, node: Node, envelope: bool = False
    ) -> Step:
        """A step making one copy of ``item``: ``node`` added (else taken away), in both forms of the part; ``envelope``, in the outer form alone (a region's)."""
        return Step(item.id, copy.index, adds, node, OUTER if envelope else BOTH)

    def hollows(self, shell: Item) -> list[Step]:
        """A shell's steps: its hollow in each copy of its body (:func:`_hollows`)."""
        return _hollows(shell, self)

    def rounding(
        self,
        item: Item,
        named: Mapping[int, tuple[tuple[str, str], ...]] | None,
        fillet: bool,
    ) -> list[Step]:
        """A rounding's or a chamfer's steps (:func:`_rounding`)."""
        return _rounding(item, named, self, fillet)

    def thread(self, item: Item) -> list[Step]:
        """A thread's steps (:func:`_thread`)."""
        return _thread(item, self)


def _rounding(
    item: Item,
    named: Mapping[int, tuple[tuple[str, str], ...]] | None,
    making: _Making,
    fillet: bool,
) -> list[Step]:
    """A rounding (``fillet``) or a chamfer, made on the shape made so far: on each copy of what it rounds."""
    edges = item.get("edges")
    if isinstance(edges, EdgeRule):
        return _ruled(item, edges, making, fillet)
    if not isinstance(edges, EdgeSet):
        raise OracleError(f"{item.id}: a rounding names its edges")
    size = _mm(item.get("radius" if fillet else "size"))
    target = making.items[edges.of]
    part = _assemble(making.steps)

    def places(origin: Array, direction: Array, length: float) -> Array:
        return _places(part, origin[None, :], direction[None, :], np.array([length]))[1]

    found: list[Step] = []
    singles: dict[int, list[tuple[rounds.Chain, frozenset[str]]]] = {}
    #: By their place in ``jobs``: where a leaning round side meets its face.
    ovals: dict[int, rounds.OvalEdge] = {}
    #: A joint's jobs, by their place in ``jobs``: the box of the copy that stands there.
    near: dict[int, tuple[Vec, Vec]] = {}
    jobs: list[
        tuple[
            int,
            list[rounds.Chain],
            bool,
            list[Node],
            Node | None,
            tuple[str, int] | None,
        ]
    ] = []
    if edges.which == "joint":
        meets = making.items.get(edges.where_meets or "")
        if meets is None:
            raise OracleError(
                f"{item.id}: a joint is where {target.id} meets another item"
            )
        for index, chains, zones, box in _joint_chains(target, meets, making, size):
            if isinstance(chains, rounds.OvalEdge):
                ovals[len(jobs)], chains = chains, []
            elif box is not None:
                near[len(jobs)] = box
            jobs.append((index, chains, True, zones, None, None))
    elif ORACLE[target.kind].outline_rounded:
        for copy in making.placed.copies[target.id]:
            whole = making.made[(target.id, copy.index)]
            # Moved onto a ball or a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fourth part): found as it
            # stands upright, then moved; carried into what it stands on, its edges along it run on down into that.
            base, motion = upright(copy)
            for chains, fill in _extrusion_chains(target, base, edges.which, _carried(copy, making.placed),
                                                  making.outlined.get((target.id, copy.index), {})):  # fmt: skip
                moved = chains if motion is None else [moved_chain(chain, motion) for chain in chains]
                jobs.append((copy.index, moved, fill, [], whole, None))
    else:
        for copy in making.placed.copies[target.id]:
            if named is not None and copy.index not in named:
                continue
            pairs = None if named is None else named[copy.index]
            if ORACLE[target.kind].taken and copy.lean is not None:
                rim = ORACLE[target.kind].aslant(target, copy, making.placed)
                if rim is None or edges.which != "top":
                    raise OracleError(f"{item.id}: a leaning {target.kind}'s {edges.which} edges aren't rounded")
                ovals[len(jobs)] = rim
                jobs.append((copy.index, [], False, [], None, None))
                continue
            chains, fill, zones, within, single = _edge_chains(
                target, copy, edges.which, pairs, making, size
            )
            singles[copy.index] = single
            key = (target.id, copy.index)
            own = key if named is not None and key not in making.hollowed else None
            jobs.append((copy.index, chains, fill, zones, within, own))
    try:
        results = [
            rounds.make(chains, size, fillet, fill, part.held_all, places, part.around)
            if chains
            else rounds.make_oval(ovals[k], size, fill, part.held_all)
            if k in ovals
            else rounds.Made((), (), fill, size, fillet, False)
            for k, (_, chains, fill, _, _, _) in enumerate(jobs)
        ]
        for k, box in near.items():
            results[k] = _by_the_copy(results[k], box, size)
        # The edge set must name an edge somewhere: on one copy at least, or where it may be.
        if not any(
            r.edged or zones
            for r, (*_, zones, _w, _o) in zip(results, jobs, strict=True)
        ):
            raise rounds.CannotMakeError(
                "none of the edges it names is left on the shape the spec makes"
            )
    except rounds.CannotMakeError as why:
        raise CannotMakeError(f"{item.id}: {why}") from None
    joints = {other.id for other in making.items.values() if isinstance(joint := other.get("edges"), EdgeSet)
              and joint.which == "joint" and target.id in (joint.of, joint.where_meets)}  # fmt: skip
    filled = [step.node for step in making.steps if step.item in joints and step.adds and step.finish and step.form == BOTH]
    for result, (index, _, _, zones, within, own) in zip(results, jobs, strict=True):
        if own is not None:
            making.own.setdefault(own, []).append(result)
        making.rounded += [
            Rounded(item.id, index, edge, a, b, size, fillet, result.fill)
            for _, edge, a, b in result.pieces
        ] + [Rounded(item.id, index, oval, 0.0, oval.span, size, fillet, result.fill) for _, oval in result.ovals]
        # A box-like body's edges rounded right up to an end: the corners its face there now has (whatever is at the
        # other: a box's top edges bevelled first, its upright ones known only up to where those meet).
        for chain, pair in singles.get(index, []):
            edge = chain.edges[0]
            across = "xyz".index(next(iter({*"xyz"} - {face[1] for face in pair})))
            for at_start, sign in ((True, "-"), (False, "+")):
                if any(a <= 1e-9 if at_start else b >= edge.span - 1e-9 for _, e, a, b in result.pieces if e is edge):
                    making.corners.setdefault((target.id, index), {})[(pair, sign + "xyz"[across])] = (item.kind, size)
        of = frozenset(name for name in (edges.of, edges.where_meets) if name)
        found += [replace(step, of=of) for step in _rounding_steps(item.id, index, result, zones, within, filled)]
        if zones and not result.pieces and edges.which in ("joint", "top"):
            _note_crossed(item.id, edges, index, zones, size, fillet, making, part)
    if (edges.which == "vertical" or edges.which[:1] == "(") and ORACLE[target.kind].outline_rounded:
        _outline_corners(item.id, target, size, fillet, [(job[0], job[1]) for job in jobs], results, making)
    return found


def _ruled(item: Item, rule: EdgeRule, making: _Making, fillet: bool) -> list[Step]:
    """A rounding or a chamfer of the edges its rule comes to, asked of the shape made so far itself (edges.md, "Edges by a
    rule"; :mod:`.ruled`), and held to what was confirmed."""
    from .euler import NotToldError
    from .ruled import OtherEdgeError, Shape, agrees, chains, unsaid

    size = _mm(item.get("radius" if fillet else "size"))
    part = _assemble(making.steps)
    shape = Shape.of(making.steps, making.items, making.placed)
    try:
        found = shape.edges_by(rule, 2 * size) if not rule.as_of else shape.along(_then(rule, making).edges_by(rule, 2 * size), 2 * size)
        unsaid(found, rule.found, shape.bounded)
        made = chains(found)
    except NotToldError as why:
        raise UntoldRuleError(f"{item.id}: which edges its rule comes to isn't told: {why}") from None
    except OtherEdgeError as why:
        raise UntoldRuleError(f"{item.id}: its rule comes to {why}, which Forge doesn't round yet") from None
    if not made:
        raise CannotMakeError(f"{item.id}: no edge of the shape the spec makes meets its rule")
    if rule.found is not None:
        why_not = agrees(found, rule.found, shape.bounded)
        if why_not is not None:
            raise OracleError(f"{item.id}: what was confirmed isn't what its rule comes to: {why_not}")

    def places(origin: Array, direction: Array, length: float) -> Array:
        return _places(part, origin[None, :], direction[None, :], np.array([length]))[1]

    steps: list[Step] = []
    of = frozenset(name for one in shape.solids for name, _ in one.whose)
    try:
        results = [rounds.make(group, size, fillet, fill, part.held_all, places, part.around) for group, fill in made]
    except rounds.CannotMakeError as why:
        raise CannotMakeError(f"{item.id}: {why}") from None
    # What is taken away and what is filled, at one corner.
    blends = rounds.blended(results[0].stops, results[1].stops, size, rounds.FILLED) if len(results) == 2 else []
    for result in results:
        making.rounded += [Rounded(item.id, 0, edge, a, b, size, fillet, result.fill) for _, edge, a, b in result.pieces]
        steps += [replace(step, of=of) for step in _rounding_steps(item.id, 0, result, blends, None)]
    return steps


def _then(rule: EdgeRule, making: _Making) -> ShapeAsked:
    """The part as it stood once the item a rule takes it as of was made (schema 1.19), as a rule is asked of it."""
    from .place import stood
    from .ruled import Shape

    order = stood(making.placed.order, rule.as_of)
    made = {step.item for step in order}
    if missing := [name for name in rule.names() if name not in made]:
        raise OracleError(f"{missing[0]} isn't made yet once {rule.as_of} is")
    hollows = {key: hollow for key, hollow in making.placed.hollows.items() if hollow.shell in made}
    return Shape.of([step for step in making.steps if step.item in made], {name: item for name, item in making.items.items() if name in made},
                    replace(making.placed, order=order, hollows=hollows))


def _note_crossed(item: str, edges: EdgeSet, index: int, zones: Sequence[Node], size: float, fillet: bool,
                  making: _Making, part: Oracle) -> None:  # fmt: skip
    """The edge a rounding known only by a zone runs along, for the check that measures it (:mod:`.crossing`): where what
    stands on a curved face meets it (a joint), or a cut's mouth in one."""
    joint = edges.which == "joint"
    for name in (edges.of, edges.where_meets) if joint else (edges.of,):
        own = making.items.get(name or "")
        on = own.get("on") if own is not None else None
        if own is None or not isinstance(on, On) or (joint and on.item not in (edges.of, edges.where_meets)):
            continue
        copy = next((c for c in making.placed.copies[own.id] if c.index == index), None)
        face = making.placed.face(copy.host) if copy is not None and copy.host is not None else None
        nodes = [step.node for step in making.steps if step.item == own.id and step.copy == index]
        if copy is None or not isinstance(face, (RoundSide, RoundBall, RoundCone)) or not nodes:
            continue
        node = nodes[0] if len(nodes) == 1 else Union(tuple(nodes))
        making.crossed += [(Crossed(item, index, material(face), node, size, fillet, joint, part,
                                    (copy.point, copy.direction)), csg_box(zone))
                           for zone in zones]  # fmt: skip


def _outline_corners(item: str, target: Item, size: float, fillet: bool, jobs: Sequence[tuple[int, list[rounds.Chain]]],
                     results: Sequence[rounds.Made], making: _Making) -> None:  # fmt: skip
    """The corners an outline's body's ends have now, edges along it rounded: at an end every one of them is rounded up
    to, a rounding of the end's edges after it runs round them (edges.md). Each by the side of the outline that ends
    there."""
    edges = making.items[item].get("edges")
    assert isinstance(edges, EdgeSet)
    sides = sides_in_turn(section_of(target))
    here = _corners_listed(target, edges.which, sides) if edges.which[:1] == "(" else frozenset(range(len(sides)))
    left: dict[int, set[int]] = {}
    for (index, chains), result in zip(jobs, results, strict=True):
        ends = left.setdefault(index, {1, -1})
        for chain in chains:
            for edge in chain.edges:
                mine = [(a, b) for _, e, a, b in result.pieces if e is edge]
                if not any(b >= edge.span - 1e-9 for _, b in mine):
                    ends.discard(1)
                if not any(a <= 1e-9 for a, _ in mine):
                    ends.discard(-1)
        # Its corners that turn inward, filled: its own material from here on, which a rounding of its ends takes too.
        filled = [node for node, *_ in result.pieces] + [corner.node() for corner in result.corners] if result.fill else []
        if filled:
            key = (target.id, index)
            making.made[key] = Union((making.made[key], *filled))
    for index, ends in left.items():
        for end in ends:
            making.outlined.setdefault((target.id, index), {}).setdefault(end, {}).update(dict.fromkeys(here, (size, fillet)))


def _rounding_steps(
    item: str, copy: int, result: rounds.Made, more: Sequence[Node], within: Node | None, beside: Sequence[Node] = ()
) -> list[Step]:
    """A rounding's steps: its exact solids outside its zones, in both forms; its zones in one form.

    Taking away, the inner form loses all of what it rounds in a zone (all
    the part must hold there is the rest) and the outer form keeps it all;
    filling, the outer form gains the whole zone. What it rounds is ``within``
    the body whose edge it is, and, where it stops at the body's joint
    rounded before it, what that joint's rounding filled ``beside`` the
    body: which of the two runs round the other there isn't told either (a
    fuzz's post, its joint rounded 0.55 mm and then its upright edges
    bevelled 1.08: V2-stage4b-0c.md 3.5, revision 28, step 4's
    eighty-second part).
    """
    zones = [*result.zones, *more]
    apart = tuple(zones)
    pieces = [*(node for node, *_ in result.pieces), *(corner.node() for corner in result.corners),
              *(node for node, _ in result.ovals)]  # fmt: skip
    found: list[Step] = []
    if pieces:
        node: Node = pieces[0] if len(pieces) == 1 else Union(tuple(pieces))
        if within is not None and not result.fill:
            node = Inter((node, within))
        drawn = node
        if zones:
            node = Minus(node, zones[0] if len(zones) == 1 else Union(tuple(zones)))
        found.append(Step(item, copy, result.fill, node, BOTH, True, zones=apart, drawn=drawn))
    if zones:
        zone: Node = zones[0] if len(zones) == 1 else Union(tuple(zones))
        if result.fill:
            found.append(Step(item, copy, True, zone, OUTER, True, zones=apart))
        else:
            taken = Inter((zone, Union((within, *beside)) if beside else within)) if within is not None else zone
            found.append(Step(item, copy, False, taken, INNER, True, zones=apart))
    return found


def _hollows(shell: Item, making: _Making) -> list[Step]:
    """A shell's hollow in each copy of its body, following the body's own roundings (shell.md).

    The hollow is every point of the body at least its wall's thickness from
    each closed face: the body less every wall's reach. A face's reach is
    the band its wall's thickness in from it; where one of the body's own
    roundings meets the face, the face ends there, so its band stops at the
    line square to it there, with the reach round that line; and a
    rounding's own face reaches the shell's thickness in from it
    (:func:`~forge_checks.rounds.face_end`,
    :func:`~forge_checks.rounds.rounding_reach`). Where a rounding is only
    bounded (its zones, grown by the walls' thickness), so is the hollow:
    there the inner form loses all of the body, and the outer form keeps it.
    """
    body = making.items[str(shell.get("of"))]
    thickness = _mm(shell.get("thickness"))
    found: list[Step] = []
    for copy in making.placed.copies[body.id]:
        key = (body.id, copy.index)
        hollow = making.placed.hollows[key]
        # A turned body (step 5.1): hollowed as it stands upright, its hollow then turned with it.
        upright_copy, motion = upright(copy)
        back = None if motion is None else motion.inverse()
        bands = ORACLE[body.kind].wall_bands(body, upright_copy, making.placed)
        off: dict[str, list[Node]] = {face: [] for face in bands}
        reaches: list[Node] = []
        zones: list[Node] = []
        assert copy.lo is not None and copy.hi is not None
        extent = 4 * float(max(np.array(copy.hi) - np.array(copy.lo))) + 10
        deepest = max(hollow.walls.values())
        for result in making.own.get(key, []):
            zones += [_grown(zone if back is None else moved_node(zone, back), deepest) for zone in result.zones]
            for _, moved_edge, a, b in result.pieces:
                edge = moved_edge if back is None else moved_chain(rounds.Chain((moved_edge,)), back).edges[0]
                faces = (_walled(body, upright_copy, edge, 1, bands), _walled(body, upright_copy, edge, 2, bands))
                for side, face in ((1, faces[0]), (2, faces[1])):
                    if face is None:
                        # A corner rounded before, whose wall is the shell's: what is within it past where it ends is
                        # within as much of this rounding's face, which runs in from there.
                        continue
                    if face not in bands:
                        raise OracleError(
                            f"{shell.id}: a rounding of {body.id} meets its face {face}, which has no wall"
                        )
                    off[face].append(
                        rounds.face_end(
                            edge, a, b, result.size, result.fillet, side, extent
                        )
                    )
                first, second = (thickness if face is None else hollow.walls[face] for face in faces)
                # Up to where a corner's ball rests, whose own reach goes on from there: all of the edge, where the balls
                # at both its ends rest at one place (its rounding half as big as it is long).
                start, end = _between_feet(moved_edge, a, b, result.corners)
                near = rounds.rounding_reach(edge, start, end, result.size, result.fillet, thickness, (first, second)) if (
                    end - start > 1e-9) else None  # fmt: skip
                if near is not None:
                    reaches.append(near)
            for corner in result.corners:
                here = corner if back is None else moved_corner(corner, back)
                one, two, three = (hollow.walls[_facing(n)] for n in here.normals)
                reaches.append(here.reach(thickness, (one, two, three)))
        walls: list[Node] = [
            Minus(band, _union(off[face])) if off[face] else band
            for face, band in bands.items()
        ]
        reach = _union([*walls, *reaches])
        whole = making.made[key] if back is None else moved_node(making.made[key], back)

        cut: Node = Minus(whole, reach)
        if zones:
            zone = _union(zones)
            found.append(Step(shell.id, copy.index, False, _placed_by(Minus(cut, zone), motion), hollow=True))
            found.append(
                Step(shell.id, copy.index, False, _placed_by(Inter((whole, zone)), motion), INNER, True)
            )
        else:
            found.append(Step(shell.id, copy.index, False, _placed_by(cut, motion), hollow=True))
        making.made[key] = _placed_by(Inter((whole, reach)), motion)
        making.hollowed.add(key)
    return found


def _between_feet(edge: rounds.Edge, a: float, b: float, corners: Sequence[rounds.RoundCorner]) -> tuple[float, float]:
    """A stretch of a rounded edge without what is by its corners' balls: up to where they rest."""
    for corner in corners:
        for way, foot in zip(corner.ways, corner.feet, strict=True):
            for at_start in (True, False):
                point, _, _ = edge.at(0.0 if at_start else edge.span)
                on = float(fv.norm(point - np.asarray(corner.point))) <= 1e-9
                if on and isinstance(edge, rounds.StraightEdge) and float(
                        fv.matmul(np.asarray(edge.along), np.asarray(way))) * (1 if at_start else -1) > 1 - 1e-9:  # fmt: skip
                    a, b = (max(a, foot), b) if at_start else (a, min(b, edge.span - foot))
    return a, b


def _facing(normal: Vec) -> str:
    """The face of a box a normal is nearest."""
    k = int(np.argmax(np.abs(np.asarray(normal))))
    return ("+" if normal[k] > 0 else "-") + "xyz"[k]


def _walled(body: Item, copy: Copy, edge: rounds.Edge, side: int, bands: Mapping[str, Node]) -> str | None:
    """Which walled face of the body is on ``side`` of one of its own edges; None for the round of a corner an earlier
    rounding made, which the edges of a box's end run round (a block's upright edges rounded, then its bottom ones)."""
    face = _face_of(body, copy, edge, side)
    if face in bands or not isinstance(edge, rounds.RoundEdge) or "side" in bands:
        return face
    if face == "side":
        return None
    boundary = edge.b1 if side == 1 else edge.b2
    assert isinstance(boundary, rounds.Line2)
    way = boundary.normal[1] * np.asarray(edge.axis, dtype=np.float64)
    k = int(np.argmax(np.abs(way)))
    return ("+" if way[k] > 0 else "-") + "xyz"[k]


def _placed_by(node: Node, motion: Motion | None) -> Node:
    """A node made as its body stands upright, moved onto the part (none: as it is)."""
    return node if motion is None else moved_node(node, motion)


def _union(nodes: Sequence[Node]) -> Node:
    return nodes[0] if len(nodes) == 1 else Union(tuple(nodes))


def _grown(zone: Node, by: float) -> Node:
    """A zone grown by ``by``: a ball's radius, or anything else's box."""
    if isinstance(zone, Ball):
        return Ball(zone.centre, zone.r + by)
    lo, hi = box(zone)
    return Prism.box(tuple(x - by for x in lo), tuple(x + by for x in hi))


def _face_of(body: Item, copy: Copy, edge: rounds.Edge, side: int) -> str:
    """Which face of the body is the one on ``side`` of one of its own edges."""
    boundary = edge.b1 if side == 1 else edge.b2
    if isinstance(boundary, rounds.Circle2):
        return "surface"
    n = boundary.normal
    if isinstance(edge, rounds.StraightEdge):
        world = n[0] * np.asarray(edge.u) + n[1] * np.asarray(edge.v)
        k = int(np.argmax(np.abs(world)))
        return ("+" if world[k] > 0 else "-") + "xyz"[k]
    if abs(n[0]) > abs(n[1]):
        return "side"
    up = float(
        fv.matmul(np.asarray(edge.axis), np.asarray(copy.direction, dtype=float))
    )
    return "+end" if n[1] * up > 0 else "-end"


def _edge_chains(
    target: Item,
    copy: Copy,
    which: str,
    pairs: tuple[tuple[str, str], ...] | None,
    making: _Making,
    size: float,
) -> tuple[
    list[rounds.Chain],
    bool,
    list[Node],
    Node | None,
    list[tuple[rounds.Chain, frozenset[str]]],
]:
    """The edges a rounding names on one copy of an item.

    Chains of them; whether it fills them; zones; what it rounds; and a
    box-like body's single edges, each with its two faces.
    """
    kind = target.kind
    entry = ORACLE[kind]
    if entry.taken:
        return (*entry.cut_chains(target, copy, which, making.placed, size), [])
    key = (target.id, copy.index)
    whole = making.made[key]
    # A turned one's, or one's on a turned item's face: found as it stands upright and unturned, then moved (edges.md,
    # "A turned item's edges").
    base, motion = upright(copy)
    up = direction_of(base.direction)
    assert up is not None
    if pairs is None:
        pairs = body_edges(kind, which, up)
        if which[:1] in ("+", "-") and len(pairs) <= which.count(","):  # edges named one by one (schema 1.17)
            raise OracleError(f"{target.id} has none of the edges {which} there: only {pairs}")
    hollow = making.placed.hollows.get(key) if key in making.hollowed else None
    if motion is None:
        chains, single = entry.rim_chains(target, copy, which, pairs, making, whole, hollow)
        return chains, False, [], whole, single
    found, single = entry.rim_chains(target, base, which, pairs, making, moved_node(whole, motion.inverse()), hollow)
    # (A single edge of those that run on round a corner is a chain of its own: its own part of theirs.)
    moved = {id(chain): moved_chain(chain, motion) for chain in (*found, *(chain for chain, _ in single))}
    if copy.lean is not None:  # its long edges run down to the face it leans on, aslant
        moved = {k: replace(chain, foot=(copy.point, copy.direction)) for k, chain in moved.items()}
    return [moved[id(c)] for c in found], False, [], whole, [(moved[id(c)], faces) for c, faces in single]


def _carried(copy: Copy, placed: Placed) -> float:
    """How far behind its point a copy standing round a side, on a ball or on a cone is carried into what it stands on
    (its prism's: items.oracle._shapes._standing_prism); none on a flat face."""
    if copy.host is None:
        return 0.0
    face = placed.faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
    if isinstance(face, RoundCone):
        return copy.foot
    if isinstance(face, RoundBall) or (isinstance(face, RoundSide) and face.outward):
        return face.radius
    return 0.0


def _extrusion_chains(
    target: Item, copy: Copy, which: str, carried: float = 0.0,
    corners: Mapping[int, Mapping[int, tuple[float, bool]]] | None = None,
) -> list[tuple[list[rounds.Chain], bool]]:
    """An extrusion's edges an edge set names (extrusion.md), as chains made together: the edges round each end and those along its axis at the outline's corners that turn outward; and, filled, those at the corners that turn inward.

    Round an end, an edge for each side of the outline in turn, each arc a
    circle's piece about its own axis; along the axis, a straight edge at
    each corner where two sides meet at an angle. Where both are rounded
    ("all"), the corners turning inward meet the ends' roundings in zones.
    An end whose corners an earlier rounding (a bevel) of the edges along it
    has rounded (``corners``, by the end, each side's: its size, and whether
    it is a round): the edges round it as that left them, round each corner
    too (edges.md). Edges listed by their outline's corners (schema 1.17):
    those alone.
    """
    only = None
    if which[:1] == "(":
        only = _corners_listed(target, which, sides_in_turn(section_of(target)))
        which = "vertical"
    assert copy.axes is not None
    outline = section_of(target)
    sides = sides_in_turn(outline)
    length = _mm(target.get("length"))
    first, second = _axis(copy.axes[0]), _axis(copy.axes[1])
    up = np.asarray(copy.direction, dtype=float)
    frame = _frame(copy.point, first, second)
    sign = float(
        fv.matmul(np.asarray(frame.w), up)
    )  # +1 or -1: the frame's third axis is the way it runs, or back
    outward: list[rounds.Chain] = []
    inward: list[rounds.Chain] = []
    corners = corners or {}
    if which in ("top", "all"):
        outward.append(_profile_chain(frame, _cornered(outline, sides, corners.get(1)), sign * length, sign))
    if which in ("bottom", "all") and not carried:  # carried, it has no -end
        outward.append(_profile_chain(frame, _cornered(outline, sides, corners.get(-1)), 0.0, -sign))
    if which in ("vertical", "all"):
        su, sv = (first, second) if sign > 0 else (second, first)
        axes = (
            np.array([float(fv.matmul(su, first)), float(fv.matmul(su, second))]),
            np.array([float(fv.matmul(sv, first)), float(fv.matmul(sv, second))]),
        )
        for k, side in enumerate(sides):
            after = sides[(k + 1) % len(sides)]
            t_in, t_out = _side_tangent(side, True), _side_tangent(after, False)
            turn = t_in[0] * t_out[1] - t_in[1] * t_out[0]
            if t_in[0] * t_out[0] + t_in[1] * t_out[1] > 1.0 - 1e-9 or (only is not None and k not in only):
                continue  # they run on smoothly: no edge there; or one not listed
            convex = turn > 0  # it turns left, round the material
            corner = side.b
            b1 = _outline_boundary(
                outline, _side_piece(side), corner, corner, material=convex, axes=axes
            )
            b2 = _outline_boundary(
                outline, _side_piece(after), corner, corner, material=convex, axes=axes
            )
            origin = np.asarray(copy.point) + corner[0] * first + corner[1] * second - carried * up
            edge = rounds.StraightEdge(
                _vec(origin), _vec(up), length + carried, _vec(su), _vec(sv), b1, b2
            )
            clean = convex or which != "all"
            (outward if convex else inward).append(
                rounds.Chain((edge,), clean=(clean, clean))
            )
    return [
        (chains, fill) for chains, fill in ((outward, False), (inward, True)) if chains
    ]


def _corners_listed(target: Item, which: str, sides: Sequence[OutlineSide]) -> frozenset[int]:
    """The corners of an outline a list of its edges names, each a point of it (schema 1.17: "(0.0,10.0),(40.0,10.0)"),
    by the side that ends there."""
    found = set()
    for text in which[1:-1].split("),("):
        x, y = (float(c) for c in text.split(","))
        k = next((k for k, side in enumerate(sides) if fs.dist(side.b, (x, y)) <= 1e-6), None)
        if k is None:
            raise OracleError(f"{target.id}'s outline has no corner at ({x:g}, {y:g})")
        t_in, t_out = _side_tangent(sides[k], True), _side_tangent(sides[(k + 1) % len(sides)], False)
        if t_in[0] * t_out[0] + t_in[1] * t_out[1] > 1.0 - 1e-9:
            raise OracleError(f"{target.id}'s outline runs on smoothly at ({x:g}, {y:g}): it has no edge there")
        found.add(k)
    return frozenset(found)


def _cornered(outline: Outline, sides: list[OutlineSide], by: Mapping[int, tuple[float, bool]] | None) -> list[OutlineSide]:
    """An outline's sides in turn, each corner where two meet at an angle rounded (bevelled) as ``by`` says, by the side
    that ends there: each side from where one corner's round meets it to where the next's does, and the round (the
    bevel) between."""
    if not by:
        return sides
    between: list[tuple[tuple[float, float], tuple[float, float], OutlineArc | None] | None] = []
    for k, side in enumerate(sides):
        after = sides[(k + 1) % len(sides)]
        t_in, t_out = _side_tangent(side, True), _side_tangent(after, False)
        if t_in[0] * t_out[0] + t_in[1] * t_out[1] > 1.0 - 1e-9 or k not in by:
            between.append(None)  # they run on smoothly: no corner; or one left sharp
            continue
        size, fillet = by[k]
        convex = t_in[0] * t_out[1] - t_in[1] * t_out[0] > 0  # it turns left, round the material
        b1, b2 = (_outline_boundary(outline, _side_piece(s), side.b, (0.0, 0.0), material=convex) for s in (side, after))
        p, q, centre = rounds.corner(side.b, b1, b2, size, fillet)
        arc = None
        if centre is not None:  # anticlockwise from where it leaves the one to where it meets the other, or back
            first, last = (p, q) if convex else (q, p)
            start = fs.atan2(first[1] - centre[1], first[0] - centre[0])
            turn = (fs.atan2(last[1] - centre[1], last[0] - centre[0]) - start) % (2 * math.pi)
            arc = OutlineArc(centre, size, start, turn)
        between.append((p, q, arc))
    found: list[OutlineSide] = []
    for k, side in enumerate(sides):
        before, here = between[k - 1], between[k]
        a = before[1] if before is not None else side.a
        b = here[0] if here is not None else side.b
        whole = side.arc
        if whole is not None and (before is not None or here is not None):
            forward = fs.dist(side.a, whole.at(whole.start)) <= fs.dist(side.a, whole.at(whole.start + whole.sweep))
            first, last = (a, b) if forward else (b, a)
            start = fs.atan2(first[1] - whole.centre[1], first[0] - whole.centre[0])
            turn = (fs.atan2(last[1] - whole.centre[1], last[0] - whole.centre[0]) - start) % (2 * math.pi)
            whole = OutlineArc(whole.centre, whole.radius, start, turn)
        if whole is not None or fs.dist(a, b) > 1e-9:  # not one its two corners' rounds take all of
            found.append(OutlineSide(a, b, whole))
        if here is not None:
            found.append(OutlineSide(*here))
    return found


def _side_piece(side: OutlineSide) -> OutlineSegment | OutlineArc:
    return side.arc if side.arc is not None else OutlineSegment(side.a, side.b)


def _side_tangent(side: OutlineSide, at_end: bool) -> tuple[float, float]:
    """The way a side of an outline runs (from ``a`` to ``b``), at its end or its start."""
    if side.arc is None:
        return _unit2(side.b[0] - side.a[0], side.b[1] - side.a[1])
    point = side.b if at_end else side.a
    out = _unit2(point[0] - side.arc.centre[0], point[1] - side.arc.centre[1])
    forward = fs.dist(side.a, side.arc.at(side.arc.start)) <= fs.dist(
        side.a, side.arc.at(side.arc.start + side.arc.sweep)
    )
    return (-out[1], out[0]) if forward else (out[1], -out[0])


def _profile_chain(
    frame: Frame, sides: Sequence[OutlineSide], z: float, face_sign: float
) -> rounds.Chain:
    """The edge all round an extrusion's end: its outline's sides in turn (anticlockwise) at height ``z`` along the frame's third axis, the end facing ``face_sign`` times it, the material inside the outline and behind the end.

    A straight side's edge is a straight edge; an arc's, a piece of a circle
    about the arc's own axis, turning the way the outline runs (an arc the
    outline runs clockwise round turns about the axis the other way, its
    material outside its circle).
    """
    u, v, w = (np.asarray(x, dtype=float) for x in (frame.u, frame.v, frame.w))
    n_face = face_sign * w
    edges: list[rounds.Edge] = []
    for side in sides:
        (x0, y0), (x1, y1) = side.a, side.b
        if side.arc is None:
            length = fs.hypot(x1 - x0, y1 - y0)
            along = ((x1 - x0) * u + (y1 - y0) * v) / length
            out = ((y1 - y0) * u - (x1 - x0) * v) / length
            sv = np.asarray(np.cross(along, n_face), dtype=np.float64)
            origin = frame.world(np.array([x0]), np.array([y0]), np.array([z]))[0]
            edges.append(rounds.StraightEdge(_vec(origin), _vec(along), length, _vec(n_face), _vec(sv),
                                             rounds.Line2((1.0, 0.0)), rounds.Line2((float(fv.matmul(out, n_face)), float(fv.matmul(out, sv))))))  # fmt: skip
            continue
        arc = side.arc
        centre = frame.world(
            np.array([arc.centre[0]]), np.array([arc.centre[1]]), np.array([z])
        )[0]
        forward = fs.dist(side.a, arc.at(arc.start)) <= fs.dist(
            side.a, arc.at(arc.start + arc.sweep)
        )
        if forward:  # anticlockwise: its material inside its circle
            edges.append(rounds.RoundEdge(_vec(centre), frame.w, frame.u, frame.v, arc.radius, 0.0,
                                          rounds.Line2((0.0, face_sign)), rounds.Line2((1.0, 0.0)), arc.start, arc.sweep))  # fmt: skip
        else:  # clockwise: about the axis the other way (v and the axis turned back), its material outside
            begin = arc.start + arc.sweep
            edges.append(rounds.RoundEdge(_vec(centre), _vec(-w), frame.u, _vec(-v), arc.radius, 0.0,
                                          rounds.Line2((0.0, -face_sign)), rounds.Line2((-1.0, 0.0)), -begin, arc.sweep))  # fmt: skip
    n = len(sides)
    smooth = tuple(
        float(
            fv.dot(
                _side_tangent(sides[i], True), _side_tangent(sides[(i + 1) % n], False)
            )
        )
        > 1.0 - 1e-9
        for i in range(n)
    )
    return rounds.Chain(tuple(edges), closed=True, smooth=smooth)


# --- Joints ----------------------------------------------------------------
def _joint_chains(
    target: Item, meets: Item, making: _Making, size: float
) -> Iterator[tuple[int, list[rounds.Chain] | rounds.OvalEdge, list[Node], tuple[Vec, Vec] | None]]:
    """Where one item stands on another: round each standing copy's foot, and under where it hangs over the face's edge; with the copy's box, beyond which none of it is (:func:`_by_the_copy`). One that leans on its face, all of its foot on it (the solver asks no other), round that alone, its sides aslant to the face; a round one's, an ellipse."""
    placed = making.placed
    standing = None
    for s, h in ((target, meets), (meets, target)):
        if any(
            c.host is not None and c.host[0] == h.id
            for c in placed.copies.get(s.id, ())
        ):
            standing, host = s, h
            break
    if standing is None:
        raise OracleError(
            f"{target.id} and {meets.id} don't meet: a joint is where one stands on the other"
        )
    for copy in placed.copies[standing.id]:
        if copy.host is None or copy.host[0] != host.id:
            continue
        face = placed.face(copy.host)
        if isinstance(face, (RoundSide, RoundBall, RoundCone)):
            yield copy.index, [], [_joint_band(standing, copy, face, size)], None
            continue
        box = None if copy.lo is None or copy.hi is None else (copy.lo, copy.hi)
        if copy.lean is not None:
            oval = ORACLE[standing.kind].aslant(standing, copy, placed)
            if oval is not None:
                yield copy.index, oval, [], None
            else:
                yield copy.index, [_leaning_foot(copy, making.made[(standing.id, copy.index)])], [], box
            continue
        base, motion = upright(copy)
        away = direction_of(base.direction)
        corners = {} if away is None else making.corners_at((standing.id, copy.index), opposite(away))
        if motion is None:
            foot = ORACLE[standing.kind].footprint_chain(standing, copy, corners)
            edge = _face_chains(face, copy)
        else:  # turned, or on a turned item's face: found as it stands upright and unturned, then moved (edges.md)
            lo, hi = csg_box(moved_node(making.made[(standing.id, copy.index)], motion.inverse()))
            foot = moved_chain(ORACLE[standing.kind].footprint_chain(standing, replace(base, lo=lo, hi=hi), corners),
                               motion)  # fmt: skip
            # The face's edge too: as it stands upright, its axes the part's (a fuzz's rib on the side of a tab turned
            # a quarter turn, its joint rounded: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).
            edge = [moved_chain(chain, motion) for chain in _face_chains(face, base)]
        yield copy.index, [foot, *edge], [], box


def _leaning_foot(copy: Copy, made: Node) -> rounds.Chain:
    """The corner round a leaning box's foot, in the air above the face it leans on and outside it: each of its four
    sides leaned, met with the face's plane; round it anticlockwise from above."""
    base, motion = upright(copy)
    assert motion is not None and base.axes is not None
    lo, hi = csg_box(moved_node(made, motion.inverse()))
    n, point = np.asarray(copy.direction, dtype=np.float64), np.asarray(copy.point, dtype=np.float64)
    (i, j) = ("xyz".index(axis) for axis in base.axes)
    sides = []  # each side's way out and how far out it is, leaned
    for k, sign in ((i, 1.0), (j, 1.0), (i, -1.0), (j, -1.0)):
        way = np.zeros(3)
        way[k] = sign
        out = np.asarray(motion.vector(_vec(way)))
        middle = (np.asarray(lo) + np.asarray(hi)) / 2
        middle[k] = hi[k] if sign > 0 else lo[k]
        sides.append((out, float(fv.dot(out, np.asarray(motion.point(_vec(middle)))))))
    # Anticlockwise from above: the first two ways' turn is the face's normal's, or the other way round.
    if float(fv.dot(np.cross(sides[0][0], sides[1][0]), n)) < 0.0:
        sides = [sides[0], sides[3], sides[2], sides[1]]
    level = float(fv.dot(n, point))

    def met(one: tuple[Array, float], other: tuple[Array, float]) -> Array:
        """Where two sides and the face's plane meet."""
        return np.asarray(fv.solve(np.array([one[0], other[0], n]), np.array([one[1], other[1], level])))

    edges: list[rounds.Edge] = []
    for m, side in enumerate(sides):
        a, b = met(sides[m - 1], side), met(side, sides[(m + 1) % 4])
        length = float(fv.norm(b - a))
        along = (b - a) / length
        across = np.cross(along, n)
        edges.append(rounds.StraightEdge(_vec(a), _vec(along), length, _vec(n), _vec(across), rounds.Line2((-1.0, 0.0)),
                                         rounds.Line2((-float(fv.dot(side[0], n)), -float(fv.dot(side[0], across))))))  # fmt: skip
    assert copy.lean is not None
    return rounds.Chain(tuple(edges), closed=True, slope=1.0 / float(fv.dot(n, np.asarray(copy.lean))))


def _by_the_copy(result: rounds.Made, box: tuple[Vec, Vec], size: float) -> rounds.Made:
    """A joint's rounding only by the copy that stands there: the face's edge is a corner under whatever hangs over it, and only this copy's overhang is its (generated part 874: a boss's joint bevelled where a block hung over the face's far edge).

    A stretch is kept where its ends or its middle lie within the copy's box,
    grown by twice the rounding's size.
    """
    reach = 2 * size + 1e-6
    lo, hi = np.asarray(box[0]) - reach, np.asarray(box[1]) + reach

    def by(piece: tuple[Node, rounds.Edge, float, float]) -> bool:
        _, edge, a, b = piece
        points = [edge.at(s)[0] for s in (a, (a + b) / 2, b)]
        return any(bool(np.all((p >= lo) & (p <= hi))) for p in points)

    return replace(result, pieces=tuple(p for p in result.pieces if by(p)))


def _face_chains(face: FlatFace, copy: Copy) -> list[rounds.Chain]:
    """Round the edge of the face an item stands on: under where it hangs over, the corner below its underside."""
    g = np.asarray(copy.direction, dtype=float)
    a1, a2 = _axis(face.axes[0]), _axis(face.axes[1])
    outline = face.outline
    middle = np.asarray(face.centre, dtype=float)
    middle = (
        middle
        + (outline.centre[0] - float(fv.matmul(middle, a1))) * a1
        + (outline.centre[1] - float(fv.matmul(middle, a2))) * a2
    )
    at = _frame(middle, a1, a2)
    sign = float(fv.matmul(np.asarray(at.w), g))
    # The air is below the face (behind it) and outside the face's edge; inside a ring's hole, inside it.
    if outline.shape == "rect":
        shape: Shape2D = RoundRect(outline.half[0], outline.half[1], outline.corners)
        return [_outline_chain(at, shape.pieces(), 0.0, sign, False, False)]
    found = [_outline_chain(at, Disc(outline.radius).pieces(), 0.0, sign, False, False)]
    if outline.shape == "ring":
        found.append(
            _outline_chain(at, Disc(outline.inner).pieces(), 0.0, sign, True, False)
        )
    return found


def _joint_band(item: Item, copy: Copy, face: RoundSide | RoundBall | RoundCone, size: float) -> Node:
    """Where an item stands round a side, on a ball's surface or on a cone's side: its foot follows no circle; the zone
    where the rounding must be."""
    reach = 4 * size
    assert copy.lo is not None and copy.hi is not None
    lo = np.asarray(copy.lo) - reach
    hi = np.asarray(copy.hi) + reach
    return Inter((Prism.box(_vec(lo), _vec(hi)), round_band(face, reach)))


# ----------------------------------------------------------------------
# Threads
# ----------------------------------------------------------------------
#: ISO 261's coarse pitches (mm), the judge's own copy: a plain metric size's pitch (thread.md).
COARSE_PITCH: Mapping[str, float] = {
    "M2": 0.4, "M2.5": 0.45, "M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25,
    "M10": 1.5, "M12": 1.75, "M16": 2.0, "M20": 2.5, "M24": 3.0,
}  # fmt: skip


def thread_pitch(designation: str) -> float:
    """A metric thread's pitch: the one it names (M8x1), or its size's coarse pitch (M8: 1.25 mm).

    >>> thread_pitch("M8"), thread_pitch("M8x1"), thread_pitch("M2.5")
    (1.25, 1.0, 0.45)
    """
    size, _, named = designation.strip().partition("x")
    if named:
        return float(named)
    if size not in COARSE_PITCH:
        raise CannotMakeError(
            f"no coarse pitch is known for an {size}: name its pitch ({size}x...)"
        )
    return COARSE_PITCH[size]


def _thread(item: Item, making: _Making) -> list[Step]:
    """A thread on each copy of what it threads: its zone, between its minor and major cylinders over its length (thread.md).

    The thread's major diameter is the rod's, and its depth the basic
    profile's, 5/8 of the sharp triangle's height. Where its helix starts
    round the axis is not the spec's to say, so the oracle bounds it: the
    part holds the core within the minor diameter there, and at most the rod
    (a step taking the rod's material between them away from the inner form
    alone).
    """
    designation = item.get("designation")
    if not isinstance(designation, Text):
        raise OracleError(f"{item.id}: a thread is named by its designation")
    target = making.items[str(item.get("of"))]
    if not ORACLE[target.kind].threadable:
        raise OracleError(f"{item.id}: a thread goes on a cylinder or a boss")
    pitch = thread_pitch(designation.text)
    radius = _mm(target.get("diameter")) / 2
    depth = 5 / 8 * math.sqrt(3) / 2 * pitch
    if depth >= radius:
        raise CannotMakeError(
            f"{item.id}: an {designation.text} thread is deeper than {target.id}'s radius"
        )
    whole = _mm(target.get(ORACLE[target.kind].rod_length))
    length = _mm(item.get("length")) if item.get("length") is not None else whole
    if length > whole + 1e-9:
        raise CannotMakeError(f"{item.id}: the thread is longer than {target.id}")
    found = []
    for copy in making.placed.copies[target.id]:
        # Along its axis: a leaning rod's lean (step 5.4), whose thread the solver keeps clear of its foot.
        frame = Frame.along(copy.point, np.asarray(copy.lean or copy.direction, dtype=float))
        start = whole - length
        ring = Minus(
            Prism(frame, Disc(radius + depth), start, whole + depth),
            Prism(frame, Disc(radius - depth), start - depth, whole + 2 * depth),
        )
        node = Inter((ring, making.made[(target.id, copy.index)]))
        found.append(Step(item.id, copy.index, False, node, INNER, True, of=frozenset((target.id,))))
    return found


# ----------------------------------------------------------------------
# The part's surfaces: witnesses and coverage
# ----------------------------------------------------------------------
#: How far either side of a surface a point is looked at to tell whether the surface is the part's (mm).
OFF = 1e-6


@dataclass(frozen=True)
class Surface:
    """One smooth piece of one solid, and every step the solid is in (one solid can be in several: a body a rounding is kept within)."""

    steps: tuple[int, ...]
    leaf: Solid
    patch: Patch


@dataclass(frozen=True)
class OracleCoverage:
    """Points on the part's surface, standing for all of it.

    Every point of the part's surface is within ``radius`` of one of
    ``points``, except within ``finest`` of a curve where two of its solids'
    surfaces meet: there the pieces are split down to ``finest`` and every
    piece found on the part's surface is kept. In each of ``finer``'s boxes,
    the same at the box's radius, and its finest a quarter of that, or
    ``finest`` if that is smaller (docs/V2-stage4.md, 13.10). ``normals`` face out of the part;
    ``surface`` says which of :meth:`Oracle.surfaces` each is on.

    Each point is on its solid's surface, and the part's surface is within
    :data:`OFF` of it along its normal: the part is inside :data:`OFF`
    behind it and outside :data:`OFF` in front. Where two surfaces run
    within that of each other (a face beside the rounding that meets it
    tangentially, which takes away a sliver thinner than that), a point on
    one may be off the part's surface by up to :data:`OFF`.
    """

    points: Array
    normals: Array
    surface: NDArray[np.int64]
    radius: float
    finest: float
    finer: tuple[tuple[Box, float], ...] = ()


@dataclass(frozen=True)
class ExpectedTopology:
    """What the part should be made of: its solids, its sealed voids and its Euler number (:mod:`.euler`), which with those
    says its through-holes (None: not counted, with the reason; not ``sure``: a part with others may be right too)."""

    solids: int
    voids: int | None
    euler: int | None
    unchecked: tuple[str, ...]
    sure: bool = True


def _bounded(leaf: Solid) -> bool:
    """Whether a solid ends every way."""
    return all(math.isfinite(x) for x in (*leaf.lo, *leaf.hi))


def _surfaces(part: Oracle) -> tuple[Surface, ...]:
    """Each solid's smooth pieces once, whatever number of steps it is in, or solids equal to it to the last digit.

    A bounded solid's pieces are its own; an endless one's are cut to the
    box of its step, so it is the same surface again only in a step with the
    same box.
    """
    held: dict[tuple[object, ...], tuple[Solid, Vec, Vec, list[int]]] = {}
    for k, step in enumerate(part.steps):
        for leaf in leaves(step.node):
            key: tuple[object, ...] = (leaf,) if _bounded(leaf) else (leaf, step.lo, step.hi)
            if key not in held:
                held[key] = (leaf, step.lo, step.hi, [])
            if k not in held[key][3]:
                held[key][3].append(k)
    return tuple(
        Surface(tuple(steps), leaf, patch)
        for leaf, lo, hi, steps in held.values()
        for patch in patches(leaf, lo, hi)
        if patch.size[0] > 0 and patch.size[1] > 0
    )


def _sides(
    part: Oracle, points: Array, normals: Array
) -> tuple[NDArray[np.bool_], Array]:
    """Whether the part's surface is at each point, facing along or against the normal, and its outward normal."""
    held_by = part._compiled
    if held_by is not None:
        faces = held_by.faces(points, normals)
        rows = np.flatnonzero(faces == 2)
        out_along, out_back = faces == 1, faces == -1
        if len(rows):
            out_along[rows], out_back[rows] = _seen_from_both(part, points[rows], normals[rows])
    else:
        out_along, out_back = _seen_from_both(part, points, normals)
    return out_along | out_back, np.where(out_back[:, None], -normals, normals)


def _seen_from_both(part: Oracle, points: Array, normals: Array) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Whether the part's surface is at each point facing along its normal, and against it."""
    plus = part.classify(points + OFF * normals)
    minus = part.classify(points - OFF * normals)
    return (plus == Side.OUT) & (minus == Side.IN), (plus == Side.IN) & (minus == Side.OUT)


#: A way this near square to a facet's normal runs along the facet (cosine).
_GRAZE = 1e-12
#: How far a way along a facet is turned to either side of it to see what is there (radians, about).
_NUDGE = 1e-6

#: The solids whose signed distance is convex (convex solids): a complement's is concave.
_CONVEX = (Prism, Frustum, Ball, Round, Halfspace)

#: What is near a cell of a surface (:func:`_near_other`): nothing that divides it, another solid's surface, or it lies
#: all of it on a surface whose own cells cover what of the part's surface is there.
_CLEAR, _BY, _AGAIN = 0, 1, 2


def _apart(
    leaf: Solid,
    centres: Array,
    corners: Array,
    normals: Array,
    reach: Array,
    bend: Array,
) -> NDArray[np.bool_]:
    """Whether a solid's surface surely misses each cell (its signed distance keeps one sign over it).

    A convex solid's signed distance is convex. Outside it, over a flat cell
    it is at least its value at the cell's middle less its slope along the
    cell times the cell's reach (a surface the cell runs alongside, as a
    face beside a rounding that meets it tangentially, is missed this way,
    where its distance alone is too small to say). Inside it, its greatest
    over the cell is at one of the cell's corners. A curved cell's points are
    within ``bend[:, 0]`` of the flat cell through its middle and
    ``bend[:, 1]`` of the flat pieces between its corners, and a signed
    distance changes no faster than distance: each bound gives its bend
    away. For a complement, the same of the solid it is the complement of.
    """
    solid = leaf.of if isinstance(leaf, Complement) else leaf
    if isinstance(solid, (Revolved, Torus)):
        return _apart_revolved(solid, centres, normals, reach, bend[:, 0])
    if isinstance(solid, LetterPrism):
        return _apart_letters(solid, centres, corners, reach, bend[:, 1])
    if isinstance(solid, Pipe):
        return solid.apart(centres, normals, reach, bend[:, 0])
    if not isinstance(solid, _CONVEX):
        return np.zeros(len(centres), dtype=bool)
    g = solid.signed_distance(centres)
    _, slope = solid.nearest(centres)
    along = slope - fv.dot(slope, normals)[:, None] * normals
    flat, chord = bend[:, 0], bend[:, 1]
    outside = (g > ON) & (g - fv.norm(along, axis=1) * reach - flat > ON)
    deepest = solid.signed_distance(corners.reshape(-1, 3)).reshape(-1, 4).max(axis=1)
    inside = (deepest + chord < -ON) & (g + chord < -ON)
    return np.asarray(outside | inside)


def _apart_letters(solid: LetterPrism, centres: Array, corners: Array, reach: Array, bend: Array) -> NDArray[np.bool_]:
    """Whether a line of letters' surface surely misses each cell: its walls, and its floor and top within them.

    Letters aren't convex (a cell between an L's two strokes has its middle
    and its corners out of them, or all in them round an e's gap), so
    nothing follows from their distance at a few points. A cell's points
    are within its reach of its middle, and so are their places in the
    letters' plane: no wall comes within it where its middle's place is
    farther than that from the letters' edge; then the cell is all out of
    the letters, or all within them, where only the planes of their floor
    and top could cut it: each lies to one side of it where it does of its
    middle and corners, less its bend from the flat pieces between those.
    """
    a, b, c = solid.frame.local(centres)
    across = solid.shape.sd(a, b)
    heights = np.concatenate([c[:, None], solid.frame.local(corners.reshape(-1, 3))[2].reshape(-1, 4)], axis=1)
    missed = np.ones(len(centres), dtype=bool)
    for t in (solid.t0, solid.t1):
        off = heights - t
        missed &= (off.min(axis=1) - bend > ON) | (off.max(axis=1) + bend < -ON)
    return np.asarray((across > reach + ON) | ((across < -reach - ON) & missed))


def _apart_revolved(
    solid: Revolved | Torus, centres: Array, normals: Array, reach: Array, bend: Array
) -> NDArray[np.bool_]:
    """Whether a solid of revolution's surface surely misses each cell, from its signed distance's convexity in its own half-plane.

    Its signed distance is its outline's, f(r, z), at a point's distance r
    from its axis and height z along it, and f is convex: so over a cell,
    f(r, z) is at least its value at the middle's (r0, z0) plus its
    gradient (g_r, g_z) there times the step (r - r0, z - z0). A step δ
    from the middle changes z by w·δ and r by at least e·δ (e the way out
    from the axis at the middle; r is convex in the point) and at most e·δ
    plus |δ|²/2(r0 - |δ|): to first order the solid's own 3D gradient
    g_r e + g_z w, and where g_r < 0 that much more times -g_r. Outside it,
    then: the middle's value, less the gradient along the cell times its
    reach, less its bend from the flat cell through its middle (as a
    convex solid's), less -g_r times
    reach²/2(r0 - reach). Inside it: f is at its most over the rectangle
    of (r, z) the cell's points may have at one of its corners, r within
    the reach of r0 (and no less than 0), z within the reach times how far
    the axis runs along the cell, and that bend, of z0. A torus is one of a
    disc, what of it is this side of the axis where its tube crosses that
    (all the solid is in the disc, and its surface is the disc's edge): a
    rounding's, which meets the face it rounds up to tangent to it, the
    cells either side of that line split to the finest far out from it
    before.
    """
    sd: Callable[[Array, Array], Array]
    if isinstance(solid, Torus):
        big, tube = solid.big, solid.r
        rho, z, ca, cb = solid._meridian(centres)
        length = fv.hypot(rho - big, z)
        some = np.where(length > 0, length, 1.0)
        g, g_r, g_z = length - tube, np.where(length > 0, (rho - big) / some, 1.0), z / some

        def disc(r: Array, h: Array) -> Array:
            return np.asarray(fv.hypot(r - big, h) - tube)

        sd = disc
    else:
        sd = solid.meridian.sd
        rho, z, ca, cb = solid._polar(centres)
        g = sd(rho, z)
        _, _, _, g_r, g_z = solid.meridian.nearest2d(rho, z)
    out = solid.frame.turn(ca, cb, np.zeros(len(ca)))
    w = np.asarray(solid.frame.w, dtype=np.float64)
    gradient = g_r[:, None] * out + g_z[:, None] * w
    along = gradient - fv.dot(gradient, normals)[:, None] * normals
    curl = np.zeros(len(rho))
    turning = g_r < 0
    far = rho > reach
    curl[turning & far] = (reach * reach / (2 * (rho - reach)))[turning & far]
    curl[turning & ~far] = np.inf
    # g_r times curl: nothing where g_r >= 0, minus -g_r times it where it is less.
    outside = (g > ON) & (g - fv.norm(along, axis=1) * reach - bend + g_r * curl > ON)
    up = w[None, :] - (fv.matmul(normals, w))[:, None] * normals
    rise = fv.norm(up, axis=1) * reach + bend
    r_lo, r_hi = np.maximum(rho - reach, 0.0), rho + reach
    deepest = np.max(
        [sd(r, z + dz) for r in (r_lo, r_hi) for dz in (-rise, rise)],
        axis=0,
    )
    inside = (deepest < -ON) & (g < -ON)
    return np.asarray(outside | inside)


def _near_other(part: Oracle, centres: Array, corners: Array, normals: Array, reach: Array,
                owners: NDArray[np.int64], bend: Array, by: NDArray[np.bool_] | None = None) -> NDArray[np.int8]:  # fmt: skip
    """Whether another solid's surface comes within ``reach`` of each centre, other than lying on it all over the cell
    (:data:`_BY`), and whether the cell lies on one covered already (:data:`_AGAIN`, whatever else is near it). ``by``:
    the cells asked only the second, as if something were near them.

    ``corners`` are each cell's four corners (n, 4, 3); ``owners`` the
    ``id`` of the solid each cell is on. A surface on which the centre and
    all four corners lie, facing the same way or the other, lies on the whole
    cell (letters' floor or top, if none of their edge comes within the
    cell's reach too): it doesn't divide it. A cell whose ``bend`` (how far it strays from
    flat, two ways: :func:`_bend`; NaN if not known) is known is also clear
    of a surface the solid's convexity shows it misses (:func:`_apart`).

    A cell lying on a convex solid's surface that comes before its own (:meth:`Oracle._covers`) is needed no more: each
    of its points is on that surface, whose own cells cover it. A dome that fourteen things stand on, each cut to it,
    was covered fifteen times over (V2-stage4.md, 13.12).
    """
    near = np.zeros(len(centres), dtype=np.int8) if by is None else np.asarray(by, dtype=np.int8) * np.int8(_BY)
    held_by = part._compiled
    if held_by is not None:
        return held_by.near_other(centres, corners, normals, reach, owners, bend, near)
    rows_all, steps_all = [], []
    for rows, steps in part._tree.within(centres, reach):
        rows_all.append(rows)
        steps_all.append(steps)
    if not rows_all:
        return near
    rows_of, step_of = np.concatenate(rows_all), np.concatenate(steps_all)
    by_leaf: dict[int, tuple[Solid, NDArray[np.bool_]]] = {}
    for k in fv.distinct(step_of):
        by_step = np.zeros(len(centres), dtype=bool)
        by_step[rows_of[step_of == k]] = True
        for leaf in leaves(part.steps[int(k)].node):
            if id(leaf) in by_leaf:
                by_leaf[id(leaf)][1][:] |= by_step
            else:
                by_leaf[id(leaf)] = (leaf, by_step.copy())
    ranks = part._ranks
    last = len(ranks)
    own = np.array([ranks.get(int(key), last) for key in owners], dtype=np.int64)
    for key, (leaf, rows_near) in by_leaf.items():
        r = np.flatnonzero(rows_near & (owners != key))
        if not len(r):
            continue
        d = leaf.signed_distance(centres[r])
        close = np.abs(d) <= reach[r]
        if not close.any():
            continue
        r, d = r[close], d[close]
        known = np.isfinite(bend[r]).all(axis=1)
        if known.any():
            clear = np.zeros(len(r), dtype=bool)
            q = r[known]
            clear[known] = _apart(
                leaf, centres[q], corners[q], normals[q], reach[q], bend[q]
            )
            r, d = r[~clear], d[~clear]
            if not len(r):
                continue
        on_it = np.abs(d) <= ON
        if on_it.any():
            c = corners[r].reshape(-1, 3)
            flat = np.all(np.abs(leaf.signed_distance(c).reshape(-1, 4)) <= ON, axis=1)
            _, n = leaf.nearest(centres[r])
            parallel = np.abs(fv.dot(n, normals[r])) >= 1 - 1e-9
            on_it &= flat & parallel
            plain = leaf.of if isinstance(leaf, Complement) else leaf
            if isinstance(plain, LetterPrism):  # (not convex: a gap of theirs may lie between the corners)
                a, b, _ = plain.frame.local(centres[r])
                on_it &= plain.shape.sd(a, b) < -reach[r]
            if key in part._covers:
                near[r[on_it & (ranks[key] < own[r])]] = _AGAIN
        rest = r[~on_it]
        near[rest] = np.maximum(near[rest], _BY)
    return near


def _bend(patch: Patch, size_u: Array, size_v: Array) -> Array:
    """How far each cell of a patch strays from flat, (n, 2): from the flat cell through its middle, and from the flat pieces between its corners (NaN where that isn't bounded here).

    A cylinder's cell is an arc of length ``size_u`` swept along its axis.
    The arc's points are within r(1 - cos(a/2)) <= size_u²/8r of the chord
    between its ends, and of the tangent at its middle (a its angle), and
    project onto that tangent within half the arc's length of the middle:
    so the cell is within that of the rectangle of its corners, and of the
    flat cell through its middle. A cone's band's cell is straight along
    its slant (``size_u``) and an arc round its axis (``size_v``, measured
    at its largest radius R): at a radius r its arc turns through size_v/R
    and strays r(1 - cos(a/2)) <= size_v²/8R from its chord and its
    tangent; the band is ruled by its straight lines, which lie in the
    tangent plane along them and, two by two, in a plane (they meet at the
    apex, or run side by side): so the cell is within that of the flat cell
    through its middle and of the flat piece between its corners. A flat
    ring's cell lies in the flat cell through its middle, and its arcs
    reach that far past its corners' piece, in its plane. A torus's cell,
    ``size_u`` round its axis (measured at its outer equator, R + r) and
    ``size_v`` round its tube (r): in those lengths the surface's second
    derivatives are at most 1/(R + r) round the axis, 1/(R + r) across and
    1/r round the tube (with the tube's centre across the axis, R below 0,
    too), so from its middle's tangent plane (Taylor's
    remainder) and from the two flat pieces between its corners (the
    bilinear piece's error, and its twist from them) it strays no more than
    size_u²/8(R + r) + size_u·size_v/4(R + r) + size_v²/8r; a ball's
    cell (its polar arc and its arc round the axis at the equator, each
    second derivative at most 1/r), (size_u + size_v)²/8r. An ellipse's and a
    pipe's round one say theirs (:mod:`~.ovals`). Other curved
    pieces aren't bounded here.
    """
    piece = patch.of if isinstance(patch, Flipped) else patch
    if isinstance(piece, FlatPatch):
        return np.zeros((len(size_u), 2))
    if isinstance(piece, RoundPatch):
        sag = np.asarray(size_u * size_u / (8 * piece.r))
        return np.stack([sag, sag], axis=1)
    if isinstance(piece, ConePatch):
        sag = np.asarray(size_v * size_v / (8 * max(piece.r0, piece.r1)))
        flat = np.zeros(len(sag)) if piece.t0 == piece.t1 else sag
        return np.stack([flat, sag], axis=1)
    if isinstance(piece, TorusPatch):
        outer = piece.big + piece.r
        bow = np.asarray(
            size_u * size_u / (8 * outer)
            + size_u * size_v / (4 * outer)
            + size_v * size_v / (8 * piece.r)
        )
        return np.stack([bow, bow], axis=1)
    if isinstance(piece, SpherePatch):
        bow = np.asarray(fv.sq(size_u + size_v) / (8 * piece.r))
        return np.stack([bow, bow], axis=1)
    if isinstance(piece, (OvalPatch, PipePatch)):
        return piece.bend(size_u, size_v)
    return np.full((len(size_u), 2), np.nan)


class _TooManyError(Exception):
    """A covering is of more points than it may have."""


def _coverage(part: Oracle, resolution: Resolution, finest: float, *, beside: Resolution | None = None,
              most: int | None = None) -> OracleCoverage:  # fmt: skip
    """Every piece of every surface, split into cells until each is shown on the part's surface, off it, or as small as ``finest``.

    A cell is split until it is no wider than the radius anywhere it may
    reach, and its finest is a quarter of that radius in a finer box, or the
    finest everywhere if that is smaller (docs/V2-stage4.md, 13.10); or, where ``beside`` is given, what
    that is there. Each round settles the cells of every surface together. ``most``: how many points it may
    have, :class:`_TooManyError` raised where they are more.
    """
    radius = resolution.radius
    if not (radius > 0 and 0 < finest <= radius):
        raise ValueError("coverage needs 0 < finest <= radius")
    if min(finest, resolution.finest / _SPLIT if resolution.finer else finest) < 8 * OFF:
        raise ValueError(f"coverage can't split cells finer than {8 * OFF} mm")
    surfaces = part.surfaces()
    if not surfaces:
        return OracleCoverage(
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            np.zeros(0, dtype=np.int64),
            radius,
            finest,
            resolution.finer,
        )
    owner_of = np.array([id(s.leaf) for s in surfaces], dtype=np.int64)
    pieces = None if part._compiled is None else compiled.patches_of([s.patch for s in surfaces])
    kept_points: list[Array] = []
    kept_normals: list[Array] = []
    kept_surface: list[NDArray[np.int64]] = []
    cells: Iterator[_Cells] = _first_cells(part, surfaces, radius)
    count = 0
    while True:
        # A share of the round's cells at a time, in order of their surface: each
        # cell is settled on its own, so the cells kept and split, and their order,
        # are the same as all at once; and the cells split are kept as they are,
        # their quarters made a share at a time in the next round.
        split_parts: list[_Cells] = []
        for which, u, v, size_u, size_v in _in_shares(cells):
            kept, split = _settle_cells(part, surfaces, pieces, owner_of, resolution, finest, beside, which, u, v, size_u, size_v)
            count += len(kept[0])
            if most is not None and count > most:
                raise _TooManyError
            kept_points.append(kept[0])
            kept_normals.append(kept[1])
            kept_surface.append(kept[2])
            split_parts.append(split)
        split_cells = _joined(split_parts)
        del split_parts
        if not len(split_cells[0]):
            break
        cells = _quarters(split_cells)
    return OracleCoverage(
        np.concatenate(kept_points) if kept_points else np.zeros((0, 3)),
        np.concatenate(kept_normals) if kept_normals else np.zeros((0, 3)),
        np.concatenate(kept_surface) if kept_surface else np.zeros(0, dtype=np.int64),
        radius,
        finest,
        resolution.finer,
    )


#: In a finer box, how many times smaller than the radius there a cell near a curve is split to at least (the finest
#: everywhere, if that is smaller): a sixteenth of it, as everywhere, made 12 million points of a hexagon 0.12 mm across
#: cut 34 mm deep, nearly all of them along its edges.
_SPLIT = 4.0

#: Cells a round of :func:`_coverage` settles at a time: each holds its corners and its surface's side
#: either way while it is settled, so millions at once (a part's letters at a fine radius) would hold gigabytes.
CELLS_AT_ONCE = 200_000

#: Cells of :func:`_coverage`: each one's surface, middle (u, v) and size (u, v), in order of their surface.
_Cells = tuple[NDArray[np.int64], Array, Array, Array, Array]


#: A surface of more cells than this is looked at in blocks of so many each way first (:func:`_first_cells`).
_MANY, _BLOCK = 4096, 16


def _first_cells(part: Oracle, surfaces: Sequence[Surface], radius: float) -> Iterator[_Cells]:
    """The cells every surface starts from, no wider than the radius, in order of their surface, a share at a time.

    A hollow is cut out by solids far larger than it (a wall's reach goes on
    past the body), so a tube 59 mm across had 44 million cells to start
    from, 630,000 points in the end, and ran out of memory. So a large
    surface's are looked at in blocks first: none of a block's cells is
    given where the part's surface is farther from its middle than the block
    reaches (:func:`_reached`), as none of them would be kept.
    """
    for index, surface in enumerate(surfaces):
        nu = max(1, math.ceil(surface.patch.size[0] / radius))
        nv = max(1, math.ceil(surface.patch.size[1] / radius))
        du, dv = surface.patch.size[0] / nu, surface.patch.size[1] / nv
        first, last = np.zeros(1, dtype=np.int64), np.full(1, nu * nv, dtype=np.int64)
        if nu * nv > _MANY:
            grid = np.meshgrid(np.arange(0, nu, _BLOCK), np.arange(0, nv, _BLOCK), indexing="ij")
            i, j = grid[0].ravel(), grid[1].ravel()
            wide, tall = np.minimum(_BLOCK, nu - i) * du, np.minimum(_BLOCK, nv - j) * dv
            middles = surface.patch.at(i * du + wide / 2, j * dv + tall / 2)[0]
            near = _reached(part, middles, fv.hypot(wide, tall) / 2)
            held = np.zeros((-(-nu // _BLOCK), -(-nv // _BLOCK)), dtype=bool)
            held[i // _BLOCK, j // _BLOCK] = near
            # Runs of cells side by side in the surface's own order (each row of them along its second way).
            rows = np.repeat(held, _BLOCK, axis=0)[:nu]
            whole = np.repeat(rows, _BLOCK, axis=1)[:, :nv].ravel()
            edges = np.flatnonzero(np.diff(np.concatenate([[False], whole, [False]])))
            first, last = edges[0::2], edges[1::2]
        for a, b in zip(first.tolist(), last.tolist(), strict=True):
            for start in range(a, b, CELLS_AT_ONCE):
                k = np.arange(start, min(b, start + CELLS_AT_ONCE), dtype=np.int64)
                n = len(k)
                u, v = (np.asarray((at + 0.5) * step, dtype=np.float64) for at, step in ((k // nv, du), (k % nv, dv)))
                yield np.full(n, index, dtype=np.int64), u, v, np.full(n, du), np.full(n, dv)


def _reached(part: Oracle, points: Array, reach: Array) -> NDArray[np.bool_]:
    """Whether the part's surface may come within ``reach`` of each point: not where the steps' bounds folded, at most
    the distance to it, are farther (V2-stage4.md, 13.12)."""
    far = reach + OFF + ON
    return np.asarray(np.abs(_fold(part, points, OUTER, far, float(far.max()))) <= far)


def _joined(parts: Sequence[_Cells]) -> _Cells:
    """Lists of cells as one, in order."""
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
        np.concatenate([p[3] for p in parts]),
        np.concatenate([p[4] for p in parts]),
    )


def _in_shares(parts: Iterator[_Cells]) -> Iterator[_Cells]:
    """Lists of cells, one after another in their order, as many together as are settled at once
    (:data:`CELLS_AT_ONCE`): a rounded box's hollow has a hundred small surfaces, and each one's cells settled on their
    own took most of the judge's time, a few cells a time."""
    held: list[_Cells] = []
    count = 0
    for part in parts:
        first = 0
        while first < len(part[0]):
            share = slice(first, first + CELLS_AT_ONCE - count)
            held.append((part[0][share], part[1][share], part[2][share], part[3][share], part[4][share]))
            count += len(held[-1][0])
            first = share.stop
            if count == CELLS_AT_ONCE:
                yield _joined(held)
                held, count = [], 0
    if held:
        yield _joined(held)


def _quarters(cells: _Cells) -> Iterator[_Cells]:
    """The quarters of cells (in order of their surface), in order of their surface: of each surface's, every one's first quarter, then every one's second, and so on; a surface and a quarter at a time.

    The order the round would have all its quarters in, sorted by their
    surface, without ever holding them all.
    """
    which, u, v, size_u, size_v = cells
    half_u, half_v = size_u / 2, size_v / 2
    for _, start, end in _groups(which):
        rows = slice(start, end)
        for sign_u, sign_v in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            yield (
                which[rows],
                u[rows] + sign_u * half_u[rows] / 2,
                v[rows] + sign_v * half_v[rows] / 2,
                half_u[rows],
                half_v[rows],
            )


def _cells_at(surfaces: Sequence[Surface], which: NDArray[np.int64], u: Array, v: Array, size_u: Array, size_v: Array) -> tuple[
        Array, Array, NDArray[np.bool_], Array, Array]:  # fmt: skip
    """Each cell's middle (its point, outward normal, and whether it is on its piece), its four corners, and its bend."""
    points = np.empty((len(u), 3))
    normals = np.empty((len(u), 3))
    valid = np.empty(len(u), dtype=bool)
    corners = np.empty((len(u), 4, 3))
    bend = np.empty((len(u), 2))
    for index, start, end in _groups(which):
        patch, cell = surfaces[index].patch, slice(start, end)
        points[cell], normals[cell], valid[cell] = patch.at(u[cell], v[cell])
        half_u, half_v = size_u[cell] / 2, size_v[cell] / 2
        corner_u = np.stack(
            [
                u[cell] - half_u,
                u[cell] + half_u,
                u[cell] + half_u,
                u[cell] - half_u,
            ],
            axis=1,
        )
        corner_v = np.stack(
            [
                v[cell] - half_v,
                v[cell] - half_v,
                v[cell] + half_v,
                v[cell] + half_v,
            ],
            axis=1,
        )
        corners[cell] = patch.at(corner_u.ravel(), corner_v.ravel())[0].reshape(
            -1, 4, 3
        )
        bend[cell] = _bend(patch, size_u[cell], size_v[cell])
    return points, normals, valid, corners, bend


def _settle_cells(
    part: Oracle,
    surfaces: Sequence[Surface],
    pieces: compiled.Patches | None,
    owner_of: NDArray[np.int64],
    resolution: Resolution,
    finest: float,
    beside: Resolution | None,
    which: NDArray[np.int64],
    u: Array,
    v: Array,
    size_u: Array,
    size_v: Array,
) -> tuple[tuple[Array, Array, NDArray[np.int64]], tuple[NDArray[np.int64], Array, Array, Array, Array]]:  # fmt: skip
    """One share of a round of :func:`_coverage`, its cells in order of their surface: the points kept (their points, outward normals and surfaces), and the cells to split (their surfaces, middles and sizes, not yet split)."""
    where: NDArray[np.int8]
    reach: Array
    if pieces is not None:
        reach, where = pieces.on(which, u, v, size_u, size_v)
    else:
        reach = fv.hypot(size_u, size_v) / 2
        where = np.empty(len(u), dtype=np.int8)
        for index, start, end in _groups(which):
            where[start:end] = surfaces[index].patch.inside(
                u[start:end], v[start:end], reach[start:end]
            )
    on_patch = where >= 0
    which, u, v, size_u, size_v = (
        which[on_patch],
        u[on_patch],
        v[on_patch],
        size_u[on_patch],
        size_v[on_patch],
    )
    reach, where = reach[on_patch], where[on_patch]
    if not len(u):
        nothing = np.zeros((0, 3))
        return (nothing, nothing, which), (which, u, v, size_u, size_v)
    if pieces is not None:
        points, normals, valid, corners, bend = pieces.at(which, u, v, size_u, size_v)
    else:
        points, normals, valid, corners, bend = _cells_at(surfaces, which, u, v, size_u, size_v)
    # A cell as small as it may be is kept or not, whatever is near it; a
    # cell partly off its patch, or wider than the radius anywhere it may
    # reach (a finer box's), is split, whatever is near it.
    wide = np.maximum(size_u, size_v)
    local = resolution.at(points, reach)
    # Exactly ``finest`` where the radius there is the radius everywhere.
    small = wide <= (np.where(local < resolution.radius, np.minimum(finest, local / _SPLIT), finest)
                     if beside is None else beside.at(points, reach))  # fmt: skip
    fits = wide <= local * (1 + 1e-9)
    asked = (where == 1) & fits & ~small
    near = _near_other(part, points, corners, normals, reach + OFF, owner_of[which], bend, ~asked)
    decided = asked & (near == _CLEAR)
    # Only the cells kept if the surface is there are asked whether it is.
    ending = np.flatnonzero(valid & (decided | small) & (near != _AGAIN))
    on, outward = _sides(part, points[ending], normals[ending])
    keep = ending[on]
    split = ~decided & ~small & (near != _AGAIN)
    # None of a cell's quarters is kept with all the part's surface farther from its middle than the cell reaches: a
    # rounded box's hollow has 336 surfaces, most of each buried in the others, and seven in eight of the cells split to
    # the finest beside one of those were for nothing (V2-stage4.md, 13.12).
    rows = np.flatnonzero(split)
    if len(rows):
        split[rows] = _reached(part, points[rows], reach[rows])
    return (points[keep], outward[on], which[keep]), (
        which[split],
        u[split],
        v[split],
        size_u[split],
        size_v[split],
    )


def _witness(part: Oracle, points: Array, radius: float | Array, misses: int | None = None) -> NDArray[np.bool_]:
    """Search for a point where the part's surface may be within ``radius`` of each point.

    First each nearby surface piece's own nearest point (exact for every
    piece); then, for the points none of those serves, beside a nearest
    point where pieces touch, tangent, the first point along the piece the
    part's first-order shape tells them apart at (:func:`_cusps`); then near
    where two pieces meet, a point on both, found by projecting onto each in
    turn; then near where three meet, the corner on all three (an edge into a
    corner runs on one side of it only, and the point on two pieces found
    beside a point may be on the other). A point
    found counts only if the part's surface may be there: it is ON (settled
    exactly), or it is where the spec lets the surface be anywhere, between
    the part's two forms (inside all it may hold, and on or outside what it
    must; or on what it may hold and outside what it must) as face
    accounting reads them. Each round's candidates are classified together.
    A point whose two forms' bounds are both beyond ``radius`` has none to
    find (every such place is on a surface of one form or the other, and a
    bound is at most the distance to it): it isn't searched.
    """
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("points are finite, (n, 3)")
    reach = np.broadcast_to(np.asarray(radius, dtype=float), (len(points),)).copy()
    if np.any(~(reach >= 0)):
        raise ValueError("a witness radius is 0 or more")
    surfaces = part.surfaces()
    by_step: dict[int, list[int]] = {}
    for n, surface in enumerate(surfaces):
        for k in surface.steps:
            by_step.setdefault(k, []).append(n)
    # A box round each patch where it is cheap to know (else all space): one beyond twice the reach can't serve.
    boxes = np.array([
        [*b[0], *b[1]] if (b := s.patch.box()) is not None else [-np.inf] * 3 + [np.inf] * 3
        for s in surfaces
    ], dtype=float).reshape(-1, 6)  # fmt: skip
    found = np.zeros(len(points), dtype=bool)
    if not len(points):
        return found
    # A point where the surface may be is its own witness (a built point on an edge of the spec's, as built).
    found[:] = _may_be_surface(part, points)
    hopeful = np.flatnonzero(
        ~found
        & (
            (np.abs(_fold(part, points, OUTER, reach, float(reach.max()))) <= reach)
            | (np.abs(_fold(part, points, INNER, reach, float(reach.max()))) <= reach)
        )
    )
    rows_all, steps_all = [], []
    for rows, steps in part._tree.within(points[hopeful], reach[hopeful]):
        rows_all.append(hopeful[rows])
        steps_all.append(steps)
    if not rows_all:
        return found
    rows_of, step_of = np.concatenate(rows_all), np.concatenate(steps_all)
    order = np.argsort(rows_of, kind="stable")
    rows_of, step_of = rows_of[order], step_of[order]
    close: dict[int, list[Surface]] = {}
    nearest: dict[int, list[tuple[Surface, Array]]] = {}
    feet: list[Array] = []
    owner: list[int] = []
    for row, start, end in _groups(rows_of):
        x = points[row]
        listed = np.array(
            sorted({n for k in step_of[start:end] for n in by_step.get(int(k), ())}),
            dtype=np.int64,
        )
        if not len(listed):
            continue
        outside = np.maximum(
            np.maximum(boxes[listed, :3] - x, x - boxes[listed, 3:]), 0.0
        )
        listed = listed[fv.norm(outside, axis=1) <= 2 * reach[row] + OFF]
        mine = close.setdefault(row, [])
        for n in listed.tolist():
            s = surfaces[n]
            q = s.patch.foot(x)
            gap = float(fv.norm(q - x))
            if gap <= reach[row]:
                feet.append(q)
                owner.append(row)
                nearest.setdefault(row, []).append((s, q))
            if gap <= 2 * reach[row] + OFF:
                mine.append(s)
    found[_served(part, feet, owner)] = True
    left = {row: pairs for row, pairs in nearest.items() if not found[row]}
    if left:  # (asked before where pieces meet: of all the points together, and seldom many)
        found[_cusps(part, points, left, reach)] = True
    # Where two pieces meet, then where three do: near a corner each edge
    # into it runs on only one side of it, and a point on two pieces found
    # beside the point may be on the side where theirs doesn't (part 4118: a
    # counterbore's floor, its bore and a pocket's rounded corner). A corner
    # within reach is on every two of its pieces' edges, each found within
    # twice the reach (alternating projections land near the nearest point
    # of where two meet): only those three are tried.
    met: dict[int, set[tuple[int, ...]]] = {}
    for many in (2, 3):
        meets: list[Array] = []
        owner = []
        for row, mine in close.items():
            if found[row]:
                continue
            x = points[row]
            edges = met.setdefault(row, set())
            for chosen in itertools.combinations(range(len(mine)), many):
                if many == 3 and not edges.issuperset(
                    itertools.combinations(chosen, 2)
                ):
                    continue
                patches = [mine[n].patch for n in chosen]
                on_all = _meet(patches, x)
                tried = [] if on_all is None else [on_all]
                # Two pieces met loosely or not at all may meet at a small angle: also where Newton's steps meet them.
                if many == 2 and (on_all is None or float(fv.norm(patches[0].foot(on_all) - on_all)) > ON):
                    steep = _meet_steeply(patches[0], patches[1], x)
                    if steep is not None:
                        tried.append(steep)
                if many == 3 and (on_all is None or max(float(fv.norm(p.foot(on_all) - on_all)) for p in patches) > ON / 10):
                    corner = _corner_steeply(patches, x)
                    if corner is not None:
                        tried.append(corner)
                for at in tried:
                    gap = float(fv.norm(at - x))
                    if many == 2 and gap <= 2 * reach[row] + OFF:
                        edges.add(chosen)
                    if gap <= reach[row]:
                        meets.append(at)
                        owner.append(row)
        found[_served(part, meets, owner)] = True
    left = {row: pairs for row, pairs in nearest.items() if not found[row]}
    missed = 0
    for row, pairs in left.items():
        if misses is not None and missed >= misses:
            break
        if not found[row] and len(pairs) >= 3:
            found[row] = _cusp_ends(part, pairs, float(reach[row])) or _spikes(part, pairs, float(reach[row]))
            missed += not found[row]
    return found


def _served(
    part: Oracle, candidates: list[Array], owner: list[int]
) -> NDArray[np.int64]:
    """The rows (``owner``, one per candidate) one of whose candidates is where the part's surface may be: on it, or between its forms."""
    if not candidates:
        return np.zeros(0, dtype=np.int64)
    on = _may_be_surface(part, np.array(candidates, dtype=float))
    rows: NDArray[np.int64] = fv.distinct(np.array(owner, dtype=np.int64)[on])
    return rows


def _may_be_surface(part: Oracle, where: Array) -> NDArray[np.bool_]:
    """Whether the part's surface may be at each point: on it (ON, settled exactly), or between its two forms, as face accounting reads them; or within :data:`OFF` of a cone's apex the rest of the part leaves bare, which no tangent plane settles (docs/V2-stage4.md, 13.4)."""
    inner, outer = part.limits(where)
    clear = (inner == Side.OUT) | (inner == Side.ON)
    same = inner == outer
    found: NDArray[np.bool_] = (
        (same & (inner == Side.ON))
        | ((outer == Side.IN) & clear)
        | ((outer == Side.ON) & (inner == Side.OUT))
    )
    apexes = part.apexes
    unsure = np.flatnonzero((inner == Side.UNKNOWN) | (outer == Side.UNKNOWN))
    if len(apexes) and len(unsure):
        # Unknown there only because of the apex: material over it, or a cut through it, would settle the side.
        gap = fv.norm(where[unsure][:, None, :] - apexes[None, :, :], axis=2).min(
            axis=1
        )
        found[unsure[gap <= OFF]] = True
    return found


#: The sine of an angle under which two facets at a point are one face two solids share (two cuts meeting
#: flush), not two surfaces tangent there and turning apart.
_SHARED = 1e-12
#: How far along a piece from where it touches another, tangent, :func:`_cusps` walks (mm): the sides of a
#: cusp whose curvatures differ by 1/r turn apart past :data:`_THROUGH` some r * 1.4e-6 from where they
#: touch, so within it for r up to about 700 mm.
_CUSP = 1e-3
#: The ways round a point, in the plane of its facets, :func:`_cusps` walks along.
_CUSP_WAYS = 8


def _cusps(
    part: Oracle,
    points: Array,
    nearest: Mapping[int, list[tuple[Surface, Array]]],
    reach: Array,
) -> NDArray[np.int64]:
    """The rows of ``points`` one of whose pieces' nearest points (within ``reach``) is where pieces touch, tangent, the part's surface running on from it between them.

    There every facet of the part's solids lies in one plane (:func:`_touching`),
    so the first-order shape the part is settled by tells only the plane's two
    sides apart, both in the air where two cuts touch: whatever lies between
    them (a cusp of material, where a pocket's rounded corner meets another
    pocket's wall: part 9213) is beyond it there, and along the pieces until
    they turn apart past :data:`_THROUGH`. Along the piece from such a point,
    each of :data:`_CUSP_WAYS` ways round it in that plane, steps doubling
    from half of ``reach`` find the first place they can be told apart; the place
    counts (:func:`_may_be_surface`) if the facets were turning apart at
    every step before it (one face two solids share never is:
    :data:`_SHARED`), within :data:`_CUSP`: the surface found there runs on
    between the pieces, the material thinning, to where they touch. Told
    apart at the first step, nothing is known between, and the place counts
    only within ``reach`` of the point, as any found is.
    """
    rows = np.array(
        [row for row, pairs in nearest.items() for _ in pairs], dtype=np.int64
    )
    pieces = [s for pairs in nearest.values() for s, _ in pairs]
    feet = np.array(
        [q for pairs in nearest.values() for _, q in pairs], dtype=float
    ).reshape(-1, 3)
    touching, normal, _ = _touching(part, feet)
    # Where another facet runs across it there, two of the point's own pieces that lie in one plane: a block's edge
    # rounded, standing on a cone's base, the round and the base tangent along the line the round starts from, where a
    # wall the round is cut off by stands too (a fuzz's).
    for row in fv.distinct(rows[~touching]).tolist():
        mine = np.flatnonzero((rows == row) & ~touching)
        ways_out = [_patch_normal(pieces[k], feet[k]) for k in mine.tolist()]
        for a, k in enumerate(mine.tolist()):
            n1 = ways_out[a]
            if n1 is not None and any(b != a and n2 is not None and 1.0 - abs(float(fv.dot(n1, n2))) <= _THROUGH
                                      and pieces[mine[b]].steps != pieces[k].steps for b, n2 in enumerate(ways_out)):  # fmt: skip
                touching[k], normal[k] = True, n1
    starts = np.flatnonzero(touching)
    if not len(starts):
        return np.zeros(0, dtype=np.int64)
    n = normal[starts]
    helper = np.where(
        np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]])
    )
    t1 = np.cross(n, helper)
    t1 /= fv.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(n, t1)
    turn = 2.0 * np.pi * np.arange(_CUSP_WAYS) / _CUSP_WAYS
    ways = (fv.cos(turn)[None, :, None] * t1[:, None, :]
            + fv.sin(turn)[None, :, None] * t2[:, None, :]).reshape(-1, 3)  # fmt: skip
    walker = np.repeat(starts, _CUSP_WAYS)
    row_of = rows[walker]
    step = reach[row_of] / 2.0  # (a step of all of it ends a rounding past it: a fuzz's row of slots side by side)
    served = np.zeros(len(reach), dtype=bool)
    first = True
    while len(walker):
        at = np.array([pieces[k].patch.foot(feet[k] + d * w)
                       for k, d, w in zip(walker.tolist(), step.tolist(), ways, strict=True)], dtype=float)  # fmt: skip
        still, _, spread = _touching(part, at)
        told = np.flatnonzero(~still)
        if first:
            gap = fv.norm(at[told] - points[row_of[told]], axis=1)
            told = told[gap <= reach[row_of[told]]]
        if len(told):
            served[row_of[told[_may_be_surface(part, at[told])]]] = True
        first = False
        step = 2 * step
        go_on = still & (spread > _SHARED) & (step <= _CUSP) & ~served[row_of]
        walker, row_of, step, ways = (
            walker[go_on],
            row_of[go_on],
            step[go_on],
            ways[go_on],
        )
    return np.flatnonzero(served)


#: How far along a spike between three pieces it is followed before they are told apart (mm): they turn apart from the
#: line they run through by its length squared over twice their radius, a hundred millionth of a millimetre here at half
#: a metre's.
_SPIKE = 4e-3

#: How far off a piece its normal at a place is taken from (mm).
_OFF_IT = 1e-3


def _cusp_ends(part: Oracle, pieces: Sequence[tuple[Surface, Array]], reach: float) -> bool:
    """Whether a point is where the edge of a cusp ends, on a face across it: ``pieces`` the surface's pieces within
    ``reach`` of it and their nearest points, two of them touching there, tangent, and a third not in their plane.

    A slot's round end in the end of a bar, touching the bar's side: the cusp between them thins to nothing along a line
    down the bar, and where the line comes out of the end the part has a corner no thicker than nothing (a fuzz's:
    V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fourth part). :func:`_cusps` walks where every facet lies in one
    plane; here the walk is along the third piece, both ways, on one of the two, to the first place they can be told
    apart: that place on the part's surface, the surface runs on from it, thinning, to the point."""
    found = [(s.patch, q, normal) for s, q in pieces if (normal := _patch_normal(s, q)) is not None]
    for (one, q, n1), (other, _, n2) in itertools.combinations(found, 2):
        if 1.0 - abs(float(fv.dot(n1, n2))) > _THROUGH:
            continue
        for across, _, n3 in found:
            way = np.cross(n1, n3)
            size = float(fv.norm(way))
            if across is one or across is other or size <= math.sqrt(2.0 * _THROUGH):
                continue
            for sign in (1.0, -1.0):
                step = max(reach, OFF)
                while step <= _CUSP:
                    at = _meet((one, across), q + sign * step / size * way)
                    if at is None:
                        break
                    turned = np.cross(_normal_beside(one, at, n1), _normal_beside(other, at, n2))
                    if float(fv.norm(turned)) <= _SHARED:
                        break  # one face the two share
                    if float(fv.dot(turned, turned)) > 2.0 * _THROUGH:
                        if bool(_may_be_surface(part, at[None, :])[0]):
                            return True
                        break
                    step *= 2.0
    return False


def _spikes(part: Oracle, pieces: Sequence[tuple[Surface, Array]], reach: float) -> bool:
    """Whether a point is the end of a spike between three pieces that run through one line there: ``pieces`` the
    surface's pieces within ``reach`` of it and their nearest points, no two of the three tangent.

    Two holes through a ball, each round's edge touching the other's on the ball: between the ball and the two holes the
    material is a wedge that thins to nothing, both ways, where they touch, its three sides each running through one
    line there, so that to first order nothing is between them and no two of them touch (a fuzz's of ordinary parts:
    V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part). From the point, both ways along where two of them
    meet, to the first place the third can be told apart from there: that place on the part's surface, the surface runs
    on from it, thinning, to the point."""
    found = [(s.patch, q, normal) for s, q in pieces if (normal := _patch_normal(s, q)) is not None]
    for (one, q, n1), (other, _, n2) in itertools.combinations(found, 2):
        way = np.cross(n1, n2)
        size = float(fv.norm(way))
        if size <= math.sqrt(2.0 * _THROUGH):
            continue  # they touch
        for third, _, n3 in found:
            if third is one or third is other or abs(float(fv.dot(way, n3))) > math.sqrt(2.0 * _THROUGH) * size:
                continue
            for sign in (1.0, -1.0):
                step = max(reach, OFF)
                while step <= _SPIKE:
                    at = _meet((one, other), q + sign * step / size * way)
                    if at is None:
                        break
                    if float(fv.norm(third.foot(at) - at)) > 2.0 * ON:
                        if bool(_may_be_surface(part, at[None, :])[0]):
                            return True
                        break
                    step *= 2.0
    return False


def _patch_normal(surface: Surface, at: Array) -> Array | None:
    """The normal of a surface's piece at a point of it: of its solid's facets there, the one no way along which stays on
    the piece."""
    for normal in surface.leaf.locals(at[None, :]).normals.reshape(-1, 3):
        if not np.isnan(normal[0]) and all(
                float(fv.norm(surface.patch.foot(p) - p)) >= 0.9 * _OFF_IT for p in (at + _OFF_IT * normal, at - _OFF_IT * normal)):  # fmt: skip
            return np.asarray(normal, dtype=np.float64)
    return None


def _normal_beside(patch: Patch, at: Array, near: Array) -> Array:
    """A piece's normal beside a point of it, ``near`` nearly it: the way to the piece from a little off it."""
    off = at + _OFF_IT * near
    way = off - patch.foot(off)
    return np.asarray(way / fv.norm(way), dtype=np.float64)


def _touching(part: Oracle, points: Array) -> tuple[NDArray[np.bool_], Array, Array]:
    """At each point, whether two facets or more of the part's solids are there, all in one plane through it (their normals on one line, as :func:`probes` and :class:`_Settle` tell lines apart); with one facet's normal, and the sine of the widest angle between the facets' lines.

    Each solid is asked once about the points near it, however many steps it
    is in (a body a rounding is kept within), so no facet is counted twice.
    """
    n = len(points)
    first = np.full((n, 3), np.nan)
    count = np.zeros(n, dtype=np.int64)
    apart = np.zeros(n)  # the greatest 1 - |cos| of a facet's normal with the first's
    spread = np.zeros(n)
    asked: dict[int, NDArray[np.bool_]] = {}
    for p, k in part._tree.within(points, np.full(n, 2 * ON)):
        for index in fv.distinct(k).tolist():
            near = fv.distinct(p[k == index])
            for leaf in leaves(part.steps[index].node):
                done = asked.setdefault(id(leaf), np.zeros(n, dtype=bool))
                rows = near[~done[near]]
                if not len(rows):
                    continue
                done[rows] = True
                found = leaf.locals(points[rows])
                given = found.normals.reshape(len(rows), -1, 3)
                used = (found.where == SURFACE)[:, None] & ~np.isnan(given[:, :, 0])
                normals = np.nan_to_num(given)
                unset = np.isnan(first[rows, 0]) & used.any(axis=1)
                first[rows[unset]] = normals[unset, np.argmax(used[unset], axis=1)]
                line = np.nan_to_num(first[rows])
                cos = np.abs(fv.dot(normals, line[:, None, :]))
                sin = fv.norm(np.cross(normals, line[:, None, :]), axis=2)
                count[rows] += used.sum(axis=1)
                apart[rows] = np.maximum(
                    apart[rows], np.where(used, 1.0 - cos, 0.0).max(axis=1, initial=0.0)
                )
                spread[rows] = np.maximum(
                    spread[rows], np.where(used, sin, 0.0).max(axis=1, initial=0.0)
                )
    return (count >= 2) & (apart <= _THROUGH), np.nan_to_num(first), spread


#: Two mixes of a step's number, summed and xor-ed over a point's steps: its set's signature.
_SET_MIX = (np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD6E8FEB86659FD93))


def _step_sets(
    point_of: NDArray[np.int64],
    step_of: NDArray[np.int64],
    rows: NDArray[np.int64],
    allowed: NDArray[np.bool_],
    n: int,
) -> tuple[NDArray[np.int64], list[tuple[int, ...]]]:
    """Each row's steps (the ``allowed`` ones among those near it), as a group: which group each row is in, and each group's steps, ascending.

    Rows are told apart by a signature of their sets (two mixes of each
    step's number, summed and xor-ed, and how many), then each row's steps
    are checked one by one against those of the row its group was taken
    for; should two different sets share a signature, they are grouped
    exactly after all. The grouping is exact either way.
    """
    slot = np.full(n, -1, dtype=np.int64)
    slot[rows] = np.arange(len(rows))
    keep = (slot[point_of] >= 0) & allowed[step_of]
    width = max(len(allowed), 1)
    key = fv.distinct(slot[point_of[keep]] * width + step_of[keep])
    row_of, step = key // width, key % width  # by row, then step
    count = np.bincount(row_of, minlength=len(rows))
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64)
    mixed = step.astype(np.uint64) + np.uint64(1)
    sums = np.zeros(len(rows), dtype=np.uint64)
    xors = np.zeros(len(rows), dtype=np.uint64)
    np.add.at(sums, row_of, mixed * _SET_MIX[0])
    np.bitwise_xor.at(xors, row_of, (mixed * _SET_MIX[1]) ^ (mixed >> np.uint64(3)))
    table = np.stack([sums, xors, count.astype(np.uint64)], axis=1)
    _, first, group = np.unique(table, axis=0, return_index=True, return_inverse=True)
    group = group.reshape(-1).astype(np.int64)
    # Each step of each row against the same place in its group's first row.
    offset = np.arange(len(step)) - start[row_of]
    theirs = step[start[first[group[row_of]]] + offset]
    if not np.array_equal(theirs, step):
        sets = [
            tuple(step[start[k] : start[k] + count[k]].tolist())
            for k in range(len(rows))
        ]
        found: dict[tuple[int, ...], int] = {}
        group = np.array(
            [found.setdefault(t, len(found)) for t in sets], dtype=np.int64
        )
        return group, list(found)
    return group, [
        tuple(step[start[k] : start[k] + count[k]].tolist()) for k in first.tolist()
    ]


def _groups(sorted_rows: NDArray[np.int64]) -> Iterator[tuple[int, int, int]]:
    """Each distinct row of a sorted array, with the range of positions it takes."""
    if not len(sorted_rows):
        return
    cuts = np.flatnonzero(np.diff(sorted_rows)) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(sorted_rows)]])
    for start, end in zip(starts, ends, strict=True):
        yield int(sorted_rows[start]), int(start), int(end)


def _meet(pieces: Sequence[Patch], x: Array, rounds: int = 200) -> Array | None:
    """A point on every one of the pieces near ``x`` (where two meet, an edge; three, a corner), by projecting onto each in turn; None if they don't all meet near it."""
    q = np.asarray(x, dtype=float)
    for _ in range(rounds):
        q_next = q
        for piece in pieces:
            q_next = piece.foot(q_next)
        if float(fv.norm(q_next - q)) <= 1e-13 * (1 + float(fv.norm(q))):
            q = q_next
            break
        q = q_next
    # On the last piece by making; on the others only where they meet there.
    if any(float(fv.norm(piece.foot(q) - q)) > 10 * ON for piece in pieces[:-1]):
        return None
    return q


#: The most steps :func:`_meet_steeply` takes.
_STEEP_ROUNDS = 60


def _meet_steeply(first: Patch, second: Patch, x: Array) -> Array | None:
    """A point on both pieces near ``x`` where they meet at a small angle; None if they don't meet near it.

    Projecting onto each in turn (:func:`_meet`) closes the gap each round
    only by the square of the cosine of the angle between them: where a
    hole through everything behind it grazes a tube's side, the wall
    between thinning to an edge, two hundred rounds leave it far from both,
    or a few billionths of a millimetre off the first, in the air beside
    the edge, where the tips of the window it cuts in the side are nearly
    tangent (generated part 1880). Each step here goes instead to the point nearest the last on the
    line where the two pieces' tangent planes at its feet meet (their
    normals the ways to it from its feet), as Newton's method does, and the
    point found is on both. A foot the point is already on keeps the normal
    last found there; a point on a piece with none found yet goes first to
    the other (a built point on a pocket's floor, at the tip of the window a
    leaning hole cuts in it: generated part 5035); two pieces parallel
    where it is don't meet there.
    """
    q = np.asarray(x, dtype=float)
    ways: list[Array | None] = [None, None]
    for _ in range(_STEEP_ROUNDS):
        feet = (first.foot(q), second.foot(q))
        gaps = []
        for k, foot in enumerate(feet):
            off = q - foot
            gap = float(fv.norm(off))
            if gap > 1e-12 * (1 + float(fv.norm(q))):
                ways[k] = off / gap
            gaps.append(gap)
        if max(gaps) <= ON:
            break
        a, b = ways
        if a is None or b is None:
            # On one piece and no way to it known yet: onto the other first, to come off it.
            q = feet[1] if a is None else feet[0]
            continue
        c = float(fv.dot(a, b))
        apart = 1.0 - c * c
        if apart <= 1e-12:
            return None
        s, t = float(fv.dot(a, q - feet[0])), float(fv.dot(b, q - feet[1]))
        q = q - ((s - c * t) / apart) * a - ((t - c * s) / apart) * b
    q = second.foot(q)
    if float(fv.norm(first.foot(q) - q)) > 10 * ON:
        return None
    return q


#: How far off a piece its normal there is read, and the most steps :func:`_corner_steeply` takes.
_BESIDE, _CORNER_ROUNDS = 1e-4, 30


def _corner_steeply(pieces: Sequence[Patch], x: Array) -> Array | None:
    """The corner of three pieces near ``x``, two of them at a small angle; None if they don't meet near it.

    Each step goes to where the three's tangent planes meet, as Newton's
    method does (:func:`_meet_steeply`, for an edge). Two holes that all but
    touch where they come out of a cone, their walls three degrees apart
    there, leave the tips of the cone between them: projected onto in turn,
    two hundred times, the tip was still a billionth of a millimetre in one
    of them (a fuzz's: V2-stage4b-0c.md 3.5, revision 28, step 4's
    eighty-first part).
    """
    q = np.asarray(x, dtype=np.float64)
    for _ in range(_CORNER_ROUNDS):
        feet = [piece.foot(q) for piece in pieces]
        ways = []
        for piece in pieces:  # its normal, from beside it: along the axis that comes off it the most
            beside = q + _BESIDE * np.eye(3)
            offs = [p - piece.foot(p) for p in beside]
            gaps = [float(fv.norm(off)) for off in offs]
            k = int(np.argmax(gaps))
            if not gaps[k] > 0.1 * _BESIDE:
                return None
            ways.append(offs[k] / gaps[k])
        a, b, c = ways
        square = float(fv.dot(a, np.cross(b, c)))
        if abs(square) < 1e-6:
            return None
        s, t, r = (float(fv.dot(way, foot - q)) for way, foot in zip(ways, feet, strict=True))
        step = (s * np.cross(b, c) + t * np.cross(c, a) + r * np.cross(a, b)) / square
        q = q + step
        if float(fv.norm(step)) <= 1e-13 * (1 + float(fv.norm(q))):
            break
    return q if max(float(fv.norm(piece.foot(q) - q)) for piece in pieces) <= ON else None


# ----------------------------------------------------------------------
# Along lines, and round circles
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class Along:
    """The part along each of many segments: where each meets a surface, and what lies between.

    Segment ``i``'s crossings are ``t[start[i]:start[i + 1]]``, in order
    (distances along it, from 0 to its length), each with the part's side
    there (``at``). Its open pieces are ``pieces[start[i] + i : start[i + 1]
    + i + 1]``, one more than its crossings: the piece before the first
    crossing, between each two, and after the last, each with the one side
    that holds all along it (except, beside a place where the line only
    grazes a surface, for the points within
    :data:`~forge_checks.shapes.ON` of it there).
    """

    t: Array
    at: NDArray[np.int8]
    pieces: NDArray[np.int8]
    start: NDArray[np.int64]


def _places(
    part: Oracle, origins: Array, directions: Array, lengths: Array
) -> tuple[NDArray[np.int64], Array]:
    """Every place each segment meets a surface of a solid of a step near it, in order along each: (segment, distance along it).

    Places nearer each other than twice :data:`~forge_checks.shapes.ON` are one.
    """
    held_by = part._compiled
    if held_by is not None:
        return held_by.places(origins, directions, lengths)
    lines_of: list[NDArray[np.int64]] = []
    ts_of: list[Array] = []
    rays_all, steps_all = [], []
    for rays, steps in part._tree.along(origins, directions, 1e-6, lengths):
        rays_all.append(rays)
        steps_all.append(steps)
    if rays_all:
        ray_of, step_of = np.concatenate(rays_all), np.concatenate(steps_all)
        order = np.lexsort((ray_of, step_of))
        ray_of, step_of = ray_of[order], step_of[order]
        for _, first, last in _groups(step_of):
            rows = ray_of[first:last]
            for leaf, lo, hi in leaves_within(part.steps[int(step_of[first])].node):
                near = rows[reached(np.asarray(lo) - 1e-6, np.asarray(hi) + 1e-6, origins[rows], directions[rows],
                                    lengths[rows] + 1e-6)]  # fmt: skip
                if not len(near):
                    continue
                found = leaf.crossings(origins[near], directions[near])
                line, column = np.nonzero(np.isfinite(found))
                t = found[line, column]
                keep = (t >= 0) & (t <= lengths[near[line]])
                lines_of.append(near[line[keep]])
                ts_of.append(t[keep])
    line = np.concatenate(lines_of) if lines_of else np.zeros(0, dtype=np.int64)
    t = np.concatenate(ts_of) if ts_of else np.zeros(0)
    order = np.lexsort((t, line))
    line, t = line[order], t[order]
    # Places nearer each other than twice ON are one: the first of them.
    apart = np.ones(len(t), dtype=bool)
    apart[1:] = (line[1:] != line[:-1]) | (t[1:] - t[:-1] > 2 * ON)
    line, t = line[apart], t[apart]
    return line, t


def _along(
    part: Oracle,
    origins: Array,
    directions: Array,
    lengths: Array,
    *,
    air_only: bool = False,
) -> Along:
    """Every place each segment meets a surface of a solid of a step near it, and each piece and place between settled exactly.

    The side of the part changes along a line only where the line meets the
    surface of one of the steps' solids (:meth:`~forge_checks.shapes.Solid.crossings`),
    so one point in each open piece between those places settles the whole
    piece, and each place is settled on its own: where the pieces either side
    of it differ (in and out), it is on the part's surface; where they are the
    same, it may be on the surface (where two solids only touch) or not (a
    hole's floor in the plate's far face, where the hole runs on into the air
    below): it is classified. Places nearer each other than twice
    :data:`~forge_checks.shapes.ON` are one place.

    ``air_only``: classify the places only on segments whose pieces are all
    air (asking whether a segment is air all along); on the others, a place
    is left as the pieces either side of it say.
    """
    origins = np.asarray(origins, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)
    n = len(origins)
    if (
        origins.shape != (n, 3)
        or directions.shape != (n, 3)
        or lengths.shape != (n,)
        or not (np.all(np.isfinite(origins)) and np.all(np.isfinite(directions)))
        or np.any(~(lengths >= 0))
        or np.any(~np.isfinite(lengths))
    ):
        raise ValueError(
            "segments are finite: origins and directions (n, 3), lengths (n,) of 0 or more"
        )
    if np.any(np.abs(fv.norm(directions, axis=1) - 1.0) > 1e-12):
        raise ValueError("a segment's direction is a unit vector")
    line, t = _places(part, origins, directions, lengths)
    count = np.bincount(line, minlength=n)
    start = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
    # Each piece's ends: 0, the places in order, the length.
    piece_start = start + np.arange(n + 1)
    lo = np.empty(len(t) + n)
    hi = np.empty(len(t) + n)
    first_piece = piece_start[:-1]
    last_piece = piece_start[1:] - 1
    lo[first_piece] = 0.0
    hi[last_piece] = lengths
    # The places, in order, end one piece and start the next.
    owner = np.repeat(np.arange(n), count)
    place_piece = piece_start[owner] + (np.arange(len(t)) - start[owner])
    hi[place_piece] = t
    lo[place_piece + 1] = t
    piece_line = np.repeat(np.arange(n), count + 1)
    middle = origins[piece_line] + ((lo + hi) / 2)[:, None] * directions[piece_line]
    pieces = part.classify(middle) if len(middle) else np.zeros(0, dtype=np.int8)
    before, after = pieces[place_piece], pieces[place_piece + 1]
    at = np.full(len(t), Side.ON, dtype=np.int8)
    unknown = (before == Side.UNKNOWN) | (after == Side.UNKNOWN)
    at[unknown & (before != after)] = Side.UNKNOWN
    ask = (before == after) | (before == Side.ON) | (after == Side.ON)
    if air_only:
        solid = np.zeros(n, dtype=bool)
        solid[piece_line[pieces != Side.OUT]] = True
        ask &= ~solid[owner]
    if ask.any():
        where = origins[owner[ask]] + t[ask][:, None] * directions[owner[ask]]
        at[ask] = part.classify(where)
    return Along(t, at, pieces, start)


def _around(part: Oracle, centre: Array, u: Array, v: Array, radius: float) -> Array:
    """Every place a circle meets the surface of a solid of a step near it (:meth:`~forge_checks.shapes.Solid.circle_crossings`), in order.

    Between two of them the part's side doesn't change round the circle, nor
    does what it is just off it: a circle that runs along a face (a rim's
    edge in the face round it) passes onto or off it only where it crosses
    the surface of another piece. Places nearer each other than twice
    :data:`~forge_checks.shapes.ON` round the circle are one place.
    """
    centre, u, v = (np.asarray(x, dtype=np.float64) for x in (centre, u, v))
    if (
        any(x.shape != (3,) or not np.all(np.isfinite(x)) for x in (centre, u, v))
        or not (math.isfinite(radius) and radius > 0)
        or abs(float(fv.norm(u)) - 1) > 1e-12
        or abs(float(fv.norm(v)) - 1) > 1e-12
        or abs(float(fv.matmul(u, v))) > 1e-12
    ):
        raise ValueError(
            "a circle has a finite centre, square unit axes and a radius above 0"
        )
    held_by = part._compiled
    if held_by is not None:
        return held_by.around(centre, u, v, radius)
    seen: set[int] = set()
    found: list[Array] = []
    # Every step whose box comes within the circle's radius of its centre (and a hair more).
    for _, steps in part._tree.within(centre[None, :], np.array([radius + 1e-6])):
        for k in fv.distinct(steps).tolist():
            for leaf in leaves(part.steps[k].node):
                if id(leaf) not in seen:
                    seen.add(id(leaf))
                    found.append(leaf.circle_crossings(centre, u, v, radius))
    a = np.sort(np.concatenate(found)) if found else np.zeros(0)
    apart = np.ones(len(a), dtype=bool)
    apart[1:] = a[1:] - a[:-1] > 2 * ON / radius
    return np.asarray(a[apart])


# ----------------------------------------------------------------------
# Volume and topology
# ----------------------------------------------------------------------
def _fold(
    part: Oracle,
    points: Array,
    form: str,
    reach: float | Array,
    enough: float = math.inf,
) -> Array:
    """The steps' bounds folded in order: negative inside the form, positive outside, 1-Lipschitz.

    Only steps within ``reach`` of a point are folded for it: a step farther
    off doesn't touch the ball of that radius round it, so the answer about
    that ball is the same. With ``enough``, the steps far from a point are
    bounded by their boxes alone there (see :func:`~forge_checks.csg.bound`):
    still a bound, its sign exact and its size at most the distance to the
    surface, but not 1-Lipschitz.
    """
    n = len(points)
    value = np.full(n, _INF)
    radius = np.broadcast_to(np.asarray(reach, dtype=float), (n,)).copy()
    held_by = part._compiled
    if held_by is not None:
        return held_by.fold(points, form == OUTER, radius, enough)
    rows_all, steps_all = [], []
    for rows, steps in part._tree.within(points, radius):
        rows_all.append(rows)
        steps_all.append(steps)
    if not rows_all:
        return value
    rows_of, step_of = np.concatenate(rows_all), np.concatenate(steps_all)
    order = np.lexsort((rows_of, step_of))
    rows_of, step_of = rows_of[order], step_of[order]
    cuts = np.flatnonzero(np.diff(step_of)) + 1
    for chunk in np.split(np.arange(len(step_of)), cuts):
        if not len(chunk):
            continue
        step = part.steps[int(step_of[chunk[0]])]
        if step.form not in (BOTH, form):
            continue
        rows = rows_of[chunk]
        b = bound(step.node, points[rows], enough)
        value[rows] = (
            np.minimum(value[rows], b) if step.adds else np.maximum(value[rows], -b)
        )
    return value


def _cells(lo: Array, hi: Array, size: float) -> tuple[Array, float]:
    counts = np.maximum(np.ceil((hi - lo) / size).astype(np.int64), 1)
    axes = [lo[k] + (np.arange(counts[k]) + 0.5) * size for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid, size


#: Cells looked at together when counting volume: enough for NumPy, few enough for memory.
_CELLS = 1 << 18
_EIGHTHS = np.array(
    [[dx, dy, dz] for dx in (-1, 1) for dy in (-1, 1) for dz in (-1, 1)],
    dtype=np.float64,
)


def _volume(part: Oracle, rel: float, budget: int) -> Interval:
    """The volume of each form, by cells.

    A cell whose centre's folded bound is beyond its half-diagonal is wholly in
    the form or wholly out of it (the bound is no more than the distance to
    the form's surface); the others are
    split in eight, level by level, until what they leave unknown is below
    ``rel`` of what is known to be in, or the budget of cells is spent. The
    cells are worked in batches, so memory stays bounded however many there
    are. The interval runs from the inner form's least to the outer form's
    most: it holds the part's volume, whatever the shape is where it is known
    only between limits.
    """
    lo, hi = np.array(part.lo) - 1e-6, np.array(part.hi) + 1e-6
    ends = []
    for form in (INNER, OUTER):
        size = float(max(hi - lo)) / 8
        unsure, _ = _cells(lo, hi, size)
        inside, spent = 0.0, 0
        while True:
            half = size * math.sqrt(3) / 2
            kept = []
            for start in range(0, len(unsure), _CELLS):
                centres = unsure[start : start + _CELLS]
                f = _fold(part, centres, form, half, half)
                inside += float((f < -half).sum()) * (size * size * size)
                kept.append(centres[np.abs(f) <= half])
            spent += len(unsure)
            unsure = np.concatenate(kept) if kept else np.zeros((0, 3))
            unknown = len(unsure) * (size * size * size)
            if unknown <= rel * max(inside, 1e-300) or spent + 8 * len(unsure) > budget:
                ends.append((inside, inside + unknown))
                break
            size /= 2
            unsure = _split(unsure, size)
    return Interval(ends[0][0], ends[1][1])


def _split(centres: Array, size: float) -> Array:
    """Each cell's eight children (their side ``size``), made a batch at a time."""
    parts = [
        (
            centres[start : start + _CELLS, None, :] + _EIGHTHS[None, :, :] * (size / 2)
        ).reshape(-1, 3)
        for start in range(0, len(centres), _CELLS)
    ]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


#: The most grid points a void count looks at, on each of its grids.
_GRID = 16_000_000
#: Grid lines settled together when counting voids.
_LINES = 4096
#: How near (in grid steps, along each axis) a void's air may come to other air before the count is looked at again more finely.
_NEAR = 2
#: How many times the void count's grid is made finer before the count is given up.
_FINER = 3


def _topology(part: Oracle, resolution: float | None) -> ExpectedTopology:
    """One solid, by the definitions (a cut that would cut the part in two is a CAN'T); its sealed voids (:func:`_voids`);
    and its Euler number, which says its through-holes (:func:`_euler`)."""
    voids, unseen = _voids(part, resolution)
    count, sure, untold = _euler(part)
    return ExpectedTopology(1, voids, count, tuple(why for why in (unseen, untold) if why), sure)


def _euler(part: Oracle) -> tuple[int | None, bool, str]:
    """The part's Euler number, told from its own shape (:mod:`.euler`; V2-stage4b-0d1.md, 15), and whether it is sure;
    None, and why, where it isn't told.

    Where a rounding, a bevel or a thread is only bounded, the number is the
    one that the part has without it and those made after it: each is made at
    the part's surface, and is no passage and no hollow (:attr:`Step.finish`).
    It is sure where both forms of what bounds the part have it too, and
    nothing else comes by there (:func:`_plain_about`).
    None of these is enough alone: a rounding wholly taken off at a box's
    corners, or not at all, can leave a passage in both forms where the part
    has none; a post's rounded edges may uncover a letter's groove under it;
    a thread's groove may break into one.
    """
    lo, hi = part.lo, part.hi
    steps = [(s, _wider(s.node, frozenset(z for z in s.zones if isinstance(z, Ball))) if s.zones else s.node) for s in part.steps]
    bounded = {(s.item, s.copy) for s in part.steps if s.form != BOTH}
    first = next((k for k, s in enumerate(part.steps) if (s.item, s.copy) in bounded), len(steps))

    def told(form: str, plain: bool = False) -> int:
        return euler([(node, s.adds) for k, (s, node) in enumerate(steps)
                      if s.form in (BOTH, form) and not (plain and s.finish and k >= first)], lo, hi)  # fmt: skip

    found: list[int | None] = []
    said = ""
    for form, plain in ((INNER, True), (INNER, False), (OUTER, False)) if bounded else ((INNER, False),):
        try:
            found.append(told(form, plain))
        except NotToldError as why:
            found.append(None)
            said = said or f"through-holes are not counted yet: {why}"
    if found[0] is None:
        return None, False, said
    return found[0], all(x == found[0] for x in found) and _plain_about(part), ""


def _plain_about(part: Oracle) -> bool:
    """Whether nothing comes by where the part is only bounded but what its edges are of and one body more: no cut, no
    other body."""
    for bounded in part.steps:
        for zone in (bounded.zones or (bounded,)) if bounded.form != BOTH else ():
            by = [s for s in part.steps if not s.finish and s.item not in bounded.of
                  and all(s.lo[k] <= zone.hi[k] and zone.lo[k] <= s.hi[k] for k in range(3))]  # fmt: skip
            if len(by) > 1 or any(not s.adds and not s.hollow for s in by):
                return False
    return True


#: How much wider the balls are taken within which a rounding is only bounded, for the Euler number: so none of them lies
#: just against another, or against a face (two corners' along an edge as long as both reach).
_WIDER = 1.00173


def _wider(node: Node, balls: frozenset[Node]) -> Node:
    """A step's shape, ``balls`` of it wider: what bounds the part bounds it still, less closely."""
    if isinstance(node, Ball):
        return Ball(node.centre, node.r * _WIDER, node.pole, node.cap) if node in balls else node
    if isinstance(node, Union | Inter):
        return type(node)(tuple(_wider(p, balls) for p in node.parts))
    if isinstance(node, Minus):
        return Minus(_wider(node.whole, balls), _wider(node.less, balls))
    return node


def _voids(part: Oracle, resolution: float | None) -> tuple[int | None, str]:
    """How many sealed voids the part has; None, and why, where they aren't counted.

    The voids are counted on a grid. Neighbouring grid points are joined only
    where the part along the grid line between them is air all the way
    (:meth:`Oracle.along`), so a wall however thin keeps them apart, and a
    cut that runs on into air (a hole's floor in the plate's far face, a vent
    into a hollow) joins them. The air the grid's border reaches is the
    outside; the rest of the air is in sealed voids, counted as the pieces it
    makes.

    The grid is a quarter of the narrowest thing that makes air (a cut, a
    bore, a hollow; not a rounding) or finer, so each has grid points all
    along it. What it can't see is air finer than it: where later items fill
    a cut but for a sliver, or two cuts only just meet. So the part's
    surface is covered to the grid's step (:func:`_seeds`), and a point just
    off each covering point, in the air, is a **seed**: every piece of air
    has seeds round it, however small, unless it is narrower than the
    covering's finest cells everywhere (:data:`_SEED_FINEST` of the step).
    Each seed must be joined by a straight
    line all in air to a grid point near it, and where the air in front of
    seeds is thin (a passage), seeds of two pieces of air near each other
    must be joined by a straight line, or the count is not made: so no
    piece of air and no passage between two goes unseen (:func:`_join_seeds`).

    The count also stands only if no grid line meets air that no grid point
    is in, and no void's air comes within :data:`_NEAR` steps of other air
    (or of letters or a region, whose shape isn't known) anywhere; otherwise
    it is made again on a grid twice as fine, up to :data:`_FINER` times,
    and then left unchecked with the reason. It is made on two grids, the
    second moved half a step along each axis, and the two must agree. Where a
    void's air runs straight into what isn't known (a closed hollow's corner, inside
    one of its body's where three roundings meet), no finer grid parts the two:
    it is left unchecked at once (a plain hollow box, every edge rounded, took
    ten minutes to be left so).

    Most parts have none, and are shown to by the seeds alone, on no grid:
    every seed is joined to the open, outside the part, by straight lines all
    in air (:func:`_all_open`). So is a part a grid fine enough would be too
    large for.
    """
    size = resolution if resolution is not None else _grid_step(part)
    lo, hi = np.array(part.lo), np.array(part.hi)
    reason = ""
    few = _few_seeds(part, resolution)
    if few is not None and _all_open(part, few):
        return 0, ""
    del few
    for _ in range(_FINER + 1):
        counts = np.ceil((hi - lo) / size).astype(np.int64) + 5
        if int(np.prod(counts)) > _GRID:
            if reason:
                reason += f"; a grid of {size:.3g} mm would be too large"
            else:
                reason = (
                    f"the part is too large to count its voids on a {size:.3g} mm grid"
                )
            break
        found = []
        seeds = _Once(functools.partial(_seeds, part, size))
        for shift in (0.371, 0.871):
            try:
                voids, why = _voids_on_grid(part, size, lo - 2 * size + shift * size, counts, seeds)
            except _NoFinerError as said:
                return None, str(said)
            if why:
                reason = why
                break
            found.append(voids)
        else:
            if found[0] == found[1]:
                return found[0], ""
            reason = (
                f"two grids of {size:.3g} mm, half a step apart, count {found[0]} and "
                f"{found[1]} voids"
            )
        size /= 2
    return None, reason


def _grid_step(part: Oracle) -> float:
    """A quarter of the narrowest thing that makes air, and at most a hundredth of the part's size (:func:`_steps`)."""
    everywhere, there = _steps(part)
    return min([everywhere, *(size for _, size in there)])


def _steps(part: Oracle) -> tuple[float, list[tuple[Solid, float]]]:
    """A hundredth of the part's size, and a quarter of how narrow each thing that makes air is, where that is less.

    Roundings and chamfers don't count: what they take away lies along
    edges, beside air already there, and opens no way between two pieces of
    air the grid doesn't find (if one does, the checks of
    :func:`_voids_on_grid` see the air the grid misses, and the count is
    made again finer).
    """
    extent = float(max(np.array(part.hi) - np.array(part.lo)))
    narrow = [(leaf, _width(leaf) / 4) for step in part.steps if not step.finish for leaf in _air(step)]
    return max(extent / 100, 1e-3), [(leaf, max(size, 1e-3)) for leaf, size in narrow if size < extent / 100]


def _air(step: Step) -> Iterator[Solid]:
    """The solids that make air: a cut's, and what a body takes out of itself (a tube's bore, a hollow)."""
    if not step.adds:
        yield from leaves(step.node)
        return

    def taken(node: Node, away: bool) -> Iterator[Solid]:
        if isinstance(node, Solid):
            if away:
                yield node
        elif isinstance(node, (Union, Inter)):
            for p in node.parts:
                yield from taken(p, away)
        else:
            yield from taken(node.whole, away)
            yield from taken(node.less, not away)

    yield from taken(step.node, False)


def _width(solid: Solid) -> float:
    """How narrow a solid is at its narrowest, across any direction (infinite for an endless one)."""
    if isinstance(solid, Prism):
        return min(_width2d(solid.shape), solid.t1 - solid.t0)
    if isinstance(solid, Frustum):
        return min(2 * max(solid.r0, solid.r1), solid.t1 - solid.t0)
    if isinstance(solid, Torus):
        return 2 * (solid.r + min(solid.big, 0.0))  # its centre across the axis: a barrel, as wide as its middle
    if isinstance(solid, (Ball, Round, Pipe)):
        return 2 * solid.r
    return _INF


def _width2d(shape: Shape2D) -> float:
    if isinstance(shape, Letters2D):
        return shape.finest
    if isinstance(shape, Disc):
        return 2 * shape.r
    if isinstance(shape, RoundRect):
        return 2 * min(shape.h1, shape.h2)
    if isinstance(shape, Polygon):
        # A convex polygon's width: across from each side, the farthest corner.
        pts = np.array(shape.corners)
        least = _INF
        for k in range(len(pts)):
            a, b = pts[k], pts[(k + 1) % len(pts)]
            n = np.array([b[1] - a[1], a[0] - b[0]]) / float(fv.norm(b - a))
            least = min(least, float(np.max(np.abs(fv.matmul(pts - a, n)))))
        return least
    return float(min(np.array(shape.hi) - np.array(shape.lo)))


@dataclass(frozen=True)
class _Seeds:
    """Points just off the part's surface, in the air, all over it, each with the way out of the part there."""

    points: Array
    normals: Array
    #: How far apart two seeds on one wall may be, at most, with no seed between them.
    spacing: float
    #: Whether the air in front of each is thin (it ends within the spacing along its normal): 1, -1 if not, 0 not asked.
    ahead: NDArray[np.int8]

    def thin(self, part: Oracle, rows: NDArray[np.int64]) -> NDArray[np.bool_]:
        """Whether the air in front of each of ``rows`` is thin, each asked once for all the grids."""
        new = rows[self.ahead[rows] == 0]
        if len(new):
            clear = _clear(part, self.points[new], self.points[new] + self.spacing * self.normals[new])
            self.ahead[new] = np.where(clear, -1, 1)
        return np.asarray(self.ahead[rows] == 1)


#: The surface is covered for seeds to this many grid steps, and its finest cells this part of one; to this many where
#: every piece of air needs only one of them (:func:`_all_open`).
_SEED_RADIUS, _SEED_FINEST, _OPEN_RADIUS = 2.0, 0.25, 8.0
#: The surface is covered so finely everywhere where nothing that makes air is narrower than four of these shares of the
#: part's size; else so finely as the narrower ones ask by them alone. And the most points there may be.
_OPEN_SHARE, _MOST_SEEDS = 1e-3, 4_000_000


def _seeds(part: Oracle, size: float) -> _Seeds:
    """Seeds for a grid of ``size``: a point :data:`OFF` out from each point covering the part's surface.

    Every point of the part's surface is within the covering's radius of a
    covering point (but within its finest cells of where two surfaces
    meet), so two seeds on one wall with none between them are at most
    twice the radius and finest cells apart.
    """
    cover = part.coverage(_SEED_RADIUS * size, _SEED_FINEST * size)
    spacing = 2 * (_SEED_RADIUS + _SEED_FINEST) * size + 4 * OFF
    return _Seeds(cover.points + OFF * cover.normals, cover.normals, spacing, np.zeros(len(cover.points), np.int8))


def _few_seeds(part: Oracle, resolution: float | None) -> _Seeds | None:
    """Seeds enough to have one in every piece of air a grid (of a step of ``resolution``, or :func:`_grid_step`) would
    see (:func:`_all_open`): one on each surface in each cube that wide. None where they are too many.

    The cells beside where two surfaces meet are what finds a narrow piece of air: they are as fine as the narrowest
    asks everywhere on most parts; where that is less than :data:`_OPEN_SHARE` of the part's size, only round each such
    thing, by its own (a random part's tab with a hole 0.005 mm across asked for fifty million points all over a tube
    53 mm across, and gigabytes)."""
    lo, hi = np.array(part.lo), np.array(part.hi)
    there: list[tuple[Solid, float]] = []
    if resolution is not None:
        size = resolution
    else:
        everywhere, there = _steps(part)
        least = max(float(max(hi - lo)) * _OPEN_SHARE, 1e-3)
        size = max(min([everywhere, *(each for _, each in there)]), least)
        there = [(leaf, each) for leaf, each in there if each < size]
    boxes = []
    for leaf, each in there:
        (x0, y0, z0), (x1, y1, z1) = np.maximum(leaf.lo, lo - 1.0) - 2 * each, np.minimum(leaf.hi, hi + 1.0) + 2 * each
        if x0 < x1 and y0 < y1 and z0 < z1:  # else all of it is out in the air
            boxes.append((Box((float(x0), float(y0), float(z0)), (float(x1), float(y1), float(z1))), _SEED_FINEST * each))
    beside = Resolution(_SEED_FINEST * size, tuple(boxes))
    try:
        cover = _coverage(part, Resolution(_OPEN_RADIUS * size), _SEED_FINEST * size, beside=beside, most=_MOST_SEEDS)
    except _TooManyError:
        return None
    wide = beside.at(cover.points) / _SEED_FINEST
    cells = np.floor((cover.points - lo) / wide[:, None]).astype(np.int64) + 1
    first = _first_of_each(cover.surface, np.searchsorted(np.unique(wide), wide), *cells.T)
    points, normals = cover.points[first], cover.normals[first]
    return _Seeds(points + OFF * normals, normals, 2 * (_OPEN_RADIUS + 1.0) * size, np.zeros(len(points), np.int8))


def _first_of_each(*columns: NDArray[np.int64]) -> NDArray[np.int64]:
    """The first row of each kind there is, in their order: rows alike in every column (each of whole numbers, none less
    than nought by more than the rows are many)."""
    kind = np.zeros(len(columns[0]), dtype=np.int64)
    for column in columns:
        if len(column):
            column = column - column.min()
            _, kind = np.unique(kind * (int(column.max()) + 1) + column, return_inverse=True)
    return np.sort(np.unique(kind, return_index=True)[1])


#: Of the seeds left after the lines one way out, the share fewer that is worth another way, and how many ways in turn
#: may leave as many (a sealed void's seeds see out no way).
_WORTH, _NO_FEWER = 0.98, 3
#: Seeds left looked out from at a time; each this many ways spread all round it, at this many open seeds nearest it, and
#: at this many drawn from the open ones among those left, and as many from those seen so before.
_ASKED, _ROUND_IT, _NEAREST_OPEN, _AMONG = 8, 192, 32, 96
#: How many times in turn they may see out no way before the rest may be in a sealed void. How many of those left a time
#: must open, else each is joined to those next to it on its wall, by lines as short: what one of a wall's sees, all of
#: them do. To so many first, then, of so few left, to so many.
_STUCK, _QUICK, _NEXT_TO, _FEW_LEFT = 3, 0.1, (8, 64), 4_000
#: At most this many of the solids' axes are looked along.
_AXES = 9


@functools.cache
def _all_round(count: int) -> Array:
    """Unit vectors spread evenly all round (a Fibonacci lattice)."""
    k = np.arange(count) + 0.5
    z = 1.0 - 2.0 * k / count
    turn = math.pi * (3.0 - math.sqrt(5.0)) * k
    across = np.sqrt(1.0 - z * z)
    return np.stack([across * fv.cos(turn), across * fv.sin(turn), z], axis=1)


def _all_open(part: Oracle, seeds: _Seeds) -> bool:
    """Whether every seed is joined to the open by straight lines all in air: so every piece of air is, and the part has
    no sealed void. False where some aren't shown to be.

    A seed outside the part's box is in the open. The rest are looked out from in a straight line, out of the part along
    their own normal, then along the axes of the part and of its solids; then a few of those left are looked out from
    all round, at the open ones nearest them and among the ones left, and, where they are open so, looked at from all
    the others left (a hole's floor round a corner, a hollow with a hole through a wall: what sees it is open with it).

    Every hollow must have some of its air known, and seen so: a hollow all within what roundings leave unknown is the
    grid's to say (:func:`_voids_on_grid`).
    """
    points, lo, hi = seeds.points, np.array(part.lo), np.array(part.hi)
    far = float(fv.norm(hi - lo)) + 1.0
    open_ = np.any((points < lo - ON) | (points > hi + ON), axis=1)
    left = np.flatnonzero(~open_)
    left = left[part.classify(points[left]) == Side.OUT]
    for hollow, _ in _open_hollows(part):
        a, b = (np.asarray(end, dtype=np.float64) for end in (hollow.lo, hollow.hi))
        near = left[fv.in_box(points[left], a, b)]
        if not any(bool(np.any(bound(hollow, points[near[k : k + _LINES_AT_ONCE]], ON) < -ON))
                   for k in range(0, len(near), _LINES_AT_ONCE)):  # fmt: skip
            return False
    kept = 0
    for k, way in enumerate(_ways_out(part)):
        lines = seeds.normals[left] if way is None else np.broadcast_to(way, (len(left), 3))
        out = _clear(part, points[left], points[left] + far * lines)
        open_[left[out]] = True
        kept = 0 if int((~out).sum()) <= _WORTH * len(left) else kept + 1
        left = left[~out]
        if k >= 6 and kept >= _NO_FEWER:
            break
    within = left  # what isn't seen out of along an axis: a hollow's, and what is round a corner
    wall, joins, helped, stuck = np.arange(len(points), dtype=np.int64), list(_NEXT_TO), len(left) < _FEW_LEFT // 4, 0
    draws = fv.Draws(len(points))
    while len(left):
        some = left[draws.uniform(0.0, len(left), (_ASKED,)).astype(np.int64)]
        some = some[_seen_out(part, points, some, np.flatnonzero(open_), left, within[open_[within]], far, draws)]
        out = np.zeros(len(left), dtype=bool)
        for one in fv.distinct(some):
            rest = np.flatnonzero(~out)
            out[rest] = _clear(part, points[left[rest]], np.broadcast_to(points[one], (len(rest), 3)))
        out |= np.isin(wall[left], fv.distinct(wall[some])) | np.isin(wall[left], fv.distinct(wall[left[out]]))
        helped, stuck = helped or bool(len(some)), 0 if len(some) else stuck + 1
        open_[left[out]] = True
        slow, left = int(out.sum()) < _QUICK * len(left), left[~out]
        if not len(left) or not (slow if joins else stuck == _STUCK):
            continue
        if not joins or not helped or (len(joins) < len(_NEXT_TO) and len(left) > _FEW_LEFT):
            if stuck == _STUCK or not helped:
                return False
            continue
        one_, next_to = _nearest_points(points, left, joins.pop(0), seeds.spacing)
        clear = _clear(part, points[one_], points[next_to])
        _join(wall, one_[clear], next_to[clear])
        wall, stuck = _roots(wall, np.arange(len(points), dtype=np.int64)), 0
        out = np.isin(wall[left], fv.distinct(wall[open_]))
        open_[left[out]] = True
        left = left[~out]
    return True


def _ways_out(part: Oracle) -> list[Array | None]:
    """The ways every seed is looked out from: its own normal's (None), then along the part's axes, and its solids'."""
    axes = {(1.0, 0.0, 0.0): None, (0.0, 1.0, 0.0): None, (0.0, 0.0, 1.0): None}
    for step in part.steps:
        for leaf in leaves(step.node):
            if isinstance(leaf, (Prism, Frustum)):
                w = leaf.frame.w
                axes[tuple(abs(x) for x in w) if max(map(abs, w)) > 1.0 - 1e-12 else w] = None  # type: ignore[index]
    return [None, *(np.array(axis) * sign for axis in list(axes)[:_AXES] for sign in (1.0, -1.0))]


def _seen_out(part: Oracle, points: Array, some: NDArray[np.int64], seen: NDArray[np.int64], left: NDArray[np.int64],
              before: NDArray[np.int64], far: float, draws: fv.Draws) -> NDArray[np.bool_]:  # fmt: skip
    """Whether each of ``some`` seeds sees out of the part, or an open one (``seen``: those nearest it; those among the
    ones ``left``; those seen so ``before``)."""
    among = seen[fv.in_box(points[seen], points[left].min(axis=0) - ON, points[left].max(axis=0) + ON)]
    starts, ends = [], []
    for one in some.tolist():
        gap = points[seen] - points[one]
        near = seen[np.argsort(fv.dot(gap, gap), kind="stable")[:_NEAREST_OPEN]]
        drawn = [rows[draws.uniform(0.0, len(rows), (_AMONG,)).astype(np.int64)] for rows in (among, before) if len(rows)]
        ends.append(np.concatenate([points[one] + far * _all_round(_ROUND_IT), points[near], *(points[rows] for rows in drawn)]))
        starts.append(np.broadcast_to(points[one], ends[-1].shape))
    clear = _clear(part, np.concatenate(starts), np.concatenate(ends)).reshape(len(some), -1)
    return np.asarray(clear.any(axis=1))


#: Lines asked about at a time (each line's crossings with every solid near it are held at once).
_LINES_AT_ONCE = 32768


def _clear(part: Oracle, starts: Array, ends: Array) -> NDArray[np.bool_]:
    """Whether the part is air all along each straight line from a start to its end (both ends included)."""
    if len(starts) > _LINES_AT_ONCE:
        return np.concatenate([
            _clear(part, starts[k : k + _LINES_AT_ONCE], ends[k : k + _LINES_AT_ONCE])
            for k in range(0, len(starts), _LINES_AT_ONCE)
        ])  # fmt: skip
    gap = ends - starts
    length = fv.norm(gap, axis=1)
    found = np.zeros(len(starts), dtype=bool)
    usable = length > 0
    if usable.any():
        rows = np.flatnonzero(usable)
        held_by = part._compiled
        if held_by is not None:
            air = held_by.air(starts[rows], gap[rows] / length[rows, None], length[rows])
            found[rows] = air == 1
            rows = rows[air == 2]
    if usable.any() and len(rows):
        along = _along(
            part,
            starts[rows],
            gap[rows] / length[rows, None],
            length[rows],
            air_only=True,
        )
        count = np.diff(along.start)
        piece_line = np.repeat(np.arange(len(rows)), count + 1)
        place_line = np.repeat(np.arange(len(rows)), count)
        blocked = np.zeros(len(rows), dtype=bool)
        blocked[piece_line[along.pieces != Side.OUT]] = True
        blocked[place_line[along.at != Side.OUT]] = True
        found[rows] = ~blocked
    if (~usable).any():
        found[~usable] = part.classify(starts[~usable]) == Side.OUT
    return found


def _open_hollows(part: Oracle) -> list[tuple[Node, bool]]:
    """What is surely cut out of each hollow, and whether the rest of it is known only within bounds (:func:`_hollows`:
    by its body's corners where roundings meet)."""
    bounded = {(s.item, s.copy) for s in part.steps if s.form == INNER and not s.adds}
    return [(s.node, (s.item, s.copy) in bounded) for s in part.steps if s.hollow and s.form == BOTH]


class _NoFinerError(Exception):
    """The voids can't be counted, and no finer grid could."""


class _Once[T]:
    """What is worked out only when it is asked for, and once."""

    def __init__(self, make: Callable[[], T]) -> None:
        self._make = make

    @functools.cached_property
    def found(self) -> T:
        return self._make()


def _voids_on_grid(
    part: Oracle,
    size: float,
    start: Array,
    counts: NDArray[np.int64],
    seeds: _Once[_Seeds] | None = None,
) -> tuple[int, str]:
    """The sealed voids on one grid, or why they can't be counted on it."""
    nx, ny, nz = (int(c) for c in counts)
    axes = [start[k] + np.arange(counts[k]) * size for k in range(3)]
    air = np.ones((nx, ny, nz), dtype=bool)
    unknown = np.zeros((nx, ny, nz), dtype=bool)
    joined: list[NDArray[np.bool_]] = []
    strays: list[Array] = []
    for axis in range(3):
        # The grid lines along this axis: one through each point of the other two.
        others = [k for k in range(3) if k != axis]
        n_along = int(counts[axis])
        across = np.stack(
            np.meshgrid(axes[others[0]], axes[others[1]], indexing="ij"), axis=-1
        ).reshape(-1, 2)
        sides = np.empty((len(across), n_along), dtype=np.int8)
        edges = np.empty((len(across), n_along - 1), dtype=bool)
        for first in range(0, len(across), _LINES):
            rows = slice(first, first + _LINES)
            origins = np.zeros((len(across[rows]), 3))
            origins[:, others[0]] = across[rows, 0]
            origins[:, others[1]] = across[rows, 1]
            origins[:, axis] = axes[axis][0]
            sides[rows], edges[rows], stray = _grid_line(
                part, origins, axis, n_along, size
            )
            strays.append(stray)
        # Back to (x, y, z) order.
        shape = [int(counts[k]) for k in others] + [n_along]
        sides3 = np.moveaxis(sides.reshape(shape), 2, axis)
        edges3 = np.moveaxis(edges.reshape([*shape[:2], n_along - 1]), 2, axis)
        air &= sides3 == Side.OUT
        unknown |= sides3 == Side.UNKNOWN
        joined.append(edges3)
    if not (
        air[0].all() and air[-1].all() and air[:, 0].all() and air[:, -1].all()
        and air[:, :, 0].all() and air[:, :, -1].all()
    ):  # fmt: skip
        raise AssertionError(
            "the void count's grid reaches past the part on every side"
        )
    for hollow, bounded in _open_hollows(part):
        # All of it, on this grid, within what the roundings of its body leave open, or where what is made after it may
        # fill it (a bevel round a ball's joint run into by what stands on the ball: its zone may be far wider than
        # it): whether it is a void isn't known.
        lo, hi = (np.asarray(end, dtype=np.float64) for end in (hollow.lo, hollow.hi))
        at = [np.flatnonzero((axes[k] >= lo[k]) & (axes[k] <= hi[k])) for k in range(3)]
        where = np.stack(np.meshgrid(*at, indexing="ij"), axis=-1).reshape(-1, 3)
        inside = []  # whether any of it is air for sure, and whether any isn't known
        for seen in (air, unknown):
            some = where[seen[where[:, 0], where[:, 1], where[:, 2]]]
            inside.append(any(bool(np.any(bound(hollow, start + some[k : k + _LINES_AT_ONCE] * size, ON) < -ON))
                              for k in range(0, len(some), _LINES_AT_ONCE)))  # fmt: skip
        if not inside[0] and (bounded or inside[1]):
            # A grid is a quarter of the narrowest hollow or finer: another would see little more, and cost minutes.
            raise _NoFinerError("a hollow lies, but for less than the grid sees, where roundings of its body meet, or "
                                "where a rounding made after it may reach, whose shape isn't given")  # fmt: skip
    # Runs along z of points joined through air are one node each; x and y join runs.
    joined[2] &= air[:, :, :-1] & air[:, :, 1:]
    begins = air.copy()
    begins[:, :, 1:] &= ~joined[2]
    numbered = np.cumsum(begins.reshape(-1)).reshape(air.shape) - 1
    run: NDArray[np.int64] = np.where(air, numbered, -1).astype(np.int64)
    runs = int(begins.sum())
    parent: NDArray[np.int64] = np.arange(runs, dtype=np.int64)
    for axis in (0, 1):
        edge = (
            joined[axis]
            & np.take(air, range(counts[axis] - 1), axis=axis)
            & np.take(air, range(1, counts[axis]), axis=axis)
        )
        a = np.take(run, range(counts[axis] - 1), axis=axis)[edge]
        b = np.take(run, range(1, counts[axis]), axis=axis)[edge]
        pairs = fv.distinct(np.minimum(a, b) * runs + np.maximum(a, b))
        _join(parent, pairs // runs, pairs % runs)
    # Air between grid points (a wedge where an overhang meets a face, a gap
    # between two items): joined to the grid points round it that a straight
    # line all in air reaches.
    stray = np.concatenate(strays)
    if len(stray):
        reached = _reach(part, stray, start, size, air)
        if reached is None:
            return 0, (
                f"air finer than the {size:.3g} mm grid that no straight line through air joins to "
                f"a grid point near it (a thin gap or a hollow narrower than the grid)"
            )
        which, cell = reached
        order = np.argsort(which, kind="stable")
        which, cell = which[order], cell[order]
        a = run[cell[:, 0], cell[:, 1], cell[:, 2]]
        same = which[1:] == which[:-1]
        _join(parent, a[1:][same], a[:-1][same])
    border = np.zeros(air.shape, dtype=bool)
    border[0] = border[-1] = border[:, 0] = border[:, -1] = True
    border[:, :, 0] = border[:, :, -1] = True

    def sealed_by() -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Each run's piece of air, and the pieces the border doesn't reach."""
        root = _roots(parent, np.arange(runs, dtype=np.int64))
        return root, np.setdiff1d(fv.distinct(root), fv.distinct(root[run[border & air]]), assume_unique=True)

    root, sealed = sealed_by()
    if len(sealed):
        _known_round(part, np.isin(root, sealed)[np.maximum(run, 0)] & air, unknown, start, size)
    if seeds is not None and len(seeds.found.points):
        parent, why = _join_seeds(part, seeds.found, start, size, air, run, parent)
        if why:
            return 0, why
        root, sealed = sealed_by()
    if not len(sealed):
        return 0, ""
    # Each void must be well clear of all other air, and of what isn't known.
    label = np.where(air, root[np.maximum(run, 0)], -1)
    for v in sealed.tolist():
        if _crowded(label, unknown, v):
            return 0, (
                f"a void's air comes within {_NEAR} steps of the {size:.3g} mm grid of other air, "
                f"or of letters or a region"
            )
    return len(sealed), ""


#: How many of the places a void's air is beside what isn't known are looked at.
_LOOKED_AT = 256


def _known_round(part: Oracle, void: NDArray[np.bool_], unknown: NDArray[np.bool_], start: Array, size: float) -> None:
    """Raise :class:`_NoFinerError` if a void's air (``void``, grid points) runs straight into what isn't known: from
    one of its grid points to the next, no material between them."""
    for axis in range(3):
        lead: list[slice] = [slice(None)] * 3
        trail: list[slice] = [slice(None)] * 3
        lead[axis], trail[axis] = slice(1, None), slice(None, -1)
        for one, other, way in ((trail, lead, 1.0), (lead, trail, -1.0)):
            at = np.argwhere(void[tuple(one)] & unknown[tuple(other)])
            at = at[:: max(1, len(at) // _LOOKED_AT)]
            if not len(at):
                continue
            if way < 0:
                at[:, axis] += 1
            direction = np.zeros((len(at), 3))
            direction[:, axis] = way
            found = part.along(start + at * size, direction, np.full(len(at), size))
            line = np.repeat(np.arange(len(at)), np.diff(found.start) + 1)
            solid = np.zeros(len(at), dtype=bool)
            solid[line[found.pieces == Side.IN]] = True
            if not solid.all():
                raise _NoFinerError(
                    "a void's air runs into a corner whose shape isn't given (where roundings meet), or letters or a region"
                )


def _reach(
    part: Oracle,
    stray: Array,
    start: Array,
    size: float,
    air: NDArray[np.bool_],
    every: bool = True,
) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
    """For points of air between grid points: the air grid points round each that a straight line all in air reaches.

    The grid points looked at are the 64 of the four steps round each
    point's cell. Returns, for every pair joined, which point and the grid
    point's indices; or None if some point is joined to none and ``every``
    point must be.
    """
    corner = np.floor((stray - start) / size).astype(np.int64)
    offsets = np.array(
        [[i, j, k] for i in range(-1, 3) for j in range(-1, 3) for k in range(-1, 3)],
        dtype=np.int64,
    )
    cell: NDArray[np.int64] = (corner[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    which: NDArray[np.int64] = np.repeat(np.arange(len(stray)), len(offsets))
    inside = np.all((cell >= 0) & (cell < np.array(air.shape)), axis=1)
    which, cell = which[inside], cell[inside]
    is_air = air[cell[:, 0], cell[:, 1], cell[:, 2]]
    which, cell = which[is_air], cell[is_air]
    clear = _clear(part, stray[which], start + cell * size)
    if every and not np.all(np.bincount(which[clear], minlength=len(stray)) > 0):
        return None
    return which[clear], cell[clear]


def _join_seeds(
    part: Oracle,
    seeds: _Seeds,
    start: Array,
    size: float,
    air: NDArray[np.bool_],
    run: NDArray[np.int64],
    parent: NDArray[np.int64],
) -> tuple[NDArray[np.int64], str]:
    """Join each seed to the air grid points round it, and seeds of two pieces of air side by side to each other; or say why the count can't stand.

    Each seed is a node after the grid's runs. It is joined to the nearest
    air corner of its grid cell that a straight line all in air reaches, else
    to every such point of the 64 round it (:func:`_reach`'s); a seed joined
    to none is air the grid doesn't reach. Then every two seeds of different
    pieces of air within a wall's seed spacing of each other, the air in
    front of either thin (it ends within the spacing along its normal), must
    be joined by a straight line all in air, or the count can't stand: they
    may be the two sides of a passage the grid can't see. Air the grid can't
    see is thin, so along any way through it there are such seeds side by
    side where the pieces change. (Where the air in front of both is wide, a
    wall parts them.)
    """
    points, n = seeds.points, len(seeds.points)
    runs = len(parent)
    parent = np.concatenate([parent, np.arange(runs, runs + n, dtype=np.int64)])
    shape = np.array(air.shape)
    base = np.floor((points - start) / size).astype(np.int64)
    corners = np.array(
        [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64
    )
    # Each seed's cell's corners: which are air, and how far (a corner at a time: a
    # million seeds' eight corners at once would take gigabytes).
    is_air = np.zeros((n, 8), dtype=bool)
    far = np.empty((n, 8))
    for c, corner in enumerate(corners):
        here = base + corner
        inside = np.flatnonzero(np.all((here >= 0) & (here < shape), axis=1))
        is_air[inside, c] = air[here[inside, 0], here[inside, 1], here[inside, 2]]
        far[:, c] = fv.norm(start + here * size - points, axis=1)
    order = np.argsort(np.where(is_air, far, np.inf), axis=1)
    del far
    joined = np.zeros(n, dtype=bool)
    for k in range(8):
        rows = np.flatnonzero(~joined & is_air[np.arange(n), order[:, k]])
        if not len(rows):
            continue
        target = base[rows] + corners[order[rows, k]]
        ok = _clear(part, points[rows], start + target * size)
        rows, target = rows[ok], target[ok]
        _join(parent, runs + rows, run[target[:, 0], target[:, 1], target[:, 2]])
        joined[rows] = True
    if not joined.all():
        rest = np.flatnonzero(~joined)
        reached = _reach(part, points[rest], start, size, air, every=False)
        if reached is not None:
            which, target = reached
            _join(
                parent,
                runs + rest[which],
                run[target[:, 0], target[:, 1], target[:, 2]],
            )
            joined[rest[which]] = True
    # A seed the grid doesn't reach: joined to the seeds nearest it that a straight line reaches.
    seed_node = runs + np.arange(n, dtype=np.int64)
    for nearest in (8, 64):
        gridded = np.zeros(runs + n, dtype=bool)
        gridded[_roots(parent, np.arange(runs, dtype=np.int64))] = True
        rest = np.flatnonzero(~gridded[_roots(parent, seed_node)])
        if not len(rest):
            break
        a, b = _nearest_points(points, rest, nearest, seeds.spacing)
        ok = _clear(part, points[a], points[b])
        _join(parent, runs + a[ok], runs + b[ok])
    # Seeds of two pieces of air side by side, either in thin air: a straight line joins them, or no count.
    a, b = _near_pairs(points, _roots(parent, seed_node), seeds.spacing, functools.partial(seeds.thin, part))
    blocked = np.zeros(len(a), dtype=bool)
    for k in range(0, len(a), _LINES_AT_ONCE):
        pa, pb = a[k : k + _LINES_AT_ONCE], b[k : k + _LINES_AT_ONCE]
        ok = _clear(part, points[pa], points[pb])
        _join(parent, runs + pa[ok], runs + pb[ok])
        blocked[k : k + _LINES_AT_ONCE] = ~ok
    # Two seeds no line joins are of two pieces only if nothing else joined them.
    a, b = a[blocked], b[blocked]
    apart = _roots(parent, runs + a) != _roots(parent, runs + b)
    if apart.any():
        q = points[a[apart][0]]
        return parent, (
            f"two pieces of air finer than the {size:.3g} mm grid lie side by side near "
            f"({q[0]:.3g}, {q[1]:.3g}, {q[2]:.3g}) with no straight line through air between them"
        )
    # Every seed's piece of air has grid points in it.
    seed_root = _roots(parent, seed_node)
    gridded = np.zeros(runs + n, dtype=bool)
    gridded[_roots(parent, np.arange(runs, dtype=np.int64))] = True
    lost = ~gridded[seed_root]
    if lost.any():
        q = points[np.flatnonzero(lost)[0]]
        return parent, (
            f"air finer than the {size:.3g} mm grid near ({q[0]:.3g}, {q[1]:.3g}, {q[2]:.3g}) "
            f"that no straight line through air joins to a grid point"
        )
    return parent, ""


def _nearest_points(
    points: Array, rows: NDArray[np.int64], count: int, reach: float
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """For each of ``rows``, the ``count`` other points nearest it within ``reach``: pairs (row, point)."""
    empty = np.zeros(0, dtype=np.int64)
    cells = np.floor(points / reach).astype(np.int64)
    lo = cells.min(axis=0) - 1
    dims = cells.max(axis=0) + 2 - lo
    key = np.ravel_multi_index((cells - lo).T, dims)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    found_a, found_b = [], []
    for first_row in range(0, len(rows), 1024):
        chunk = rows[first_row : first_row + 1024]
        both_i, both_j = [], []
        for offset in np.ndindex(3, 3, 3):
            other = np.ravel_multi_index(
                (cells[chunk] - lo + np.array(offset) - 1).T, dims
            )
            first = np.searchsorted(sorted_key, other, side="left")
            many = np.searchsorted(sorted_key, other, side="right") - first
            i = np.repeat(chunk, many)
            within = np.arange(len(i)) - np.repeat(np.cumsum(many) - many, many)
            both_i.append(i)
            both_j.append(order[np.repeat(first, many) + within])
        i, j = np.concatenate(both_i), np.concatenate(both_j)
        far = fv.norm(points[i] - points[j], axis=1)
        keep = (i != j) & (far <= reach)
        i, j, far = i[keep], j[keep], far[keep]
        by = np.lexsort((far, i))
        i, j = i[by], j[by]
        starts = np.flatnonzero(np.concatenate([[True], i[1:] != i[:-1]]))
        rank = np.arange(len(i)) - np.repeat(
            starts, np.diff(np.concatenate([starts, [len(i)]]))
        )
        found_a.append(i[rank < count])
        found_b.append(j[rank < count])
    if not found_a:
        return empty, empty
    return np.concatenate(found_a), np.concatenate(found_b)


def _near_pairs(
    points: Array, labels: NDArray[np.int64], reach: float, thin: Callable[[NDArray[np.int64]], NDArray[np.bool_]]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Every pair of points (i < j, in order) of different labels within ``reach`` of each other, either of them ``thin``.

    The points are put in cells ``reach`` wide. Only points with a point of
    another label in a cell next to theirs are looked at, a few thousand at
    a time, so a crowd of points of one label (where a rounding meets a face)
    costs little; and only pairs with a thin one are made (the two sides of a
    hollow's wall alone are tens of millions).
    """
    empty = np.zeros(0, dtype=np.int64)
    if len(points) < 2:
        return empty, empty
    cells = np.floor(points / reach).astype(np.int64)
    lo = cells.min(axis=0) - 1
    dims = cells.max(axis=0) + 2 - lo
    key = np.ravel_multi_index((cells - lo).T, dims)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    # Each cell's least and greatest label; a point is asked about if a cell next to it has another.
    keys, starts = np.unique(sorted_key, return_index=True)
    least = np.minimum.reduceat(labels[order], starts)
    most = np.maximum.reduceat(labels[order], starts)
    offsets = [np.array(o) - 1 for o in np.ndindex(3, 3, 3)]
    asked = np.zeros(len(points), dtype=bool)
    for shift in offsets:
        other = np.ravel_multi_index((cells - lo + shift).T, dims)
        at = np.minimum(np.searchsorted(keys, other), len(keys) - 1)
        there = keys[at] == other
        asked |= there & ((least[at] != labels) | (most[at] != labels))
    rows = np.flatnonzero(asked)
    rows = rows[thin(rows)]
    is_thin = np.zeros(len(points), dtype=bool)
    is_thin[rows] = True
    found_a, found_b = [], []
    for first_row in range(0, len(rows), 4096):
        chunk = rows[first_row : first_row + 4096]
        for shift in offsets:
            other = np.ravel_multi_index((cells[chunk] - lo + shift).T, dims)
            first = np.searchsorted(sorted_key, other, side="left")
            count = np.searchsorted(sorted_key, other, side="right") - first
            if not count.any():
                continue
            i = np.repeat(chunk, count)
            within = np.arange(len(i)) - np.repeat(np.cumsum(count) - count, count)
            j = order[np.repeat(first, count) + within]
            keep = (labels[i] != labels[j]) & ((i < j) | ~is_thin[j])  # two thin ones are found from both
            i, j = i[keep], j[keep]
            keep = fv.norm(points[i] - points[j], axis=1) <= reach
            found_a.append(np.minimum(i[keep], j[keep]))
            found_b.append(np.maximum(i[keep], j[keep]))
    if not found_a:
        return empty, empty
    a, b = np.concatenate(found_a), np.concatenate(found_b)
    ranked = np.lexsort((b, a))
    return a[ranked], b[ranked]


def _grid_line(
    part: Oracle, origins: Array, axis: int, n: int, size: float
) -> tuple[NDArray[np.int8], NDArray[np.bool_], Array]:
    """Along grid lines with ``n`` points ``size`` apart: each point's side, whether each two neighbours are joined through air, and a point in each piece of air no grid point is in."""
    lines = len(origins)
    directions = np.zeros((lines, 3))
    directions[:, axis] = 1.0
    found = part.along(origins, directions, np.full(lines, (n - 1) * size))
    count = np.diff(found.start)
    owner = np.repeat(np.arange(lines), count)
    # Each line's elements in order: piece, place, piece, ..., piece.
    first = 2 * found.start[:-1] + np.arange(lines)
    elements = np.empty(2 * len(found.t) + lines, dtype=np.int8)
    piece_line = np.repeat(np.arange(lines), count + 1)
    piece_index = np.arange(len(found.pieces)) - (found.start[piece_line] + piece_line)
    elements[first[piece_line] + 2 * piece_index] = found.pieces
    place_index = np.arange(len(found.t)) - found.start[owner]
    elements[first[owner] + 2 * place_index + 1] = found.at
    # Each grid point's element: after every place before it; on a place it is exactly at.
    t = found.t
    after = np.floor(t / size).astype(np.int64) + 1
    after = np.where((after - 1) * size > t, after - 1, after)
    after = np.where(after * size <= t, after + 1, after)
    passed = np.zeros((lines, n + 1), dtype=np.int64)
    np.add.at(passed, (owner, np.minimum(after, n)), 1)
    before = np.cumsum(passed, axis=1)[:, :n]
    exact = np.zeros((lines, n), dtype=np.int64)
    at_point = np.rint(t / size).astype(np.int64)
    on = (at_point >= 0) & (at_point < n) & (at_point * size == t)
    exact[owner[on], at_point[on]] = 1
    element = first[:, None] + 2 * before + exact
    sides = elements[element]
    bad = np.concatenate([[0], np.cumsum(elements != Side.OUT)])
    joins = bad[element[:, 1:] + 1] - bad[element[:, :-1]] == 0
    # Air no grid point is in: a run of air elements with no point's element in it.
    out = elements == Side.OUT
    line_of = np.repeat(np.arange(lines), 2 * count + 1)
    run = np.cumsum(~out) + line_of
    hosted = np.zeros(int(run.max()) + 2 if len(run) else 1, dtype=bool)
    mine = element.reshape(-1)
    hosted[run[mine[out[mine]]]] = True
    stray = out & ~hosted[run]
    middles = np.zeros((0, 3))
    if stray.any():
        # Its pieces with some length (a place alone is no room), by their middles.
        piece_lo = np.zeros(len(found.pieces))
        piece_hi = np.full(len(found.pieces), (n - 1) * size)
        inner = piece_index > 0
        piece_lo[inner] = t[found.start[piece_line[inner]] + piece_index[inner] - 1]
        last = piece_index < count[piece_line]
        piece_hi[last] = t[found.start[piece_line[last]] + piece_index[last]]
        piece_at = first[piece_line] + 2 * piece_index
        chosen = stray[piece_at] & (piece_hi - piece_lo > 1e-6)
        middle = (piece_lo + piece_hi)[chosen] / 2
        rows = piece_line[chosen]
        middles = origins[rows] + middle[:, None] * directions[rows]
    return sides, joins, middles


def _join(
    parent: NDArray[np.int64], a: NDArray[np.int64], b: NDArray[np.int64]
) -> None:
    """Join the trees of each pair: each root to the lesser root."""
    while len(a):
        ra, rb = _roots(parent, a), _roots(parent, b)
        keep = ra != rb
        a, b, ra, rb = a[keep], b[keep], ra[keep], rb[keep]
        if not len(a):
            return
        np.minimum.at(parent, np.maximum(ra, rb), np.minimum(ra, rb))


def _roots(parent: NDArray[np.int64], x: NDArray[np.int64]) -> NDArray[np.int64]:
    """Each node's root, shortening the paths walked."""
    r = parent[x]
    while True:
        up = parent[r]
        if np.array_equal(up, r):
            parent[x] = r
            return r
        r = up


def _crowded(label: NDArray[np.int64], unknown: NDArray[np.bool_], v: int) -> bool:
    """Whether void ``v``'s points come within :data:`_NEAR` steps (along each axis) of other air or of what isn't known."""
    where = np.argwhere(label == v)
    lo = np.maximum(where.min(axis=0) - _NEAR, 0)
    hi = np.minimum(where.max(axis=0) + _NEAR + 1, label.shape)
    box_ = tuple(slice(int(lo[k]), int(hi[k])) for k in range(3))
    sub = label[box_]
    mine = sub == v
    grown = mine.copy()
    for k in range(3):
        step = grown.copy()
        for d in range(1, _NEAR + 1):
            lead = [slice(None)] * 3
            trail = [slice(None)] * 3
            lead[k], trail[k] = slice(d, None), slice(None, -d)
            step[tuple(lead)] |= grown[tuple(trail)]
            step[tuple(trail)] |= grown[tuple(lead)]
        grown = step
    other = ((sub >= 0) & (sub != v)) | unknown[box_]
    return bool((grown & other).any())

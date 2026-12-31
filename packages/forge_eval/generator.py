"""Random specs with their truth: parts no one picked, and where the definitions put every copy of them.

The generator chooses a part's items as a **plan** (each item's kind, the
face it is on, its sizes, its depth, its position along each axis or round a
side, its pattern), then :func:`render` works out from the field
definitions alone (docs/definitions) where every copy goes and what solid
each makes (:mod:`forge_eval.truth`), and writes the part's brief, one
sentence per item, and the draft whose fields say so, each value citing the
brief's words for it as a person's spec writer would
(:mod:`forge_eval.brief`). Nothing here reads the solver's or the judge's
placement, or the oracle (rule R2).

- **Valid parts** (:func:`generate`): every item lies wholly on its face,
  clear of what else is on it; a blind cut fits in the material under its
  mouth; a cut through the material comes out where nothing stands. Items
  stand on and cut into each other: a hole through a boss and the plate it
  stands on, a hole in a post's side, a pocket in a block standing on the
  first one, a hole through a lug (a tab, square or round-ended). Shapes at
  the ends of their ranges are made on purpose: a pocket whose corners round
  its ends all across, a slot as long as it is wide, a tab all half-disc.
- **Impossible ones** (:func:`impossible`): a valid part with one item made
  not to fit (run off its face, cut deeper than its material, its copies
  overlapping), whose expected ending is CAN'T, with the reason.
- **One leaf changed** (:func:`mutants`): for every leaf field of every item,
  the part with that one value moved beyond its tolerance (a count one
  fewer, a choice the other way, a depth through made blind), still a valid
  part; its draft differs from the original's in that leaf alone. Built, it
  is the part a mistake in that one field would make, and the original
  spec's check of that field must reject it (rule R1).

Values are on a 0.001 mm grid (angles on 0.5 degrees), so the fields written
are exactly the values the truth is made from, and two solids' faces seldom
meet in one plane by chance.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import math
import random
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .brief import Mark, Writer, number
from .truth import (
    QUADRANTS,
    Copy,
    Corner,
    Frustum,
    Kept,
    Letters,
    Outline2,
    OvalRing,
    Prism,
    Pushed,
    RingCorner,
    Step,
    Threaded,
    Truth,
    Turned,
    Wedge,
    bounds,
    ink_box,
    line_pieces,
    unit_of,
)

__all__ = [
    "Case",
    "DoesNotFitError",
    "End",
    "Feature",
    "Pattern",
    "Plan",
    "Position",
    "generate",
    "impossible",
    "mutants",
    "one_mutant",
    "render",
]

Vec = tuple[float, float, float]
Array = NDArray[np.float64]

#: How far apart things are kept: from a face's edge, and from each other (mm).
GAP = 0.5
#: How far a solid is carried on into air or into what it is joined to, for a mesh (mm): no
#: plane of it then lies in another's, and, short of the gap, it meets nothing else on the way.
REACH = 0.05
#: The frame table (frame.md): each flat face's first and second axes.
FACE_AXES = {"z": ("x", "y"), "x": ("y", "z"), "y": ("x", "z")}
#: Round a side (place.md): each axis's 0 degree and 90 degree directions.
TURN_AXES = {"z": ("x", "y"), "x": ("y", "z"), "y": ("z", "x")}


if TYPE_CHECKING:
    # The registries' entries, asked when called (below), never when this module is imported.
    from .items.brief.pattern import PatternBrief
    from .items.brief.protocol import BriefKind
    from .items.draw.pattern import PatternDraw
    from .items.draw.protocol import DrawKind
    from .items.truth.protocol import TruthKind


def _truth(kind: str) -> TruthKind:
    """The kind's entry in the ``truth`` registry, asked when called, never when this module is imported: the kinds' modules use this module's own vocabulary."""
    from .items.truth import TRUTH

    return TRUTH[kind]


def _brief(kind: str) -> BriefKind:
    """The kind's entry in the ``brief`` registry, asked when called, never when this module is imported: the kinds' modules use this module's own vocabulary."""
    from .items.brief import BRIEF

    return BRIEF[kind]


def _draw(kind: str) -> DrawKind:
    """The kind's entry in the ``draw`` registry, asked when called, never when this module is imported: the kinds' modules use this module's own vocabulary."""
    from .items.draw import DRAW

    return DRAW[kind]


class DoesNotFitError(ValueError):
    """A plan that doesn't make a valid part, and why."""


# ----------------------------------------------------------------------
# Plans
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Position:
    """Where along one axis: ``none`` (centred, assumed), ``centred``, ``offset`` by ``distance``, or ``side`` (``distance`` from that edge, to the item's ``centre`` or ``edge``)."""

    mode: str
    distance: float = 0.0
    side: str = ""
    to: str = "centre"


@dataclass(frozen=True)
class Pattern:
    """A pattern of copies: its kind, values (mm, degrees for ``start``), counts and axis."""

    kind: str
    values: Mapping[str, float]
    counts: Mapping[str, int]
    axis: str = ""


@dataclass(frozen=True)
class End:
    """A cut's end by a condition (schema 1.7; V2-stage4b-0c.md 3.5, item 2b's first step): through everything made
    before it, ``face`` None (its feature's ``depth`` None too); or up to the plane of ``face`` (an item's, by the
    item and the face's name), ``offset`` back from it towards its mouth (its feature's ``depth`` how deep that is
    as drawn; as built, the generator reads it from its own faces). ``next`` (schema 1.8, its second step): through
    the next face, out of what is made before it all across its mouth for the first time, as its own shape says.
    ``as_of`` (schema 1.19): either, of the part as it stood once that item was made: the first body's material under its
    mouth, as the generator draws it, whatever stands on its far face since (:func:`_as_it_stood_now_and_then`)."""

    face: tuple[str, str] | None = None
    offset: float = 0.0
    next: bool = False
    as_of: str = ""


@dataclass(frozen=True)
class Feature:
    """One item of a plan: a first body, a body or feature standing on a face, or a cut into one.

    ``sizes`` are its values by field name (mm); ``depth`` None for a cut
    through; ``choices`` its choices by field name; ``recess`` a
    counterbore's (``("counterbore", diameter, depth)``) or a countersink's
    (``("countersink", diameter, angle)``); ``place`` its position along each
    axis, ``angle`` round a side, ``pattern`` its copies.
    """

    id: str
    kind: str
    sizes: Mapping[str, float]
    on: tuple[str, str] | None = None
    depth: float | None = None
    choices: Mapping[str, str] = field(default_factory=dict)
    recess: tuple[str, float, float] | None = None
    place: Mapping[str, Position] = field(default_factory=dict)
    angle: float | None = None
    pattern: Pattern | None = None
    #: An extrusion's outline or a revolution's half outline: its shape's name and its sizes (mm).
    outline: tuple[str, tuple[tuple[str, float], ...]] | None = None
    #: A line of letters' words (text.md), exactly as written; a thread's designation (M8, M8x1).
    words: str | None = None
    #: What a change to another item changes: the rod a thread is cut into, the body a shell hollows.
    of: str | None = None
    #: A shell's open faces (none: sealed).
    faces: tuple[str, ...] | None = None
    #: How far it is turned in its flat face's plane, from the face's first axis towards its second (degrees;
    #: ``place.turn``, V2-stage4b-0c.md 3.3, 1b's first move): a slot, a rectangular pocket, a rib, a tab, a block, a
    #: post or a line of letters.
    turn: float | None = None
    #: How far it leans from square to its flat face (degrees), and towards which of the face's axes, + or -
    #: (``tilt`` and ``tilt_towards``, V2-stage4b-0c.md 3.3, 1b's second move): a hole, a boss or a post.
    tilt: tuple[float, str] | None = None
    #: Its face's axes as the part names them, where the draft names them by the face's own, ``u`` and ``v``
    #: (schema 1.4; V2-stage4b-0c.md 3.3, 1b's third move): on a turned face always, now and then on any flat face.
    own_axes: tuple[str, str] | None = None
    #: On a ball's or a dome's surface, how far up from its equator towards its pole (degrees; schema 1.6, item 3b's
    #: second step); ``angle`` is then how far round its pole.
    latitude: float | None = None
    #: A cut's end by a condition, through everything or up to a face (schema 1.7, item 2b's first step), on a flat
    #: face.
    end: End | None = None
    #: The first body's: the whole part turned (schema 1.12; frame.md, "The part turned"), each turn about one of the
    #: part's axes by its angle in degrees, in order. A body at its own place's: it alone turned so, about its point.
    turns: tuple[tuple[str, float], ...] = ()
    #: A body at its own place (schema 1.13; frame.md, "A body at its own place"): where its own origin goes, in the
    #: part as drafted (mm). It is made as the first body is, turned by its ``turns``, moved there and fused.
    at: Vec | None = None
    #: A body's second direction standing on a flat face (schema 1.14): how far it goes on behind its foot (mm), or
    #: "symmetric", its length half each way from the face. A cut's (schema 1.15): how far it goes on out of its face
    #: (mm), or "everything", out through everything in front of it.
    second: float | str | None = None
    #: Where it starts off its flat face (schema 1.16): its foot's or its mouth's offset along the face's normal (mm; +
    #: out of it, - into it). A cut's ``depth`` is how far it goes into the face; the draft's, from its mouth, so much
    #: more. The generator draws a hole's mouth out of its face, and a pin's foot sunk into it.
    start: float | None = None
    #: A rounding's edges as the draft gives them, by a rule (schema 1.18; edges.md, "Edges by a rule"), where the edge set
    #: its ``choices`` name is what the rule comes to: the part is made, and judged, by that set.
    rule: Mapping[str, Any] | None = None
    #: What the draft says it is made after (schema 1.19; frame.md, "The order the part is made in"): a cut after a rounding
    #: is made after it here too, and may run over it. The plan is in the order made: roundings and threads last, but for
    #: such cuts.
    after: tuple[str, ...] = ()
    #: Its place in the draft's list, where that isn't the plan's.
    listed: int | None = None


Plan = tuple[Feature, ...]


@dataclass(frozen=True)
class Case:
    """A generated part: its brief, its draft's items citing it, its truth (None if it is impossible), and why it is impossible."""

    plan: Plan
    brief: str
    items: tuple[dict[str, Any], ...]
    truth: Truth | None
    cant: str | None = None


# ----------------------------------------------------------------------
# Faces as the generator keeps them
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _Foot:
    """A footprint on a flat face, in the frame's coordinates along the face's two axes: a rectangle with its corners rounded."""

    at: tuple[float, float]
    half: tuple[float, float]
    corner: float

    def clear_of(self, other: _Foot, gap: float) -> bool:
        """Whether the two are at least ``gap`` apart (their boxes, or their circles when both are discs)."""
        du, dv = abs(self.at[0] - other.at[0]), abs(self.at[1] - other.at[1])
        if self._disc() and other._disc():
            return fs.hypot(du, dv) >= self.half[0] + other.half[0] + gap
        return (
            du >= self.half[0] + other.half[0] + gap
            or dv >= self.half[1] + other.half[1] + gap
        )

    def _disc(self) -> bool:
        return self.half[0] == self.half[1] == self.corner


class _FaceFrame:
    """A face's frame as the generator reads it (4b.0c item 1a; V2-stage4b-0c.md, 3.3): its origin, its first and second axes and its normal.

    Round a side, ``u`` and ``v`` are the ways out at 0 and 90 degrees and
    ``n`` its axis. Coordinates in its plane are measured along ``u`` and
    ``v`` from the part's origin, as the generator's footprints are. An
    aligned frame (each axis one of the part's) is applied by choosing
    coordinates and their signs, never a product with 0 or 1, so the numbers
    are those the axis names gave; any other by its products (item 1b). The
    generator's own, made from the definitions (R2). Its axes are handed out
    as fresh arrays.
    """

    def __init__(self, origin: Array, u: Vec, v: Vec, n: Vec) -> None:
        self.origin = origin
        self._u, self._v, self._n = u, v, n
        self._axes = tuple(_aligned_axis(d) for d in (u, v, n))

    @staticmethod
    def of_names(origin: Array, u: str, v: str, n: str) -> _FaceFrame:
        return _FaceFrame(
            origin, *(unit_of(a if a[0] in "+-" else "+" + a) for a in (u, v, n))
        )

    @property
    def u(self) -> Array:
        return _v(self._u)

    @property
    def v(self) -> Array:
        return _v(self._v)

    @property
    def n(self) -> Array:
        return _v(self._n)

    def plane(self, p: Array) -> tuple[float, float]:
        """Where ``p`` is in the face's plane, along ``u`` and ``v`` from the part's origin."""
        found = []
        for j, d in ((0, self._u), (1, self._v)):
            axis = self._axes[j]
            if axis is not None:
                k, plus = axis
                found.append(float(p[k]) if plus else -float(p[k]))
            else:
                found.append(float(p[0] * d[0] + p[1] * d[1] + p[2] * d[2]))
        return found[0], found[1]

    def components(self, d: Array) -> tuple[float, float, float]:
        """A direction's parts along ``u``, ``v`` and ``n``."""
        found = []
        for j, e in enumerate((self._u, self._v, self._n)):
            axis = self._axes[j]
            if axis is not None:
                k, plus = axis
                found.append(float(d[k]) if plus else -float(d[k]))
            else:
                found.append(float(d[0] * e[0] + d[1] * e[1] + d[2] * e[2]))
        return found[0], found[1], found[2]

    def point(self, at: tuple[float, float]) -> Array:
        """The point of the face's plane at ``at`` in it (:meth:`plane`'s inverse there)."""
        p = self.origin.copy()
        for j, (d, value) in enumerate(((self._u, at[0]), (self._v, at[1]))):
            axis = self._axes[j]
            if axis is not None:
                k, plus = axis
                p[k] = value if plus else -value
            else:
                p = p + (value - float(p[0] * d[0] + p[1] * d[1] + p[2] * d[2])) * _v(d)
        return p


def _aligned_axis(d: Vec) -> tuple[int, bool] | None:
    """(which coordinate, whether the + way) of a vector that is exactly one of +-x, +-y, +-z; else None."""
    for k in range(3):
        if abs(d[k]) == 1.0 and all(d[j] == 0.0 for j in range(3) if j != k):
            return k, d[k] > 0.0
    return None


@dataclass
class _Flat:
    """A flat face: centre, outward normal, axes, its outline (``rect`` half sizes or a ``disc``'s radius), the material under it, and where a cut through it comes out.

    ``corners``: a rectangle's corner radii, in the order of
    :data:`~forge_eval.truth.QUADRANTS` (a round-ended tab's broad face has
    two, its half width).
    """

    key: tuple[str, int, str]
    centre: Array
    normal: Array
    axes: tuple[str, str]
    shape: str
    half: tuple[float, float]
    material: float
    exit: tuple[str, int, str] | None
    taken: list[_Foot] = field(default_factory=list)
    #: The blind cuts into it, and how deep: one from the far side may break into them, never all but.
    dug: list[tuple[_Foot, float]] = field(default_factory=list)
    corners: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    #: A ``profile`` face's outline, in the frame's coordinates along its axes.
    outline: Outline2 | None = None
    #: A ``ring``'s inner radius.
    inner: float = 0.0
    #: A ``frame``'s mouth (shell.md, "The rim"): an open box's rim, the face less its hollow's mouth, which lies about
    #: its centre, these half sizes along its axes.
    mouth: tuple[float, float] = (0.0, 0.0)
    #: A hollow cone's or an open dome's rim (shell.md, "The rim"), a ``ring``: what goes on it is drawn from a stream of
    #: its own (:func:`_onto_rim`), and no cut goes right through it (it would come out of the wall's side).
    own: bool = False
    #: And where the hollow widens under it (a cone's narrower end): by how much for each millimetre down.
    undercut: float = 0.0
    #: A ``profile`` face's widest disc within it, about (its radius): what is put on it is sized from that.
    widest: float = 0.0
    #: A dome's flat face: the dome's radius, its material under a point the dome's height over it (frame.md).
    dome: float = 0.0
    #: A cone's top wider than its base (cone.md): the base's radius and the cone's length. Past the base's radius
    #: what is under the top is the cone alone, down to its flank: its length there, less as the flank rises.
    flare: tuple[float, float] = (0.0, 0.0)
    #: How far things may rise out of it: in a hollow, to the wall it faces (a standing item stays ``GAP``
    #: short of it); a face within a hollow, other than one facing that way, nothing stands on.
    room: float = math.inf
    #: The hollow it faces, by its body's copy: what stands on it stands in that hollow, clear of the rest there.
    hollow: tuple[str, int] | None = None
    #: How much further than the gap things keep in from each of a rectangle's sides (its low side and its high
    #: along its first axis, then along its second): what a rounding of the edge there takes of the face.
    margin: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    #: How much further than the gap things keep in from a disc's or a ring's rim: a rounding of it.
    rim: float = 0.0
    #: The same material under all of it, as the solver reads it (forge_spec.geometry.uniform): a first block's
    #: faces, a first cylinder's ends, the sides of a box standing on a face. Only there does an item lean.
    level: bool = False
    #: A turned item's far face, and what stands on one (place.md, "A turned item's far face"): its axes turned in its
    #: plane by this many degrees from the part's ``axes``, the first towards the second.
    turn: float = 0.0
    #: A turned item's other faces (place.md, "A turned item's faces"): its first and second axes on the part, its
    #: ``axes`` naming them as they are with the item upright; its ``normal`` is the part's.
    oriented: tuple[Vec, Vec] | None = None
    #: A leaning item's far face (V2-stage4b-0c.md 3.3, 1b's step 5, with item 2b), or a leaning block's hollow's floor
    #: (step 5.5), oriented as above: the material under it is its own, from each point back along its axis to the
    #: face it leans on, ``material`` at its centre and ``tan`` less for each millimetre along ``way`` (in its
    #: coordinates). What goes on it is drawn from a stream of its own (:func:`_onto_leaning`), not as on a turned
    #: item's face.
    slant: tuple[tuple[float, float], float] | None = None
    #: A leaning box's side (V2-stage4b-0c.md 3.3, a leaning item's sides), or a leaning block's face over its hollow
    #: or inside it (step 5.5), oriented as above: where it is clear of its foot. A cut square to it, or what stands
    #: square on it clear of the face it leans on, goes on one, from a stream of its own (:func:`_onto_leaning_side`).
    leans: bool = False
    #: A flat side of a post standing round a rod's side (place.md, "Round a side"): its box's, from its point out, clear
    #: of the side where its foot follows the curve below it. A cut square into it goes on one, from a stream of its
    #: own (:func:`_onto_footed_side`).
    footed: bool = False
    #: Whether things are put on it: not on a hollow cone's section behind its closed end, where a cut right through
    #: the end comes out, which takes nothing else yet (shell.md, "cone").
    takes: bool = True
    #: A leaning item's far face (``slant``): the face it leans on, which a cut right through it goes on through
    #: (V2-stage4b-0c.md 3.5, revision 26, item 5), and its tilt's cosine and sine.
    leant: tuple[tuple[str, int, str], float, float] | None = None
    #: The far face of a boss or a post standing on a ball's surface or a cone's side: the ball or the cone, its point
    #: there and its way out (its axis), its way up the cone's slope (a cone's), its latitude (a ball's), its height. A
    #: hole on its axis goes right through it on through the ball or the cone (revision 28, step 4's twenty-first
    #: part: :func:`_through_curved_far`).
    far_of: tuple[_Ball | _Cone, Array, Array, Array | None, float, float] | None = None

    @property
    def turned(self) -> bool:
        """Whether its axes aren't the part's: a turned item's face."""
        return self.turn != 0.0 or self.oriented is not None

    @functools.cached_property
    def frame(self) -> _FaceFrame:
        """Its centre, its first and second axes and its outward normal, turned in its plane by its ``turn``."""
        if self.oriented is not None:
            return _FaceFrame(self.centre, self.oriented[0], self.oriented[1], _t(self.normal))
        e1, e2 = unit_of("+" + self.axes[0]), unit_of("+" + self.axes[1])
        if self.turn != 0.0:
            c, s = _cos_sin(self.turn)
            e1, e2 = (_t(c * _v(e1) + s * _v(e2) + 0.0), _t(c * _v(e2) - s * _v(e1) + 0.0))
        return _FaceFrame(self.centre, e1, e2, _t(self.normal))

    def coords(self) -> tuple[float, float]:
        return self.frame.plane(self.centre)

    def frame_at(self, at: tuple[float, float]) -> _FaceFrame:
        """The face's frame at the point of its plane at ``at`` (item 3a's placeable face)."""
        frame = self.frame
        return _FaceFrame(frame.point(at), frame._u, frame._v, frame._n)

    # Item 3a's placeable face, second part: what an item covers on it, and the material under that.
    def foot(self, f: Feature, at: tuple[float, float]) -> _Foot:
        """What a copy of ``f`` centred at ``at`` covers on the face: its outline; letters, their ink's box (it
        reaches past the line's); a cone wider at its top than its base, its top's circle; turned, the box round its
        turned outline (what is clear of that is clear of it)."""
        if f.turn is not None and not _draw(f.kind).turns_its_outline:
            return _Foot(at, _turned_half(f, self.axes, _draw(f.kind).foot_of(f, self, (0.0, 0.0))), 0.0)
        return _draw(f.kind).foot_of(f, self, at)

    def material_under(self, foot: _Foot) -> float:
        """The least material under a footprint on the face: the face's; under a dome's flat face the dome's height
        over the footprint's farthest point from its centre (frame.md); on a flared cone's top, past its base's
        radius, the cone's own height over that point, from its flank up (generated part 3375).

        The farthest point is bounded by the footprint's box's corner.
        """
        if self.slant is not None:  # least where the footprint's box reaches farthest along the way it leans
            (w1, w2), tan = self.slant
            cu, cv = self.coords()
            reach = w1 * (foot.at[0] - cu) + w2 * (foot.at[1] - cv) + abs(w1) * foot.half[0] + abs(w2) * foot.half[1]
            return max(self.material - tan * reach, 0.0)
        if self.undercut > 0:  # as deep as its nearest point is in from the hollow, whose side runs out under it
            return min(self.material, max(_rounded_rect_distance(foot, self.coords()) - self.inner, 0.0) / self.undercut)
        if self.dome <= 0 and self.flare[1] <= 0:
            return self.material
        cu, cv = self.coords()
        widest = fs.hypot(abs(foot.at[0] - cu) + foot.half[0], abs(foot.at[1] - cv) + foot.half[1])
        if self.flare[1] > 0:
            base, length = self.flare
            if widest <= base:
                return self.material
            top = self.half[0]
            return length * max(top - widest, 0.0) / (top - base)
        return min(self.material, math.sqrt(max(self.dome * self.dome - widest * widest, 0.0)))

    @property
    def uniform(self) -> bool:
        """Whether an item may lean on it: the same material under all of it (``level``), a rectangle or a disc, no
        dome or flared cone under it, out of any hollow, a cut through it coming out on its far face."""
        return (
            self.level
            and self.shape in ("rect", "disc")
            and self.dome <= 0
            and self.flare[1] <= 0
            and self.hollow is None
            and math.isinf(self.room)
            and self.exit is not None
            and not self.exit[2].startswith("inner")
        )

    def holds(
        self,
        foot: _Foot,
        gap: float = GAP,
        flush: frozenset[tuple[int, float]] = frozenset(),
        beyond: frozenset[tuple[int, float]] = frozenset(),
    ) -> bool:
        """Whether the footprint lies wholly on the face, ``gap`` in from its edge.

        A footprint is the rectangle between its corners' centres grown by
        its corner radius ``r``; so it lies within the face shrunk by ``gap``
        when that rectangle's corners lie within the face shrunk by
        ``gap + r``: a rectangle (a disc, a square) whose sides are that much
        in, each rounded corner rounded that much less about the same centre
        (or sharp, where that leaves nothing of it). On a rectangle, a side the
        footprint is ``flush`` with (its axis's index and which end, -1 or 1)
        it may touch: no gap there, nor any margin; a side it reaches
        ``beyond`` (a body overhanging the face: :func:`_overhang`) bounds it
        nowhere.
        """
        cu, cv = self.coords()
        r = foot.corner
        if self.shape == "profile":
            assert self.outline is not None
            return _within_outline(self.outline, foot, gap)
        if self.shape == "ring":
            near = _rounded_rect_distance(foot, (cu, cv))
            far = max(fs.hypot(foot.at[0] - cu + su * (foot.half[0] - r), foot.at[1] - cv + sv * (foot.half[1] - r))
                      for su, sv in QUADRANTS) + r  # fmt: skip
            return near >= self.inner + gap and far <= self.half[0] - gap - self.rim
        if self.shape == "frame":  # on its walls: clear of its mouth by the gap, and within it as a rectangle
            apart = fs.hypot(max(abs(foot.at[0] - cu) - (foot.half[0] - r) - self.mouth[0], 0.0),
                             max(abs(foot.at[1] - cv) - (foot.half[1] - r) - self.mouth[1], 0.0)) - r  # fmt: skip
            if flush or beyond or apart < gap:
                return False
        shrink = gap + r + (self.rim if self.shape == "disc" else 0.0)
        radii = (self.half[0],) * 4 if self.shape == "disc" else self.corners
        # How far in from each side (its low end and high along the first axis, then the second) it must keep.
        keep = [shrink + m for m in self.margin]
        for sides, at in ((flush, r), (beyond, -math.inf)):
            for k, end in sides:
                # Flush with, or over, only a rectangle's side that nothing has taken.
                if self.shape != "rect" or self.margin[2 * k + (end > 0)] > 0:
                    return False
                keep[2 * k + (end > 0)] = at
        lo1, hi1, lo2, hi2 = keep
        for su, sv in QUADRANTS:
            u = foot.at[0] - cu + su * (foot.half[0] - r)
            v = foot.at[1] - cv + sv * (foot.half[1] - r)
            if not (-(self.half[0] - lo1) - 1e-9 <= u <= self.half[0] - hi1 + 1e-9):
                return False
            if not (-(self.half[1] - lo2) - 1e-9 <= v <= self.half[1] - hi2 + 1e-9):
                return False
            for (q1, q2), radius in zip(QUADRANTS, radii, strict=True):
                du, dv = (
                    q1 * u - (self.half[0] - radius),
                    q2 * v - (self.half[1] - radius),
                )
                # The corner's arc shrunk as much as the more kept of the two sides it joins.
                most = max(hi1 if q1 > 0 else lo1, hi2 if q2 > 0 else lo2)
                if (
                    radius > most
                    and du > 0
                    and dv > 0
                    and fs.hypot(du, dv) > radius - most
                ):
                    return False
        return True


def _rounded_rect_distance(foot: _Foot, p: tuple[float, float]) -> float:
    """How far a point is outside a footprint (negative within it): its rounded rectangle's signed distance."""
    r = foot.corner
    qu = abs(p[0] - foot.at[0]) - (foot.half[0] - r)
    qv = abs(p[1] - foot.at[1]) - (foot.half[1] - r)
    return fs.hypot(max(qu, 0.0), max(qv, 0.0)) + min(max(qu, qv), 0.0) - r


#: How far apart the points an outline is followed by are, to see that a footprint keeps clear of it (mm).
_FOLLOW = 0.02


def _within_outline(outline: Outline2, foot: _Foot, gap: float) -> bool:
    """Whether a footprint lies in an outline, ``gap`` in from its sides: its centre in it, and every side of it at least ``gap`` from the footprint.

    The sides are followed every :data:`_FOLLOW` mm and each point held
    :data:`_FOLLOW` further off than ``gap``: a footprint's signed distance
    changes no faster than the point moves, so between two of them the side
    keeps more than ``gap`` away too. It errs one way only: a footprint it
    passes is on the face.
    """
    if not outline.inside(np.array([foot.at[0]]), np.array([foot.at[1]]))[0]:
        return False
    points = outline.followed(_FOLLOW)
    r = foot.corner
    qu = np.abs(points[:, 0] - foot.at[0]) - (foot.half[0] - r)
    qv = np.abs(points[:, 1] - foot.at[1]) - (foot.half[1] - r)
    distance = (
        fv.hypot(np.maximum(qu, 0.0), np.maximum(qv, 0.0))
        + np.minimum(np.maximum(qu, qv), 0.0)
        - r
    )
    return bool(np.all(distance >= gap + _FOLLOW))


@dataclass
class _Round:
    """A rod's round side: its axis (by name), its base and far end, radius and the material a cut along the radius meets (its diameter)."""

    key: tuple[str, int, str]
    axis: str
    start: Array
    length: float
    radius: float
    #: The holes round it: along its axis, angle round it, radius, depth (None: through).
    taken: list[tuple[float, float, float, float | None]] = field(default_factory=list)
    #: A tube's bore radius: a cut through its side goes through its wall only (hole.md); 0 for a solid rod.
    bore: float = 0.0
    #: Where along it the bore is (from its start): all of it, but in a hollowed cylinder, between its ends' walls.
    bored: tuple[float, float] = (-math.inf, math.inf)
    #: How much further than the gap holes keep from its start and its end: what a rounding of its rim there takes.
    margin: tuple[float, float] = (0.0, 0.0)
    #: The stretches along it items standing round it take (from its start): a rounding of its rim or a thread
    #: made after keeps clear of them.
    standing: list[tuple[float, float]] = field(default_factory=list)
    #: A round-ended tab's end (item 3b's fourth step): the angle round it (degrees) of the middle of its half, the way
    #: the tab sticks out; None for a whole side.
    half: float | None = None
    #: Behind such a half, how far the tab runs on, as wide as it, to its foot.
    behind: float = 0.0
    #: A leaning boss's or cylinder's side (V2-stage4b-0c.md 3.3, a leaning item's sides): its ways out at 0 and 90
    #: degrees round it and its axis, as it leans; its start and length where it is clear of its foot. Only a hole goes
    #: into it, from a stream of its own (:func:`_onto_leaning_side`).
    oriented: tuple[Vec, Vec, Vec] | None = None
    #: A boss's side standing round a rod's side, from its point out, where it is clear of the rod (place.md, "Round a
    #: side"; revision 28, step 3): only a hole goes into it, from a stream of its own (:func:`_onto_footed_round`).
    footed: bool = False
    #: A round-ended tab's end: the face the tab stands on, which a cut right through the end on down the tab goes on
    #: through (revision 28, step 4's nineteenth part).
    host: _Flat | None = None

    @property
    def leans(self) -> bool:
        """Whether it is a leaning item's side."""
        return self.oriented is not None

    def through_end(self, f: Feature, angle: float, r: float) -> float:
        """Right through a round-ended tab's end (revision 28, step 4): how far a hole ``r`` round at ``angle`` goes,
        past the end's axis, until it is out of the tab's far flat side all across (the farther of its edges' lines,
        in the tab's section); it, and the air it is carried into past there, kept above the tab's foot by the gap. Or,
        where the solver has it reach the foot (:meth:`down_the_tab`), on down the tab, through its foot and the level
        face it stands on, all of it within the foot by the gap (its nineteenth part): to where its axis meets the
        foot's plane, ``(behind + R cos) / cos``, then on until its whole circle is past the face's material, ``(T + r
        sin) / cos`` (``cos`` and ``sin`` of its angle off the half's middle)."""
        assert self.half is not None
        c, s = _cos_sin(angle - self.half)  # along the way the half faces, and across it
        if not self.down_the_tab(angle, r):
            starts = [(self.radius * s + e * c, self.radius * c - e * s) for e in (-r, r)]  # in along (-s, -c)
            depth = max((x0 + math.copysign(self.radius, s)) / s for x0, _ in starts)
            if abs(s) < 0.2 or any(y0 - (depth + REACH) * c < -self.behind + GAP for _, y0 in starts):
                raise DoesNotFitError(f"{f.id} right through {self.key[0]}'s round end would come out by its foot")
            return depth
        face = self.host
        if face is None or not face.uniform or face.turned or c < 0.2 \
                or (self.behind * abs(s) + r) / c > self.radius - 2 * GAP:  # fmt: skip
            raise DoesNotFitError(f"{f.id} right through {self.key[0]}'s round end doesn't all go on down the tab")
        return (self.behind + self.radius * c) / c + (face.material + r * abs(s)) / c

    def down_the_tab(self, angle: float, r: float) -> bool:
        """Whether a cut ``r`` round at ``angle`` right through a round-ended tab's end reaches the foot's plane, as the
        solver reads it (``SideFace.half_through``): straight down the tab, or a line of it there before it is out of
        the tab's far flat side."""
        assert self.half is not None
        c, s = _cos_sin(angle - self.half)
        if abs(s) <= 1e-9:
            return True
        starts = [(self.radius * s + e * c, self.radius * c - e * s) for e in (-r, r)]
        depth = max((x0 + math.copysign(self.radius, s)) / s for x0, _ in starts)
        return any(y0 - depth * c <= -self.behind + 1e-6 for _, y0 in starts)

    def end_exits(self, r: float, angle: float) -> list[float]:
        """Into a round-ended tab's end at ``angle``: how far each of the lines ``r`` either side of its point, in along
        its normal from the plane touching the end there, stays in the tab's section across its thickness (the
        half-disc and the strip behind it down to its foot), asked a hundredth of a millimetre at a time and settled
        to a micron."""
        assert self.half is not None
        c, s = _cos_sin(angle - self.half)

        def inside(x: float, y: float) -> bool:
            return abs(x) <= self.radius and y >= -self.behind and (y <= 0.0 or x * x + y * y <= self.radius * self.radius)

        found = []
        for e in (-r, r):
            x0, y0 = self.radius * s + e * c, self.radius * c - e * s
            t, last = 0.0, 0.0
            while t < 4 * (self.radius + self.behind):
                if inside(x0 - t * s, y0 - t * c):
                    last = t
                t += 0.01
            lo, hi = last, last + 0.01
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if inside(x0 - mid * s, y0 - mid * c) else (lo, mid)
            found.append(lo)
        return found

    def on_half(self, f: Feature, angles: Sequence[float], across: float) -> None:
        """On a round-ended tab's end, all of a copy stays on its half: within a quarter turn of its middle, its reach
        round from its point included, by the gap."""
        if self.half is None:
            return
        spread = math.degrees(fs.asin(min(across / self.radius, 1.0))) + math.degrees(GAP / self.radius)
        if any(abs(math.remainder(a - self.half, 360.0)) + spread > 90.0 for a in angles):
            raise DoesNotFitError(f"{f.id} runs off the round end of {self.key[0]}")

    @functools.cached_property
    def frame(self) -> _FaceFrame:
        """Its start; the ways out at 0 and 90 degrees round it; its axis (as it leans, where it does)."""
        if self.oriented is not None:
            return _FaceFrame(self.start, *self.oriented)
        u, v = TURN_AXES[self.axis]
        return _FaceFrame.of_names(self.start, u, v, self.axis)

    def frame_at(self, out: Array, along: float) -> _FaceFrame:
        """The side's frame at a point on it (item 3a): ``out`` the way out there (a unit radial), ``along`` from its start."""
        w = self.frame.n
        p = self.start + along * w + self.radius * out
        return _FaceFrame(p, _t(np.cross(w, out)), _t(w), _t(out))


@dataclass
class _Ball:
    """A ball's or a dome's surface (item 3b's second step; sphere.md): its centre, the way its pole lies, its radius;
    a dome's (the half on its pole's side) or a whole ball's, standing on a face or not (a whole one standing on a face
    has its lower half in it). A point on it is at a latitude from its equator and an angle round its pole from its
    frame's ``u``."""

    key: tuple[str, int, str]
    centre: Array
    up: str
    radius: float
    dome: bool
    standing: bool
    #: What is on it: each copy's angle round its pole and latitude (degrees), and how far round the ball its foot
    #: reaches from its point (degrees).
    taken: list[tuple[float, float, float]] = field(default_factory=list)
    #: Standing on a face: that face.
    host: _Flat | None = None
    #: Hollowed (revision 28, step 4's twenty-second part): its hollow's radius (0: solid), and a dome's floor, how far
    #: over its flat face its hollow begins (0: open there).
    inner: float = 0.0
    floor: float = 0.0
    #: Standing round a side, on a ball or on a cone (revision 28, step 4's forty-fourth part): its frame as it stands
    #: there, ``up`` and its axes named as with it standing upright before it is moved (as the solver places on it).
    oriented: tuple[Vec, Vec, Vec] | None = None

    @functools.cached_property
    def frame(self) -> _FaceFrame:
        """Its centre; ``u`` its zero meridian's way out at its equator, ``v`` a quarter round its pole, ``n`` its pole's
        way."""
        if self.oriented is not None:
            return _FaceFrame(self.centre, *self.oriented)
        u, v = TURN_AXES[self.up[1]]
        return _FaceFrame.of_names(self.centre, "+" + u, self.up[0] + v, self.up)

    @property
    def lowest(self) -> float:
        """How far down (latitude) what is on it may reach: a dome's rim, a standing ball's equator."""
        return 0.0 if self.dome or self.standing else -90.0

    def ways(self, angle: float, latitude: float) -> tuple[Array, Array, Array]:
        """Its way out at a point on it, and east and south there (an item's first and second axes, as the solver's)."""
        f = self.frame
        cl, sl = _cos_sin(angle)
        cp, sp = _cos_sin(latitude)
        level = cl * f.u + sl * f.v
        out = cp * level + sp * f.n + 0.0
        east = -sl * f.u + cl * f.v + 0.0
        south = sp * level - cp * f.n + 0.0
        return out, east, south


@dataclass
class _RoundFloor:
    """A pocket's floor round a rod's side (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 4): its
    pocket's point on the side, its way out there and its depth from the plane touching the side along the line through
    it; its outline's half sizes round the side and along its axis, and its corners' radius; the pocket's place round
    the side (its angle) and along it (from its start), as the side keeps what is cut into it (``_Round.taken``). Its
    axes, as the solver names them, are the side's frame's second reference axis and the side's axis (the floor made at
    the frame's first axis's angle, then turned with the side). The material under a point of it, ``s`` round the side
    from its middle: from a solid rod's, ``R - depth + sqrt(R^2 - s^2)``; over a tube's bore or a hollowed cylinder's
    hollow (all of it along the side), ``R - depth - sqrt(r^2 - s^2)``, and past it round the side as a solid rod's
    (revision 28, step 4's twenty-eighth part)."""

    key: tuple[str, int, str]
    side: _Round
    point: Array
    radial: Array
    depth: float
    half: tuple[float, float]
    corner: float
    angle: float
    along: float
    #: What is cut into it: each hole's place on it (round the side and along its axis) and radius.
    taken: list[tuple[float, float, float]] = field(default_factory=list)

    @property
    def round_way(self) -> Array:
        """Its first axis on the part: round the side, the side's axis across its way out."""
        return np.asarray(np.cross(self.side.frame.n, self.radial), dtype=np.float64)

    def under(self, s: float) -> float:
        """The material under the line ``s`` round the side from its middle: over a bore, to it; past it, across."""
        r, bore = self.side.radius, self.side.bore
        a = abs(s)
        if a < bore:
            return r - self.depth - math.sqrt(bore * bore - a * a)
        return r - self.depth + math.sqrt(max(r * r - a * a, 0.0))

    def least(self, s: float, radius: float) -> float:
        """The least material under a hole ``radius`` round at ``s``: over a bore, nearest its middle; past it, or into
        a solid rod, farthest (the material grows to the bore's edge, then falls away: least at an end of its run)."""
        near, far = (0.0 if abs(s) <= radius else abs(s) - radius), abs(s) + radius
        return min(self.under(near), self.under(far))

    def most(self, s: float, radius: float) -> float:
        """How far a hole ``radius`` round at ``s`` right through goes: out all across it (into the bore, all of it over
        it; or out of the rod's far side)."""
        near, far = (0.0 if abs(s) <= radius else abs(s) - radius), abs(s) + radius
        return self.under(far if far < self.side.bore else near)


@dataclass
class _Cone:
    """A cone's tapered side (item 3b's third step; cone.md): its axis (by name), the centre of its end at the smaller
    coordinate along it, its length and its radius there and at its other end. A point on it is at an angle round its
    axis, from its frame's ``u``, and a distance from its start along it; its normal leans from the radius there
    towards its narrower end by its half angle."""

    key: tuple[str, int, str]
    axis: str
    start: Array
    length: float
    start_radius: float
    end_radius: float
    #: What is on it: each copy's angle round it (degrees), how far round it its foot reaches either way from its point
    #: (degrees, at its narrowest), where along it (from its start) and how far along its axis either way.
    taken: list[tuple[float, float, float, float]] = field(default_factory=list)
    #: Standing on something (not the first body): an end of it joined to what it stands on.
    standing: bool = False
    #: Standing on a face: that face, and which of its ends is joined to it (``start`` or ``end``).
    host: _Flat | None = None
    joined: str = ""
    #: Hollowed (revision 28, step 4's twenty-fifth part): its side wall's thickness square to it (0: solid), and the
    #: hollow's stretch along its axis from its start.
    wall: float = 0.0
    hollow: tuple[float, float] | None = None
    #: Standing round a side, on a ball or on a cone (revision 28, step 4's forty-fifth part): its frame as it stands
    #: there, its axis and the ways round it named as with it standing upright before it is moved (:attr:`upright`).
    oriented: tuple[Vec, Vec, Vec] | None = None

    @functools.cached_property
    def upright(self) -> _FaceFrame:
        """Its frame as its names give it: its start; the ways out at 0 and 90 degrees round it; its axis."""
        u, v = TURN_AXES[self.axis]
        return _FaceFrame.of_names(self.start, u, v, self.axis)

    @functools.cached_property
    def frame(self) -> _FaceFrame:
        """Its start; the ways out at 0 and 90 degrees round it; its axis: as it stands."""
        if self.oriented is not None:
            return _FaceFrame(self.start, *self.oriented)
        return self.upright

    def into_hollow(self, along: float, radius: float, by: float) -> bool:
        """Whether every line of a cut ``radius`` round along its normal ``along`` from its start comes into its hollow
        through its side, ``by`` clear of an end's wall: in the plane through its point and the axis, the hollow's side
        parallel to the cone's ``wall`` in, its edges there the farthest up and down the axis."""
        if self.hollow is None:
            return False
        lc, ls = self.lean
        z = along + self.wall * ls
        return self.hollow[0] + by <= z - radius * lc and z + radius * lc <= self.hollow[1] - by

    def hollow_through(self, p: Array, normal: Array, around: Array, slant: Array, radius: float) -> float:
        """How far a cut ``radius`` round from ``p`` along ``-normal`` goes into its hollow all across: each rim
        line's way in, where it first meets the hollow's cone, the most round the rim (asked every degree, then by
        thirds about the most)."""
        f = self.frame
        a = f.n
        k = (self.end_radius - self.start_radius) / self.length
        inner0 = self.start_radius - self.wall * math.sqrt(1.0 + k * k)
        na = float(fv.matmul(normal, a))
        m = normal - na * a

        def deep(angle: float) -> float:
            c, s = _cos_sin(angle)
            d0 = p + radius * (c * around + s * slant) - self.start
            z0 = float(fv.matmul(d0, a))
            q = d0 - z0 * a
            e, g = inner0 + k * z0, k * na
            qa = float(fv.matmul(m, m)) - g * g
            qb = -2.0 * float(fv.matmul(q, m)) + 2.0 * e * g
            qc = float(fv.matmul(q, q)) - e * e
            roots = [-qc / qb] if abs(qa) < 1e-15 else []
            if abs(qa) >= 1e-15 and qb * qb - 4.0 * qa * qc >= 0.0:
                root = math.sqrt(qb * qb - 4.0 * qa * qc)
                roots = [(-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)]
            found = [t for t in roots if t >= 0.0 and e - g * t >= 0.0]
            return min(found) if found else self.wall

        best = max((float(d) for d in range(360)), key=deep)
        lo, hi = best - 1.0, best + 1.0
        for _ in range(60):
            one, two = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (one, hi) if deep(one) < deep(two) else (lo, two)
        return max(self.wall, deep(best), deep((lo + hi) / 2))

    @property
    def lean(self) -> tuple[float, float]:
        """The cosine and sine of its half angle, from a radius's way out to its normal (towards its narrower end)."""
        k = (self.end_radius - self.start_radius) / self.length
        q = math.sqrt(1.0 + k * k)
        return 1.0 / q, k / q

    def radius_at(self, along: float) -> float:
        """Its radius ``along`` from its start."""
        return self.start_radius + (self.end_radius - self.start_radius) * along / self.length

    def ways(self, angle: float, along: float) -> tuple[Array, Array, Array, Array]:
        """Its point at an angle round it and ``along`` from its start; there its normal, its way round (an item's
        first axis) and its way up its slope (its second)."""
        f = self.frame
        c, s = _cos_sin(angle)
        radial = c * f.u + s * f.v + 0.0
        lc, ls = self.lean
        p = self.start + along * f.n + self.radius_at(along) * radial
        normal = lc * radial - ls * f.n + 0.0
        around = -s * f.u + c * f.v + 0.0
        slant = lc * f.n + ls * radial + 0.0
        return p, normal, around, slant

    def inside(self, points: Array, by: float = 0.0) -> NDArray[np.bool_]:
        """Which of the points are in the cone, ``by`` in from its surface and its ends."""
        f = self.frame
        d = points - self.start
        along = fv.matmul(d, f.n)
        radial = d - along[:, None] * f.n
        rho = np.sqrt(fv.dot(radial, radial))
        r = self.start_radius + (self.end_radius - self.start_radius) * along / self.length
        return np.asarray((along >= by) & (along <= self.length - by) & (rho <= r - by / self.lean[0]), dtype=bool)

    def exit(self, points: Array, way: Array) -> Array:
        """How far from each point along ``way`` it is last in the cone (0 where it never is), asked a hundredth of a
        millimetre at a time and settled to a micron."""
        step, reach = 1e-2, 2.0 * (self.length + 2 * max(self.start_radius, self.end_radius))
        t = np.arange(0.0, reach, step)
        lo = np.zeros(len(points))
        some = np.zeros(len(points), dtype=bool)
        for k, p in enumerate(points):
            first, last = self._span(p, way, step)
            on = np.flatnonzero(self.inside(p[None, :] + t[first:last, None] * way[None, :]))
            if len(on):
                lo[k], some[k] = t[first + int(on[-1])], True
        hi = lo + step
        for _ in range(14):
            mid = (lo + hi) / 2
            within = self.inside(points + mid[:, None] * way)
            lo, hi = np.where(within, mid, lo), np.where(within, hi, mid)
        return np.where(some, lo, 0.0)

    def _span(self, p: Array, way: Array, step: float) -> tuple[int, int]:
        """The steps along ``way`` from ``p`` between which alone it can be in the cone: between its ends, and no farther
        from its axis than its wider one, a step more all round."""
        n, d = self.frame.n, p - self.start
        a0, a1 = float(fv.matmul(d, n)), float(fv.matmul(way, n))
        r0, r1 = d - a0 * n, way - a1 * n
        least, most = 0.0, math.inf
        if abs(a1) > 1e-9:
            ends = sorted(((-step - a0) / a1, (self.length + step - a0) / a1))
            least, most = max(least, ends[0]), min(most, ends[1])
        wide = max(self.start_radius, self.end_radius) + step
        a, b, c = float(fv.matmul(r1, r1)), float(fv.matmul(r0, r1)), float(fv.matmul(r0, r0)) - wide * wide
        if a > 1e-9:
            if b * b < a * c:
                return 0, 0
            root = math.sqrt(b * b - a * c)
            least, most = max(least, (-b - root) / a), min(most, (-b + root) / a)
        if most < least:
            return 0, 0
        return max(int(least / step) - 1, 0), (1 << 40) if math.isinf(most) else int(most / step) + 2


def _v(a: Any) -> Array:
    return np.asarray(a, dtype=np.float64)


def _t(a: Array) -> Vec:
    return (float(a[0]) + 0.0, float(a[1]) + 0.0, float(a[2]) + 0.0)


def _named(direction: Array) -> str:
    """The frame direction a unit vector along an axis is: ``+x``."""
    k = int(np.argmax(np.abs(direction)))
    return ("+" if direction[k] > 0 else "-") + "xyz"[k]


def _flat_axes(name: str) -> tuple[str, str]:
    return FACE_AXES[name[-1]]


# ----------------------------------------------------------------------
# Drafting values
# ----------------------------------------------------------------------
def _q(x: float, step: float = 0.001) -> float:
    return round(round(x / step) * step, 6) + 0.0


# ----------------------------------------------------------------------
# Rendering a plan: where every copy goes, the solids, the draft
# ----------------------------------------------------------------------
@dataclass
class _Part:
    copies: dict[str, list[Copy]] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    flats: dict[tuple[str, int, str], _Flat] = field(default_factory=dict)
    rounds: dict[tuple[str, int, str], _Round] = field(default_factory=dict)
    #: Balls' and domes' surfaces (item 3b's second step).
    balls: dict[tuple[str, int, str], _Ball] = field(default_factory=dict)
    #: Cones' sides (item 3b's third step).
    cones: dict[tuple[str, int, str], _Cone] = field(default_factory=dict)
    #: Round-ended tabs' ends (item 3b's fourth step), as round sides over their halves.
    ends: dict[tuple[str, int, str], _Round] = field(default_factory=dict)
    #: Tubes' bores (item 2b's fourth step), by the bore's key: each its tube's side, whose holes from outside and from
    #: inside go into one wall.
    bores: dict[tuple[str, int, str], _Round] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)
    #: What stands in each hollow: each copy's item and its box (low and high corners).
    inside: dict[tuple[str, int], list[tuple[str, Array, Array]]] = field(
        default_factory=dict
    )
    #: The steps made last, in the plan's order: roundings, chamfers and threads (frame.md).
    late: list[Step] = field(default_factory=list)
    #: Where roundings leave the shape to the making (Truth.zones).
    zones: list[tuple[Vec, Vec]] = field(default_factory=list)
    #: The boxes round roundings' pieces (and what rounds them), grown by half the gap: nothing made after may
    #: reach into one (an edge another item cuts across, or stands over, is rounded only where it is left, which
    #: the truth doesn't follow).
    #: Each with the item whose own steps, and those of what stands on it or is cut into it, may reach into it
    #: (an overhang's), or None (a rounding's: nothing may).
    kept: list[tuple[str, Array, Array, str | None]] = field(default_factory=list)
    #: Each thread's rod's material that must stay whole: the thread's id, and points round its stretch from a
    #: wall in from its root out (:func:`_threaded_clear`); what is made after it is held to them too.
    threads: list[tuple[str, Array]] = field(default_factory=list)
    #: How deep each cut up to a face goes, as the generator reads it from its own faces (item 2b's first step).
    resolved: dict[str, float] = field(default_factory=dict)
    #: How deep each cut through the next face goes from a flat face, its first copy's: every copy's is the same, as
    #: the preview records one (forge_occ.resolve; item 2b's second step).
    outs: dict[str, float] = field(default_factory=dict)
    #: Pockets' floors round a rod's side (pocket.md, "Round a side"; revision 28, step 4), by the floor's key.
    floors: dict[tuple[str, int, str], _RoundFloor] = field(default_factory=dict)
    #: Each cut through everything's way (item 2b): the box round its mouth carried along its axis as far as it goes,
    #: which nothing made after it that adds to the part reaches into (the solver asks about a body made after one
    #: that stands in its way: forge_spec.placement._check_closed). A cut through the next face's, a little past
    #: where it comes out; from a turned item's face, the box round all it sweeps where it is.
    ways: list[tuple[str, Array, Array]] = field(default_factory=list)


#: What of a part so far is changed as more is made (:func:`_copied`): its faces.
_CHANGED = frozenset((_Flat, _Round, _Ball, _RoundFloor, _Cone))


def _footprint(f: Feature, axes: tuple[str, str]) -> tuple[tuple[float, float], float]:
    """An item's outline on a face with these axes, about its centre: half sizes and corner radius (frame.md, place.md)."""
    return _draw(f.kind).footprint(f, axes)


def _turn_of(f: Feature) -> tuple[float, float] | None:
    """The cosine and sine of an item's turn in its face's plane, exact on the quarter turns; None if it isn't turned."""
    return None if f.turn is None else _cos_sin(f.turn)


def _cos_sin(degrees: float) -> tuple[float, float]:
    """The cosine and sine of an angle in degrees, exact on the quarter turns."""
    quarters = degrees / 90.0
    if abs(quarters - round(quarters)) < 1e-12:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[round(quarters) % 4]
    t = math.radians(degrees)
    return fs.cos(t), fs.sin(t)


def _turned_half(
    f: Feature, axes: tuple[str, str], foot: _Foot | None = None
) -> tuple[float, float]:
    """The half sizes, along the face's axes, of the box about its point round a turned item's outline (its
    footprint), or round ``foot`` (what it covers, placed at its point: letters' ink's box, off their line's
    middle): its rectangle's corners' circles' centres turned, and their radius past them (a rounded rectangle
    is its inner rectangle widened by its corner's radius all round)."""
    turn = _turn_of(f)
    assert turn is not None
    c, s = turn
    corners = _draw(f.kind).corners(f, axes) if foot is None else None
    if corners is not None:  # an outline of straight sides (a hexagon): the box round its corners turned, exactly
        return (max(abs(c * x - s * y) for x, y in corners) + 0.0, max(abs(s * x + c * y) for x, y in corners) + 0.0)
    if foot is None:
        (h1, h2), r = _footprint(f, axes)
        m1, m2 = 0.0, 0.0
    else:
        (h1, h2), r, (m1, m2) = foot.half, foot.corner, foot.at
    reach = [0.0, 0.0]
    for q1 in (-1.0, 1.0):
        for q2 in (-1.0, 1.0):
            x, y = m1 + q1 * (h1 - r), m2 + q2 * (h2 - r)
            reach = [max(reach[0], abs(c * x - s * y)), max(reach[1], abs(s * x + c * y))]
    return reach[0] + r, reach[1] + r


def _turned_frame(f: Feature, e1: Array, e2: Array) -> tuple[Array, Array]:
    """An item's own first and second ways on its face, turned from the face's first axis towards its second."""
    turn = _turn_of(f)
    if turn is None:
        return e1, e2
    c, s = turn
    return c * e1 + s * e2 + 0.0, c * e2 - s * e1 + 0.0


#: How often the generator turns in a flat face's plane an item that can be (DrawKind.turnable).
_TURNED = 0.2


def _turned_now_and_then(rng: random.Random, f: Feature, face: _Flat) -> Feature | None:
    """Now and then a slot, a rectangular pocket, a rib, a tab, a block, a post or a line of letters on a flat face turned in
    its plane (place.turn), from a stream of its own: a share of turns by quarters' halves, the rest anywhere on a
    half-degree grid, between 0 and 180 degrees (each outline is the same turned half a turn), or for letters all
    the way round (upside down, they read otherwise); None when it isn't turned. A disc (a slot as long as it is
    wide) isn't: it is the same turned."""
    if rng.random() >= _TURNED or not _draw(f.kind).turnable or f.on is None or f.on[1] == "side":
        return None
    try:
        (h1, h2), corner = _footprint(f, face.axes)
    except DoesNotFitError:  # an outline its sizes don't make (generated part 2401): it isn't drawn, turned or not
        return None
    if h1 == h2 == corner:  # a disc (a round pocket's, a slot as long as it is wide): the same turned
        return None
    if _draw(f.kind).turns_all_round:
        nice, most = (30.0, 45.0, 90.0, 180.0, 270.0, 315.0), 359.5
    else:
        nice, most = (30.0, 45.0, 60.0, 120.0, 135.0, 150.0), 179.5
    turn = rng.choice(nice) if rng.random() < 0.5 else _q(rng.uniform(0.5, most), 0.5)
    return replace(f, turn=turn)


# ----------------------------------------------------------------------
# Leaning from square to the face (tilt; place.md, "Leaning on the face"; V2-stage4b-0c.md 3.3, 1b's second move)
# ----------------------------------------------------------------------
#: How often the generator leans an item that can (DrawKind.leans), and the most it leans one (degrees).
_LEANED = 0.2
_MOST_LEAN = 75.0


@dataclass(frozen=True)
class _Lean:
    """How an item leans on its flat face: ``tilt`` degrees (its cosine ``c`` and sine ``s``) towards ``way``, a unit
    vector in the face's two coordinates (turned with the item where it is turned); ``along_first``: its lean is
    along its own first axis, else its second."""

    tilt: float
    c: float
    s: float
    way: tuple[float, float]
    along_first: bool

    @property
    def tan(self) -> float:
        return self.s / self.c

    def in_part(self, face: _Flat) -> Array:
        """Its way as a direction in the part, along the face."""
        return self.way[0] * face.frame.u + self.way[1] * face.frame.v + 0.0

    def direction(self, face: _Flat) -> Array:
        """Its direction: the face's outward normal turned ``tilt`` towards its way (place.md)."""
        return self.c * face.normal + self.s * self.in_part(face) + 0.0


def _lean_of(f: Feature, axes: tuple[str, str]) -> _Lean:
    """How a leaning item leans on a flat face with these axes (a :class:`DoesNotFitError` where it leans towards
    neither)."""
    assert f.tilt is not None
    tilt, towards = f.tilt
    if towards[1] not in axes:
        raise DoesNotFitError(f"{f.id} leans towards {towards}, which isn't one of its face's axes {axes}")
    if not 0.0 < tilt < 90.0:
        raise DoesNotFitError(f"{f.id} leans {tilt:g} degrees: a lean is more than 0 and less than 90")
    sign = 1.0 if towards[0] == "+" else -1.0
    first = towards[1] == axes[0]
    way = (sign, 0.0) if first else (0.0, sign)
    turn = _turn_of(f)
    if turn is not None:  # turned with it: its lean is along its own axis
        ct, st = turn
        way = (ct * way[0] - st * way[1] + 0.0, st * way[0] + ct * way[1] + 0.0)
    t = math.radians(tilt)
    return _Lean(tilt, fs.cos(t), fs.sin(t), way, first)


def _own_halves(f: Feature, axes: tuple[str, str], lean: _Lean) -> tuple[float, float]:
    """A leaning item's half sizes square to its direction, along its lean and across it: a post's own; a boss's
    radius; a hole's widest (its counterbore's, where that is wider), both ways."""
    (h1, h2), _ = _footprint(f, axes)
    if not _draw(f.kind).leans_round:  # a post's or a block's own
        return (h1, h2) if lean.along_first else (h2, h1)
    return h1, h1


def _lean_box(lean: _Lean, at: tuple[float, float], offset: float, along: float, across: float) -> _Foot:
    """The box along the face's axes round a rectangle on it running along a lean's way: ``along`` its half size
    that way, ``across`` its other, its middle ``offset`` along the way from ``at``."""
    w1, w2 = abs(lean.way[0]), abs(lean.way[1])
    centre = (at[0] + offset * lean.way[0], at[1] + offset * lean.way[1])
    return _Foot(centre, (w1 * along + w2 * across, w2 * along + w1 * across), 0.0)


#: A leaning cut's reach on a face without the same material under all of it, in so many strips square to its lean
#: (as the solver takes it: forge_spec.lean.STRIPS).
_STRIPS = 16


def _lean_strips(lean: _Lean, at: tuple[float, float], radius: float, depth: float) -> list[tuple[_Foot, float]]:
    """A blind leaning cut's reach on its face, the generator's way: from its mouth's back edge, ``radius / cos``
    back against its lean from ``at``, to its floor's front edge, ``depth sin + radius cos`` along it, in
    :data:`_STRIPS` strips square to it, each the box round it and the deepest the cut goes under it, at its deeper
    edge (``depth cos + radius sin`` where it holds the floor's back edge)."""
    c, s = lean.c, lean.s
    start, end = -radius / c, depth * s + radius * c
    peak = depth * s - radius * c
    found = []
    for k in range(_STRIPS):
        a, b = start + (end - start) * k / _STRIPS, start + (end - start) * (k + 1) / _STRIPS
        deep = depth * c + radius * s if a <= peak <= b else max(
            (min(depth, (x + radius * c) / s) - x * s) / c for x in (a, b))  # fmt: skip
        found.append((_lean_box(lean, at, (a + b) / 2, (b - a) / 2, radius), deep))
    return found


def _leans_over(f: Feature, face: _Flat) -> bool:
    """Whether the generator leans an item on a face without the same material under all of it (V2-stage4b-0c.md 3.5,
    revision 25): a blind hole, a boss or a post, on a dome's flat face or a flared cone's top (a rectangle or a
    disc, out of any hollow), where its own model of the material under each point is the solver's (falling away
    from its centre). Not right through: where all it crosses has the same material only, which it doesn't draw."""
    if _draw(f.kind).cut_out and (f.depth is None or f.end is not None):
        return False
    return (face.dome > 0 or face.flare[1] > 0) and face.shape in ("rect", "disc") and face.hollow is None \
        and math.isinf(face.room) and face.slant is None  # fmt: skip


def _leaning_foot(f: Feature, axes: tuple[str, str]) -> tuple[float, float]:
    """The half sizes of the box round a leaning item's foot about its point (place.md: its cross-section's section
    by the face, drawn out along its lean by 1 / cos(tilt)), along the face's two axes: what it is placed by."""
    lean = _lean_of(f, axes)
    along, across = _own_halves(f, axes, lean)
    return _lean_box(lean, (0.0, 0.0), 0.0, along / lean.c, across).half




def _on_flat_leaning(f: Feature, face: _Flat, index: int, part: _Part, strict: bool) -> list[Copy]:
    """Every copy of a hole, a boss or a post leaning on one copy of a flat face (place.md, "Leaning on the face").

    Its direction ``u`` is the face's outward normal turned ``tilt`` towards
    its way; its cross-section, square to ``u``, is what it is unleaning. A
    boss or a post is that cross-section run along ``u`` from far enough back
    that all of it is past the face's plane, out to its height, and kept on
    the face's open side; a hole (and its counterbore) its circle run along
    ``-u`` into the material, its depth, or right through: on until all of it
    is past the far face, ``(T + r sin) / cos``, and kept within the face's
    ``T`` of material, which is the same under all of it (``_level``).

    What it covers, as the generator keeps it clear of everything else (and
    the face's edges, and its far face's): the box round all of it seen
    along the face's normal, from its foot (its cross-section's section by
    the face, ``1 / cos(tilt)`` longer along its lean) to its top's
    cross-section, ``height sin(tilt)`` along its lean (a cut: to its floor
    or the far face, against it). Placed by its foot's box, as the solver
    places it; its faces take nothing yet; it is neither rounded nor
    threaded.
    """
    if not _draw(f.kind).leans:
        raise DoesNotFitError(f"{f.id}: the generator leans a hole, a boss or a post")
    if f.recess is not None and f.recess[0] == "countersink":
        raise DoesNotFitError(f"{f.id}: a countersunk hole doesn't lean yet")
    if f.turn is not None and not _draw(f.kind).turnable:
        raise DoesNotFitError(f"{f.id}: the generator turns a post that leans, not a {f.kind}")
    if f.pattern is not None and _pattern_draw(f.pattern.kind).at_the_corners and face.shape != "rect":
        raise DoesNotFitError(f"{f.id}: corners are a rectangle's")
    if f.pattern is not None and not _names_the_axes(f.pattern, face.axes):
        raise DoesNotFitError(f"{f.id}: its pattern's values don't run along {face.key}'s axes {face.axes}")
    for axis in (f.pattern.axis if f.pattern is not None else None, *f.place):
        if axis and axis not in face.axes:
            raise DoesNotFitError(f"{f.id}: {axis} isn't one of {face.key}'s axes {face.axes}")
    # On a dome's flat face or a flared cone's top: the material along its lean, strip by strip. A leaning box's side
    # (revision 26, item 5) has the box's size across it under all of it.
    over = not (face.uniform or face.leans)
    if over and not _leans_over(f, face):
        raise DoesNotFitError(f"{f.id} leans on {face.key}, which hasn't the same material under all of it")
    lean = _lean_of(f, face.axes)
    if strict and lean.tilt > _MOST_LEAN:
        raise DoesNotFitError(f"{f.id} leans more than {_MOST_LEAN:g} degrees")
    thick = face.material
    along, across = _own_halves(f, face.axes, lean)
    cut = _draw(f.kind).cut_out
    # A cut's bores: the hole's, then its counterbore's, each its radius and its depth along its axis (None: right
    # through); how far each reaches against the lean, seen along the normal: to its floor's far side, or the far
    # face's section of it.
    bores: list[tuple[float, float | None]] = []
    if cut:
        bores.append((f.sizes["diameter"] / 2, f.depth))
        if f.recess is not None:
            bores.append((f.recess[1] / 2, f.recess[2]))
        # Its foot's far side back against the lean, too: a shallow cut's floor may reach less far (generated part 669's
        # neighbour, a boss's foot, was held apart from a leaning foot by less than the foot).
        low = min(-along / lean.c, *(-thick * lean.tan - r / lean.c if d is None else -d * lean.s - r * lean.c
                                     for r, d in bores))  # fmt: skip
        high = along / lean.c
        deepest = max(thick if d is None else d * lean.c + r * lean.s for r, d in bores)
    else:
        height = f.sizes[_draw(f.kind).stand_height]
        # Its foot's front, too: a short one's top may reach less far along the lean than its foot (generated part
        # 669: two bosses 2 mm tall leaning 45 degrees along their row, their feet overlapping).
        low, high = -along / lean.c, max(along / lean.c, height * lean.s + along * lean.c)
        deepest = 0.0
    spots = _flat_spots(f, face)
    covers = [_lean_box(lean, at, (low + high) / 2, (high - low) / 2, across) for at in spots]
    out = part.flats.get(face.exit) if face.exit is not None else None
    if strict:
        for k, cover in enumerate(covers):
            if not face.holds(cover, GAP):
                raise DoesNotFitError(f"{f.id} copy {k}, leaning, doesn't lie wholly over {face.key}")
            for other in face.taken + covers[:k]:
                if not cover.clear_of(other, GAP):
                    raise DoesNotFitError(f"{f.id} copy {k}, leaning, meets something else on {face.key}")
        if not cut and along * lean.tan > min(face.material_under(cover) if over else thick for cover in covers) - GAP:
            # It reaches back into the face from its foot (the solver asks for that much material under it).
            raise DoesNotFitError(f"{f.id} leans further back into {face.key} than its material")
        if cut and over:  # blind, each bore held to the material along its lean, strip by strip (forge_spec.lean)
            for at, (r, d) in itertools.product(spots, bores):
                assert d is not None
                if any(deep > face.material_under(strip) - GAP for strip, deep in _lean_strips(lean, at, r, d)):
                    raise DoesNotFitError(f"{f.id}, leaning, is deeper than the material along it under {face.key}")
            if f.recess is not None and f.depth is not None and f.recess[2] > f.depth - GAP:
                raise DoesNotFitError(f"{f.id}'s counterbore is as deep as it is")
        elif cut:
            for r, d in bores:
                if d is not None and d * lean.c + r * lean.s > thick - GAP:
                    raise DoesNotFitError(f"{f.id}, leaning, is deeper than the material under {face.key}")
            if f.recess is not None and f.depth is not None and f.recess[2] > f.depth - GAP:
                raise DoesNotFitError(f"{f.id}'s counterbore is as deep as it is")
            if out is None:
                raise DoesNotFitError(f"{f.id} would come out where {face.exit} is pressed against another")
            for k, near in enumerate(covers):
                cover = _on_exit(face, out, near)
                # Over its far face all the way, as on its own: none of it comes near the part's other sides.
                if not out.holds(cover, GAP):
                    raise DoesNotFitError(f"{f.id} copy {k}, leaning, doesn't lie wholly over {face.exit}")
                for foot in out.taken if f.depth is None else ():
                    if not cover.clear_of(foot, GAP):
                        raise DoesNotFitError(f"{f.id} comes out through {face.exit} where something is")
                for foot, deep in out.dug:
                    if not cover.clear_of(foot, 0.0) and abs(deepest + deep - thick) < 0.3:
                        raise DoesNotFitError(f"{f.id} all but breaks into a cut from the far side")
    n = face.normal
    w = lean.in_part(face)
    u = lean.direction(face)
    tilted = lean.c * w - lean.s * n + 0.0  # its lean's way square to its direction
    side = np.asarray(np.cross(n, w), dtype=np.float64) + 0.0  # across its lean: (tilted, side, u) right-handed
    made = []
    first = len(part.steps)
    for k, at in enumerate(spots):
        p = _point(face, at)
        copy_index = index + k
        made.append(Copy(f.id, copy_index, face.key, _t(p), _t(n), face.axes, lean=_t(u)))
        if cut:
            for r, d in bores:
                back = r * lean.tan + 1.0  # all of its circle past the face's plane
                if d is None:
                    run, keep, reach = (thick + r * lean.s) / lean.c + 1.0, (-thick, 0.0), (REACH, REACH)
                else:
                    run, keep, reach = d, (-(d * lean.c + r * lean.s) - 1.0, 0.0), (0.0, REACH)
                rod = Prism(_t(p), _t(tilted), _t(side), _t(u), (r, r), r, -run, back)
                part.steps.append(Step(f.id, copy_index, False, Kept(rod, _t(p), _t(n), *keep), reach))
        else:
            height = f.sizes[_draw(f.kind).stand_height]
            corner = along if _draw(f.kind).leans_round else 0.0
            body = Prism(_t(p), _t(tilted), _t(side), _t(u), (along, across), corner, -(along * lean.tan + 1.0),
                         height)  # fmt: skip
            top = height * lean.c + along * lean.s + 1.0
            part.steps.append(Step(f.id, copy_index, True, Kept(body, _t(p), _t(n), 0.0, top), (REACH, 0.0)))
            if strict and face.leans:  # on a leaning box's side: clear of the face the box leans on (revision 26)
                ends = [p + s1 * along / lean.c * w + s2 * across * side for s1 in (-1, 1) for s2 in (-1, 1)]
                ends += [p + height * u + s1 * along * tilted + s2 * across * side for s1 in (-1, 1) for s2 in (-1, 1)]
                _leaning_side_clear(f, face, ends, part)
            # Leaning on a turned item's face, its faces take nothing yet, as the solver has them (generated part 5332:
            # a hole in the far face of a block leaning on a turned block's side). Turned in its face too, they are
            # its faces as upright and unturned, turned, then leaned (V2-stage4b-0c.md 3.5, revision 27, item 9).
            if not face.turned:
                _leaning_far(f, copy_index, p, n, u, w, tilted, side, height, along, across, lean, face, part)
                if not _draw(f.kind).leans_round:
                    _leaning_sides(f, copy_index, p, n, u, w, tilted, side, height, along, across, lean, part,
                                   face)  # fmt: skip
                else:
                    _leaning_round_side(f, copy_index, p, n, u, w, tilted, side, height, along, lean, part)
    if strict and not cut:
        _stands_in_air(f, made, part.steps[first:], (*part.steps[:first], *part.late))
    for k, at in enumerate(spots):
        face.taken.append(covers[k])
        if cut and f.depth is None and out is not None:
            # Where it comes out, as the solver keeps what stands there clear of it: its widest circle (its
            # counterbore's, where it has one) across its section, moved to where its axis meets the far face
            # (generated part 2345: a boss over a leaning counterbored hole's way out).
            r = max(_own_halves(f, face.axes, lean))
            out.taken.append(_on_exit(face, out, _lean_box(lean, at, -thick * lean.tan, r / lean.c, r)))
        elif cut:
            face.dug.append((covers[k], deepest))
    return made


def _leaning_far(f: Feature, index: int, p: Array, n: Array, u: Array, w: Array, tilted: Array, side: Array,
                 height: float, along: float, across: float, lean: _Lean, face: _Flat, part: _Part) -> None:  # fmt: skip
    """A leaning item's far face (1b's step 5, with item 2b), named as with it upright and oriented as it leans: its
    axes the face's own turned by its lean (each the part of it along the way it leans turned to ``tilted``, the part
    across kept), its outline its own cross-section, the material under it its own back along its axis (a
    :class:`_Flat`'s ``slant``). A cut right through it goes on through the face it leans on (its ``leant``), where
    that has the same material under all of it, and comes out of that face's far face (:func:`_through_leaning`)."""
    name = "+end" if _draw(f.kind).leans_round else _named(n)
    a1, a2 = _turned_frame(f, face.frame.u, face.frame.v)  # turned in its face, its own axes turned so

    def leaned(a: Array) -> Vec:
        return _t(float(fv.matmul(a, w)) * tilted + float(fv.matmul(a, side)) * side + 0.0)

    if _draw(f.kind).leans_round:
        shape, half = "disc", (along, along)
    else:
        shape, half = "rect", (along, across) if lean.along_first else (across, along)
    key = (f.id, index, name)
    part.flats[key] = _Flat(key, p + height * u, u.copy(), face.axes, shape, half, height, None,
                            oriented=(leaned(a1), leaned(a2)), slant=(_unturned_way(f, lean), lean.tan),
                            leant=(face.key, lean.c, lean.s) if face.uniform else None)  # fmt: skip


def _unturned_way(f: Feature, lean: _Lean) -> tuple[float, float]:
    """The way an item leans, along its face's axes, as with it unturned (turned in its face, it leans along its own
    turned axis: its far face's own coordinates are as with it upright and unturned)."""
    turn = _turn_of(f)
    if turn is None:
        return lean.way
    c, s = turn
    w1, w2 = lean.way
    return (round(c * w1 + s * w2) + 0.0, round(c * w2 - s * w1) + 0.0)


def _through_leaning(f: Feature, face: _Flat, p: Array, n: Array, foot: _Foot, part: _Part, strict: bool) -> float:
    """How far along its axis a cut right through a leaning item's far face goes from its point ``p`` (V2-stage4b-0c.md
    3.5, revision 26, item 5), as the generator reads its own faces: its own material back along its axis to the face
    it leans on, then on through that face's material ``T``, the same under all of it, until all of it is past it,
    ``(T + a sin) / cos``, ``a`` how far its outline's box reaches along the lean (a hole's bore's radius). It comes out of
    that face's far face, ``T tan`` on against the lean from where its axis meets it, drawn out along the lean by 1 /
    cos there: wholly on it, clear of what is there, and what is put there after keeps clear of it; nothing cut into
    that far face before is under where it crosses the material (else its material isn't the same under all of it).
    A :class:`DoesNotFitError` where it doesn't fit so, or the item leans on a face without the same material under
    all of it."""
    if face.leant is None or face.slant is None:
        raise DoesNotFitError(f"{f.id} can't go right through {face.key}")
    key, c, s = face.leant
    host = part.flats[key]
    out = part.flats.get(host.exit) if host.exit is not None else None
    if out is None or host.exit is None or host.exit[2].startswith("inner"):
        raise DoesNotFitError(f"{f.id} right through {face.key} would come out nowhere the generator keeps")
    big_n = host.normal
    square = float(fv.matmul(n, big_n))
    own = float(fv.matmul(p - host.centre, big_n)) / square
    (w1, w2), _ = face.slant
    h1, h2 = foot.half
    if f.recess is not None:  # a hole's counterbore or countersink is at its mouth: its bore goes on through
        h1 = h2 = f.sizes["diameter"] / 2
    along, across = abs(w1) * h1 + abs(w2) * h2, abs(w2) * h1 + abs(w1) * h2
    thick = host.material
    on = (thick + along * s) / c
    meets = p - own * n
    lean = n - square * big_n
    lean = lean / float(fv.norm(lean))  # the way it leans, along the face it leans on
    exit_at = meets - thick / c * n
    o1, o2, _ = out.frame.components(lean)
    mine = _Foot(out.frame.plane(exit_at), (abs(o1) * along / c + abs(o2) * across, abs(o2) * along / c + abs(o1) * across),
                 0.0)  # fmt: skip
    if strict:
        if not out.holds(mine):
            raise DoesNotFitError(f"{f.id} right through {face.key} doesn't come out wholly on {out.key}")
        if any(not mine.clear_of(other, GAP) for other in out.taken):
            raise DoesNotFitError(f"{f.id} right through {face.key} comes out through {out.key} where something is")
        # All it crosses of the material, seen along the face's normal: from its section where its axis meets the face
        # it leans on to where it is all past the far face.
        crossed = [meets + t * (-n) + q for t in (0.0, on) for q in (along / c * lean, -along / c * lean)]
        for g in (host, out):  # each in its own face's coordinates
            ends = [g.frame.plane(q) for q in crossed]
            g1, g2, _ = g.frame.components(lean)
            lo = (min(e[0] for e in ends), min(e[1] for e in ends))
            hi = (max(e[0] for e in ends), max(e[1] for e in ends))
            region = _Foot(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2),
                           ((hi[0] - lo[0]) / 2 + abs(g2) * across, (hi[1] - lo[1]) / 2 + abs(g1) * across), 0.0)  # fmt: skip
            if any(not region.clear_of(dug, GAP) for dug, _ in g.dug):
                raise DoesNotFitError(f"{f.id} right through {face.key} crosses a cut into what it leans on")
    out.taken.append(mine)
    return own + on


def _leaning_sides(f: Feature, index: int, p: Array, n: Array, u: Array, w: Array, tilted: Array, side: Array,
                   height: float, along: float, across: float, lean: _Lean, part: _Part, face: _Flat) -> None:  # fmt: skip
    """A leaning box's sides (V2-stage4b-0c.md 3.3, a leaning item's sides): each its upright side less the band along
    its foot as high as its foot rises on the low side (its half size along its lean times its tilt's tan), above
    which its cross-section is wholly clear of the face it leans on; named as with it upright and oriented as it leans,
    the box's own size across it under it, a cut through it coming out on the side across."""
    rise = along * lean.tan
    if height <= rise:
        return  # its foot reaches all the way up its sides: they take nothing
    turn = _turn_of(f)
    e1, e2 = face.frame.u, face.frame.v

    def leaned(a: Array) -> Array:
        if turn is not None:  # turned in its face first, from its first axis towards its second (revision 27, item 9)
            c, s = turn
            a1, a2 = float(fv.matmul(a, e1)), float(fv.matmul(a, e2))
            a = a + (c * a1 - s * a2 - a1) * e1 + (s * a1 + c * a2 - a2) * e2 + 0.0
        return float(fv.matmul(a, w)) * tilted + float(fv.matmul(a, side)) * side + float(fv.matmul(a, n)) * u + 0.0

    # As upright and unturned, its lean along one of its face's axes, its sides named so.
    if turn is None:
        w0, side0 = w, side
    else:
        w1, w2 = _unturned_way(f, lean)
        w0 = w1 * e1 + w2 * e2 + 0.0
        side0 = np.asarray(np.cross(n, w0), dtype=np.float64) + 0.0
    extent = {_named(w0)[1]: 2.0 * along, _named(side0)[1]: 2.0 * across, _named(n)[1]: height - rise}
    for upright, half in ((w0, along), (side0, across)):
        for sign in (1.0, -1.0):
            d = sign * upright + 0.0
            name, other = _named(d), _named(-d)
            b1, b2 = _flat_axes(name)
            key = (f.id, index, name)
            part.flats[key] = _Flat(key, p + half * leaned(d) + (height + rise) / 2 * u, leaned(d), (b1, b2), "rect",
                                    (extent[b1] / 2, extent[b2] / 2), 2.0 * half, (f.id, index, other),
                                    oriented=(_t(leaned(_v(unit_of("+" + b1)))), _t(leaned(_v(unit_of("+" + b2))))),
                                    leans=True)  # fmt: skip


def _leaning_round_side(f: Feature, index: int, p: Array, n: Array, u: Array, w: Array, tilted: Array, side: Array,
                        height: float, radius: float, lean: _Lean, part: _Part) -> None:  # fmt: skip
    """A leaning boss's or cylinder's side (V2-stage4b-0c.md 3.3, a leaning item's sides): its upright side less the
    band along its foot as high as its foot rises on the low side (its radius times its tilt's tan), oriented as it
    leans: running along its frame axis from its end with the lesser coordinate, as upright."""
    rise = radius * lean.tan
    if height <= rise:
        return  # its foot reaches all the way up its side: it takes nothing

    def leaned(a: Array) -> Vec:
        return _t(float(fv.matmul(a, w)) * tilted + float(fv.matmul(a, side)) * side + float(fv.matmul(a, n)) * u + 0.0)

    up = _named(n)
    zero, quarter = TURN_AXES[up[1]]
    start = p + rise * u if up[0] == "+" else p + height * u  # its foot at its start, or at its far end
    key = (f.id, index, "side")
    part.rounds[key] = _Round(key, up[1], start + 0.0, height - rise, radius,
                              oriented=(leaned(_v(unit_of("+" + zero))), leaned(_v(unit_of("+" + quarter))),
                                        leaned(_v(unit_of("+" + up[1])))))  # fmt: skip


def _clear_of_the_lean(f: Feature, side: _Flat, new: Sequence[Step], part: _Part) -> None:
    """What stands on a leaning box's side, or on its far face, stays clear of the face the box leans on, by the gap
    (V2-stage4b-0c.md 3.3, step 5's sides): every corner of the box round each of its solids, as the solver asks of the
    box round it as it stands upright on the face, moved with the box. On the far face of a box leaning steeply, a
    post near its low edge reaches down past that face (generated part 247's mutant, a post 0.6 mm longer: drawn, the
    solver asked about it)."""
    item, index, _ = side.key
    leaner = next((c for c in part.copies.get(item, []) if c.index == index), None)
    under = part.flats.get(leaner.host) if leaner is not None and leaner.host is not None else None
    if under is None:
        return
    for step in new:
        solid = step.solid
        if not step.add or not isinstance(solid, Prism):
            continue
        p, e1, e2, n = (_v(x) for x in (solid.centre, solid.first, solid.second, solid.normal))
        (h1, h2), heights = solid.half, (max(solid.low, 0.0), solid.high)
        for s1, s2, t in itertools.product((-h1, h1), (-h2, h2), heights):
            corner = p + s1 * e1 + s2 * e2 + t * n
            if float(fv.matmul(corner - under.centre, under.normal)) < GAP:
                raise DoesNotFitError(f"{f.id} reaches down to the face {item} leans on")


def _leaning_side_clear(f: Feature, face: _Flat, points: Sequence[Array], part: _Part) -> None:
    """What leans on a leaning box's side stays clear of the face the box leans on, by the gap (revision 26, item 5),
    as the solver asks (forge_spec.placement._clear_of_the_lean): every corner of the box round it as it leans on the
    side with the box upright (here, the box round ``points``: its foot's and its top's corners, round what the
    solver bounds), leaned with the box."""
    item, index, name = face.key
    leaner = next((c for c in part.copies.get(item, []) if c.index == index), None)
    under = part.flats.get(leaner.host) if leaner is not None and leaner.host is not None else None
    if under is None or leaner is None or face.oriented is None:
        return
    inner = name.startswith("inner ")
    normal = _v(unit_of(name.removeprefix("inner ")))
    upright = (_v(unit_of("+" + face.axes[0])), _v(unit_of("+" + face.axes[1])), -normal if inner else normal)
    tipped = (_v(face.oriented[0]), _v(face.oriented[1]), _v(face.normal))
    pivot = _v(leaner.point)

    def turn(q: Array, src: tuple[Array, Array, Array], dst: tuple[Array, Array, Array]) -> Array:
        d = q - pivot
        return pivot + sum((float(fv.matmul(d, src[j])) * dst[j] for j in range(3)), _v((0.0, 0.0, 0.0)))

    back = np.array([turn(q, tipped, upright) for q in points])
    lo, hi = back.min(axis=0), back.max(axis=0)
    for c in itertools.product(*zip(lo, hi, strict=True)):
        corner = turn(np.array(c), upright, tipped)
        if float(fv.matmul(corner - under.centre, under.normal)) < GAP:
            raise DoesNotFitError(f"{f.id} reaches down to the face {item} leans on")


def _leaned_now_and_then(rng: random.Random, f: Feature, face: _Flat) -> Feature | None:
    """Now and then a hole (plain or counterbored), a boss, a post, a block or a cylinder (turned or not; a body in schema
    1.5) on a face with the same material
    under all of it leaning (tilt, tilt_towards), from a stream of its own: a share of leans by nice angles, the rest
    anywhere on a half-degree grid up to the most Forge leans one, towards either way of either of the face's axes;
    None when it doesn't lean."""
    if rng.random() >= _LEANED or not _draw(f.kind).leans or f.on is None or f.on[1] == "side":
        return None
    if not (face.uniform or face.leans or _leans_over(f, face)) or f.angle is not None or (f.recess is not None
                                                                              and f.recess[0] == "countersink"):
        return None
    tilt = rng.choice((10.0, 15.0, 20.0, 30.0, 45.0, 60.0)) if rng.random() < 0.5 else _q(rng.uniform(0.5, _MOST_LEAN), 0.5)
    towards = rng.choice(("+", "-")) + rng.choice(face.axes)
    return replace(f, tilt=(tilt, towards))


def _turns_with(f: Feature, face: _Flat) -> bool:
    """Whether the generator puts an item on a turned face (place.md, "A turned item's far face"), turned with it: a
    cut whose faces it keeps none of, or one standing as a box or a rod does (its own far face, turned so)."""
    from .items.draw.protocol import DrawKind

    entry = _draw(f.kind)
    if entry.cut_out:
        return entry.cuts_turned_faces
    return type(entry).stand_flat is DrawKind.stand_flat or entry.spun or entry.turns_its_outline


def _turned_sides(part: _Part, item: str, index: int, p: Array, up: str, axes: tuple[str, str],
                  sizes: tuple[float, float, float], turn: float) -> None:  # fmt: skip
    """A turned box's sides (place.md, "A turned item's faces"): each its own face, named as with the box upright, its
    axes turned with it, the box's own size across it under it, a cut through it coming out on the side across."""
    c, s = _cos_sin(turn)
    e1, e2 = _v(unit_of("+" + axes[0])), _v(unit_of("+" + axes[1]))
    ways = {axes[0]: c * e1 + s * e2 + 0.0, axes[1]: c * e2 - s * e1 + 0.0, up[1]: _v(unit_of("+" + up[1]))}
    length, width, height = sizes
    extent = {axes[0]: length, axes[1]: width, up[1]: height}
    n = _v(unit_of(up))
    middle = p + height / 2 * n
    for axis in axes:
        for sign in ("+", "-"):
            name, other = sign + axis, ("-" if sign == "+" else "+") + axis
            d = (1.0 if sign == "+" else -1.0) * ways[axis]
            b1, b2 = _flat_axes(name)
            part.flats[(item, index, name)] = _Flat(
                (item, index, name), middle + extent[axis] / 2 * d, d, (b1, b2), "rect",
                (extent[b1] / 2, extent[b2] / 2), extent[axis], (item, index, other), level=True,
                oriented=(_t(ways[b1]), _t(ways[b2])))  # fmt: skip


def _profile_box(f: Feature) -> tuple[tuple[float, float], tuple[float, float]]:
    """The box round an extrusion's outline or a revolution's half outline: its least and greatest coordinates; an
    extrusion turned in its face's plane, round its outline turned so about its point (V2-stage4b-0c.md 3.5, revision
    26, item 7)."""
    assert f.outline is not None
    return _turned_profile(f).box()


def _turned_profile(f: Feature) -> Outline2:
    """An extrusion's outline in its face's coordinates about its point: turned by its ``place.turn`` where it has one
    (its corners and its arcs' centres turned, each arc turning the way it did)."""
    assert f.outline is not None
    shape = outline_of(f.outline[0], dict(f.outline[1]))
    turn = _turn_of(f)
    if turn is None:
        return shape
    c, s = turn

    def at(q: tuple[float, float]) -> tuple[float, float]:
        return (c * q[0] - s * q[1] + 0.0, s * q[0] + c * q[1] + 0.0)

    return Outline2(at(shape.start), tuple((at(to), None if centre is None else at(centre), clockwise)
                                           for to, centre, clockwise in shape.sides))  # fmt: skip


def _extent(
    f: Feature, axes: tuple[str, str]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """How far an item reaches back and forth along a face's two axes from the point it is placed by (place.md): an extrusion's outline, from its point (0, 0); anything else, its footprint about its centre; turned, the box round its turned outline; leaning, the box round its foot (its cross-section's section by the face)."""
    if f.tilt is not None:
        h1, h2 = _leaning_foot(f, axes)
        return (-h1, h1), (-h2, h2)
    if f.turn is not None and not _draw(f.kind).turns_its_outline:
        h1, h2 = _turned_half(f, axes)
        return (-h1, h1), (-h2, h2)
    return _draw(f.kind).extent(f, axes)


def _line_length(f: Feature) -> float:
    """A line of letters' length (text.md): its letters' advances, its capitals ``height`` tall."""
    from forge_spec.font import CAP_HEIGHT

    assert f.words is not None
    return line_pieces(f.words)[1] * f.sizes["height"] / CAP_HEIGHT


def _right(face: _Flat) -> Array:
    """The way letters on a flat face run: its up (the face's second axis) across its outward normal (text.md)."""
    return np.asarray(np.cross(face.frame.v, face.normal), dtype=np.float64)






def _pattern_draw(mode: str) -> PatternDraw:
    """The pattern mode's entry in the ``draw`` role's modes, asked when drawing (as :func:`_draw`)."""
    from .items.draw.pattern import PATTERN_DRAW

    return PATTERN_DRAW[mode]


def _offsets(pattern: Pattern | None, face: _Flat | None) -> list[tuple[float, float]]:
    """Each copy's offset from the pattern's centre along the face's two axes, in the order they are numbered (place.md)."""
    if pattern is None:
        return [(0.0, 0.0)]
    v, c, kind = pattern.values, pattern.counts, pattern.kind
    return _pattern_draw(kind).offsets(pattern, face, v, c, kind)


def _names_the_axes(pattern: Pattern, axes: tuple[str, str]) -> bool:
    """Whether a pattern's values and counts that run along an axis name the face's two (place.md): a grid's pitches and counts, a rectangle's sides, the corners' insets."""
    a1, a2 = axes
    want = _pattern_draw(pattern.kind).axis_names(a1, a2)
    if want is None:
        return True
    return set(pattern.values) == want[0] and set(pattern.counts) == want[1]


def _centre_along(
    face: _Flat,
    k: int,
    pos: Position,
    offsets: list[float],
    extent: tuple[float, float],
    whole: bool,
) -> float:
    """The pattern's centre along the face's ``k``-th axis (place.md, "On a flat face"): from an edge to the item's point, or to its edge, ``extent`` (how far it reaches back and forth from its point) away."""
    centre = face.coords()[k]
    half = face.half[
        k
    ]  # a disc's and a ring's are its radius both ways; an outline's, its box's
    if pos.mode in ("none", "centred"):
        return centre
    if pos.mode == "offset":
        return centre + pos.distance
    sign = 1.0 if pos.side[0] == "+" else -1.0
    edge = centre + sign * half
    if whole:  # a circle is measured to its centre
        return edge - sign * pos.distance
    nearest = max(offsets) if sign > 0 else min(offsets)
    reach = (extent[1] if sign > 0 else extent[0]) if pos.to == "edge" else 0.0
    return edge - sign * pos.distance - reach - nearest


def _flat_spots(f: Feature, face: _Flat) -> list[tuple[float, float]]:
    """Where each copy's centre is on a flat face, along its two axes."""
    pattern = f.pattern
    extent = _extent(f, face.axes)
    if pattern is not None and _pattern_draw(pattern.kind).at_the_corners:
        cu, cv = face.coords()
        i1, i2 = (
            pattern.values[f"inset_{face.axes[0]}"],
            pattern.values[f"inset_{face.axes[1]}"],
        )
        h1, h2 = face.half
        return [
            (cu + s1 * (h1 - i1), cv + s2 * (h2 - i2))
            for s1 in (-1, 1)
            for s2 in (-1, 1)
        ]
    offsets = _offsets(pattern, face)
    whole = pattern is not None and _pattern_draw(pattern.kind).round_whole
    centre = [
        _centre_along(
            face,
            k,
            f.place.get(axis, Position("none")),
            [o[k] for o in offsets],
            extent[k],
            whole,
        )
        for k, axis in enumerate(face.axes)
    ]
    return [(centre[0] + o[0], centre[1] + o[1]) for o in offsets]


def _point(face: _Flat, at: tuple[float, float]) -> Array:
    return face.frame_at(at).origin


def _on_exit(face: _Flat, out: _Flat, foot: _Foot) -> _Foot:
    """A footprint on a face as the face a cut through it comes out on reads it: the same where their axes run the same
    ways; else (a turned item's far face, its cuts coming out on its host's far face) at the same point along the
    cut, the box round it along the far face's axes, a disc a disc (exit run 1436: a hole through a turned tab's far
    face came out under a block standing on the far end, its place read in the tab's coordinates)."""
    near, far = face.frame, out.frame
    if near._u == far._u and near._v == far._v:
        return foot
    at = far.plane(near.point(foot.at))
    if foot._disc():
        return _Foot(at, foot.half, foot.corner)
    (a1, a2, _), (b1, b2, _) = far.components(near.u), far.components(near.v)
    h1, h2 = foot.half
    return _Foot(at, (abs(a1) * h1 + abs(b1) * h2, abs(a2) * h1 + abs(b2) * h2), 0.0)


def _exit_over(face: _Flat, under: float) -> tuple[str, int, str] | None:
    """The face a cut right through what stands on ``face`` comes out on: ``face``'s own, where the material under
    what stands there is the face's all over it. On a flared cone's end, past its smaller end's radius, it isn't:
    a line down there comes out of the cone's flank, one further in out of its far end, and right through what
    stands there has no one depth (generated part 4468: a pocket right through a post on a cone's base, cut by the
    generator only as deep as the least under the whole post, by Forge out of the cone's top)."""
    if face.flare[1] > 0 and under < face.material - 1e-9:
        return None
    return face.exit


def _register_box(part: _Part, item: str, index: int, base: Array, up: str, axes: tuple[str, str],
                  sizes: tuple[float, float, float], under: float, exit_key: tuple[str, int, str] | None) -> None:  # fmt: skip
    """A box's faces (a block's or a post's): its far face over its host's material, its sides across it."""
    length, width, height = sizes
    n = _v(unit_of(up))
    e = {axes[0]: length, axes[1]: width, up[1]: height}
    middle = base + height / 2 * n
    for axis in "xyz":
        for sign in (1.0, -1.0):
            name = ("+" if sign > 0 else "-") + axis
            if name == ("-" if up[0] == "+" else "+") + up[1]:
                continue  # the face it is joined by
            d = _v(unit_of(name))
            centre = middle + e[axis] / 2 * d
            fa = _flat_axes(name)
            half = (e[fa[0]] / 2, e[fa[1]] / 2)
            if name == up:
                material, out = height + under, exit_key
            else:
                material, out = (
                    e[axis],
                    (item, index, ("-" if sign > 0 else "+") + axis),
                )
            part.flats[(item, index, name)] = _Flat(
                (item, index, name), centre, d, fa, "rect", half, material, out, level=name != up
            )


def _first(f: Feature, part: _Part) -> None:
    _draw(f.kind).first(f, part)


def _hosts_standing(part: _Part, item: str) -> bool:
    """Whether things are drawn standing on a face of ``item``: as its kind's entry says, and a first body's also as
    its entry says of one (a cone takes what stands on its ends as the first body; standing on a face, what is cut)."""
    entry = _draw(part.kinds[item])
    return entry.hosts_standing or (entry.first_hosts_standing and item == next(iter(part.kinds)))


# ----------------------------------------------------------------------
# Outlines (extrusion.md, revolution.md; docs/V2-stage4.md, 6.6)
# ----------------------------------------------------------------------
#: The outlines an extrusion's first body is drawn with, and the half outlines a revolution's.
PUSHED = ("L", "T", "stadium", "corner")
TURNED = ("flange", "knob", "pulley")


def outline_of(shape: str, p: Mapping[str, float]) -> Outline2:
    """An outline the generator draws, from its sizes; a :class:`DoesNotFitError` where they don't make one.

    - ``L``: ``a`` along the first axis, ``b`` along the second, legs ``t`` thick;
    - ``T``: a bar ``w`` wide and ``t`` thick on a stem ``s`` wide, ``h`` high in all;
    - ``stadium``: ``l`` long, ``w`` wide, its ends round;
    - ``corner``: ``a`` by ``b``, its (+, +) corner rounded to ``r`` and its (-, +) corner cut back ``c``;
    - ``flange`` (turned): a disc ``R`` in radius and ``t`` thick, a hub ``rh`` in radius rising to ``h``,
      a bore ``rb`` in radius (0: none);
    - ``knob`` (turned): a stem ``rs`` in radius to ``h1``, a disc ``R`` in radius from ``h1`` to ``h2``,
      its rim rounded ``c`` above and below;
    - ``pulley`` (turned): ``R`` in radius and ``h`` high, a groove ``g`` in radius round its rim at
      half its height, a bore ``rb`` in radius;
    - ``spire`` (turned): a foot ``R`` in radius narrowing straight up to ``rt`` at ``h1``, a stem that wide on
      up to ``h`` (its side leaving its -end's rim sloping: V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-ninth
      part);
    - ``socket`` (turned): a ring ``h`` high, ``R`` in radius at its -end and ``rt`` at its +end, its bore ``rb`` and
      ``rbt`` there, its side and its bore straight between (each sloping from its -end's rim: its fortieth part).
    """

    def need(*conditions: bool) -> None:
        if not all(conditions):
            raise DoesNotFitError(f"a {shape} outline isn't made by {dict(p)}")

    def straight(
        *points: tuple[float, float],
    ) -> tuple[tuple[tuple[float, float], None, bool], ...]:
        return tuple((q, None, False) for q in points)

    if shape == "L":
        a, b, t = p["a"], p["b"], p["t"]
        need(0 < t < a - 1, t < b - 1)
        return Outline2(
            (0.0, 0.0), straight((a, 0.0), (a, t), (t, t), (t, b), (0.0, b), (0.0, 0.0))
        )
    if shape == "T":
        w, t, s_, h = p["w"], p["t"], p["s"], p["h"]
        need(0 < s_ < w - 1, 0 < t < h - 1)
        return Outline2((-s_ / 2, 0.0), straight((s_ / 2, 0.0), (s_ / 2, h - t), (w / 2, h - t), (w / 2, h), (-w / 2, h),
                                                 (-w / 2, h - t), (-s_ / 2, h - t), (-s_ / 2, 0.0)))  # fmt: skip
    if shape == "stadium":
        length, w = p["l"], p["w"]
        need(length > w + 1, w > 1)
        r, x = w / 2, length / 2 - w / 2
        return Outline2((-x, -r), (((x, -r), None, False), ((x, r), (x, 0.0), False), ((-x, r), None, False),
                                   ((-x, -r), (-x, 0.0), False)))  # fmt: skip
    if shape == "corner":
        a, b, r, c = p["a"], p["b"], p["r"], p["c"]
        need(0 < r < min(a, b) / 2, 0 < c < min(a, b) / 2)
        return Outline2((0.0, 0.0), (((a, 0.0), None, False), ((a, b - r), None, False), ((a - r, b), (a - r, b - r), False),
                                     ((c, b), None, False), ((0.0, b - c), None, False), ((0.0, 0.0), None, False)))  # fmt: skip
    if shape == "flange":
        rb, big, t, rh, h = p["rb"], p["R"], p["t"], p["rh"], p["h"]
        need(0 <= rb < rh - 1, rh < big - 1, 0 < t < h - 1)
        return Outline2(
            (rb, 0.0),
            straight((big, 0.0), (big, t), (rh, t), (rh, h), (rb, h), (rb, 0.0)),
        )
    if shape == "knob":
        rs, h1, big, c, h2 = p["rs"], p["h1"], p["R"], p["c"], p["h2"]
        need(0 < rs < big - c - 1, h1 > 0, h1 + 2 * c < h2 - 0.5, c > 0)
        return Outline2((0.0, 0.0), (((rs, 0.0), None, False), ((rs, h1), None, False), ((big - c, h1), None, False),
                                     ((big, h1 + c), (big - c, h1 + c), False), ((big, h2 - c), None, False),
                                     ((big - c, h2), (big - c, h2 - c), False), ((0.0, h2), None, False),
                                     ((0.0, 0.0), None, False)))  # fmt: skip
    if shape == "pulley":
        rb, big, g, h = p["rb"], p["R"], p["g"], p["h"]
        need(0 < rb < big - g - 1, 0 < g < h / 2 - 0.5)
        m = h / 2
        return Outline2((rb, 0.0), (((big, 0.0), None, False), ((big, m - g), None, False), ((big, m + g), (big, m), True),
                                    ((big, h), None, False), ((rb, h), None, False), ((rb, 0.0), None, False)))  # fmt: skip
    if shape == "spire":
        big, rt, h1, h = p["R"], p["rt"], p["h1"], p["h"]
        need(0.5 < rt < big - 0.5, 0.5 < h1 < h - 0.5)
        return Outline2((0.0, 0.0), straight((big, 0.0), (rt, h1), (rt, h), (0.0, h), (0.0, 0.0)))
    if shape == "socket":
        big, rt, rb, rbt, h = p["R"], p["rt"], p["rb"], p["rbt"], p["h"]
        need(0.3 < rb < big - 0.5, 0.3 < rbt < rt - 0.5, h > 0.5)
        return Outline2((rb, 0.0), straight((big, 0.0), (rt, h), (rbt, h), (rb, 0.0)))
    raise DoesNotFitError(f"no outline {shape!r}")


def _turned_ends(
    shape: str, p: Mapping[str, float]
) -> dict[str, tuple[float, float, float, float, bool]]:
    """A revolution's flat ends, each (its height, inner radius, outer radius, the least material under it, whether every line down through it runs right through to the other end)."""
    if shape == "flange":
        return {
            "+end": (p["h"], p["rb"], p["rh"], p["h"], True),
            "-end": (0.0, p["rb"], p["R"], p["t"], False),
        }
    if shape == "knob":
        return {"+end": (p["h2"], 0.0, p["R"] - p["c"], p["h2"] - p["h1"], False),
                "-end": (0.0, 0.0, p["rs"], p["h2"], True)}  # fmt: skip
    if shape == "spire":  # its -end's rim has its sloping foot over it, nothing under its edge
        return {"+end": (p["h"], 0.0, p["rt"], p["h"], True), "-end": (0.0, 0.0, p["R"], 0.0, False)}
    if shape == "socket":  # its ends' rims have its sloping side or bore over or under them
        return {"+end": (p["h"], p["rbt"], p["rt"], 0.0, False), "-end": (0.0, p["rb"], p["R"], 0.0, False)}
    least = p["h"] / 2 - p["g"]
    return {
        "+end": (p["h"], p["rb"], p["R"], least, False),
        "-end": (0.0, p["rb"], p["R"], least, False),
    }


def _first_extrusion(f: Feature, part: _Part) -> None:
    """An extrusion as the first body: its outline in x and y from the origin, pushed ``length`` up z (extrusion.md)."""
    assert f.outline is not None
    shape = outline_of(f.outline[0], dict(f.outline[1]))
    length = f.sizes["length"]
    part.copies[f.id] = [
        Copy(f.id, 0, None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), ("x", "y"))
    ]
    part.steps.append(Step(f.id, 0, True, Pushed((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
                                                  shape, 0.0, length)))  # fmt: skip
    (l1, l2), (h1, h2) = shape.box()
    middle = ((l1 + h1) / 2, (l2 + h2) / 2)
    widest = _widest(shape)
    for name, z, sign, other in (
        ("+end", length, 1.0, "-end"),
        ("-end", 0.0, -1.0, "+end"),
    ):
        part.flats[(f.id, 0, name)] = _Flat((f.id, 0, name), _v((middle[0], middle[1], z)), _v((0.0, 0.0, sign)),
                                            ("x", "y"), "profile", ((h1 - l1) / 2, (h2 - l2) / 2), length,
                                            (f.id, 0, other), outline=shape, widest=widest)  # fmt: skip


def _widest(shape: Outline2) -> float:
    """About how wide the widest disc in an outline is (its radius): the farthest from its sides of a grid of points in it."""
    (l1, l2), (h1, h2) = shape.box()
    u, v = (w.ravel() for w in np.meshgrid(np.linspace(l1, h1, 41), np.linspace(l2, h2, 41)))
    inside = shape.inside(u, v)
    if not np.any(inside):
        return 0.0
    sides = shape.followed(0.5)
    gaps = np.min(
        fv.hypot(
            u[inside, None] - sides[None, :, 0], v[inside, None] - sides[None, :, 1]
        ),
        axis=1,
    )
    return float(gaps.max())


def _first_revolution(f: Feature, part: _Part) -> None:
    """A revolution as the first body: its half outline turned about z through the origin (revolution.md); its flat ends discs or rings."""
    assert f.outline is not None
    name, values = f.outline[0], dict(f.outline[1])
    shape = outline_of(name, values)
    part.copies[f.id] = [
        Copy(f.id, 0, None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), ("x", "y"))
    ]
    part.steps.append(
        Step(f.id, 0, True, Turned((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), shape))
    )
    for end, (height, inner, outer, least, through) in _turned_ends(
        name, values
    ).items():
        other = "-end" if end == "+end" else "+end"
        part.flats[(f.id, 0, end)] = _Flat((f.id, 0, end), _v((0.0, 0.0, height)), _v((0.0, 0.0, 1.0 if end == "+end" else -1.0)),
                                           ("x", "y"), "ring" if inner > 0 else "disc", (outer, outer), least,
                                           (f.id, 0, other) if through else None, inner=inner)  # fmt: skip


def _outline_draft(f: Feature, source: dict[str, Any]) -> dict[str, Any]:
    """An outline as the draft writes it (extrusion.md): its start and each side, to a point, round a centre where an arc; ``source`` where it comes from."""
    assert f.outline is not None
    # A pocket's drawn outline about the middle of the box round it (its own); an extrusion's or a revolution's as drawn.
    shape = _draw(f.kind).own_outline(f, ("x", "y")) or outline_of(f.outline[0], dict(f.outline[1]))
    segments: list[dict[str, Any]] = []
    for to, centre, clockwise in shape.sides:
        if centre is None:
            segments.append({"line_to": [to[0], to[1]]})
        else:
            segments.append(
                {
                    "arc_to": [to[0], to[1]],
                    "centre": [centre[0], centre[1]],
                    **({"clockwise": True} if clockwise else {}),
                }
            )
    return {
        "start": [shape.start[0], shape.start[1]],
        "segments": segments,
        "from": source,
    }


#: How far a cut through everything goes on past all that is made before it (mm): the generator's own, as the solver's
#: and the judge's are theirs.
_PAST_ALL = 1.5
#: How far apart along a cut through everything the generator asks where its lines are in the part, and where it
#: asks first (mm): off the 0.001 mm grid sizes are drawn on, so that no face's plane falls on one.
_ALL_STEP, _ALL_FIRST = 0.2468, 0.0123
#: How far past where a cut through the next face comes out into a hollow what stands in it after keeps clear (mm):
#: more than the solver's millimetre (forge_spec.placement._CLOSED_PAST) by the gap.
_NEXT_KEPT = 1.0 + GAP


def _up_to_depth(f: Feature, face: _Flat, part: _Part) -> float:
    """How deep a cut up to a face goes from ``face`` (item 2b's first step), as the generator reads its own faces: to
    the plane of the face it is cut up to, square to it, less its offset. A :class:`DoesNotFitError` where that face
    isn't one Forge cuts up to: a flat face of an item with one copy, not turned with it nor inside a hollow, parallel
    to the cut's own face and behind its mouth."""
    assert f.end is not None and f.end.face is not None
    item, name = f.end.face
    target = part.flats.get((item, 0, name))
    if target is None or target.turned or name.startswith("inner") or len(part.copies.get(item, ())) != 1:
        raise DoesNotFitError(f"{f.id}: the generator cuts up to a flat face of an item with one copy, not {item}'s {name}")
    n = face.normal
    if abs(abs(float(fv.matmul(target.normal, n))) - 1.0) > 1e-9:
        raise DoesNotFitError(f"{f.id}: {item}'s {name} isn't parallel to {face.key}")
    depth = float(fv.matmul(face.centre - target.centre, n)) - f.end.offset
    if depth <= GAP:
        raise DoesNotFitError(f"{f.id}: the plane of {item}'s {name}, less its offset, isn't behind its mouth")
    return depth


def _footprint_points(half: tuple[float, float], corner: float, grow: float) -> list[tuple[float, float]]:
    """Points round a footprint's outline (its half sizes and corner radius, about its centre) grown by ``grow`` (in,
    where it is less than 0): along each straight side and round each corner."""
    h1, h2 = half
    c1, c2 = h1 - corner, h2 - corner
    r = max(corner + grow, 0.0)
    points = []
    for s1, s2 in QUADRANTS:
        for k in range(3):
            a = (k + 0.5) * math.pi / 6
            points.append((s1 * (c1 + r * fs.cos(a)), s2 * (c2 + r * fs.sin(a))))
    for k in range(5):
        u, v = -c1 + k * c1 / 2, -c2 + k * c2 / 2
        points += [(u, h2 + grow), (u, -h2 - grow), (h1 + grow, v), (-h1 - grow, v)]
    return points


def _through_everything(f: Feature, face: _Flat, at: tuple[float, float], p: Array, e1: Array, e2: Array, n: Array,
                        name: str, part: _Part, strict: bool, first: bool = False, air: bool = True) -> float:  # fmt: skip
    """How deep a copy of a cut through everything goes (item 2b's first step): as far as all that is made before it
    reaches behind its mouth, and on past it by :data:`_PAST_ALL`, as the generator's own solids say. ``first``:
    through the next face (its second step), as far as where it first comes out of what is made before it: the plane
    of the face it comes out on, held as below as far as there (not strict, as far as that where it is so), with
    twice :data:`REACH` of air past it under all its mouth (``air``: strict only).

    Strict, a :class:`DoesNotFitError` unless what it goes through lies all across it: asked at points along lines
    through it, within its outline and just outside it, each depth it is asked at is material all across or air all
    across; it comes out into air, or into a hollow and in again, only on a face the generator keeps (a wall's, a
    hollow's), which holds its outline. Each such face is taken where it comes out, or goes in again (nothing stands
    there after); its way across a hollow is kept clear there as what stands in it is."""
    made = (*part.steps, *part.late)
    reach = 0.0
    for step in made:
        if step.add:
            lo, hi = bounds(step.solid)
            for k in range(8):
                corner = np.array([(lo, hi)[(k >> j) & 1][j] for j in range(3)])
                reach = max(reach, float(fv.matmul(p - corner, n)))
    depth = reach + _PAST_ALL
    if not strict:
        if not first:
            return depth
        try:
            return _through_everything(f, face, at, p, e1, e2, n, name, part, True, first, air=False)
        except DoesNotFitError:
            return depth
    (h1, h2), r = _footprint(f, face.axes)
    within = [(0.0, 0.0), *((s1 * h1 / 2, s2 * h2 / 2) for s1, s2 in QUADRANTS), *_footprint_points((h1, h2), r, -0.2)]
    across = np.array([*within, *_footprint_points((h1, h2), r, 0.9 * GAP)])
    mouth = p + np.outer(across[:, 0], e1) + np.outer(across[:, 1], e2)
    ts = _ALL_FIRST + _ALL_STEP * np.arange(int(depth / _ALL_STEP) + 1)
    points = mouth[None, :, :] - ts[:, None, None] * n[None, None, :]
    inside = Truth({}, made).inside(points.reshape(-1, 3)).reshape(len(ts), len(across))
    full = inside.all(axis=1)
    if not full[0]:
        raise DoesNotFitError(f"{f.id} has no material under its mouth")
    if first:  # through the next face: only as far as where it first comes out, and just past it
        out = int(np.argmin(full))
        if full[out]:
            raise DoesNotFitError(f"{f.id} doesn't come out of what is made before it")
        ts, full, inside = ts[: out + 1], full[: out + 1], inside[: out + 1]
    if np.any(inside.any(axis=1) & ~full):
        raise DoesNotFitError(f"{f.id} through everything meets something that doesn't lie all across it")
    foot = face.foot(f, at)
    changes = [j for j in range(1, len(ts)) if full[j] != full[j - 1]]
    for m, j in enumerate(changes):
        leaving = bool(full[j - 1])  # out of material into air; else into material again
        facing = -n if leaving else n
        found = []
        for g in part.flats.values():
            level = float(fv.matmul(p - g.centre, n))
            if ts[j - 1] < level < ts[j] and float(fv.matmul(g.normal, facing)) > 1 - 1e-9:
                mine = _on_exit(face, g, foot)
                if g.holds(mine):
                    found.append((g, mine, level))
        if not found:
            raise DoesNotFitError(f"{f.id} through everything comes {'out' if leaving else 'in'} where the generator "
                                  "keeps no face that holds it")  # fmt: skip
        if leaving and any(not mine.clear_of(other, GAP) for g, mine, _ in found for other in g.taken):
            # Out where something stands on the face, or is cut into it: across part of its mouth only, which the
            # points it is asked at may miss (generated part 3877: a rib's corner over the end of a slot through the
            # next face, which comes out of the rib's top).
            raise DoesNotFitError(f"{f.id} through everything comes out where something is")
        for g, mine, level in found:
            g.taken.append(mine)
            if leaving and g.hollow is not None and m + 1 < len(changes):
                # Across the hollow, to where it goes in again: kept clear there as what stands in it is.
                again = (ts[changes[m + 1] - 1] + ts[changes[m + 1]]) / 2
                part.inside.setdefault(g.hollow, []).append((name, *_box_over(g, mine, again - level)))
            elif first and g.hollow is not None:
                # Out into a hollow: what stands in it after keeps clear of its way out, as the solver asks it to.
                part.inside.setdefault(g.hollow, []).append((name, *_box_over(g, mine, _NEXT_KEPT)))
    reached = found[0][2] if first else depth
    if first and air and bool(np.any(Truth({}, made).inside(np.array([q - (reached + k * REACH) * n for q in mouth[:len(within)]
                                                              for k in (1, 2)])))):  # fmt: skip
        raise DoesNotFitError(_TOO_LITTLE_AIR.format(f.id))
    # Its way, which nothing made after it that adds to the part reaches into; through the next face, on past where
    # it comes out as far as the solver asks after.
    (w1, w2), _ = _footprint(f, face.axes)
    corners = [p + s1 * w1 * e1 + s2 * w2 * e2 for s1, s2 in QUADRANTS]
    way = reached + _NEXT_KEPT if first else depth
    ends = np.array([*corners, *(m - way * n for m in corners)])
    part.ways.append((f"{f.id} copy {name.split(' ')[-1]}", ends.min(axis=0), ends.max(axis=0)))
    return reached


def _on_flat(
    f: Feature, face: _Flat, index: int, part: _Part, strict: bool
) -> list[Copy]:
    """Every copy of a feature on one copy of a flat face: its copies, solids and new faces."""
    if f.angle is not None:
        raise DoesNotFitError(
            f"{f.id}: an angle places an item round a side, not on a flat face"
        )
    # Through the next face, a hole on a turned or leaning item's face too (item 2b's third step).
    sampled = (f.end is not None and f.end.next and face.turned and _draw(f.kind).on_curved and _draw(f.kind).cut_out
               and f.recess is None)  # a hole: the one cut that goes on a curved face too
    # Through everything or up to a face on a turned item's face, or a leaning box's side, as on any flat face (item
    # 2b's third step): where it comes out on faces the generator keeps, square to it, or to a face parallel to it (not
    # from a leaning item's far face, at a slant).
    moved_all = (f.end is not None and not f.end.next and face.turned and face.slant is None)  # or up to a face
    if f.end is not None and (f.tilt is not None or (face.turned and not sampled and not moved_all)
                              or not _draw(f.kind).cut_out):  # fmt: skip
        raise DoesNotFitError(f"{f.id}: the generator ends a hole, a pocket or a slot square to a flat face by a "
                              "condition, not leaning, nor on a turned item's face but a hole through the next one or "
                              "through everything")  # fmt: skip
    if f.tilt is not None:
        return _on_flat_leaning(f, face, index, part, strict)
    if f.second is not None and _draw(f.kind).cut_out:  # out of its face too (schema 1.15)
        return _out_through(f, face, index, part, strict)
    if (
        f.pattern is not None
        and _pattern_draw(f.pattern.kind).at_the_corners
        and face.shape != "rect"
    ):
        raise DoesNotFitError(f"{f.id}: corners are a rectangle's")
    if f.pattern is not None and not _names_the_axes(f.pattern, face.axes):
        raise DoesNotFitError(
            f"{f.id}: its pattern's values don't run along {face.key}'s axes {face.axes}"
        )
    for axis in (
        f.choices.get("along"),
        f.choices.get("thickness_along"),
        f.pattern.axis if f.pattern is not None else None,
        *f.place,
    ):
        if axis and axis not in face.axes:
            raise DoesNotFitError(
                f"{f.id}: {axis} isn't one of {face.key}'s axes {face.axes}"
            )
    if f.turn is not None and (f.on is None or not _draw(f.kind).turnable):
        raise DoesNotFitError(f"{f.id}: the generator turns a slot, a pocket, a rib, a tab, a block, a post or letters on a flat face")
    if face.turned and not _turns_with(f, face):
        raise DoesNotFitError(f"{f.id}: on a turned face, the generator puts a hole, a slot, a pocket, a boss, a "
                              "cylinder, a block, a post, a rib, an extrusion or a revolution")  # fmt: skip
    if late := _made_late(f, part):  # over a round made before it: held to its face as it was before that
        face = replace(face, margin=(0.0, 0.0, 0.0, 0.0), rim=0.0)
    half, corner = _footprint(f, face.axes)
    if f.turn is not None and not _draw(f.kind).turns_its_outline:
        # what it covers, as the generator keeps it: the box round its turned outline
        half, corner = _turned_half(f, face.axes), 0.0
    spots = _flat_spots(f, face)
    feet = [face.foot(f, at) for at in spots]
    # Turned, or on a turned face, it is wholly on its face, clear of its edges by the gap: flush with none, over none.
    plain = f.turn is None and not face.turned
    flush = _flush(f, face) if plain else frozenset()
    beyond = _overhang(f, face, feet, strict) if plain else frozenset()
    if strict:
        for k, foot in enumerate(feet):
            if not face.holds(foot, _LATE_GAP if late else GAP, flush, beyond) and not (plain and _round_its_mouth(f, face, foot)):
                raise DoesNotFitError(
                    f"{f.id} copy {k} doesn't lie wholly on {face.key}"
                )
            for other in face.taken + feet[:k]:
                if not foot.clear_of(other, GAP):
                    raise DoesNotFitError(
                        f"{f.id} copy {k} meets something else on {face.key}"
                    )
    standing = _draw(f.kind).stands(f)
    rise = _rise(f) if standing else 0.0
    if strict and standing:
        _stays_in_room(f, face, feet, rise, part)
    before = set(part.flats)
    n = face.normal
    e1, e2 = _turned_frame(f, face.frame.u, face.frame.v)
    made = []
    first = len(part.steps)
    for k, at in enumerate(spots):
        p = _point(face, at)
        copy_index = index + k
        made.append(Copy(f.id, copy_index, face.key, _t(p), _t(n), face.axes))
        cut = _draw(f.kind).cut_out
        if cut:
            # Through everything, or up to a face (item 2b's first step): as the generator reads its own part.
            everything = f.end is not None and f.end.face is None
            deep = f.depth
            if f.end is not None and f.end.face is not None:
                deep = part.resolved[f.id] = _up_to_depth(f, face, part)
                if deep < _recess_depth(f) + GAP - 0.001:  # as _sizes_hold holds a blind one's drawn depth
                    raise DoesNotFitError(f"{f.id}: a hole up to a face goes on past its {f.recess[0] if f.recess else ''}")
            past = True
            if f.end is not None and f.end.as_of:
                depth, past = _as_it_stood(f, face, feet[k], part)
            elif sampled:  # how deep from its own shape, round its mouth (item 2b's third step)
                depth, past = _comes_out_alike(f, [(p, n, e1, e2)], f.sizes["diameter"] / 2, part, copy_index)
                if strict and not past:
                    raise DoesNotFitError(_TOO_LITTLE_AIR.format(f.id))
            elif face.slant is not None and deep is None and not everything:
                # Right through a leaning item's far face, on through what it leans on (revision 26, item 5).
                depth = _through_leaning(f, face, p, n, feet[k], part, strict)
            elif face.far_of is not None and deep is None and not everything:
                # Right through what stands on a ball or a cone, on through it (revision 28, step 4).
                depth = _through_curved_far(f, face, p, part, strict)
            else:
                depth = (_through_everything(f, face, at, p, e1, e2, n, f"{f.id} {copy_index}", part, strict,
                                             first=f.end is not None and f.end.next)
                         if everything else face.material if deep is None else deep)  # fmt: skip
            if strict and f.end is not None and f.end.next and abs(part.outs.setdefault(f.id, depth) - depth) > 1e-6:
                # The preview records one depth for every copy, and can't where they differ (generated part 3633:
                # pockets at a hollow box's corners, two over its thick end, two over its hollow).
                raise DoesNotFitError(f"{f.id}'s copies come out at different depths")
            if strict and deep is not None and deep > face.material - GAP:
                raise DoesNotFitError(
                    f"{f.id} is deeper than the material under {face.key}"
                )
            if strict and _recess_depth(f) > face.material - GAP:
                raise DoesNotFitError(
                    f"{f.id}'s {f.recess[0] if f.recess else ''} is deeper than the material under {face.key}"
                )
            if (
                strict
                and deep is not None
                and (face.dome > 0 or face.slant is not None or face.undercut > 0)
                and deep > face.material_under(feet[k]) - GAP
            ):
                # Under a dome's flat face the material is the dome's height over a point: least at the cut's
                # farthest from the centre (its box's corner, a bound).
                raise DoesNotFitError(f"{f.id} is deeper than the dome over it")
            if strict and face.flare[1] > 0:
                room = face.material_under(feet[k])
                if deep is None and not everything and room < face.material:
                    # Past a flared cone's base, a line down comes out of its flank into the air under it, and
                    # in again further down: right through has no one meaning (generated part 3375).
                    raise DoesNotFitError(
                        f"{f.id} can't go right through {face.key} past its cone's base"
                    )
                if deep is not None and deep > room - GAP:
                    raise DoesNotFitError(
                        f"{f.id} is deeper than the cone over its flank"
                    )
                if _recess_depth(f) > room - GAP:
                    raise DoesNotFitError(
                        f"{f.id}'s recess is deeper than the cone over its flank"
                    )
            through = deep is None and not everything
            if strict and through and face.exit is None and face.slant is None and face.far_of is None:
                # Not every line down through the face comes out on another (a flange's foot, its hub deeper
                # than its rim): what is under it isn't one depth, and right through has no one meaning
                # (generated part 771's mutant, a hole moved to its revolution's other end).
                raise DoesNotFitError(f"{f.id} can't go right through {face.key}")
            if strict and face.exit is not None and face.exit not in part.flats:
                # The far face is pressed against something (a box flush with a hollow's wall): there is no face
                # there for a cut to come out on, only what it is pressed against.
                if through:
                    raise DoesNotFitError(
                        f"{f.id} would come out where {face.exit} is pressed against another"
                    )
            elif strict and face.exit is not None and not everything:  # through everything: its own (above)
                out = part.flats[face.exit]
                if late:
                    out = replace(out, margin=(0.0, 0.0, 0.0, 0.0), rim=0.0)
                mine = _on_exit(face, out, feet[k])  # what it covers (a drawn outline's box is off its point)
                if through and not out.holds(mine):
                    raise DoesNotFitError(
                        f"{f.id} doesn't come out wholly on {face.exit}"
                    )
                for foot in out.taken if through else ():
                    if not mine.clear_of(foot, GAP):
                        raise DoesNotFitError(
                            f"{f.id} comes out through {face.exit} where something is"
                        )
                for foot, dug in out.dug:
                    if (
                        not mine.clear_of(foot, 0.0)
                        and abs(depth + dug - face.material) < 0.3
                    ):
                        raise DoesNotFitError(
                            f"{f.id} all but breaks into a cut from the far side"
                        )
            low_reach = REACH if through or (everything and past) else 0.0
            solid, radius = _draw(f.kind).cut_solid(f, p, e1, e2, n, depth, face)
            if f.start is not None:  # its mouth out of its face (schema 1.16): from there, through air
                solid = replace(solid, high=f.start)
                if strict:
                    _out_clear(f, solid, face, part)
            part.steps.append(Step(f.id, copy_index, False, solid, (low_reach, REACH)))
            if f.recess is not None:
                what, d, third = f.recess
                if what == "counterbore":
                    part.steps.append(Step(f.id, copy_index, False,
                                           Prism(_t(p), _t(e1), _t(e2), _t(n), (d / 2, d / 2), d / 2, -third, 0.0), (0.0, REACH)))  # fmt: skip
                else:
                    recess = (d / 2 - radius) / fs.tan(math.radians(third / 2))
                    # Carried on into the hole (air), and out of its mouth only as far
                    # as it widens within the gap round it: out there may be the wall
                    # of what its face stands beside.
                    part.steps.append(
                        Step(f.id, copy_index, False, Frustum(_t(p), _t(-n), (d / 2, radius), recess), (REACH, 0.2))
                    )  # fmt: skip
        else:
            _draw(f.kind).stand_flat(
                f, copy_index, p, n, e1, e2, face, part, strict, feet, k, beyond, flush
            )
    if strict and standing:
        _stands_in_air(f, made, part.steps[first:], (*part.steps[:first], *part.late))
        if face.leans or face.slant is not None:  # a leaning item's side, or its far face (generated part 247's mutant)
            _clear_of_the_lean(f, face, part.steps[first:], part)
    _in_room(face, before, part)
    if standing and face.hollow is not None:
        for k, foot in enumerate(feet):
            part.inside.setdefault(face.hollow, []).append(
                (f"{f.id} {index + k}", *_box_over(face, foot, rise))
            )
    for at in spots:
        face.taken.append(face.foot(f, at))
        _draw(f.kind).marks(f, face, at, half, corner, part)
    return made


#: How near a face's edge a cut made after its rounding comes (mm): over the round, most of the way.
_LATE_GAP = 0.1


def _made_late(f: Feature, part: _Part) -> bool:
    """Whether it is made after a rounding or a thread, as it says."""
    return any(_draw(part.kinds[name]).order_rank for name in f.after if name in part.kinds)


def _as_it_stood(f: Feature, face: _Flat, foot: _Foot, part: _Part) -> tuple[float, bool]:
    """How deep a cut as of the first body goes (:func:`_as_it_stood_now_and_then`), into a face of that body: the
    material under it, to the plane of the far face; and whether it comes out there into the air: not where something
    round stands over all of its end."""
    if face.exit is None or face.exit not in part.flats or face.key[0] != next(iter(part.kinds)):
        raise DoesNotFitError(f"{f.id}: the generator cuts the first body as it stood, right through")
    out = part.flats[face.exit]
    mine = _on_exit(face, out, foot)
    if not out.holds(mine):
        raise DoesNotFitError(f"{f.id} doesn't come to {face.exit} wholly")
    over = [other for other in out.taken if not mine.clear_of(other, GAP)]
    if any(not (mine._disc() and other._disc() and _apart(mine, other) + mine.corner <= other.corner - GAP) for other in over):
        raise DoesNotFitError(f"{f.id} ends across the edge of something on {face.exit}")
    if any(not mine.clear_of(other, 0.0) for other, _ in out.dug):
        raise DoesNotFitError(f"{f.id} ends in a cut from the far side")
    return face.material, not over


def _apart(a: _Foot, b: _Foot) -> float:
    return fs.hypot(a.at[0] - b.at[0], a.at[1] - b.at[1])


def _round_its_mouth(f: Feature, face: _Flat, foot: _Foot) -> bool:
    """Whether a blind cut covers all of the hole in the middle of a ring or of a frame, by the gap, and lies within the
    outside of it (pocket.md, "Over a hole"): a rebate round a hollow's mouth, a counterbore of a tube's end."""
    if not _draw(f.kind).cut_out or f.depth is None or f.pattern is not None or face.shape not in ("ring", "frame"):
        return False
    cu, cv = face.coords()
    off = [abs(foot.at[0] - cu), abs(foot.at[1] - cv)]
    if face.shape == "ring":
        if foot.corner >= max(foot.half):  # a disc
            covers = fs.hypot(*off) + face.inner + GAP <= foot.half[0]
        else:  # a rectangle: a disc as wide as it is lies in it, about its middle, whatever its corners
            covers = max(off) == 0.0 and min(foot.half) >= face.inner + GAP
        return covers and replace(face, shape="disc").holds(foot)
    covers = foot.corner <= GAP and all(foot.half[i] - off[i] >= face.mouth[i] + GAP for i in (0, 1))
    return covers and replace(face, shape="rect").holds(foot)


#: How far past a face's edge, at least, a body that overhangs it reaches; and how much of it, at least, stays
#: over the face across that edge (mm).
_OVERHANG = (GAP, 1.0)
#: How far in from the block's sides and the face's edges an overhanging block's foot is kept (mm): none of
#: its sides then lies within a rounding error of a side of theirs, for a mesh.
_FOOT_IN = 0.001


def _overhang(
    f: Feature, face: _Flat, feet: list[_Foot], strict: bool
) -> frozenset[tuple[int, float]]:
    """The sides of a rectangle a single block standing on it reaches past, each its axis's index and which end (frame.md: a body may overhang the face it stands on, but must meet it).

    It reaches past by ``_OVERHANG[0]`` at least, and stays over the face by
    ``_OVERHANG[1]``; the face is a plain rectangle (no corner or side a
    rounding has taken: what is under the overhang there would be air), out
    of any hollow.
    """
    return _draw(f.kind).overhang(f, face, feet, strict)


def _flush(f: Feature, face: _Flat) -> frozenset[tuple[int, float]]:
    """The sides of a face an item stands flush with (place.md: ``0`` from that edge, to its edge): a box's side in the plane of the face's side there, or a boss's round side touching the edge (tangent to it), its axis's index and which end; only a block, a post or a boss, one copy, here."""
    found = frozenset(
        (k, 1.0 if pos.side[0] == "+" else -1.0)
        for k, axis in enumerate(face.axes)
        if (pos := f.place.get(axis)) is not None
        and pos.mode == "side"
        and pos.distance == 0
        and pos.to == "edge"
    )
    if found and (not _draw(f.kind).stands_flush or f.pattern is not None):
        raise DoesNotFitError(
            f"{f.id}: the generator stands only a single box or boss flush with a face's edge"
        )
    if found and _draw(f.kind).falls_flush and face.key[2].startswith("inner"):
        # Inside a hollow the next wall rises from the edge: the boss would lie along it, touching it on a line.
        raise DoesNotFitError(
            f"{f.id}: a boss touches only an edge its face falls away from"
        )
    return found


def _pressed_sides(f: Feature, index: int, p: Array, frame: tuple[Array, Array, Array], half: tuple[float, float],
                   height: float, face: _Flat, part: _Part, flush: frozenset[tuple[int, float]], strict: bool) -> None:  # fmt: skip
    """A box standing flush with an edge of its face, where something is in front of the face past that edge: its side
    there lies against that, and is no face of the part, so nothing goes on it; nor on the face it lies against, where
    it does (generated part 2274: a block on a standing block's side, flush with its foot, lay against the cylinder the
    block stood on; a slot cut into that side hid in the part, and its mouth, carried on into what it took for air,
    cut the cylinder). Asked just past the side, across it and up it. What is on that face already keeps clear."""
    e1, e2, n = frame
    so_far: Truth | None = None
    up = _named(n)
    for j, end in flush:
        e, other, along = (e1, e2)[j], (e1, e2)[1 - j], (half[1], half[0])[j]
        foot = p + end * half[j] * e
        asked = np.array([foot + end * REACH * e + a * along * other + t * height * n
                          for a in (-0.9, 0.0, 0.9) for t in (0.1, 0.5, 0.9)])  # fmt: skip
        so_far = so_far if so_far is not None else Truth({}, tuple(part.steps))
        if not so_far.inside(asked).any():
            continue
        side = ("+" if end > 0 else "-") + face.axes[j]
        part.flats.pop((f.id, index, side), None)
        middle = foot + 0.5 * height * n
        across = {face.axes[1 - j]: along, up[1]: 0.5 * height}
        for wall in part.flats.values():
            if (float(fv.matmul(wall.normal, end * e)) > -1.0 + 1e-9
                    or abs(float(fv.matmul(middle - wall.centre, wall.normal))) > 1e-6
                    or any(a not in across for a in wall.axes)):  # fmt: skip
                continue
            pressed = _Foot(wall.frame.plane(middle), (across[wall.axes[0]], across[wall.axes[1]]), 0.0)
            # Clear of what is there, but for the foot of what it stands on, which it lies along.
            if strict and not all(pressed.clear_of(o, GAP) or _abuts(pressed, o) for o in wall.taken):
                raise DoesNotFitError(f"{f.id} would be pressed against {wall.key} where something is")
            wall.taken.append(pressed)


def _abuts(one: _Foot, other: _Foot) -> bool:
    """Whether two rectangular footprints touch along a side and don't overlap: one's side in the other's."""
    du, dv = abs(one.at[0] - other.at[0]), abs(one.at[1] - other.at[1])
    su, sv = one.half[0] + other.half[0], one.half[1] + other.half[1]
    return (abs(du - su) <= 1e-6 and dv < sv) or (abs(dv - sv) <= 1e-6 and du < su)


def _touches_falling_edges(f: Feature, p: Array, frame: tuple[Array, Array, Array], radius: float, height: float,
                           flush: frozenset[tuple[int, float]], part: _Part) -> None:  # fmt: skip
    """A boss flush with a face's edge touches the edge along a line: only an edge the face falls away from, with nothing in front of the face just past it (generated part 1566: a boss on a standing block's side, flush with the block's foot, lay along the plate the block stands on, touching it on a line: two solids meeting along an edge, no solid).

    The part as made so far is asked about points :data:`_PAST` beyond the
    edge, along the line where the boss touches it.
    """
    e1, e2, n = frame
    along = np.linspace(0.1, 0.9, 9) * height
    so_far = Truth({}, (*part.steps[:-1], *part.late))
    for j, end in flush:
        out = end * (e1, e2)[j]
        points = p + (radius + _PAST) * out + along[:, None] * n
        if np.any(so_far.inside(points)):
            raise DoesNotFitError(
                f"{f.id}: a boss touches only an edge its face falls away from"
            )


#: How far past a face's edge a boss flush with it is asked to have nothing in front of the face (mm).
_PAST = 0.01


def _overhanging(f: Feature, index: int, p: Array, frame: tuple[Array, Array, Array], half: tuple[float, float],
                 height: float, face: _Flat, part: _Part, strict: bool) -> None:  # fmt: skip
    """A block overhanging the face it stands on: itself from the face's plane up, and, where it is over the face, its foot run a hair into the face and out of it, its sides a hair in from the block's and the face's edges (:data:`_FOOT_IN`), so a mesh of the two is joined there and none of its faces hangs under the overhang.

    What it hangs over past each edge is kept clear of everything made
    before or after, but what stands on it or is cut into it (a post on the
    plate below, taller than the plate it stands on, would run into it).
    """
    e1, e2, n = frame
    block = Prism(_t(p), _t(e1), _t(e2), _t(n), half, 0.0, 0.0, height)
    part.steps.append(Step(f.id, index, True, block))
    centre, at = face.coords(), face.frame.plane(p)
    lo = [max(at[k] - half[k], centre[k] - face.half[k]) for k in (0, 1)]
    hi = [min(at[k] + half[k], centre[k] + face.half[k]) for k in (0, 1)]
    middle = p + ((lo[0] + hi[0]) / 2 - at[0]) * e1 + ((lo[1] + hi[1]) / 2 - at[1]) * e2
    foot = Prism(
        _t(middle),
        _t(e1),
        _t(e2),
        _t(n),
        ((hi[0] - lo[0]) / 2 - _FOOT_IN, (hi[1] - lo[1]) / 2 - _FOOT_IN),
        0.0,
        -REACH,
        REACH,
    )
    part.steps.append(Step(f.id, index, True, foot))
    box_lo, box_hi = bounds(block)
    for k in (0, 1):
        i = "xyz".index(face.axes[k])
        for end, edge in (
            (-1.0, centre[k] - face.half[k]),
            (1.0, centre[k] + face.half[k]),
        ):
            if end * (at[k] - edge) + half[k] <= 0:
                continue
            # What hangs past this edge, a hair in from its own faces.
            a, b = box_lo.copy(), box_hi.copy()
            if end > 0:
                a[i] = edge
            else:
                b[i] = edge
            a, b = a + 1e-6, b - 1e-6
            if strict:
                for other in (*part.steps[:-2], *part.late):
                    c, d = bounds(other.solid)
                    if other.item != f.id and np.all(a <= d) and np.all(c <= b):
                        raise DoesNotFitError(f"{f.id} overhangs {other.item}")
            part.kept.append((f"{f.id}'s overhang", a, b, f.id))


def _rise(f: Feature) -> float:
    """How far a standing item rises out of the face it stands on: its height, its length, a ball's radius, a revolution's greatest height, embossed letters' depth."""
    return _draw(f.kind).rise(f)


def _box_over(face: _Flat, foot: _Foot, rise: float) -> tuple[Array, Array]:
    """The box a standing copy takes up over a face: its footprint, out of the face as far as it rises."""
    lo, hi = np.empty(3), np.empty(3)
    for a, at, h in zip(face.axes, foot.at, foot.half, strict=True):
        lo["xyz".index(a)], hi["xyz".index(a)] = at - h, at + h
    k = int(np.argmax(np.abs(face.normal)))
    plane = float(face.centre[k])
    out = plane + rise * float(face.normal[k])
    lo[k], hi[k] = min(plane, out), max(plane, out)
    return lo, hi


def _stays_in_room(
    f: Feature, face: _Flat, feet: list[_Foot], rise: float, part: _Part
) -> None:
    """A standing item in a hollow keeps ``GAP`` short of the wall across it, and its box ``GAP`` clear of the boxes of the rest standing there (all but the copy it stands on)."""
    if rise > face.room - GAP:
        raise DoesNotFitError(
            f"{f.id} rises to the wall across the hollow from {face.key}"
        )
    if face.hollow is None:
        return
    host = f"{face.key[0]} {face.key[1]}"
    for foot in feet:
        lo, hi = _box_over(face, foot, rise)
        for who, a, b in part.inside.get(face.hollow, []):
            if who != host and not np.any((lo >= b + GAP) | (a >= hi + GAP)):
                raise DoesNotFitError(
                    f"{f.id} meets what stands in {face.hollow[0]}'s hollow"
                )


def _stands_in_air(
    f: Feature, copies: list[Copy], new: Sequence[Step], earlier: Sequence[Step]
) -> None:
    """What stands on a face stands in air: no point within it, above its face past its foot, is in what was made before (generated part 2404: a block on the lower of two stacked copies of a block ran up into the upper one, and a hole through it ran on into that one's material).

    And what of it lies under the face, past the ``REACH`` its foot is carried
    on into the face by, lies in what was made before, as a rod's foot does
    (:func:`_foot_in_material`): it adds nothing there (generated part 2995:
    a whole ball sunk to its middle in a block's top, over a hole drilled
    right through the block, refilled 4 mm of the hole, which then went
    through only by its definitions' order).

    Above, asked at the middles of a grid of cells over each copy's solids'
    box; under, where anything is (a whole ball's lower half), at most
    :data:`_UNDER_STEP` apart over the box's part under the face.
    """
    made_before = Truth({}, tuple(earlier))
    for copy in copies:
        mine = tuple(s for s in new if s.index == copy.index and s.add)
        if not mine:
            continue
        boxes = [bounds(s.solid) for s in mine]
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        cells = [
            (lo[k] + (np.arange(_AIR_CELLS) + 0.5) * (hi[k] - lo[k]) / _AIR_CELLS)
            for k in range(3)
        ]
        grid = np.stack(np.meshgrid(*cells, indexing="ij"), axis=-1).reshape(-1, 3)
        point, up = _v(copy.point), _v(copy.direction)
        above = grid[fv.matmul(grid - point, up) > REACH + 1e-3]
        within = above[Truth({}, mine).inside(above)]
        if len(within) and np.any(made_before.inside(within)):
            raise DoesNotFitError(f"{f.id} runs into something made before it")
        corners = np.array(
            [[(lo, hi)[(k >> j) & 1][j] for j in range(3)] for k in range(8)]
        )
        if float(np.min(fv.matmul(corners - point, up))) >= -(REACH + 1e-3):
            continue  # nothing of it under its face but its foot
        if f.second is not None or f.start is not None:
            continue  # it goes on through its face and out of the far side, clear of what is there (_through_its_face)
        # Over the whole box, and finer over where each cut made before meets it: a hole's air is
        # looked at by points a tenth of its box apart, however large what is sunk over it.
        regions: list[tuple[Any, Any, float]] = [(lo, hi, max(_SUNK_STEP, float(np.max(hi - lo)) / _SUNK_CELLS))]
        for step in earlier:
            if step.add:
                continue
            a, b = bounds(step.solid)
            a, b = np.maximum(a, lo), np.minimum(b, hi)
            if np.all(b > a):
                regions.append((a, b, min(_SUNK_STEP, float(np.min(b - a)) / 10)))
        under = np.concatenate([_grid(a, b, h) for a, b, h in regions])
        under = under[fv.matmul(under - point, up) < -(REACH + 1e-3)]
        within = under[Truth({}, mine).inside(under)]
        if len(within) and not np.all(made_before.inside(within)):
            raise DoesNotFitError(
                f"{f.id} would fill what is cut into or lies past {copy.host}"
            )


def _grid(lo: Array, hi: Array, h: float) -> Array:
    """Points ``h`` apart at most over a box, its sides included, each axis at most :data:`_SUNK_CELLS` + 1 of them."""
    axes = [
        np.linspace(
            lo[k], hi[k], min(_SUNK_CELLS, max(1, math.ceil((hi[k] - lo[k]) / h))) + 1
        )
        for k in range(3)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


#: How many cells a side the grid :func:`_stands_in_air` asks at the middles of has.
_AIR_CELLS = 12
#: How far apart, at most, the points under a standing item's face are asked at (mm), and how many a side.
_SUNK_STEP = 0.25
_SUNK_CELLS = 64


def _in_room(face: _Flat, before: set[tuple[str, int, str]], part: _Part) -> None:
    """The faces made by what stands on a face in a hollow are in it too: a face facing the same way has the room left above it; any other, none (what stood on it might meet the hollow's walls)."""
    if face.hollow is None and math.isinf(face.room):
        return
    for key in set(part.flats) - before:
        new = part.flats[key]
        new.hollow = face.hollow
        if float(fv.matmul(new.normal, face.normal)) > 0.5:
            new.room = face.room - float(
                fv.matmul(new.centre - face.centre, face.normal)
            )
        else:
            new.room = 0.0 if face.hollow is not None else math.inf


def _on_round(
    f: Feature, side: _Round, index: int, part: _Part, strict: bool
) -> list[Copy]:
    """Holes round a rod's side: at an angle round its axis (a circle of them), along it from its ends; a boss or a post standing round it (:func:`_standing_round`)."""
    if f.tilt is not None:
        raise DoesNotFitError(f"{f.id}: an item leans on a flat face, not round a side")
    return _draw(f.kind).on_round(f, side, index, part, strict)


def _on_bore(f: Feature, key: tuple[str, int, str], side: _Round, index: int, part: _Part,
             strict: bool) -> list[Copy]:  # fmt: skip
    """A hole from inside a tube's bore (hole.md, "On a round side"; item 2b's fourth step): at an angle round its axis
    (a circle of them), along it from its ends, out along the radius from the bore's surface, its tool from the axis;
    blind (no deeper than the least of the wall under its mouth), out through the wall, through the next face (out of
    the tube itself, into air), through everything, or up to a face, as deep as drawn. In the wall, it is kept as a
    hole from outside through the wall is, by holes and what stands round the side, before it and after; what is made
    before it that it would cut into, besides its tube and what that stands on, it keeps clear of, and what is made
    after keeps clear of the bore's air its tool runs through from the axis."""
    entry = _draw(f.kind)
    if entry.flat_round:  # a keyway or a pocket out of a bore (revision 28, step 4)
        return entry.on_bore(f, key, side, index, part, strict)
    if not (entry.cut_out and entry.on_curved) or f.recess is not None or f.tilt is not None or f.outline is not None:
        raise DoesNotFitError(f"{f.id}: inside a bore, a plain hole")
    if f.pattern is not None and not _pattern_draw(f.pattern.kind).round_whole:
        raise DoesNotFitError(f"{f.id}: inside a bore, copies go round it (a circle)")
    if set(f.place) - {side.axis} or f.turn is not None or f.latitude is not None:
        raise DoesNotFitError(f"{f.id}: inside a bore, a place along its axis and an angle round it only")
    r = f.sizes["diameter"] / 2
    bore, outer = side.bore, side.radius
    if bore <= 0.0 or side.half is not None or side.leans:
        raise DoesNotFitError(f"{f.id}: {key[0]} has no bore")
    nxt = f.end is not None and f.end.next
    everything = f.end is not None and f.end.face is None and not f.end.next
    up_to = f.end is not None and f.end.face is not None
    through = f.depth is None and f.end is None
    if (up_to and f.depth is None) or (f.depth is not None and f.end is not None and not up_to):
        raise DoesNotFitError(f"{f.id}: inside a bore, a hole up to a face is drawn with its depth")
    wall = outer - bore
    # The least of the wall under its mouth, at its rim across the bore's axis: the wall's outside comes nearest there.
    least = math.sqrt(max(outer * outer - r * r, 0.0)) - bore
    n = f.pattern.counts["count"] if f.pattern is not None else 1
    start = f.angle or 0.0
    angles = [start + k * 360.0 / n for k in range(n)]
    along = _along(f.place.get(side.axis, Position("none")), side, r)
    w = side.frame.n
    zero, quarter = side.frame.u, side.frame.v
    radials = [fs.cos(math.radians(a)) * zero + fs.sin(math.radians(a)) * quarter for a in angles]
    # Each copy's point on the bore's surface, the way out of it there (to the axis) and two ways square to that.
    ways = [(side.start + along * w + bore * u, -u, w, np.asarray(np.cross(-u, w), dtype=np.float64)) for u in radials]
    found: tuple[float, bool] | None = None
    if nxt:
        found = _comes_out_alike(f, ways, r, part)
        if strict and not found[1]:
            raise DoesNotFitError(_TOO_LITTLE_AIR.format(f.id))
        if strict and found[0] > wall + 1e-6:
            raise DoesNotFitError(f"{f.id} through the next face comes out past the tube, not of it")
    alls = _everything_round(f, ways, r, part, strict) if everything else None
    if strict:
        if along - r < GAP + side.margin[0] or along + r > side.length - GAP - side.margin[1]:
            raise DoesNotFitError(f"{f.id} runs past the bore's end, or onto a rounding of its rim")
        if r > bore / 2:
            raise DoesNotFitError(f"{f.id} is too wide for the bore, here")
        if f.depth is not None and f.depth > least - GAP:
            raise DoesNotFitError(f"{f.id} is deeper than the tube's wall under its mouth")
        # In the wall as one through it from outside: holes and what stands round the side keep apart from it.
        mine = [(along, a, r, wall) for a in angles]
        for k, hole in enumerate(mine):
            for other in side.taken + mine[:k]:
                if not _holes_apart(hole, other, outer):
                    raise DoesNotFitError(f"{f.id} meets another hole, or what stands, round the side")
        if (through or nxt) and any(lo < along + r + GAP and hi > along - r - GAP for lo, hi in side.standing):
            raise DoesNotFitError(f"{f.id} would come out under what stands round the side")
    host = key[0]
    beside = {host, *(c.host[0] for c in part.copies.get(host, []) if c.host is not None)}
    sag = bore - math.sqrt(max(bore * bore - r * r, 0.0))
    made = []
    for k, (p, out, e1, e2) in enumerate(ways):
        copy_index = index + k
        depth = (alls[k] if alls is not None else wall if through
                 else found[0] if found is not None else float(f.depth or 0.0))  # fmt: skip
        # From just past where the bore's curve leaves its mouth, in the bore's air (its tool runs on to the axis there,
        # through air), out to its depth; carried on into the air past it where it comes out.
        solid = Prism(_t(p), _t(e1), _t(e2), _t(out), (r, r), r, -depth, sag + REACH)
        past = through or everything or (found is not None and found[1])
        if strict and not everything:  # through everything goes through what is behind it, all across (above)
            lo, hi = bounds(solid)
            for earlier in (*part.steps, *part.late):
                its_lo, its_hi = bounds(earlier.solid)
                if earlier.item not in beside and np.all(lo <= its_hi + GAP) and np.all(its_lo <= hi + GAP):
                    raise DoesNotFitError(f"{f.id} cuts into {earlier.item}")
        part.steps.append(Step(f.id, copy_index, False, solid, (REACH if past else 0.0, 0.0)))
        # The bore's air its tool runs through from the axis: nothing made after reaches into it.
        air = bounds(Prism(_t(p), _t(e1), _t(e2), _t(out), (r, r), r, 0.0, bore))
        part.kept.append((f"{f.id} inside {host}'s bore", np.asarray(air[0]) - GAP / 2, np.asarray(air[1]) + GAP / 2,
                          f.id))  # fmt: skip
        made.append(Copy(f.id, copy_index, key, _t(p), _t(out), None))
    side.taken += [(along, a, r, wall) for a in angles]
    return made


def _along(pos: Position, side: _Round | _Cone, half: float) -> float:
    """Where along a rod's side (from its start) a position puts an item's centre, ``half`` its extent along the axis."""
    if pos.mode in ("none", "centred"):
        return side.length / 2
    if pos.mode == "offset":
        return side.length / 2 + pos.distance
    to_edge = half if pos.to == "edge" else 0.0
    if pos.side[0] == "+":
        return side.length - pos.distance - to_edge
    return pos.distance + to_edge


def _standing_round(f: Feature, side: _Round, index: int, part: _Part, strict: bool) -> list[Copy]:  # fmt: skip
    """A boss or a post standing round a rod's side (place.md): out along the radius at any angle (item 3b's first step;
    at 0, 90, 180 or 270 degrees before it), or a circle of them, its length round the side and its width along its
    axis; one copy, or a circle. At an angle that isn't a frame axis's, its far face is named as at the frame axis at
    or below it, its axes turned with it (``oriented``).

    Its height is from its point on the side's surface. Its truth runs on
    into the rod past where the side curves away under its foot (the
    surface's sag across its round extent, and :data:`REACH`), all of it in
    the rod's material (a tube's wall must hold it). What stands out is kept
    clear of everything else made before or after but what stands on it or
    is cut into it; a rounding of the rod's rim, or a thread on it, keeps
    clear of its stretch.
    """
    if f.pattern is not None and (not _pattern_draw(f.pattern.kind).round_whole or side.half is not None):
        raise DoesNotFitError(f"{f.id}: round a side, copies go round it (a circle); on a tab's round end, one")
    if set(f.place) - {side.axis}:
        raise DoesNotFitError(f"{f.id}: round a side, placed along its axis")
    s = f.sizes
    entry = _draw(f.kind)
    if entry.round_foot:  # a boss's, a cylinder's, a tube's or a cone's (revision 28, step 4's 30th and 32nd parts)
        rounded = wide = entry.foot_radius(f)
        height = entry.rise(f)
        taper = entry.taper_foot(f)  # a cone's foot following its taper (its 37th part), as wide round it where it meets
        if taper is not None:
            meets = _taper_meets(*taper, side.radius)
            if meets is None:
                raise DoesNotFitError(f"{f.id}: round a side, its foot following its taper would outgrow it")
            rounded += max((taper[0] - taper[1]) / taper[2], 0.0) * meets
    elif entry.flat_outline:  # an extrusion's outline as on a flat face facing its way out (its 34th part), the same
        # facing any of the four ways out round the side: round it and along it
        out_way = next(a for a in "xyz" if a != side.axis)
        across = next(a for a in "xyz" if a not in (out_way, side.axis))
        rounded, wide = entry.halves_along(f, "+" + out_way, (across, side.axis))
        rounded = max(rounded, entry.halves_along(f, "+" + across, (out_way, side.axis))[0])
        wide = max(wide, entry.halves_along(f, "+" + across, (out_way, side.axis))[1])
        height = entry.rise(f)
    else:
        rounded, wide, height = s["length"] / 2, s["width"] / 2, entry.rise(f)
    start = f.angle if f.angle is not None else (side.half or 0.0)
    n = f.pattern.counts["count"] if f.pattern is not None else 1
    angles = [start + k * 360.0 / n for k in range(n)]
    along = _along(f.place.get(side.axis, Position("none")), side, wide)
    if strict:
        side.on_half(f, angles, rounded)
    sag = side.radius - math.sqrt(
        max(side.radius * side.radius - rounded * rounded, 0.0)
    )
    carry = max(sag, entry.side_foot_depth(f)) + REACH  # a whole ball's lower half (its thirty-third part), a dome's
    carry = _bored_carry(f, entry, carry, side.radius)
    if strict:
        if (
            along - wide < GAP + side.margin[0]
            or along + wide > side.length - GAP - side.margin[1]
        ):
            raise DoesNotFitError(
                f"{f.id} runs past the side's end, or onto a rounding of its rim"
            )
        if rounded > side.radius / 2:
            raise DoesNotFitError(f"{f.id} is too wide for the rod, here")
        if side.bore > 0 and carry + REACH > side.radius - side.bore - GAP:
            raise DoesNotFitError(f"{f.id}'s foot would reach the tube's bore")
        mine = [(along, a, fs.hypot(rounded, wide), carry) for a in angles]
        for k, here in enumerate(mine):
            for other in side.taken + mine[:k]:
                if not _holes_apart(here, other, side.radius):
                    raise DoesNotFitError(f"{f.id} meets something else round the side")
    # Round a leaning boss's or cylinder's side (revision 26, item 5): placed as round its side upright, its ways
    # named so, then leaned with it (``leaned``: an upright direction as it leans).
    names = TURN_AXES[side.axis]
    upright = (_v(unit_of("+" + names[0])), _v(unit_of("+" + names[1])), _v(unit_of("+" + side.axis)))
    tipped = (side.frame.u, side.frame.v, side.frame.n)

    def leaned(d: Array) -> Array:
        return sum((float(fv.matmul(d, upright[j])) * tipped[j] for j in range(3)), _v((0.0, 0.0, 0.0))) + 0.0

    w_up, w = upright[2], tipped[2]
    zero, quarter = upright[0], upright[1]
    # What else is on this side is kept apart above; the rod itself is what it stands on.
    beside = {
        c.item for copies in part.copies.values() for c in copies if c.host == side.key
    }
    beside.add(side.key[0])
    made = []
    first = len(part.steps)
    for k, a in enumerate(angles):
        square = abs(a / 90.0 - round(a / 90.0)) <= 1e-9
        below = a if square else 90.0 * math.floor(a / 90.0)
        u = (
            np.round(fs.cos(math.radians(below)) * zero + fs.sin(math.radians(below)) * quarter)
            + 0.0
        )
        third = "xyz"[int(np.argmax(np.abs(np.cross(u, w_up))))]
        e = _v(unit_of("+" + third))
        up = _named(u)
        oriented: tuple[Vec, Vec] | None = None
        if not square:  # its own ways turned with the side about its axis by the rest (item 3b's first step)
            sign = float(fv.dot(e, np.cross(u, w_up)))
            u = fs.cos(math.radians(a)) * zero + fs.sin(math.radians(a)) * quarter + 0.0
            e = sign * np.asarray(np.cross(u, w_up), dtype=np.float64) + 0.0
        if side.leans:
            u, e = leaned(u), leaned(e)
        if not square or side.leans:
            ways = {third: e, side.axis: w}
            oriented = (_t(ways[_flat_axes(up)[0]]), _t(ways[_flat_axes(up)[1]]))
        p = side.frame_at(u, along).origin
        copy_index = index + k
        if entry.round_foot:
            solid: Prism = Prism(
                _t(p), _t(e), _t(w), _t(u), (rounded, rounded), rounded, -carry, height
            )
        elif entry.flat_outline:  # its outline along the axes a flat face facing ``up`` has (its 34th part)
            ways = {third: e, side.axis: w}
            a1, a2 = _flat_axes(up)
            solid = Prism(_t(p), _t(ways[a1]), _t(ways[a2]), _t(u), entry.halves_along(f, up, (a1, a2)), 0.0, -carry,
                          height)  # fmt: skip
        else:
            solid = Prism(
                _t(p), _t(e), _t(w), _t(u), (rounded, wide), 0.0, -carry, height
            )
        lo, hi = bounds(replace(solid, low=0.0))  # what stands out of the rod
        if strict:
            _foot_in_material(f, solid, side, w, part)
            for earlier in (*part.steps, *part.late):
                c, d = bounds(earlier.solid)
                if earlier.item not in beside and np.all(lo <= d) and np.all(c <= hi):
                    raise DoesNotFitError(f"{f.id} stands into {earlier.item}")
        truth = (entry.side_truth(f, solid) if entry.round_foot  # a tube's bore, a cone's taper
                 else entry.curved_truth(f, solid, np.asarray(solid.first), np.asarray(solid.second))
                 if entry.flat_outline else solid)  # fmt: skip
        part.steps.append(Step(f.id, copy_index, True, truth, (REACH, 0.0)))
        part.kept.append(
            (f"{f.id} round {side.key[0]}'s side", lo - GAP / 2, hi + GAP / 2, f.id)
        )
        made.append(Copy(f.id, copy_index, side.key, _t(p), _t(u),
                         _flat_axes(up) if entry.flat_outline else (third, side.axis)))  # fmt: skip
        if entry.flat_outline:  # its far end its outline, over its own length (its forty-third part)
            _profile_far(f, (f.id, copy_index, "+end"), p, u, (_v(solid.first), _v(solid.second)), _flat_axes(up),
                         oriented, entry.far_material(f), part)  # fmt: skip
            continue
        c_t, s_t = _cos_sin(a - below)

        def turned(d: Array, c_t: float = c_t, s_t: float = s_t) -> Array:
            """An upright direction as it stands: turned with the side about its axis by the rest, and leaned."""
            al, be, ga = (float(fv.matmul(d, x)) for x in (zero, quarter, w_up))
            d = (al * c_t - be * s_t) * zero + (al * s_t + be * c_t) * quarter + ga * w_up + 0.0
            return leaned(d) if side.leans else d

        _stood_surface(f, copy_index, p, up, turned, part, oriented is None)
        # Only its far face takes anything (place.md, for now), over its own height.
        fa = _flat_axes(up)
        if entry.round_foot:  # its far end round (a disc, a ring), or none (a cone's point, a ball)
            end = entry.far_end(f)
            far = (f.id, copy_index, "+end")
            if end is not None:
                shape, radius, inner = end
                part.flats[far] = _Flat(far, p + height * u, u.copy(), fa, shape, (radius, radius), entry.far_material(f),
                                        None, oriented=oriented, inner=inner, flare=entry.far_flare(f))  # fmt: skip
            if oriented is None and entry.side_is_round:  # its round side, from its point out (revision 28, step 3)
                key = (f.id, copy_index, "side")
                begins = p if up[0] == "+" else p + height * u  # its end with the lesser coordinate along its axis
                part.rounds[key] = _Round(key, up[1], begins + 0.0, height, rounded, footed=True,
                                          bore=0.0 if end is None else end[2])  # fmt: skip
                if end is not None and end[2] > 0.0:  # a tube's bore, from its point out (its forty-fifth part)
                    part.bores[(f.id, copy_index, "bore")] = part.rounds[key]
        else:
            far = (f.id, copy_index, up)
            half = {third: rounded, side.axis: wide}
            part.flats[far] = _Flat(far, p + height * u, u.copy(), fa, "rect", (half[fa[0]], half[fa[1]]), height,
                                    None, oriented=oriented)  # fmt: skip
            # Its flat sides, from its point out (place.md, "Round a side"), each its box's size across it under it.
            ways = {third: e, side.axis: w, up[1]: u if up[0] == "+" else -u}  # each the way its + side faces
            extent = {third: 2.0 * rounded, side.axis: 2.0 * wide, up[1]: height}
            for axis in (third, side.axis):
                for sign in (1.0, -1.0):
                    name = ("+" if sign > 0 else "-") + axis
                    b1, b2 = _flat_axes(name)
                    key = (f.id, copy_index, name)
                    part.flats[key] = _Flat(
                        key, p + sign * extent[axis] / 2 * ways[axis] + height / 2 * u, sign * ways[axis] + 0.0,
                        (b1, b2), "rect", (extent[b1] / 2, extent[b2] / 2), extent[axis],
                        (f.id, copy_index, ("-" if sign > 0 else "+") + axis),
                        oriented=None if oriented is None else (_t(ways[b1]), _t(ways[b2])), footed=True)  # fmt: skip
    side.taken += [(along, a, fs.hypot(rounded, wide), carry) for a in angles]
    if strict and side.leans:
        _round_clear_of_the_lean(f, side, part.steps[first:], part, leaned)
    side.standing.append((along - wide, along + wide))
    return made


def _round_clear_of_the_lean(f: Feature, side: _Round, new: Sequence[Step], part: _Part,
                             leaned: Callable[[Array], Array]) -> None:  # fmt: skip
    """What stands round a leaning boss's or cylinder's side stays clear of the face it leans on, by the gap (revision
    26, item 5), as the solver asks it (forge_spec.placement._clear_of_the_lean): every corner of the box round it as
    it stands round the side upright (round its axis at its angle, from its point out), moved with the item."""
    item, index, _ = side.key
    leaner = next((c for c in part.copies.get(item, []) if c.index == index), None)
    under = part.flats.get(leaner.host) if leaner is not None and leaner.host is not None else None
    if under is None or leaner is None:
        return
    pivot = _v(leaner.point)
    tipped = (side.frame.u, side.frame.v, side.frame.n)
    names = TURN_AXES[side.axis]
    upright = (_v(unit_of("+" + names[0])), _v(unit_of("+" + names[1])), _v(unit_of("+" + side.axis)))

    def back(q: Array) -> Array:  # a point as it is with the item upright
        d = q - pivot
        return pivot + sum((float(fv.matmul(d, tipped[j])) * upright[j] for j in range(3)), _v((0.0, 0.0, 0.0)))

    for step in new:
        solid = step.solid
        if not step.add or not isinstance(solid, Prism):
            continue
        p, e1, e2, n = (_v(x) for x in (solid.centre, solid.first, solid.second, solid.normal))
        (h1, h2), heights = solid.half, (max(solid.low, 0.0), solid.high)
        corners = np.array([back(p + s1 * e1 + s2 * e2 + t * n)
                            for s1, s2, t in itertools.product((-h1, h1), (-h2, h2), heights)])  # fmt: skip
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        for c in itertools.product(*zip(lo, hi, strict=True)):
            corner = pivot + leaned(np.array(c) - pivot)
            if float(fv.matmul(corner - under.centre, under.normal)) < GAP:
                raise DoesNotFitError(f"{f.id} reaches down to the face {item} leans on")


#: Round a hole's mouth, how many points the generator asks whether it is out of the part (item 2b's third step).
_RIM_ASKED = 720


#: Through the next face, past where it first comes out the air under all its mouth is twice REACH deep, or it isn't
#: drawn: the planner carries its end on into it, and the preview asks that (V2-stage4.md, 5.2; generated part 4944).
_TOO_LITTLE_AIR = "{} through the next face comes out where there is too little air past it"


#: How much wider than its mouth the generator keeps a hole through the next face's way from a curved face or a
#: turned item's (:func:`_comes_out_alike`): a tenth of a millimetre past the solver's box, which no difference in
#: reckoning between them reaches; the gap there would keep what stands beside its mouth from where the solver lets it
#: stand (generated part 4944: a post round a cone's side beside a hole through the next face from it).
_WAY_WIDER = 0.1


#: How many depths :func:`_comes_out_alike` asks at once.
_DEPTHS = 40


def _comes_out_alike(f: Feature, ways: Sequence[tuple[Array, Array, Array, Array]], radius: float,
                     part: _Part, first: int = 0) -> tuple[float, bool]:  # fmt: skip
    """How deep a hole through the next face goes from each of its copies' points (``ways``: each point, the way out of
    the face there and two ways square to it, from copy ``first`` on) on a ball's surface or a cone's side, a bore's,
    or a turned item's face (item 2b's third step), as the generator's own shape of what is made so far says: the first
    depth at which its mouth is out of it all across, asked round its rim and within it every 0.05 mm, then halved to
    a nanometre; the same for every copy (the spec records one); and whether it is out a little further on (into air
    the generator may carry it). A :class:`DoesNotFitError` where it doesn't come out, or its copies come out apart.

    Each copy's way, which nothing made after it that adds to the part reaches into, on past where it comes out as far
    as the solver asks after (forge_spec.placement._check_closed_swept): the box round all it sweeps where it is, its
    mouth's disc reaching along each axis as far as that axis leans off its way (generated part 2356: a hole through
    the next face from a turned tab's side, a revolution standing after it in its way; 5188, from a turned post's side,
    a pin beside the post not in it)."""
    so_far = Truth({}, tuple(part.steps))
    lo, hi = so_far.box()
    rim = [_cos_sin(360.0 * (k + 0.5) / _RIM_ASKED) for k in range(_RIM_ASKED)]
    within = [(a, b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6) if a * a + b * b < 1.0]
    found = []
    for p, out, e1, e2 in ways:
        base = np.array([p + radius * (c * e1 + s * e2) for c, s in (*rim, *within)])
        reach = max(float(fv.matmul(p - np.array([x, y, z]), out)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                    for z in (lo[2], hi[2])) + 0.05  # fmt: skip

        def clear(t: float, base: Array = base, out: Array = out) -> bool:
            return not bool(np.any(so_far.inside(base - t * out)))

        t, step = 0.05, 0.05
        while t <= reach:  # so many depths asked at once: the first it is clear at
            depths = [t]
            while len(depths) < _DEPTHS:
                depths.append(depths[-1] + step)
            # A few of the points first: most depths have one of those within it still.
            left = np.arange(len(depths))
            for some in (base[::_RIM_ASKED // 4], base):
                if len(left):
                    asked = some[None] - np.array(depths)[left, None, None] * out
                    left = left[~so_far.inside(asked.reshape(-1, 3)).reshape(len(left), -1).any(axis=1)]
            if len(left):
                t = depths[int(left[0])]
                break
            t = depths[-1] + step
        if t > reach or t <= step:
            raise DoesNotFitError(f"{f.id} doesn't come out of what is made before it")
        low, high = t - step, t
        while high - low > 1e-9:
            middle = (low + high) / 2
            low, high = (low, middle) if clear(middle) else (middle, high)
        # Where it comes out squarely enough: a mouth a tenth of a millimetre wider is out all across within a quarter
        # of a millimetre more. Coming out of a face at a glancing slant, or into a hollow it barely fits, how far in it
        # is out all across turns on a hair of where that face is, and every program may find it apart (generated part
        # 2372: a hole through the next face of a ball, out of its flat face 80 degrees from square, 0.3 mm apart).
        wide = np.array([p + (radius + 0.1) * (c * e1 + s * e2) for c, s in rim])
        if bool(np.any(so_far.inside(wide - (high + 0.25) * out))):
            raise DoesNotFitError(f"{f.id} comes out at a glancing slant, or where it barely fits")
        found.append((high, clear(high + REACH) and clear(high + 2 * REACH)))
    depths = [d for d, _ in found]
    if max(depths) - min(depths) > 1e-6:
        raise DoesNotFitError(f"{f.id}'s copies come out at different depths")
    deep = round(depths[0], 6) + 0.0  # as the spec records it
    for k, (p, out, _, _) in enumerate(ways):  # where it crosses a flat face the generator keeps, it is taken there
        _taken_where_it_crosses(part, p, out, radius, depths[0])  # (as through all)
        ends = np.array([p, p - (deep + _NEXT_KEPT) * out])
        across = (radius + _WAY_WIDER) * np.array([fs.hypot(float(out[(j + 1) % 3]), float(out[(j + 2) % 3]))
                                                   for j in range(3)])  # fmt: skip
        part.ways.append((f"{f.id} copy {first + k}", ends.min(axis=0) - across, ends.max(axis=0) + across))
    return deep, all(past for _, past in found)


def _taken_where_it_crosses(part: _Part, p: Array, out: Array, radius: float, depth: float) -> None:
    """Where a hole from ``p`` in along ``-out``, ``depth`` deep, crosses a flat face the generator keeps, it is taken
    there: what is put on that face after keeps clear of it (generated part 31, a counterbore at the middle of a dome's
    flat face cut where a hole through everything from its surface had gone through it; 816, 1202 and 4163, a boss
    standing on a dome's flat face where a hole through the next face from its surface had come out, its foot's
    carry into the dome filling the hole's end)."""
    for g, foot in _crossings(part, p, out, radius, depth):
        g.taken.append(foot)


def _crossings(part: _Part, p: Array, out: Array, radius: float, depth: float) -> list[tuple[_Flat, _Foot]]:
    """Each flat face the generator keeps that a hole from ``p`` in along ``-out``, ``depth`` deep, crosses, and the box
    round where it does (along the face's axes: as wide as the hole over the sine of its slant to the face)."""
    found = []
    for g in part.flats.values():
        slope = float(fv.matmul(out, g.normal))
        if abs(slope) < 1e-6:
            continue
        t = float(fv.matmul(p - g.centre, g.normal)) / slope
        if not 0.0 < t < depth + REACH:
            continue
        spread = radius / abs(slope)
        at = g.frame.plane(p - t * out)
        middle = g.coords()
        if abs(at[0] - middle[0]) <= g.half[0] + spread and abs(at[1] - middle[1]) <= g.half[1] + spread:
            found.append((g, _Foot(at, (spread, spread), 0.0)))
    return found


#: The least slant two copies of one hole through everything cross at (degrees), where they cross.
_ALL_SLANT = 20.0


def _everything_round(f: Feature, ways: Sequence[tuple[Array, Array, Array, Array]], radius: float, part: _Part,
                      strict: bool, mouth: Sequence[tuple[float, float]] | None = None) -> list[float]:  # fmt: skip
    """How deep a hole through everything goes from each of its copies' points (``ways``: each point, the way out of
    the face there and two ways square to it) on a round side, a ball's surface or a cone's side, or on a turned item's
    face (item 2b's third step): as far as all that is made before it reaches behind its mouth, and on past it by
    :data:`_PAST_ALL`, as the generator's own solids say (each copy its own). A keyway's (revision 28, step 4) so too,
    its mouth the points ``mouth`` along those two ways from its point, ``radius`` as far as its corner reaches.

    Strict, as on a flat face: past where it first comes out of what it is cut into all across (crossing its own curved
    face there at a slant), what it goes through lies all across it or not at all, asked round its rim and within it
    along its axis; it crosses no face the generator keeps where something made before it is (stands on it, or is cut
    into it: as on a flat face, it doesn't come out where something is; generated part 5468, two holes from a dome's
    surface through its middle, 10.9 mm across, coming out of its flat face round a boss 6.2 mm across that stood
    there, which they cut off the part); and nothing made after it that adds to the part reaches into its way."""
    made = (*part.steps, *part.late)
    so_far = Truth({}, made)
    # What was on each face before it: its own copies crossing one another (through a dome's middle) are no matter.
    before = {key: len(g.taken) for key, g in part.flats.items()}
    rim = [_cos_sin(360.0 * (k + 0.5) / 64) for k in range(64)]
    within = [(a, b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6) if a * a + b * b < 1.0]
    found = []
    for k, (p, out, e1, e2) in enumerate(ways):
        reach = 0.0
        for step in made:
            if step.add:
                lo, hi = bounds(step.solid)
                for j in range(8):
                    corner = np.array([(lo, hi)[(j >> i) & 1][i] for i in range(3)])
                    reach = max(reach, float(fv.matmul(p - corner, out)))
        depth = reach + _PAST_ALL
        found.append(depth)
        if strict:
            base = (np.array([p + radius * (c * e1 + s * e2) for c, s in (*rim, *within)]) if mouth is None
                    else np.array([p + a * e1 + b * e2 for a, b in mouth]))  # fmt: skip
            ts = _ALL_FIRST + _ALL_STEP * np.arange(int(depth / _ALL_STEP) + 1)
            points = base[None, :, :] - ts[:, None, None] * out[None, None, :]
            inside = so_far.inside(points.reshape(-1, 3)).reshape(len(ts), len(base))
            some, full = inside.any(axis=1), inside.all(axis=1)
            if not some[0]:
                raise DoesNotFitError(f"{f.id} has no material under its mouth")
            gone = int(np.argmin(some))  # where it first comes out all across
            if some[gone]:
                raise DoesNotFitError(f"{f.id} doesn't come out of what it is cut into")
            if np.any(some[gone:] & ~full[gone:]):
                raise DoesNotFitError(f"{f.id} through everything meets something that doesn't lie all across it")
            for g, foot in _crossings(part, p, out, radius, depth - REACH):
                if any(not foot.clear_of(other, GAP) for other in g.taken[: before.get(g.key, 0)]):
                    raise DoesNotFitError(f"{f.id} through everything comes out where something is")
        if strict:
            # Its own copies may cross one another (through a dome's middle), along one line or at a slant; at a slant
            # less than :data:`_ALL_SLANT` their walls meet along long thin curves, which OpenCascade holds only
            # loosely (generated part 8881's mutant: two holes through everything from opposite sides of a cone's side,
            # crossing at 15 degrees at its axis).
            for j, (q, other, _, _) in enumerate(ways[:k]):
                cos = abs(float(fv.matmul(out, other)))
                if cos < fs.cos(math.radians(_ALL_SLANT)):
                    continue
                across = np.cross(out, other)
                size = float(fv.norm(across))
                gap = q - p
                if size < 1e-9:  # along one line, or beside it
                    apart = float(fv.norm(gap - float(fv.matmul(gap, out)) * out))
                    if apart <= 1e-9:
                        continue
                else:  # where their axes come nearest, if that is within both (each from its point, into the part)
                    apart = abs(float(fv.matmul(gap, across))) / size
                    m = np.array([[1.0, -float(fv.matmul(out, other))], [float(fv.matmul(out, other)), -1.0]])
                    t1, t2 = fv.solve(m, [float(fv.matmul(-gap, out)), float(fv.matmul(-gap, other))])
                    if not (-radius <= t1 <= depth + radius and -radius <= t2 <= found[j] + radius):
                        continue
                if apart < 2 * radius + GAP:
                    raise DoesNotFitError(f"{f.id} copies {j + 1} and {k + 1} through everything cross at a slant "
                                          f"too shallow to make")  # fmt: skip
        # Its way, which nothing made after it that adds to the part reaches into (the solver asks about one that
        # does): the box round all it sweeps, as wide as its mouth every way.
        ends = np.array([p, p - (depth + _NEXT_KEPT) * out])
        part.ways.append((f"{f.id} copy {k}", ends.min(axis=0) - radius - GAP, ends.max(axis=0) + radius + GAP))
        # Where it crosses a flat face the generator keeps, it is taken there (what is put on that face after keeps
        # clear of it, as of one through everything coming out of it).
        _taken_where_it_crosses(part, p, out, radius, depth - REACH)
    return found


def _on_ball(f: Feature, ball: _Ball, index: int, part: _Part, strict: bool) -> list[Copy]:
    """A hole, a boss or a post on a ball's or a dome's surface (item 3b's second step; place.md, "On a ball's
    surface"): at its latitude (90, its pole, where it gives none) and its angle round the pole, or a circle of them
    there; along the ball's radius, a hole's depth from its point, a standing one's height out of it, its foot carried
    into the ball past where the surface curves away under it. Its faces take nothing, for now. What it is made of is
    kept clear of everything else made but the ball and what the ball stands on."""
    entry = _draw(f.kind)
    if not (entry.on_curved or entry.outlined_on_curved):
        raise DoesNotFitError(f"{f.id}: on a ball's surface, a hole, a pocket, a slot, a boss or a post")
    if f.pattern is not None and not _pattern_draw(f.pattern.kind).round_whole:
        raise DoesNotFitError(f"{f.id}: round a ball's pole, copies go round it (a circle)")
    if f.place or f.turn is not None or f.tilt is not None or f.recess is not None:
        raise DoesNotFitError(f"{f.id}: on a ball's surface, a latitude and an angle round its pole only")
    latitude = 90.0 if f.latitude is None else f.latitude
    start = f.angle or 0.0
    n = f.pattern.counts["count"] if f.pattern is not None else 1
    angles = [start + k * 360.0 / n for k in range(n)]
    s = f.sizes
    cut = entry.cut_out
    # A pocket (revision 28, step 4's twenty-third part): its outline on the plane touching the ball at its point, its
    # length round the pole and its width along its meridian, rounded at its corners; a round one's. Its floor flat.
    floored = cut and entry.outlined_on_curved
    corner = 0.0
    if floored:
        if entry.corners(f, ("x", "y")) is not None or entry.own_outline(f, ("x", "y")) is not None:
            raise DoesNotFitError(f"{f.id}: on a ball's surface, the generator cuts rectangular and round pockets")
        (h1, h2), corner = _footprint(f, _drawn_on_curved(f, ball.up[1]))
        corner = min(corner, h1, h2)
    elif cut:
        h1 = h2 = s["diameter"] / 2
    elif entry.round_foot:  # a boss's, a cylinder's, a tube's or a cone's (revision 28, step 4's 30th and 32nd parts)
        h1 = h2 = entry.foot_radius(f)
    elif entry.flat_outline:  # an extrusion's outline as on a flat face facing the pole (its 34th part): round the
        # pole (east) and along its meridian
        meridian, east_name = TURN_AXES[ball.up[1]]
        h1, h2 = entry.halves_along(f, ball.up, (east_name, meridian))
    else:  # a post's, a rib's or a tab's box, along what it runs along there (revision 28, step 4's 29th part)
        (h1, h2), _ = _footprint(f, _drawn_on_curved(f, ball.up[1]))
    r = ball.radius
    reach = (fs.hypot(h1 - corner, h2 - corner) + corner if floored
             else fs.hypot(h1, h2) if not (cut or entry.round_foot) else h1)  # fmt: skip
    rad = reach if floored else h1  # how far it reaches round its axis, as a hole's radius does: a pocket's box's
    if floored and f.end is not None:
        raise DoesNotFitError(f"{f.id}: a pocket on a ball's surface, blind or right through")
    if reach >= r / 2:
        raise DoesNotFitError(f"{f.id} is too wide for the ball, here")
    spread = math.degrees(fs.asin(reach / r))
    margin = math.degrees(GAP / r)
    nxt = cut and f.end is not None and f.end.next  # through the next face (item 2b's third step)
    everything = cut and f.end is not None and f.end.face is None and not f.end.next  # through everything, too
    through = cut and f.depth is None and not nxt and not everything
    hollowed = ball.inner > 0.0  # its surface over its hollow (revision 28, step 4's twenty-second part)
    if hollowed and (nxt or everything or f.end is not None):
        raise DoesNotFitError(f"{f.id}: into a hollowed ball, a hole blind or into its hollow")
    if strict and hollowed:  # all of it over the hollow, over a dome's floor, by the gap
        c_h, s_h = _cos_sin(latitude)
        wide = reach + GAP
        if ball.inner <= wide + GAP or (ball.dome and s_h * math.sqrt(ball.inner * ball.inner - wide * wide) - wide * c_h
                                        < ball.floor + GAP):  # fmt: skip
            raise DoesNotFitError(f"{f.id} on a hollowed ball is not all over its hollow")
    found: tuple[float, bool] | None = None
    if nxt:
        found = _comes_out_alike(f, [(ball.centre + r * ball.ways(a, latitude)[0], *ball.ways(a, latitude)) for a in angles],
                                 h1, part)  # fmt: skip
        if strict and not found[1]:
            raise DoesNotFitError(_TOO_LITTLE_AIR.format(f.id))
        if strict and found[0] > r + math.sqrt(max(r * r - h1 * h1, 0.0)) + 1e-6:
            # Out of the ball itself, into the air beyond it, or not drawn: on into what it stands on, or another item
            # past it, it comes out at a joint or a corner, which OpenCascade may not cut cleanly, nor every program
            # read alike (generated parts 2515, 3614, 4237, 4398, 4599: OpenCascade left a shell open, or the faces
            # built weren't the spec's).
            raise DoesNotFitError(f"{f.id} through the next face comes out past the ball, not of it")
    alls = (_everything_round(f, [(ball.centre + r * ball.ways(a, latitude)[0], *ball.ways(a, latitude)) for a in angles],
                              h1, part, strict) if everything else None)  # fmt: skip
    if strict:
        if latitude - spread < ball.lowest + 2 * margin or latitude > 90.0:
            raise DoesNotFitError(f"{f.id} runs past where the ball's surface ends")
        if through and ball.standing and not hollowed and (ball.host is None or not ball.host.uniform
                                                           or ball.host.turned):  # fmt: skip
            raise DoesNotFitError(f"{f.id}: right through a dome or a ball standing on a level face, or standing on "
                                  "nothing")  # fmt: skip
        if cut and f.depth is not None:
            least = r + math.sqrt(r * r - reach * reach)
            if ball.dome:
                c, sp = _cos_sin(latitude)
                least = min(least, r - reach * c / sp)
            if hollowed:  # its wall, to its hollow, on its axis
                least = r - ball.inner
            if f.depth > least - GAP:
                raise DoesNotFitError(f"{f.id} is deeper than the ball under it")
            if floored and f.depth <= r - math.sqrt(r * r - reach * reach) + GAP:
                raise DoesNotFitError(f"{f.id}'s floor would come out of the ball under its corners")
        # Apart from the rest on the ball where they come closest: at their feet, and holes where they reach deepest.
        into = r - math.sqrt(max(ball.inner * ball.inner - rad * rad, 0.0)) if hollowed else 2 * r
        deep = (r - (into if through else 2 * r if everything else found[0] if found is not None else (f.depth or 0.0))
                if cut else r)  # fmt: skip
        mine = [(a, latitude, spread) for a in angles]
        for k, here in enumerate(mine):
            for other in ball.taken + mine[:k]:
                (c1, s1), (c2, s2) = _cos_sin(here[1]), _cos_sin(other[1])
                apart = fs.acos(min(1.0, max(-1.0, s1 * s2 + c1 * c2 * _cos_sin(here[0] - other[0])[0])))
                if math.degrees(apart) < here[2] + other[2] + 2 * margin:
                    raise DoesNotFitError(f"{f.id} meets something else on {ball.key[0]}'s surface")
                if cut and other in mine and deep > GAP and 2 * deep * fs.sin(apart / 2) < 2 * reach + GAP:
                    raise DoesNotFitError(f"{f.id}'s copies meet inside {ball.key[0]}")
    host = ball.key[0]
    beside = {host, *(c.host[0] for c in part.copies.get(host, []) if c.host is not None)}
    # Right through a dome standing on nothing (revision 28, step 4): through its centre on its flat face, until out of
    # that face all across, r + h1 cot(latitude) in; a whole ball's, across it.
    c_l, s_l = _cos_sin(latitude)
    through_depth = r + rad * c_l / s_l if ball.dome and s_l > 1e-9 else 2 * r
    if through and hollowed:  # into its hollow all across, as through a tube's wall
        through_depth = r - math.sqrt(max(ball.inner * ball.inner - rad * rad, 0.0))
    elif through and ball.standing and ball.host is not None:
        # Standing on a level face, on through it from the centre there, as a leaning cut right through it is
        # (revision 28, step 4): until its whole circle is past the face's material, (T + r cos) / sin. A whole ball's
        # lower half is all in it: one is drawn only on a face thicker than its radius (draw/sphere.py), so this is
        # further than the ball's own R past its centre.
        through_depth = r + (ball.host.material + rad * c_l) / s_l
    if through and (ball.dome or ball.standing) and not hollowed and strict:  # not where something is on the face
        # it comes out of
        for a in angles:
            out = ball.ways(a, latitude)[0]
            crossed = _crossings(part, ball.centre + r * out, out, rad, through_depth)
            for g, foot in crossed:
                if ball.host is not None and g.key == ball.host.key:
                    continue  # where it stands: within its own foot there
                if any(not foot.clear_of(other, GAP) for other in g.taken):
                    raise DoesNotFitError(f"{f.id} right through comes out where something is on {g.key[0]}")
            if ball.standing and ball.host is not None:  # out of what it stands on's far face, all on it
                far = part.flats.get(ball.host.exit) if ball.host.exit is not None else None
                there = [foot for g, foot in crossed if g is far]
                if far is None or not there or not far.holds(there[0]):
                    raise DoesNotFitError(f"{f.id} right through would come out of what {ball.key[0]} stands on "
                                          "other than across it")  # fmt: skip
    made = []
    for k, a in enumerate(angles):
        out, east, south = ball.ways(a, latitude)
        p = ball.centre + r * out
        copy_index = index + k
        if cut:
            depth = (alls[k] if alls is not None else through_depth if through
                     else found[0] if found is not None else float(f.depth or 0.0))  # fmt: skip
            if through and (ball.dome or ball.standing) and not hollowed:  # where it comes out of its flat face,
                # or what it stands on, it is taken there
                _taken_where_it_crosses(part, p, out, rad, depth)
            solid = Prism(_t(p), _t(east), _t(south), _t(out), (h1, h2), corner if floored else h1, -depth, 0.0)
            past = through or everything or (found is not None and found[1])  # out into air past its far end
            step = Step(f.id, copy_index, False, solid, (REACH if past else 0.0, REACH))
        else:
            sag = r - math.sqrt(max(r * r - reach * reach, 0.0))
            corner = h1 if entry.round_foot else 0.0
            carry = max(sag, entry.foot_depth(f)) + REACH  # a whole ball's lower half (its thirty-third part)
            solid = Prism(_t(p), _t(east), _t(south), _t(out), (h1, h2), corner, -carry, entry.rise(f))
            truth = entry.standing_truth(f, solid) if entry.round_foot else solid  # a tube's bore, a cone's taper
            if entry.flat_outline:  # its outline's axes as at the pole, moved with it (its 34th part)
                a1, a2 = _flat_axes(ball.up)
                truth = entry.curved_truth(f, solid, _ball_way(ball, a1, (out, east, south)),
                                           _ball_way(ball, a2, (out, east, south)))  # fmt: skip
            step = Step(f.id, copy_index, True, truth, (REACH, 0.0))
        if strict and not everything:  # through everything goes through what is behind it, all across (above)
            lo, hi = bounds(replace(solid, low=0.0)) if not cut else bounds(solid)
            for earlier in (*part.steps, *part.late):
                its_lo, its_hi = bounds(earlier.solid)
                # Its hollow, cut before anything is on it: what is on it goes into that air, or stands over it.
                hollowing = hollowed and earlier.item in part.kinds and _draw(part.kinds[earlier.item]).hollows
                if earlier.item not in beside and not hollowing and np.all(lo <= its_hi) and np.all(its_lo <= hi):
                    raise DoesNotFitError(f"{f.id} {'cuts' if cut else 'stands'} into {earlier.item}")
            if not cut:
                _foot_in_ball(f, solid, ball, part)
        part.steps.append(step)
        if floored and entry.curved_floor and not through and f.depth is not None:  # its floor takes things
            _ball_floor(f, copy_index, p, (out, east, south), ball, latitude, (h1, h2), corner, reach, f.depth, part)
        if not cut:
            lo, hi = bounds(replace(solid, low=0.0))
            part.kept.append((f"{f.id} on {host}'s surface", lo - GAP / 2, hi + GAP / 2, f.id))
            _ball_far(f, copy_index, p, (out, east, south), ball, latitude, (h1, h2), reach, part)
            _stood_surface(f, copy_index, p, ball.up, functools.partial(_ball_moved, ball, ways=(out, east, south)), part)
        meridian, east_name = TURN_AXES[ball.up[1]]
        made.append(Copy(f.id, copy_index, ball.key, _t(p), _t(out),
                         None if cut and not floored else (east_name, meridian)))  # fmt: skip
    ball.taken += [(a, latitude, spread) for a in angles]
    return made


def _ball_way(ball: _Ball, axis: str, ways: tuple[Array, Array, Array]) -> Array:
    """The way the part's ``axis`` points as at a ball's pole, moved down to a copy's point (its way out, east and south
    there: ``ways``), as the solver moves what stands there (:func:`_ball_far`)."""
    return _ball_moved(ball, _v(unit_of("+" + axis)), ways)


def _ball_moved(ball: _Ball, e: Array, ways: tuple[Array, Array, Array]) -> Array:
    """A direction as at a ball's pole, moved down to a copy's point (:func:`_ball_way`)."""
    out, east, south = ways
    frame = ball.frame
    return (float(fv.matmul(e, frame.u)) * south + float(fv.matmul(e, frame.v)) * east
            + float(fv.matmul(e, frame.n)) * out + 0.0)  # fmt: skip


def _drawn_on_curved(f: Feature, axis: str) -> tuple[str, str]:
    """The axes an outline on a ball's surface or a cone's side is drawn along, its first round the pole (the cone),
    its second along its meridian (up its slope): of one that runs along one of them (a slot's ``along``: slot.md,
    "On a ball's surface"; revision 28, step 4's twenty-seventh part), along the host's own axis ``axis`` (the ball's
    pole's, the cone's) the second, along either other the first, named by it (a rib's ``along``, a tab's
    ``thickness_along`` so too: its twenty-ninth part); of any other, x and y."""
    runs = f.choices.get("along", f.choices.get("thickness_along"))
    if runs is None:
        return ("x", "y")
    return (runs, axis) if runs != axis else (next(a for a in "xyz" if a != axis), axis)


def _through_curved_far(f: Feature, face: _Flat, p: Array, part: _Part, strict: bool) -> float:
    """How far a hole right through the far face of a boss or a post standing on a ball's surface or a cone's side goes
    from its point ``p`` (revision 28, step 4's twenty-first part): on its axis only (the face's middle), through its
    height to where it stands and on through the ball or the cone as a hole there along that axis goes: across a free
    ball, ``2R``, its far mouth clear of all else on the ball; out of a dome's flat face, ``R + r cot(latitude)``; on
    through the level face a dome or a ball stands on; out of a cone that is the first body; on through the foot of
    one standing on a level face (:func:`_on_through_foot`). Out across what it comes out of, clear of what is there,
    and taken there; clear of all else made but what it goes through."""
    assert face.far_of is not None
    curved, base, out, slant, latitude, height = face.far_of
    entry = _draw(f.kind)
    if not (entry.cut_out and entry.on_curved) or f.pattern is not None or f.recess is not None:
        raise DoesNotFitError(f"{f.id}: right through what stands on a ball or a cone, one plain hole")
    if fs.hypot(fs.hypot(*(float(x) for x in (p - base - height * out)[:2])), float((p - base - height * out)[2])) > 1e-6:
        raise DoesNotFitError(f"{f.id}: right through what stands on a ball or a cone, on its axis only")
    r = f.sizes["diameter"] / 2
    exits: list[tuple[_Flat | None, str]] = []  # where it comes out on faces kept: the face it comes out of
    if isinstance(curved, _Cone):
        assert slant is not None
        if curved.hollow is not None:  # hollowed: into its hollow all across (revision 28, step 4's twenty-fifth part)
            if not curved.into_hollow(float(fv.matmul(base - curved.start, curved.frame.n)), r, 2 * GAP):
                raise DoesNotFitError(f"{f.id} right through {curved.key[0]} meets an end's wall before its hollow")
            through = curved.hollow_through(base, out, np.cross(slant, out), slant, r)
        elif curved.standing:
            through = _on_through_foot(f, curved, base, out, r)
            exits.append((part.flats.get(curved.host.exit) if curved.host is not None and curved.host.exit else None,
                          "what it stands on"))  # fmt: skip
        else:
            through = _through_cone(curved, base, out, slant, r)
    else:
        c_l, s_l = _cos_sin(latitude)
        big = curved.radius
        if curved.inner > 0.0:  # hollowed: into its hollow all across, as through its wall (step 4's 22nd part); the
            # boss over the hollow by the gap (_on_ball), its axis's hole no wider
            through = big - math.sqrt(max(curved.inner * curved.inner - r * r, 0.0))
        elif curved.standing:
            if curved.host is None or not curved.host.uniform or curved.host.turned or s_l < 0.2:
                raise DoesNotFitError(f"{f.id}: right through a ball standing on a level face only, here")
            through = big + (curved.host.material + r * c_l) / s_l
            exits.append((part.flats.get(curved.host.exit) if curved.host.exit is not None else None,
                          "what it stands on"))  # fmt: skip
        elif curved.dome:
            if s_l < 0.2:
                raise DoesNotFitError(f"{f.id}: right through a dome near its rim")
            through = big + r * c_l / s_l
            exits.append((part.flats.get((curved.key[0], curved.key[1], "-end")), "its flat face"))
        else:  # across a free ball: its far mouth, half a turn round from its point, clear of all else on it
            through = 2 * big
            spread = math.degrees(fs.asin(min(r / big, 1.0)))
            margin = math.degrees(GAP / big)
            far = -out
            for a, lat, spread2 in curved.taken:
                way = curved.ways(a, lat)[0]
                apart = math.degrees(fs.acos(min(1.0, max(-1.0, float(fv.matmul(far, way))))))
                if apart < spread + spread2 + 2 * margin:
                    raise DoesNotFitError(f"{f.id} right through {curved.key[0]} comes out where something is on it")
            ball_frame = curved.frame
            curved.taken.append((math.degrees(fs.atan2(float(fv.matmul(far, ball_frame.v)), float(fv.matmul(far, ball_frame.u)))),
                                 math.degrees(fs.asin(max(-1.0, min(1.0, float(fv.matmul(far, ball_frame.n)))))), spread))  # fmt: skip
    depth = height + through
    if strict:
        crossed = _crossings(part, p, out, r, depth)
        for g, spot in crossed:
            if g.key == face.key or (isinstance(curved, (_Ball, _Cone)) and curved.host is not None
                                     and g.key == curved.host.key):  # fmt: skip
                continue  # its mouth; where what it goes through stands, within its foot there
            if any(not spot.clear_of(other, GAP) for other in g.taken):
                raise DoesNotFitError(f"{f.id} right through comes out where something is on {g.key[0]}")
        for flat, what in exits:
            there = [spot for g, spot in crossed if g is flat]
            if flat is None or not there or not flat.holds(there[0]):
                raise DoesNotFitError(f"{f.id} right through would come out of {what} other than across it")
        lo, hi = bounds(Prism(_t(p), _t(face.frame.u), _t(face.frame.v), _t(out), (r, r), r, -(depth + REACH), 0.0))
        beside = {face.key[0], curved.key[0], *(c.host[0] for c in part.copies.get(curved.key[0], []) if c.host)}
        hollowed = ((isinstance(curved, _Ball) and curved.inner > 0.0)
                    or (isinstance(curved, _Cone) and curved.hollow is not None))  # fmt: skip
        for earlier in (*part.steps, *part.late):
            its_lo, its_hi = bounds(earlier.solid)
            hollowing = hollowed and earlier.item in part.kinds and _draw(part.kinds[earlier.item]).hollows
            if earlier.item not in beside and not hollowing and np.all(lo <= its_hi) and np.all(its_lo <= hi):
                raise DoesNotFitError(f"{f.id} right through cuts into {earlier.item}")
    _taken_where_it_crosses(part, p, out, r, depth)
    return depth


def _out_of_tab_foot(f: Feature, side: _Round, p: Array, out: Array, radius: float, depth: float, part: _Part) -> None:
    """A cut right through a round-ended tab's end on down the tab (revision 28, step 4's nineteenth part), from ``p``
    in along ``-out``, ``depth`` deep, ``radius`` round (a keyway's or a pocket's, round its box): out across the far
    face of what the tab stands on, all on it, not where something is on a face it crosses; taken there."""
    crossed = _crossings(part, p, out, radius, depth)
    for g, foot in crossed:
        if side.host is not None and g.key == side.host.key:
            continue  # where the tab stands: within its foot there
        if any(not foot.clear_of(other, GAP) for other in g.taken):
            raise DoesNotFitError(f"{f.id} right through comes out where something is on {g.key[0]}")
    far = part.flats.get(side.host.exit) if side.host is not None and side.host.exit is not None else None
    there = [foot for g, foot in crossed if g is far]
    if far is None or not there or not far.holds(there[0]):
        raise DoesNotFitError(f"{f.id} right through {side.key[0]}'s round end would come out of what it stands on "
                              "other than across it")  # fmt: skip
    _taken_where_it_crosses(part, p, out, radius, depth)


def _on_round_floor(f: Feature, floor: _RoundFloor, index: int, part: _Part, strict: bool) -> list[Copy]:
    """A hole into a pocket's floor round a rod's side (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28,
    step 4): square to the floor, placed along its own axes from its middle (round the side, then along its axis);
    blind, no deeper than the material under it (:meth:`_RoundFloor.least`), or right through, round the side at its
    middle (:meth:`_RoundFloor.most`): out of a solid rod's far side, or into a tube's bore, all across. Kept clear of
    the rest round the side as a hole into the side there is."""
    entry = _draw(f.kind)
    if not (entry.cut_out and entry.on_curved) or f.pattern is not None or f.end is not None or f.turn is not None \
            or f.tilt is not None or f.recess is not None or f.second is not None or f.start is not None:  # fmt: skip
        raise DoesNotFitError(f"{f.id}: into a pocket's floor round a side, a plain hole, here")
    side = floor.side
    names = (TURN_AXES[side.axis][1], side.axis)
    if set(f.place) - set(names):
        raise DoesNotFitError(f"{f.id}: on a pocket's floor round a side, placed along its own axes")

    def offset(name: str) -> float:
        pos = f.place.get(name, Position("none"))
        if pos.mode in ("none", "centred"):
            return 0.0
        if pos.mode != "offset":
            raise DoesNotFitError(f"{f.id}: on a pocket's floor round a side, centred or offset from its middle")
        return pos.distance

    u, v = offset(names[0]), offset(names[1])
    r = f.sizes["diameter"] / 2
    through = f.depth is None
    if strict:
        keep = r + GAP  # within the floor, its corners rounded, by the gap
        h1, h2, c = floor.half[0] - keep, floor.half[1] - keep, max(floor.corner - keep, 0.0)
        if abs(u) > h1 or abs(v) > h2 or fs.hypot(max(abs(u) - (h1 - c), 0.0), max(abs(v) - (h2 - c), 0.0)) > c:
            raise DoesNotFitError(f"{f.id} runs off {floor.key[0]}'s floor")
        if through and side.bore <= 0.0 and abs(u) > 1e-9:
            raise DoesNotFitError(f"{f.id}: right through a rod from a pocket's floor, at its middle round the side")
        if through and side.bore > 0.0 and abs(u) + r > side.bore - GAP:
            # Over the bore all across (revision 28, step 4's twenty-eighth part): some of it past the bore, it would
            # come out into it and go on through the wall at once.
            raise DoesNotFitError(f"{f.id}: right through a tube from a pocket's floor, all of it over the bore")
        if f.depth is not None and f.depth > floor.least(u, r) - GAP:
            raise DoesNotFitError(f"{f.id} is deeper than the material under {floor.key[0]}'s floor")
        if any(fs.hypot(u - u2, v - v2) < r + r2 + GAP for u2, v2, r2 in floor.taken):
            raise DoesNotFitError(f"{f.id} meets another hole in {floor.key[0]}'s floor")
    depth = floor.most(u, r) if through else float(f.depth or 0.0)
    here = (floor.along + v, floor.angle, r, None if through and side.bore <= 0.0 else floor.depth + depth)
    if strict:
        for other in side.taken:
            if abs(other[0] - floor.along) <= 1e-9 and abs(other[1] - floor.angle) <= 1e-9:
                continue  # its own pocket
            if not _holes_apart(here, other, side.radius):
                raise DoesNotFitError(f"{f.id} meets something else round {side.key[0]}'s side")
    w = side.frame.n
    across = floor.round_way
    p = floor.point - floor.depth * floor.radial + u * across + v * w
    solid = Prism(_t(p), _t(across), _t(w), _t(floor.radial), (r, r), r, -depth, 0.0)
    if strict:
        beside = {side.key[0], floor.key[0], *(c.host[0] for c in part.copies.get(side.key[0], []) if c.host is not None)}
        lo, hi = bounds(solid)
        for earlier in (*part.steps, *part.late):
            its_lo, its_hi = bounds(earlier.solid)
            hollowing = _draw(part.kinds.get(earlier.item, "")).hollows if earlier.item in part.kinds else False
            if earlier.item not in beside and not hollowing and np.all(lo <= its_hi) and np.all(its_lo <= hi):
                raise DoesNotFitError(f"{f.id} cuts into {earlier.item}")
    part.steps.append(Step(f.id, index, False, solid, (REACH if through else 0.0, REACH)))
    floor.taken.append((u, v, r))
    side.taken.append(here)
    return [Copy(f.id, index, floor.key, _t(p), _t(floor.radial), names)]  # on a flat face: its axes, as the judge's


def _through_cone(cone: _Cone, p: Array, normal: Array, slant: Array, radius: float) -> float:
    """How far a hole ``radius`` round right through a cone that is the first body goes from its point ``p`` (revision
    28, step 4): out of it all across, by its far side or an end. How far a line of it is in the cone is concave across
    it, most on the plane through its point and the axis, there up its slope: found by thirds, to a micron."""

    def in_it(w: float) -> float:  # how far the line ``w`` up the slope from its point is in the cone
        return float(cone.exit((p + w * slant)[None, :], -normal)[0])

    lo_w, hi_w = -radius, radius
    for _ in range(40):
        a, b = lo_w + (hi_w - lo_w) / 3, hi_w - (hi_w - lo_w) / 3
        lo_w, hi_w = (a, hi_w) if in_it(a) < in_it(b) else (lo_w, b)
    return max(in_it(-radius), in_it(radius), in_it((lo_w + hi_w) / 2))


def _on_through_foot(f: Feature, cone: _Cone, p: Array, normal: Array, radius: float) -> float:
    """How far a hole ``radius`` round from ``p`` right through a cone's side goes on through the end it stands on and
    the level face it stands on (revision 28, step 4's eighteenth part): where all of it leaves the cone by that end,
    a gap within its circle there (the ellipse its circle crosses that end's plane in, ``r / cos`` along its lean from
    where its axis does, ``cos`` its tilt's from the face's normal), along its axis to there, then on until its whole
    circle is past the face's material, ``(T + r sin) / cos``."""
    face = cone.host
    if face is None or not face.uniform or face.turned:
        raise DoesNotFitError(f"{f.id}: right through a cone's side, a cone that is the first body, or one standing on "
                              "a level face")  # fmt: skip
    square = float(fv.matmul(normal, face.normal))  # its tilt's cosine from the face's normal, in along -normal
    if square <= 1e-6:
        raise DoesNotFitError(f"{f.id} right through a cone's side doesn't go on into what it stands on")
    t = float(fv.matmul(p - face.centre, face.normal)) / square
    meets = p - t * normal
    frame = cone.frame
    centre = cone.start if cone.joined == "start" else cone.start + cone.length * frame.n
    end_radius = cone.start_radius if cone.joined == "start" else cone.end_radius
    off = meets - centre
    if t <= 0.0 or fs.hypot(fs.hypot(float(off[0]), float(off[1])), float(off[2])) + radius / square \
            > end_radius - 2 * GAP:  # fmt: skip
        raise DoesNotFitError(f"{f.id} right through a cone's side doesn't all go on through the end it stands on")
    sine = math.sqrt(max(1.0 - square * square, 0.0))
    return t + (face.material + radius * sine) / square


def _on_cone(f: Feature, cone: _Cone, index: int, part: _Part, strict: bool) -> list[Copy]:
    """A hole, a boss or a post on a cone's side (item 3b's third step; place.md, "On a cone's side"): at its angle round
    the axis and its place along it, as round a side, or a circle of them there; along the cone's normal, a hole's
    depth from its point, a standing one's height out of it, its foot carried into the cone twice as far as the side
    falls away under its farthest reach, at its narrowest. Its faces take nothing, for now. A hole is blind, through the
    next face or through everything, or, one alone, right through a cone that is the first body (revision 28, step 4),
    or on through the end one stands on and the level face it stands on, out across that's far face (its eighteenth
    part). What it is made of is kept clear of everything else made but the cone and what the cone stands on."""
    entry = _draw(f.kind)
    if not (entry.on_curved or entry.outlined_on_curved):
        raise DoesNotFitError(f"{f.id}: on a cone's side, a hole, a pocket, a slot, a boss or a post")
    if f.pattern is not None and not _pattern_draw(f.pattern.kind).round_whole:
        raise DoesNotFitError(f"{f.id}: round a cone, copies go round it (a circle)")
    if set(f.place) - {cone.axis} or f.turn is not None or f.tilt is not None or f.recess is not None:
        raise DoesNotFitError(f"{f.id}: on a cone's side, a place along its axis and an angle round it only")
    if f.latitude is not None:
        raise DoesNotFitError(f"{f.id}: a latitude is a ball's")
    cut = entry.cut_out
    nxt = cut and f.end is not None and f.end.next  # through the next face (item 2b's third step)
    everything = cut and f.end is not None and f.end.face is None and not f.end.next  # through everything, too
    through = cut and f.depth is None and not nxt and not everything  # right through it (revision 28, step 4)
    if through and f.pattern is not None:
        raise DoesNotFitError(f"{f.id}: right through a cone's side, one hole")
    s = f.sizes
    # A pocket (revision 28, step 4's twenty-fourth part): its outline on the plane touching the side along its slope
    # through its point, its length round the cone and its width along its slope, rounded at its corners; a round
    # one's. Its floor flat.
    floored = cut and entry.outlined_on_curved
    corner = 0.0
    if floored:
        if entry.corners(f, ("x", "y")) is not None or entry.own_outline(f, ("x", "y")) is not None:
            raise DoesNotFitError(f"{f.id}: on a cone's side, the generator cuts rectangular and round pockets")
        if f.end is not None:
            raise DoesNotFitError(f"{f.id}: a pocket on a cone's side, blind or right through")
        (h1, h2), corner = _footprint(f, _drawn_on_curved(f, cone.axis))
        corner = min(corner, h1, h2)
    elif cut:
        h1 = h2 = s["diameter"] / 2
    elif entry.round_foot:  # a boss's, a cylinder's, a tube's or a cone's (revision 28, step 4's 30th and 32nd parts)
        h1 = h2 = entry.foot_radius(f)
        taper = entry.taper_foot(f)  # a cone's foot following its taper (its 37th part), where it meets the side
        if taper is not None and _taper_meets(*taper, min(cone.start_radius, cone.end_radius)) is None:
            raise DoesNotFitError(f"{f.id}: on a cone's side, its foot following its taper would outgrow it")
    elif entry.flat_outline:  # an extrusion's outline as on a flat face facing its way out at the frame axis at or
        # below its angle (its 34th part): round the cone and along it, the most either of those ways may have
        others = [a for a in "xyz" if a != cone.axis]
        h1 = h2 = 0.0
        for k, out_way in enumerate(others):
            got = entry.halves_along(f, "+" + out_way, (others[1 - k], cone.axis))
            h1, h2 = max(h1, got[0]), max(h2, got[1])
    else:  # a post's, a rib's or a tab's box, along what it runs along there (revision 28, step 4's 29th part)
        (h1, h2), _ = _footprint(f, _drawn_on_curved(f, cone.axis))
    reach = (fs.hypot(h1 - corner, h2 - corner) + corner if floored
             else fs.hypot(h1, h2) if not (cut or entry.round_foot) else h1)  # fmt: skip
    rad = reach if floored else h1  # how far it reaches round its axis, as a hole's radius does: a pocket's box's
    lc, ls = cone.lean
    reach_along = h2 * lc
    along = _along(f.place.get(cone.axis, Position("none")), cone, reach_along)
    narrowest = min(cone.radius_at(along - reach_along), cone.radius_at(along + reach_along))
    curve = narrowest / lc
    sag = curve - math.sqrt(max(curve * curve - reach * reach, 0.0))
    carry = max(2 * sag, entry.side_foot_depth(f)) + REACH  # a whole ball's lower half (its 33rd part), a dome's (38th)
    taper = entry.taper_foot(f) if entry.round_foot and not cut else None
    if taper is not None:  # its foot following its taper (its 37th part): just past where it meets the side all round,
        # short of where a steep one's would come out again
        meets = _taper_meets(*taper, curve)
        if meets is None:
            raise DoesNotFitError(f"{f.id}: on a cone's side, its foot following its taper would outgrow it")
        carry = _bored_carry(f, entry, meets + REACH, curve)
    start = f.angle or 0.0
    n = f.pattern.counts["count"] if f.pattern is not None else 1
    angles = [start + k * 360.0 / n for k in range(n)]
    if narrowest <= 0.0 or reach >= narrowest / 2:
        raise DoesNotFitError(f"{f.id} is too wide for the cone, here")
    hollowed = cone.hollow is not None  # its side over its hollow (revision 28, step 4's twenty-fifth part)
    if hollowed and cut and (nxt or everything):
        raise DoesNotFitError(f"{f.id}: into a hollowed cone, a cut blind or into its hollow")
    if strict and hollowed and cut and not cone.into_hollow(along, rad, 2 * GAP):
        raise DoesNotFitError(f"{f.id} on a hollowed cone is not all over its hollow")
    spread = math.degrees(fs.asin(min(h1 / narrowest, 1.0)))
    found: tuple[float, bool] | None = None
    if nxt:
        found = _comes_out_alike(f, [cone.ways(a, along) for a in angles], h1, part)
        if strict and not found[1]:
            raise DoesNotFitError(_TOO_LITTLE_AIR.format(f.id))
    alls = _everything_round(f, [cone.ways(a, along) for a in angles], h1, part, strict) if everything else None
    through_depth = 0.0
    if through:
        # Right through it (revision 28, step 4): out of the cone all across, by its far side or an end, the same all
        # round it; a cone that is the first body only (its ends free: what it stands on, and what that is beside, aren't
        # the generator's to keep clear). How far a line of it is in the cone is concave across it, most on the plane
        # through its point and the axis, there up its slope: found by thirds, to a micron.
        p, normal, around, slant = cone.ways(0.0, along)
        if hollowed:  # into its hollow all across
            through_depth = cone.hollow_through(p, normal, around, slant, rad)
        elif cone.standing:  # on through the end it stands on, all of it, and through the level face it stands on
            through_depth = _on_through_foot(f, cone, p, normal, rad)
        else:
            through_depth = _through_cone(cone, p, normal, slant, rad)
    if strict and through and cone.standing and not hollowed:  # out of what it stands on's far face, all on it, not
        # under what is there
        for a in angles:
            p, normal, _, _ = cone.ways(a, along)
            crossed = _crossings(part, p, normal, rad, through_depth)
            for g, spot in crossed:
                if cone.host is not None and g.key == cone.host.key:
                    continue  # where it stands: within its foot there
                if any(not spot.clear_of(other, GAP) for other in g.taken):
                    raise DoesNotFitError(f"{f.id} right through comes out where something is on {g.key[0]}")
            far = part.flats.get(cone.host.exit) if cone.host is not None and cone.host.exit is not None else None
            there = [spot for g, spot in crossed if g is far]
            if far is None or not there or not far.holds(there[0]):
                raise DoesNotFitError(f"{f.id} right through would come out of what {cone.key[0]} stands on other "
                                      "than across it")  # fmt: skip
    if strict:
        foot = reach_along + carry * abs(ls)
        if along - foot < 2 * GAP or along + foot > cone.length - 2 * GAP:
            raise DoesNotFitError(f"{f.id} runs past the end of {cone.key[0]}'s side")
        margin = math.degrees(GAP / narrowest)
        if cut and not nxt and not everything and not through:
            p, normal, around, slant = cone.ways(0.0, along)
            rim = [p + rad * (c * around + si * slant) for c, si in (_cos_sin(a) for a in range(0, 360, 5))]
            least = cone.wall if hollowed else float(np.min(cone.exit(np.asarray(rim), -normal)))
            if float(f.depth or 0.0) > least - GAP:
                raise DoesNotFitError(f"{f.id} is deeper than the cone under it")
            if floored and float(f.depth or 0.0) <= curve - math.sqrt(max(curve * curve - h1 * h1, 0.0)) + GAP:
                raise DoesNotFitError(f"{f.id}'s floor would come out of the cone under its edges round it")
        # Apart from the rest on the cone where they come closest: at their feet, and holes where they reach deepest.
        deep = (narrowest - (max(alls) if alls is not None else found[0] if found is not None
                             else through_depth if through else float(f.depth or 0.0)) * lc if cut else narrowest)  # fmt: skip
        mine = [(a, spread, along, foot) for a in angles]
        for k, here in enumerate(mine):
            for other in cone.taken + mine[:k]:
                if abs(here[2] - other[2]) >= here[3] + other[3] + GAP:
                    continue  # apart along it
                apart = abs(math.remainder(here[0] - other[0], 360.0))
                if apart < here[1] + other[1] + 2 * margin:
                    raise DoesNotFitError(f"{f.id} meets something else on {cone.key[0]}'s side")
                if cut and other in mine and deep > GAP and 2 * deep * fs.sin(math.radians(apart) / 2) < 2 * rad + GAP:
                    raise DoesNotFitError(f"{f.id}'s copies meet inside {cone.key[0]}")
    host = cone.key[0]
    beside = {host, *(c.host[0] for c in part.copies.get(host, []) if c.host is not None)}
    made = []
    for k, a in enumerate(angles):
        p, normal, around, slant = cone.ways(a, along)
        copy_index = index + k
        rounded = corner if floored else h1 if (cut or entry.round_foot) else 0.0
        if cut:
            depth = (alls[k] if alls is not None else found[0] if found is not None else through_depth if through
                     else float(f.depth or 0.0))  # fmt: skip
            if through and not hollowed:  # where it comes out of what it stands on, or an end, it is taken there
                # (a cone that is the first body: generated part 3202, a post turned on its base over where a hole
                # right through came out, filling its end)
                _taken_where_it_crosses(part, p, normal, rad, depth)
            solid = Prism(_t(p), _t(around), _t(slant), _t(normal), (h1, h2), rounded, -depth, 0.0)
            past = everything or through or (found is not None and found[1])  # out into air past its far end
            step = Step(f.id, copy_index, False, solid, (REACH if past else 0.0, REACH))
        else:
            solid = Prism(_t(p), _t(around), _t(slant), _t(normal), (h1, h2), rounded, -carry, entry.rise(f))
            truth = entry.side_truth(f, solid) if entry.round_foot else solid  # a tube's bore, a cone's taper
            if entry.flat_outline:  # its outline's axes as at the frame axis at or below its angle, moved (34th part)
                way = _cone_way(cone, a, (normal, around, slant))
                up_there = _named(way("+"))
                a1, a2 = _flat_axes(up_there)
                halves = entry.halves_along(f, up_there, (a1, a2))
                solid = Prism(_t(p), _t(way(a1)), _t(way(a2)), _t(normal), halves, 0.0, -carry, entry.rise(f))
                truth = entry.curved_truth(f, solid, way(a1), way(a2))
            step = Step(f.id, copy_index, True, truth, (REACH, 0.0))
        if strict and not everything:  # through everything goes through what is behind it, all across (above)
            # Right through, with the air it is carried into past it, which nothing else is in.
            lo, hi = (bounds(replace(solid, low=0.0)) if not cut
                      else bounds(replace(solid, low=-(depth + REACH))) if through else bounds(solid))  # fmt: skip
            for earlier in (*part.steps, *part.late):
                its_lo, its_hi = bounds(earlier.solid)
                # Its hollow, cut before anything is on it: what is cut into it goes into that air.
                hollowing = hollowed and earlier.item in part.kinds and _draw(part.kinds[earlier.item]).hollows
                if earlier.item not in beside and not hollowing and np.all(lo <= its_hi) and np.all(its_lo <= hi):
                    raise DoesNotFitError(f"{f.id} {'cuts' if cut else 'stands'} into {earlier.item}")
            if not cut:
                _foot_in_cone(f, solid, cone, part)
        part.steps.append(step)
        if not cut:
            lo, hi = bounds(replace(solid, low=0.0))
            part.kept.append((f"{f.id} on {host}'s side", lo - GAP / 2, hi + GAP / 2, f.id))
        below = 90.0 * math.floor(a / 90.0 + 1e-9)
        c, si = _cos_sin(below)
        up = _named(c * cone.upright.u + si * cone.upright.v)
        axes = (next(x for x in "xyz" if x not in (up[1], cone.axis)), cone.axis)
        if not cut:
            _cone_far(f, copy_index, p, (normal, around, slant), cone, below, axes, (h1, h2), part)
            way = _cone_way(cone, a, (normal, around, slant))
            _stood_surface(f, copy_index, p, up, way, part)
        elif floored and entry.curved_floor and not through and f.depth is not None:  # its floor takes things
            _cone_floor(f, copy_index, p, (normal, around, slant), cone, below, axes, (h1, h2), corner, rad, f.depth,
                        part)  # fmt: skip
        made.append(Copy(f.id, copy_index, cone.key, _t(p), _t(normal), None if cut and not floored else axes))
    cone.taken += [(a, spread, along, reach_along + carry * abs(ls)) for a in angles]
    return made


def _cone_way(cone: _Cone, angle: float, ways: tuple[Array, Array, Array]) -> Callable[[str | Array], Array]:
    """The ways the part's axes point as standing out along the radius at the frame axis at or below ``angle`` round a
    cone, moved onto a copy there (its normal, its way round and up its slope: ``ways``), as the solver moves what
    stands there (:func:`_cone_far`); given "+", its way out there before it is moved."""
    normal, around, slant = ways
    below = 90.0 * math.floor(angle / 90.0 + 1e-9)
    c, si = _cos_sin(below)
    upright = cone.upright  # its ways as named, before it is moved where it stands moved (its 45th part)
    radial = c * upright.u + si * upright.v + 0.0
    round_way = -si * upright.u + c * upright.v + 0.0

    def way(axis: str | Array) -> Array:
        if isinstance(axis, str) and axis == "+":
            return radial
        e = _v(unit_of("+" + axis)) if isinstance(axis, str) else axis
        return (float(fv.matmul(e, radial)) * normal + float(fv.matmul(e, round_way)) * around
                + float(fv.matmul(e, upright.n)) * slant + 0.0)  # fmt: skip

    return way


def _cone_far(f: Feature, index: int, p: Array, ways: tuple[Array, Array, Array], cone: _Cone, below: float,
              axes: tuple[str, str], half: tuple[float, float], part: _Part) -> None:  # fmt: skip
    """The far face of a boss or a post on a cone's side (V2-stage4b-0c.md 3.5, revision 28, step 2): named as with it
    standing out along the radius at the frame axis at or below its angle, oriented as it is leaned with the slope and
    turned round the axis (its way out there its normal, its way round there its way round, the cone's axis its way up
    the slope, as the solver moves it); the material under it its own height alone, as the solver holds it. Nothing
    goes right through it."""
    normal, around, slant = ways
    c, si = _cos_sin(below)
    upright = cone.upright  # its ways as named, before it is moved where it stands moved (its 45th part)
    radial = c * upright.u + si * upright.v + 0.0
    round_way = -si * upright.u + c * upright.v + 0.0
    up = _named(radial)
    name = "+end" if _draw(f.kind).round_foot else up
    faces = _flat_axes(up)

    def moved(axis: str) -> Vec:
        e = _v(unit_of("+" + axis))
        return _t(float(fv.matmul(e, radial)) * normal + float(fv.matmul(e, round_way)) * around
                  + float(fv.matmul(e, upright.n)) * slant + 0.0)  # fmt: skip

    sizes = {axes[0]: half[0], axes[1]: half[1]}  # its length round the cone, its width along it
    height = _draw(f.kind).rise(f)
    key = (f.id, index, name)
    shape, inner = "rect", 0.0
    if _draw(f.kind).flat_outline:  # an extrusion's: its outline, along the axes it was drawn along (its 43rd part)
        _profile_far(f, (f.id, index, "+end"), p, normal, (_v(moved(faces[0])), _v(moved(faces[1]))), faces,
                     (moved(faces[0]), moved(faces[1])), _draw(f.kind).far_material(f), part,
                     (cone, p.copy(), normal.copy(), slant.copy(), 0.0, height))  # fmt: skip
        return
    if _draw(f.kind).round_foot:  # a disc, a tube's ring, a cone's top; none where it comes to a point
        end = _draw(f.kind).far_end(f)
        if end is None:
            return
        shape, radius, inner = end
        sizes = {axes[0]: radius, axes[1]: radius}
    part.flats[key] = _Flat(key, p + height * normal, normal.copy(), faces, shape, (sizes[faces[0]], sizes[faces[1]]),
                            _draw(f.kind).far_material(f), None, oriented=(moved(faces[0]), moved(faces[1])),
                            far_of=(cone, p.copy(), normal.copy(), slant.copy(), 0.0, height), inner=inner,
                            flare=_draw(f.kind).far_flare(f))  # fmt: skip


def _ball_floor(f: Feature, index: int, p: Array, ways: tuple[Array, Array, Array], ball: _Ball, latitude: float,
                half: tuple[float, float], corner: float, reach: float, depth: float, part: _Part) -> None:  # fmt: skip
    """The floor of a pocket on a ball's or a dome's surface (pocket.md, "On a ball's surface"; revision 28, step 4's
    twenty-third part): named as at the ball's pole, along the part's axes for its way there (its length round the
    pole, its width along its meridian), oriented as the solver moves it; the material under it the least under the plane
    touching the ball at its point over all its outline, as under the far face of what stands there
    (:func:`_ball_far`), less its depth. A hole right through it on its axis goes on through the ball as one from that
    plane does (its far face ``depth`` back)."""
    out, east, south = ways
    r = ball.radius
    least = r + math.sqrt(max(r * r - reach * reach, 0.0))
    if ball.dome or ball.standing:
        c, sp = _cos_sin(latitude)
        least = min(least, r - reach * c / sp)
    if ball.inner > 0.0:  # hollowed: its wall, to its hollow, on its axis
        least = r - ball.inner
    frame = ball.frame
    meridian, east_name = TURN_AXES[ball.up[1]]
    axes = _flat_axes(ball.up)  # the part's for its way, as every face facing that way is named (as the solver does)
    sizes = {east_name: half[0], meridian: half[1]}  # its length round the pole, its width along its meridian

    def moved(axis: str) -> Vec:
        e = _v(unit_of("+" + axis))
        return _t(float(fv.matmul(e, frame.u)) * south + float(fv.matmul(e, frame.v)) * east
                  + float(fv.matmul(e, frame.n)) * out + 0.0)  # fmt: skip

    key = (f.id, index, "bottom")
    shape = "disc" if corner >= min(half) else "rect"
    part.flats[key] = _Flat(key, p - depth * out, out.copy(), axes, shape, (sizes[axes[0]], sizes[axes[1]]),
                            least - depth, None,
                            corners=(corner, corner, corner, corner), oriented=(moved(axes[0]), moved(axes[1])),
                            far_of=(ball, p.copy(), out.copy(), None, latitude, -depth))  # fmt: skip


def _cone_floor(f: Feature, index: int, p: Array, ways: tuple[Array, Array, Array], cone: _Cone, below: float,
                axes: tuple[str, str], half: tuple[float, float], corner: float, reach: float, depth: float,
                part: _Part) -> None:  # fmt: skip
    """The floor of a pocket on a cone's side (pocket.md, "On a cone's side"; revision 28, step 4's twenty-fourth
    part): named as at the frame axis at or below its angle, along the pocket's own axes there (its length round the
    cone, its width along its axis), oriented as it is leaned with the slope and turned round the axis (as
    :func:`_cone_far`); the material under it the least a cut its reach round along the normal meets (a hollowed one's,
    its wall), less its depth. A hole right through it on its axis goes on through the cone as one from its side does
    (its far face ``depth`` back)."""
    normal, around, slant = ways
    c, si = _cos_sin(below)
    upright = cone.upright  # its ways as named, before it is moved where it stands moved (its 45th part)
    radial = c * upright.u + si * upright.v + 0.0
    round_way = -si * upright.u + c * upright.v + 0.0
    if cone.hollow is not None:
        least = cone.wall
    else:
        rim = [p + reach * (cc * around + ss * slant) for cc, ss in (_cos_sin(a) for a in range(0, 360, 5))]
        least = float(np.min(cone.exit(np.asarray(rim), -normal)))

    def moved(axis: str) -> Vec:
        e = _v(unit_of("+" + axis))
        return _t(float(fv.matmul(e, radial)) * normal + float(fv.matmul(e, round_way)) * around
                  + float(fv.matmul(e, upright.n)) * slant + 0.0)  # fmt: skip

    key = (f.id, index, "bottom")
    shape = "disc" if corner >= min(half) else "rect"
    part.flats[key] = _Flat(key, p - depth * normal, normal.copy(), axes, shape, half, least - depth, None,
                            corners=(corner, corner, corner, corner), oriented=(moved(axes[0]), moved(axes[1])),
                            far_of=(cone, p.copy(), normal.copy(), slant.copy(), 0.0, -depth))  # fmt: skip


def _foot_in_cone(f: Feature, solid: Prism, cone: _Cone, part: _Part) -> None:
    """A standing item's foot lies all in its cone (carried in, it comes out of no end, nor out through the side
    beyond it), and what of it lies within the cone's side lies in the part made so far: it fills no hole drilled into
    the cone there."""
    centre, first, second, n = (_v(x) for x in (solid.centre, solid.first, solid.second, solid.normal))
    h1, h2 = solid.half
    a, b = np.meshgrid(np.linspace(-h1, h1, 15), np.linspace(-h2, h2, 15), indexing="ij")
    if solid.corner >= min(h1, h2):  # a boss: a disc
        keep = a * a + b * b <= solid.corner * solid.corner
        a, b = a[keep], b[keep]
    across = centre + a.reshape(-1, 1) * first + b.reshape(-1, 1) * second
    if not np.all(cone.inside(across + solid.low * n, 1e-3)):
        raise DoesNotFitError(f"{f.id}'s foot would come out of {cone.key[0]}")
    depth = np.linspace(solid.low, 0.0, 8)
    points = (across[:, None, :] + depth[None, :, None] * n).reshape(-1, 3)
    within = points[cone.inside(points, 1e-3)]
    if len(within) and not np.all(Truth({}, (*part.steps, *part.late)).inside(within)):
        raise DoesNotFitError(f"{f.id}'s foot would fill what is cut into {cone.key[0]}")


def _ball_far(f: Feature, index: int, p: Array, ways: tuple[Array, Array, Array], ball: _Ball, latitude: float,
              half: tuple[float, float], reach: float, part: _Part) -> None:  # fmt: skip
    """The far face of a boss or a post on a ball's or a dome's surface (V2-stage4b-0c.md 3.5, revision 28, step 1):
    named as with it standing at the ball's pole, oriented as it is moved down to its latitude and round its pole (its
    pole's first axis south there, its second east, as the solver moves it); the material under it the least along its
    axis, its own height and the ball's, which runs through the ball's centre: through a free ball to its far side
    ``sqrt(r^2 - reach^2)`` past the centre, through a dome or a ball standing in what it stands on to the plane through
    the centre square to its pole, ``reach cot(latitude)`` short of it on its side nearer the rim, where that is
    first. Nothing goes right through it (the solver holds the material under it as the least over all of it)."""
    out, east, south = ways
    r = ball.radius
    least = r + math.sqrt(max(r * r - reach * reach, 0.0))
    if ball.dome or ball.standing:
        c, sp = _cos_sin(latitude)
        least = min(least, r - reach * c / sp)
    if ball.inner > 0.0:  # hollowed: its wall, to its hollow, on its axis (revision 28, step 4)
        least = r - ball.inner
    frame = ball.frame
    up = ball.up
    name = "+end" if _draw(f.kind).round_foot else up
    axes = _flat_axes(up)

    def moved(axis: str) -> Vec:
        e = _v(unit_of("+" + axis))
        return _t(float(fv.matmul(e, frame.u)) * south + float(fv.matmul(e, frame.v)) * east
                  + float(fv.matmul(e, frame.n)) * out + 0.0)  # fmt: skip

    meridian, east_name = TURN_AXES[up[1]]
    sizes = {east_name: half[0], meridian: half[1]}  # its length round the pole, its width along its meridian
    shape, inner = "rect", 0.0
    key = (f.id, index, name)
    height = _draw(f.kind).rise(f)
    own = _draw(f.kind).far_material(f) + (least if _draw(f.kind).far_through(f) else 0.0)
    if _draw(f.kind).flat_outline:  # an extrusion's: its outline, along the axes it was drawn along (its 43rd part)
        _profile_far(f, (f.id, index, "+end"), p, out, (_v(moved(axes[0])), _v(moved(axes[1]))), axes,
                     (moved(axes[0]), moved(axes[1])), own, part, (ball, p.copy(), out.copy(), None, latitude, height))  # fmt: skip
        return
    if _draw(f.kind).round_foot:  # a disc, a tube's ring, a cone's top; none where it comes to a point
        end = _draw(f.kind).far_end(f)
        if end is None:
            return
        shape, radius, inner = end
        sizes = {east_name: radius, meridian: radius}
    part.flats[key] = _Flat(key, p + height * out, out.copy(), axes, shape, (sizes[axes[0]], sizes[axes[1]]),
                            own, None, oriented=(moved(axes[0]), moved(axes[1])),
                            far_of=(ball, p.copy(), out.copy(), None, latitude, height), inner=inner,
                            flare=_draw(f.kind).far_flare(f))  # fmt: skip


def _profile_far(f: Feature, key: tuple[str, int, str], p: Array, n: Array, ways: tuple[Array, Array],
                 axes: tuple[str, str], oriented: tuple[Vec, Vec] | None, material: float, part: _Part,
                 far_of: tuple[_Ball | _Cone, Array, Array, Array | None, float, float] | None = None) -> None:
    """An extrusion's far end standing round a side, on a ball's surface or on a cone's side (V2-stage4b-0c.md 3.5,
    revision 28, step 4's forty-third part: it took nothing the generator drew there): its outline as it was drawn,
    along ``ways`` from its point ``p`` (as on a flat face facing its way out there, then moved), its length on along
    ``n``; named ``axes``, oriented so where its axes aren't the part's (``oriented``, else ``ways`` where they run
    otherwise); the least material under it ``material``."""
    assert f.outline is not None
    shape = outline_of(f.outline[0], dict(f.outline[1]))
    top = p + _draw(f.kind).rise(f) * n
    first, second = ways
    frame = _FaceFrame(top, *(oriented or (unit_of("+" + axes[0]), unit_of("+" + axes[1]))), _t(n))
    if np.max(np.abs(frame.u - first)) > 1e-12 or np.max(np.abs(frame.v - second)) > 1e-12:
        oriented = (_t(first), _t(second))
        frame = _FaceFrame(top, oriented[0], oriented[1], _t(n))
    at = frame.plane(top)
    moved = _moved(shape, at[0], at[1])
    (l1, l2), (h1, h2) = moved.box()
    part.flats[key] = _Flat(key, frame.point(((l1 + h1) / 2, (l2 + h2) / 2)), _v(n), axes, "profile",
                            ((h1 - l1) / 2, (h2 - l2) / 2), material, None, oriented=oriented, outline=moved,
                            widest=_widest(moved), far_of=far_of)  # fmt: skip


def _stood_surface(f: Feature, index: int, p: Array, up: str, moved: Callable[[Array], Array], part: _Part,
                   square: bool = False) -> None:  # fmt: skip
    """What stands round a side, on a ball or on a cone with a ball's surface (a ball, a dome: revision 28, step 4's
    forty-fourth part) keeps it, centred on its point ``p``: named as with it standing upright along ``up``, before it
    is moved (``moved``: an upright direction as it stands), as the solver places on it; a cone its side so (its
    forty-fifth part), aligned with the part's axes where it stands along a frame axis unturned (``square``)."""
    u, v = TURN_AXES[up[1]]
    upright = _FaceFrame.of_names(p, "+" + u, up[0] + v, up)
    oriented = (_t(moved(upright.u)), _t(moved(upright.v)), _t(moved(upright.n)))
    _draw(f.kind).stood_surface(f, (f.id, index, "surface"), p, up, oriented, part)
    _draw(f.kind).stood_side(f, (f.id, index, "side"), p, up, moved, square, part)


def _foot_in_ball(f: Feature, solid: Prism, ball: _Ball, part: _Part) -> None:
    """What of a standing item's foot lies within its ball's surface lies in the part made so far (as a rod's:
    :func:`_foot_in_material`): its foot fills no hole drilled into the ball there."""
    centre, first, second, n = (_v(x) for x in (solid.centre, solid.first, solid.second, solid.normal))
    h1, h2 = solid.half
    a, b = np.meshgrid(np.linspace(-h1, h1, 15), np.linspace(-h2, h2, 15), indexing="ij")
    if solid.corner >= min(h1, h2):  # a boss: a disc
        keep = a * a + b * b <= solid.corner * solid.corner
        a, b = a[keep], b[keep]
    across = centre + a.reshape(-1, 1) * first + b.reshape(-1, 1) * second
    depth = np.linspace(solid.low, 0.0, 8)
    points = (across[:, None, :] + depth[None, :, None] * n).reshape(-1, 3)
    d = points - ball.centre
    within = points[fv.dot(d, d) < fv.sq(ball.radius - 1e-3)]
    if len(within) and not np.all(Truth({}, (*part.steps, *part.late)).inside(within)):
        raise DoesNotFitError(f"{f.id}'s foot would fill what is cut into {ball.key[0]}")


def _foot_in_material(
    f: Feature, solid: Prism, side: _Round, w: Array, part: _Part
) -> None:
    """What of a standing item's foot lies within its rod's surface lies in the part made so far (generated part 2115: a post's foot, carried into a tube's wall under the side's curve, over a hole drilled along the wall from its end, would have filled the hole's air).

    Asked at points through the foot, a hair within the surface.
    """
    centre, first, second, n = (
        _v(x) for x in (solid.centre, solid.first, solid.second, solid.normal)
    )
    h1, h2 = solid.half
    a, b = np.meshgrid(
        np.linspace(-h1, h1, 15), np.linspace(-h2, h2, 15), indexing="ij"
    )
    if solid.corner >= min(h1, h2):  # a boss: a disc
        keep = a * a + b * b <= solid.corner * solid.corner
        a, b = a[keep], b[keep]
    across = centre + a.reshape(-1, 1) * first + b.reshape(-1, 1) * second
    depth = np.linspace(solid.low, 0.0, 8)
    points = (across[:, None, :] + depth[None, :, None] * n).reshape(-1, 3)
    d = points - side.start
    off = d - np.outer(fv.matmul(d, w), w)
    within = points[fv.dot(off, off) < fv.sq(side.radius - 1e-3)]
    if len(within) and not np.all(Truth({}, (*part.steps, *part.late)).inside(within)):
        raise DoesNotFitError(
            f"{f.id}'s foot would fill what is cut into {side.key[0]}"
        )


def _ball(f: Feature) -> Outline2:
    """A sphere's half outline about its axis, from its point (sphere.md): a whole ball's, its centre at the point; a dome's, its flat face there.

    A dome standing on a face runs on a hair into it (``REACH``) as the
    ball it is part of, so its rim is no circle in the face's plane; a whole
    ball's arc is drawn in two, split a little below its equator, so a
    polygon of either arc has no corner on the face it stands on.
    """
    r = f.sizes["diameter"] / 2
    if f.choices["portion"] == "whole":
        split = (r * fs.cos(0.3), -r * fs.sin(0.3))
        return Outline2(
            (0.0, -r),
            (
                (split, (0.0, 0.0), False),
                ((0.0, r), (0.0, 0.0), False),
                ((0.0, -r), None, False),
            ),
        )
    if f.on is None:
        return Outline2(
            (0.0, 0.0),
            (
                ((r, 0.0), None, False),
                ((0.0, r), (0.0, 0.0), False),
                ((0.0, 0.0), None, False),
            ),
        )
    foot = (math.sqrt(r * r - REACH * REACH), -REACH)
    return Outline2(
        (0.0, -REACH),
        (
            (foot, None, False),
            ((0.0, r), (0.0, 0.0), False),
            ((0.0, -REACH), None, False),
        ),
    )


def _standing_cone(
    f: Feature,
    index: int,
    base: Array,
    n: Array,
    face: _Flat,
    part: _Part,
    under: float,
) -> None:
    """A cone standing on a face (cone.md): its -end centred on its point, its radius changing straight from its base's to its top's as it rises its length; its top a disc (none where it comes to a point), over its length and the face's ``under`` material. Its foot runs on into the face."""
    s = f.sizes
    rb, rt, length = s["base_diameter"] / 2, s["top_diameter"] / 2, s["length"]
    part.steps.append(
        Step(
            f.id, index, True, Frustum(_t(base), _t(n), (rb, rt), length), (REACH, 0.0)
        )
    )
    if rt > 0:
        far = (f.id, index, "+end")
        part.flats[far] = _Flat(far, base + length * n, n.copy(), _flat_axes(_named(n)), "disc", (rt, rt),
                                length + under, _exit_over(face, under),
                                flare=(rb, length) if rt > rb else (0.0, 0.0))  # fmt: skip
    way = _named(n)
    if not face.turned and abs(float(n["xyz".index(way[1])])) == 1.0:  # its side takes things (item 3b's third step)
        key = (f.id, index, "side")
        forward = way[0] == "+"
        part.cones[key] = _Cone(key, way[1], base.copy() if forward else base + length * n, length,
                                rb if forward else rt, rt if forward else rb, standing=True, host=face,
                                joined="start" if forward else "end")  # fmt: skip


def _standing_profile(
    f: Feature,
    index: int,
    base: Array,
    n: Array,
    face: _Flat,
    part: _Part,
    under: float,
) -> None:
    """An extrusion or a revolution standing on a face (extrusion.md, revolution.md), its foot run on a hair into it.

    An extrusion: its outline along the face's axes from its point, pushed
    out of the face its length; its +end that outline, over its length and
    the face's ``under`` material. A revolution: its half outline turned
    about the line out of the face through its point; its +end, where it has
    one, a disc or a ring over the least material under it in the
    revolution, and the face's too where every line down through it runs
    right through to the face.
    """
    _draw(f.kind).standing_profile(f, index, base, n, face, part, under)


def _moved(outline: Outline2, du: float, dv: float) -> Outline2:
    """An outline moved ``du`` along its first coordinate and ``dv`` along its second."""

    def at(q: tuple[float, float]) -> tuple[float, float]:
        return (q[0] + du, q[1] + dv)

    return Outline2(
        at(outline.start),
        tuple(
            (at(to), None if centre is None else at(centre), clockwise)
            for to, centre, clockwise in outline.sides
        ),
    )


def _sunk(outline: Outline2, by: float) -> Outline2:
    """A half outline that meets the face it stands on (its height 0) run ``by`` on into it: each of its points at height 0 moved that far down (the straight sides there; no arc ends there)."""

    def at(q: tuple[float, float]) -> tuple[float, float]:
        return (q[0], -by) if abs(q[1]) < 1e-12 else q

    sides = []
    before = outline.start
    for to, centre, clockwise in outline.sides:
        if centre is not None and (abs(before[1]) < 1e-12 or abs(to[1]) < 1e-12):
            raise DoesNotFitError(
                "an arc of a standing revolution's outline ends on the face it stands on"
            )
        sides.append((at(to), centre, clockwise))
        before = to
    return Outline2(at(outline.start), tuple(sides))


def _standing_tube(
    f: Feature, index: int, base: Array, n: Array, face: _Flat, part: _Part
) -> None:
    """A tube standing on a face (tube.md): every point between its bore's radius and its outside's from its axis, from the face out to its length; its bore open down to the face. Its foot runs on into the face; its far end is a ring, its side round with a wall a cut through goes through."""
    s = f.sizes
    r, inner, length = s["outer_diameter"] / 2, s["inner_diameter"] / 2, s["length"]
    corners = ((r, -REACH), (r, length), (inner, length), (inner, -REACH))
    ring = Outline2((inner, -REACH), tuple((c, None, False) for c in corners))
    part.steps.append(Step(f.id, index, True, Turned(_t(base), _t(n), ring)))
    up = _named(n)
    far = (f.id, index, "+end")
    part.flats[far] = _Flat(far, base + length * n, n.copy(), _flat_axes(up), "ring", (r, r), length, None,
                            inner=inner)  # fmt: skip
    # The side runs along its frame axis from its end with the lesser coordinate (it may grow either way along it).
    start = base.copy() if up[0] == "+" else base + length * n
    part.rounds[(f.id, index, "side")] = _Round(
        (f.id, index, "side"), up[1], start, length, r, bore=inner
    )
    part.bores[(f.id, index, "bore")] = part.rounds[(f.id, index, "side")]


def _round_tab(
    f: Feature,
    index: int,
    base: Array,
    n: Array,
    face: _Flat,
    part: _Part,
    turned: tuple[Array, Array] | None = None,
) -> None:
    """A round-ended tab (tab.md): seen along its thickness a rectangle ``length`` out from the face, its far corners rounded to half its width; its broad faces with that outline, its narrow sides as far as its rounding starts, no far face.

    Its solid runs on into the face it stands on (``REACH``), so its foot is
    no plane of the face's.
    """
    s = f.sizes
    thin = f.choices["thickness_along"]
    other = face.axes[1] if thin == face.axes[0] else face.axes[0]
    t, w, length = s["thickness"], s["width"], s["length"]
    r = w / 2
    if length < r:
        raise DoesNotFitError(
            f"{f.id}: a round-ended tab sticks out at least half its width"
        )
    up = _named(n)
    e_thin, e_other = _v(unit_of("+" + thin)), _v(unit_of("+" + other))
    if turned is not None:  # turned in its face's plane: its own axes, the face's turned (1b's first move)
        e1, e2 = turned
        e_thin, e_other = (e1, e2) if thin == face.axes[0] else (e2, e1)
    centre = base + (length - REACH) / 2 * n
    part.steps.append(Step(f.id, index, True, Prism(_t(centre), _t(n), _t(e_other), _t(e_thin), ((length + REACH) / 2, r),
                                                    r, -t / 2, t / 2, (True, False, False, True))))  # fmt: skip
    if turned is not None:
        return  # its faces take nothing yet (a later move): none is kept
    size = {thin: t, other: w, up[1]: length}
    for sign in (1.0, -1.0):
        name = ("+" if sign > 0 else "-") + thin
        axes = _flat_axes(name)
        k = axes.index(up[1])
        way = 1 if up[0] == "+" else -1
        corners = tuple(r if q[k] == way else 0.0 for q in QUADRANTS)
        part.flats[(f.id, index, name)] = _Flat(
            (f.id, index, name), base + length / 2 * n + sign * t / 2 * e_thin, sign * e_thin, axes, "rect",
            (size[axes[0]] / 2, size[axes[1]] / 2), t, (f.id, index, ("-" if sign > 0 else "+") + thin),
            corners=(corners[0], corners[1], corners[2], corners[3]))  # fmt: skip
    straight = length - r
    if not face.turned:  # its round end takes things, as a round side over its half (item 3b's fourth step)
        key = (f.id, index, up)
        u, v = TURN_AXES[thin]
        middle = {("+", u): 0.0, ("+", v): 90.0, ("-", u): 180.0, ("-", v): 270.0}[(up[0], up[1])]
        part.ends[key] = _Round(key, thin, base + straight * n - t / 2 * e_thin, t, r, half=middle, behind=straight,
                                host=face)  # fmt: skip
    if straight <= 0:
        return  # all half-disc: no narrow side
    for sign in (1.0, -1.0):
        name = ("+" if sign > 0 else "-") + other
        axes = _flat_axes(name)
        half = tuple(straight / 2 if a == up[1] else t / 2 for a in axes)
        part.flats[(f.id, index, name)] = _Flat(
            (f.id, index, name), base + straight / 2 * n + sign * r * e_other, sign * e_other, axes, "rect",
            (half[0], half[1]), w, (f.id, index, ("-" if sign > 0 else "+") + other))  # fmt: skip


def _holes_apart(
    one: tuple[float, float, float, float | None],
    other: tuple[float, float, float, float | None],
    radius: float,
) -> bool:
    """Whether two holes round a rod (along, angle, radius, depth or through) stay apart: their mouths (a hole through has two) and, blind, their insides; holes through may meet only at the axis (place.md)."""
    (s1, a1, r1, d1), (s2, a2, r2, d2) = one, other
    reach = r1 + r2 + GAP
    if abs(s1 - s2) >= reach:
        return True

    def chord(x: float, y: float) -> float:
        return 2 * radius * abs(fs.sin(math.radians((x - y) / 2)))

    mouths1 = [a1] if d1 is not None else [a1, a1 + 180.0]
    mouths2 = [a2] if d2 is not None else [a2, a2 + 180.0]
    if any(chord(x, y) < reach for x in mouths1 for y in mouths2):
        return False
    turn = math.radians(abs(a1 - a2) % 360.0)
    if d1 is not None and d2 is not None:
        inner = max(radius - d1, radius - d2)
        return (
            2 * inner * abs(fs.sin(turn / 2)) >= reach or abs(fs.cos(turn / 2)) < 1e-9
        )
    if (
        d1 is not None or d2 is not None
    ):  # a blind one beside one through: its end from the other's line
        depth = d1 if d1 is not None else d2
        assert depth is not None
        return (radius - depth) * abs(fs.sin(turn)) >= reach
    return True


# ----------------------------------------------------------------------
# The brief, and the draft citing it (docs/V2-stage4.md, 12.1)
# ----------------------------------------------------------------------
#: What the brief calls the items after their kind ("Hole Alpha"; the first body is "the body"), in plan
#: order: words that are no number, unit, axis or option of any field.
NAMES = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Theta", "Iota", "Kappa", "Lambda", "Omicron",
         "Sigma", "Upsilon", "Omega", "Vega", "Rigel", "Altair", "Deneb", "Spica", "Castor", "Pollux", "Sirius",
         "Antares", "Mira")  # fmt: skip
#: What a size says it measures, by its field's name.
_MEASURES = {"length": "long", "width": "wide", "height": "tall", "diameter": "across", "thickness": "thick",
             "across_flats": "across its flats",
             "base_diameter": "across at its base", "top_diameter": "across at its top",
             "outer_diameter": "across outside", "inner_diameter": "across inside"}  # fmt: skip
#: An outline in words: its sizes are the drawing's, which the brief points to (a draft's outline cites no
#: number).
_OUTLINE_WORDS = {"L": "an L-shaped outline", "T": "a T-shaped outline", "stadium": "a stadium-shaped outline",
                  "corner": "a plate outline with a corner rounded and a corner cut back",
                  "flange": "a flange's outline", "knob": "a knob's outline", "pulley": "a pulley's outline",
                  "spire": "a spire's outline", "socket": "a socket's outline"}  # fmt: skip
#: Each edge set in words (edges.md).
def edges_said(which: str, of: str, meets: str) -> str:
    """How the brief names the edges a rounding rounds: an edge set's own words, or each edge by the two faces it lies
    between (schema 1.17)."""
    if which in _EDGE_WORDS:
        return _EDGE_WORDS[which].format(of=of, meets=meets)
    listed = [f"{a} and {b}" for a, b in _listed(which)]
    edges = "the edge" if len(listed) == 1 else "the edges"
    return f"{edges} of {of} between its faces " + ", ".join(listed[:-1]) + (", and " if len(listed) > 1 else "") + listed[-1]


def rule_said(rule: Mapping[str, Any], names: Mapping[str, str]) -> str:
    """How the brief names the edges a rule comes to (schema 1.18)."""
    said = f"every {rule['every']} edge"
    if "between" in rule:
        return f"{said} between {names[rule['between'][0]]} and {names[rule['between'][1]]}"
    of = f" of {names[rule['of'][0]]}" if "of" in rule else " of the part"
    if "round" in rule:
        return f"{said}{of} on the {rule['round']['face']} face of {names[rule['round']['item']]}"
    return said + of + (f" along {rule['along']}" if "along" in rule else "")


def edges_drafted(which: str) -> str | list[str]:
    """An edge set as a draft gives it: its name, or a list of the edges."""
    return [a + b for a, b in _listed(which)] or which


_EDGE_WORDS = {"all": "all the edges of {of}", "top": "the top edges of {of}", "bottom": "the bottom edges of {of}",
               "vertical": "the vertical edges of {of}", "both": "the edges at each end of {of}",
               "joint": "the joint where {of} meets {meets}"}  # fmt: skip
#: Marks that would end a quotation, or a sentence, inside letters the brief quotes.
_UNQUOTABLE = frozenset("\"'\u201c\u201d\u2018\u2019\u00ab\u00bb`.!?;")
#: Where a line of letters no quotation can hold comes from.
_DRAWN = {"assumed": "the letters as drawn with the brief"}


def _names(plan: Plan) -> dict[str, str]:
    """What the brief calls each item: the first body "the body", any other its kind and a name of its own."""
    names: dict[str, str] = {}
    for f in plan:
        if f.id == "body":
            names[f.id] = "the body"
            continue
        k = sum(1 for g in names if g != "body")
        own = NAMES[k % len(NAMES)]
        if k >= len(NAMES):
            own = f"{NAMES[k // len(NAMES) - 1]} {own}"
        names[f.id] = f"{f.kind.capitalize()} {own}"
    return names


def _mm(w: Writer, v: float, *, before: str = "", after: str = "", unit: str = "mm") -> dict[str, Any]:  # fmt: skip
    """A value, said as ``before``, its number and its unit, then ``after``: those words cited."""
    word = "degrees" if unit == "deg" else unit
    said = w.cite(f"{before}{number(v)} {word}{after}")
    return {"value": v, "unit": unit, "from": {"words": said}}


def _counted(w: Writer, n: int, after: str = "") -> dict[str, Any]:
    return {"count": n, "from": {"words": w.cite(f"{n}{after}")}}


def _chosen(w: Writer, option: str, words: str) -> dict[str, Any]:
    return {"choose": option, "from": {"words": w.cite(words)}}


def _quotable(text: str) -> bool:
    """Whether letters can be quoted in the brief: no mark in them ends the quotation or the sentence, and some are letters or figures, which make words."""
    return not _UNQUOTABLE & set(text) and any(ch.isalnum() for ch in text)


def _draft(f: Feature, w: Writer, names: Mapping[str, str]) -> dict[str, Any]:
    """The item as the draft writes it, and its sentence of the brief: every value cites the words that say it, the rest of the sentence is the item's own."""
    return _brief(f.kind).draft(f, w, names)


def _order_said(f: Feature, w: Writer, names: Mapping[str, str], found: dict[str, Any]) -> None:
    """What it is said to be made after (schema 1.19), the end of its sentence."""
    if f.after:
        w.say(f", made after {' and '.join(names[name] for name in f.after)}")
        found["after"] = list(f.after)


def _rounding_said(f: Feature, w: Writer, names: Mapping[str, str], found: dict[str, Any]) -> None:  # fmt: skip
    _brief(f.kind).rounding_said(f, w, names, found)


def _words_value(words: str, said: object) -> dict[str, object]:
    """A text value as the draft writes it: its words, and where the brief says them (or that they were drawn)."""
    return {"text": words, "from": said}


def _item_said(f: Feature, w: Writer, names: Mapping[str, str], found: dict[str, Any]) -> None:  # fmt: skip
    """A body, an item standing on a face or a cut into one: what it is and its sizes, then its choices, where it stands, where it is on its face and its copies."""
    s, kind = f.sizes, f.kind
    own = _brief(kind)
    profile = None
    if f.outline is not None:
        profile = {"words": Mark()}
        found["profile"] = _outline_draft(f, profile)
    w.say(own.article)
    for choice, words in own.option_words.items():
        option = f.choices[choice]
        found[choice] = _chosen(w, option, words[option])
        w.say(" ")
    if own.names_itself:
        w.say(kind + " ")
    own.words_said(f, w, found)
    said = own.sizes_said(f)
    said = [entry for entry in said if entry[0] != "corner_radius"]
    if own.cut_out and f.depth is not None and f.end is None:  # from its mouth, off its face where it starts there
        said.append(("depth", f.depth if f.start is None else _q(f.depth + f.start), "", " deep"))
    for k, (size, v, before, after) in enumerate(said):
        w.say("" if not k else " and " if k == len(said) - 1 else ", ")
        found[size] = _mm(w, v, before=before, after=after)
    if own.cut_out and f.end is not None:  # through everything, or up to a face (schema 1.7, item 2b's first step)
        w.say(", ")
        if f.end.as_of:  # of the part as it stood (schema 1.19): how deep, the preview finds
            how, said_so = ("through_next", "the next face it comes out of") if f.end.next else ("through_all", "all there was")
            found["depth"] = {how: True, "as_of": f.end.as_of, "from": {"words": w.cite(
                f"right through {said_so} once {names[f.end.as_of]} alone was made")}}  # fmt: skip
        elif f.end.next:  # through the next face (schema 1.8, its second step): how deep, the preview finds
            found["depth"] = {"through_next": True, "from": {"words": w.cite("right through the next face it comes out of")}}
        elif f.end.face is None:
            found["depth"] = {"through_all": True, "from": {"words": w.cite("right through everything behind it")}}
        else:
            item, face_name = f.end.face
            ended: dict[str, Any] = {"up_to": {"item": item, "face": face_name},
                                     "from": {"words": w.cite(f"down to the plane of the {face_name} face of {names[item]}")}}  # fmt: skip
            if f.end.offset:
                w.say(", ")
                ended["offset"] = _mm(w, f.end.offset, after=" short of it")
            found["depth"] = ended
    elif own.cut_out and f.depth is None:
        w.say(", ")
        found["depth"] = {"through": True, "from": {"words": w.cite("right through")}}
    if "corner_radius" in s:
        w.say(", ")
        found["corner_radius"] = _mm(w, s["corner_radius"], before="its corners rounded to ")  # fmt: skip
    if profile is not None:
        w.say(" of " if s or own.cut_out else "")  # a pocket's outline after its depth
        assert f.outline is not None
        w.cite(
            _OUTLINE_WORDS[f.outline[0]] + " drawn with this brief", profile["words"]
        )
    if f.recess is not None:
        what, d, third = f.recess
        w.say(f", with a {what} ")
        recess = {"diameter": _mm(w, d, after=" across")}
        if what == "counterbore":
            w.say(" and ")
            recess["depth"] = _mm(w, third, after=" deep")
        else:
            w.say(" at ")
            recess["angle"] = _mm(w, third, unit="deg")
        found[what] = recess
    for choice, option in f.choices.items():
        if choice in own.option_words:
            continue
        w.say(", ")
        if choice in ("along", "thickness_along"):
            option = _spelled(f, option)
        phrase = {"along": f"along {option}", "thickness_along": f"its thickness along {option}",
                  "ends": f"with {option} ends", "end": f"with a {option} end"}[choice]  # fmt: skip
        found[choice] = _chosen(w, option, phrase)
    if f.on is not None:
        host, face = f.on
        found["on"] = {"item": host, "face": face}
        w.say(f", on the {face}{'' if face in ('side', 'surface', 'bore') else ' face'} of {names[host]}")
        if f.start is not None:  # schema 1.16: where it starts, off that face
            w.say(", ")
            found["start"] = {"offset": _mm(w, f.start, before="starting at an offset of ", after=" from that face")}
        if f.second == "symmetric":  # schema 1.14: its length half each way from the face
            w.say(", ")
            found["second"] = {"symmetric": True, "from": {"words": w.cite("its length half each way from that face")}}
        elif f.second == "everything":  # a cut's, schema 1.15: out through everything in front of its face
            w.say(", ")
            found["second"] = {"through_all": True,
                               "from": {"words": w.cite("and on out through everything in front of that face")}}
        elif isinstance(f.second, float):
            w.say(", ")
            found["second"] = _mm(w, f.second, before="going on ",
                                  after=" out of that face" if own.cut_out else " behind that face")
        if f.tilt is not None:
            tilt, towards = f.tilt
            w.say(", ")
            found["tilt"] = _mm(w, tilt, before="leaning ", unit="deg")
            w.say(" ")
            towards = towards[0] + _spelled(f, towards[1])
            found["tilt_towards"] = _chosen(w, towards, f"towards {towards}")
    elif own.axial:
        # The generator's first body stands upright.
        w.say(", ")
        found["axis"] = _chosen(w, "z", "its axis along z")
    if f.on is None and f.at is not None:  # a body at its own place (schema 1.13): made so, turned, moved there
        w.say(", crossing the body, its own origin (where it would sit as the first body) at ")
        point: dict[str, Any] = {}
        for k, axis in enumerate("xyz"):
            w.say("" if not k else " and " if k == 2 else ", ")
            point[axis] = _mm(w, f.at[k], before=f"{axis} ")
        found["at"] = point
        if f.turns:
            w.say(", turned ")
            its_turns: list[dict[str, Any]] = []
            for k, (about, degrees) in enumerate(f.turns):
                w.say("" if not k else ", then ")
                angle = _mm(w, degrees, unit="deg")
                w.say(" ")
                its_turns.append({"about": _chosen(w, about, f"about {about}"), "angle": angle})
            w.say(" about that point")
            found["orientation"] = {"turns": its_turns}
        w.say(", fused to it")
    elif f.on is None and f.turns:  # the whole part turned (schema 1.12): drafted upright, then turned so
        w.say(", the whole part then turned ")
        turned: list[dict[str, Any]] = []
        for k, (about, degrees) in enumerate(f.turns):
            w.say("" if not k else ", then ")
            angle = _mm(w, degrees, unit="deg")
            w.say(" ")
            turned.append({"about": _chosen(w, about, f"about {about}"), "angle": angle})
        found["orientation"] = {"turns": turned}
    place = _place_said(f, w)
    if place:
        found["place"] = place


def _pattern_brief(mode: str) -> PatternBrief:
    """The pattern mode's entry in the ``brief`` role's modes, asked when writing (as :func:`_brief`)."""
    from .items.brief.pattern import PATTERN_BRIEF

    return PATTERN_BRIEF[mode]


def _place_said(f: Feature, w: Writer) -> dict[str, Any]:
    """Where on its face an item is, along each axis the plan says and round a side, and its copies."""
    place: dict[str, Any] = {}
    for named, pos in f.place.items():
        if pos.mode == "none":
            continue  # left unsaid: the solver assumes it centred, as a person's would be
        axis = _spelled(f, named)
        if pos.side:
            pos = replace(pos, side=pos.side[0] + _spelled(f, pos.side[1:]))
        w.say(", ")
        if pos.mode == "centred":
            place[axis] = {"centred": {"words": w.cite(f"centred along {axis}")}}
        elif pos.mode == "offset":
            place[axis] = {"offset": _mm(w, pos.distance, before="offset ", after=f" along {axis}")}  # fmt: skip
        else:
            distance = _mm(w, pos.distance, before=f"its {pos.to} ", after=f" from the {pos.side} edge")  # fmt: skip
            place[axis] = {"side": pos.side, "distance": distance, "to": pos.to}
    if f.latitude is not None:  # on a ball's surface (item 3b's second step)
        w.say(", ")
        place["latitude"] = _mm(w, f.latitude, before="at latitude ", unit="deg")
        if f.angle is not None:
            w.say(", ")
            place["angle"] = _mm(w, f.angle, after=" round its pole", unit="deg")
    elif f.angle is not None:
        w.say(", ")
        place["angle"] = _mm(w, f.angle, before="at ", after=" round the side", unit="deg")  # fmt: skip
    if f.turn is not None:
        w.say(", ")
        place["turn"] = _mm(w, f.turn, before="turned ", after=" in its face", unit="deg")
    p = f.pattern
    if p is None:
        return place
    body: dict[str, Any] = {}
    w.say(", ")
    if f.own_axes is not None:  # its values along the face's axes, and its axis, by the face's own names
        names = {f.own_axes[0]: "u", f.own_axes[1]: "v"}

        def spelled(name: str) -> str:
            before, _, last = name.rpartition("_")
            return name if last not in names else (before + "_" if before else "") + names[last]

        p = replace(p, values={spelled(k): v for k, v in p.values.items()},
                    counts={spelled(k): c for k, c in p.counts.items()}, axis=names.get(p.axis, p.axis))  # fmt: skip
    _pattern_brief(p.kind).said(p, w, body)
    place["pattern"] = {p.kind: body}
    return place


def _spelled(f: Feature, axis: str) -> str:
    """An axis of an item's face as its draft names it: by the face's own, ``u`` and ``v``, where it names them so."""
    if f.own_axes is None or axis not in f.own_axes:
        return axis
    return "u" if axis == f.own_axes[0] else "v"


def _sizes_hold(f: Feature) -> None:
    """The definitions' own limits on an item's sizes (each kind's page): a :class:`DoesNotFitError` where one is broken."""
    s = f.sizes
    entry = _draw(f.kind)
    sizes = {name: v for name, v in s.items() if name not in entry.may_be_zero}
    if any(not v > 0 for v in sizes.values()) or (
        f.depth is not None and not f.depth > 0
    ):
        raise DoesNotFitError(f"{f.id}: every size is more than 0")
    entry.limits(f)
    if f.outline is not None:
        outline_of(f.outline[0], dict(f.outline[1]))
    if f.recess is not None:
        what, d, third = f.recess
        if not (d > s["diameter"] and third > 0):
            raise DoesNotFitError(f"{f.id}: a {what} is wider than its hole")
        # GAP past it, as the generator makes them (a value on the 0.001 grid may round below).
        if f.depth is not None and f.depth < _recess_depth(f) + GAP - 0.001:
            raise DoesNotFitError(f"{f.id}: a blind hole goes on past its {what}")


def _recess_depth(f: Feature) -> float:
    """How deep a hole's counterbore or countersink goes (none: 0)."""
    if f.recess is None:
        return 0.0
    what, d, third = f.recess
    if what == "counterbore":
        return third
    return (d - f.sizes["diameter"]) / 2 / fs.tan(math.radians(third / 2))


#: Parts made so far, each after one of its plan's items, the latest last (:func:`_build`), and how many are kept.
_MADE: OrderedDict[tuple[bool, tuple[int, ...]], tuple[Plan, _Part]] = OrderedDict()
_MADE_KEPT = 96


def _seen(plan: Plan) -> list[Plan]:
    """What the making of each of a plan's items may look at: the items before it and itself, and of those after it only
    the ones that change what one of those changes (a shell hollows a body its roundings go before, and each is made
    knowing of the other). So what is made up to an item is the same in every plan that is the same so far."""
    changes = [_draw(f.kind).rounds_edges or _draw(f.kind).hollows for f in plan]
    found = []
    of: set[str | None] = set()
    for k, f in enumerate(plan):
        if changes[k]:
            of.add(f.of)
        found.append((*plan[: k + 1], *(g for g, also in zip(plan[k + 1 :], changes[k + 1 :], strict=True) if also and g.of in of)))
    return found


def _copied(part: _Part) -> _Part:
    """A part made so far, to go on from: its lists and its faces its own (they change as what is on them is made), one
    face still one wherever the part names it, and everything else, which nothing changes, shared."""
    memo: dict[int, Any] = {}

    def own(x: Any) -> Any:
        kind = type(x)
        if kind is list:
            return [own(v) for v in x]
        if kind is dict:
            return {k: own(v) for k, v in x.items()}
        if kind is tuple:
            return tuple(own(v) for v in x) if any(type(v) in _CHANGED for v in x) else x
        if kind in _CHANGED:
            if id(x) not in memo:
                memo[id(x)] = new = object.__new__(kind)
                new.__dict__.update({k: own(v) for k, v in vars(x).items()})
            return memo[id(x)]
        return x

    new = _Part()
    new.__dict__.update({k: own(v) for k, v in vars(part).items()})
    return new


def _build(plan: Plan, strict: bool) -> _Part:
    """A plan's part, item by item; gone on from the part another plan made, as far as it is the same (a generator tries
    one item more many times over, and a mutant changes one: a part of twelve items was made from nothing 80 times)."""
    seen = _seen(plan)
    keys = [(strict, (k, *map(id, looked))) for k, looked in enumerate(seen)]
    start = next((k + 1 for k in range(len(plan) - 1, -1, -1) if keys[k] in _MADE), 0)
    part = _Part()
    if start:
        _MADE.move_to_end(keys[start - 1])
        part = _copied(_MADE[keys[start - 1]][1])
    for k in range(start, len(plan)):
        _build_next(plan[k], seen[k], part, strict)
        _MADE[keys[k]] = seen[k], _copied(part)  # its items kept with it: no other is where they are
        if len(_MADE) > _MADE_KEPT:
            _MADE.popitem(last=False)
    return part


def _build_next(f: Feature, plan: Plan, part: _Part, strict: bool) -> None:
    """One item more of a part, and that nothing it makes is where what was made before it needs clear."""
    part.kinds[f.id] = f.kind
    _sizes_hold(f)
    made = (len(part.steps), len(part.late))
    threads = list(part.threads)
    _build_one(f, plan, part, strict)
    if _made_late(f, part) and not _draw(f.kind).order_rank:  # after the roundings it is made after
        part.late += part.steps[made[0] :]
        del part.steps[made[0] :]
    if strict:
        new = (*part.steps[made[0] :], *part.late[made[1] :])
        _threads_whole(f, threads, new, part)
    if strict:  # nothing made after a cut through everything stands in its way (item 2b)
        for step in (*part.steps[made[0] :], *part.late[made[1] :]):
            if not step.add:
                continue
            lo, hi = _out_of_its_face(step, part)
            for who, a, b in part.ways:
                if who.split(" ")[0] != f.id and np.all(lo < b - 1e-9) and np.all(a < hi - 1e-9):
                    raise DoesNotFitError(f"{f.id} stands in the way of {who}, made before it")
    # A shell's hollow is made to follow its body's roundings (_shell); everything else keeps clear of them.
    if strict and not _draw(f.kind).follows_roundings:
        chain = _chain(f, plan)
        for step in (*part.steps[made[0] :], *part.late[made[1] :]):
            lo, hi = bounds(step.solid)
            for who, a, b, root in part.kept:
                if who.split("'")[0] in f.after:  # a rounding it is made after, and may run over
                    continue
                if root not in chain and np.all(lo <= b) and np.all(a <= hi):
                    raise DoesNotFitError(f"{f.id} reaches into {who}")


def _out_of_its_face(step: Step, part: _Part) -> tuple[Array, Array]:
    """The box round what a step adds, out of the face its copy stands on (past :data:`REACH`, where it stands square
    to it along one of the part's axes): what of it is carried on into the face adds nothing there
    (:func:`_stands_in_air`)."""
    lo, hi = (np.array(x, dtype=np.float64) for x in bounds(step.solid))
    copy = next((c for c in part.copies.get(step.item, ()) if c.index == step.index), None)
    if copy is None:
        return lo, hi
    if copy.lean is not None and isinstance(step.solid, Kept):
        # Leaning: all of its box, its foot carried back into the face it leans on too, which the solver counts as
        # it (generated part 2009: a post leaning under a block's floor, its foot back into the block across the way
        # of a hole through the next face made before it).
        return tuple(np.array(x, dtype=np.float64) for x in bounds(step.solid.solid))  # type: ignore[return-value]
    if step.item in part.kinds and _draw(part.kinds[step.item]).sinks_into_its_face:
        # A whole ball is half sunk into what it stands on, and the solver counts that half as it: it fills what a cut
        # made before it took there (generated part 5469: a ball on a block's side in the way of a pocket right
        # through the next face, made before it).
        return lo, hi
    d = _v(copy.direction)
    k = int(np.argmax(np.abs(d)))
    if abs(abs(float(d[k])) - 1.0) > 1e-12:
        return lo, hi  # leaning: all of its box
    if d[k] > 0:
        lo[k] = max(lo[k], copy.point[k] + REACH)
    else:
        hi[k] = min(hi[k], copy.point[k] - REACH)
    return lo, hi


def _threads_whole(
    f: Feature, threads: list[tuple[str, Array]], new: Sequence[Step], part: _Part
) -> None:
    """Every thread made before ``f`` still has its rod's material whole round it (``part.threads``), where what ``f`` made reaches (generated part 1574: a letter engraved in a stud's end, after its thread)."""
    for thread, points in threads:
        reached = False
        for step in new:
            lo, hi = bounds(step.solid)
            reached |= bool(np.any(np.all((points >= lo) & (points <= hi), axis=1)))
        if not reached:
            continue
        every = (*part.steps, *part.late)
        rest = tuple(s for s in every if not isinstance(s.solid, Threaded))
        if not np.all(Truth({}, rest).inside(points)):
            raise DoesNotFitError(f"{f.id} is cut where {thread} is")


def _chain(f: Feature, plan: Plan) -> set[str]:
    """An item and what it stands on, is cut into or changes, and so on down to the first body."""
    found = {f.id}
    below: Feature | None = f
    while below is not None and (below.on is not None or below.of is not None):
        name = below.on[0] if below.on is not None else below.of
        below = next((g for g in plan if g.id == name), None)
        if below is not None:
            found.add(below.id)
    return found


def _build_one(f: Feature, plan: Plan, part: _Part, strict: bool) -> None:
    """One item of a plan: its copies, its solids and the faces it makes or changes."""
    if f.on is None and f.at is not None:
        _at_its_place(f, plan, part, strict)
        return
    _draw(f.kind).build_one(f, plan, part, strict)


#: How far a body at its own place keeps clear of everything made before it but the first body (mm), and the least
#: share of it that is in the part made so far, and out of it.
_AT_CLEAR, _AT_SHARE = 1.0, 0.15


def _at_its_place(f: Feature, plan: Plan, part: _Part, strict: bool) -> None:
    """A body at its own place (schema 1.13): made as the first body is, at the origin, turned by its own turns about
    it, then moved to its point, and fused with the part made so far. The generator puts it last, crossing the first
    body alone: clear of everything else made before it by :data:`_AT_CLEAR` (whose faces and edges it would cover),
    with a share of it in the part and a share out of it. Nothing stands on it or is cut into it."""
    assert f.at is not None
    alone = _Part()
    _draw(f.kind).first(replace(f, at=None, turns=()), alone)
    rows = np.asarray(_turned_rows(f.turns) if f.turns else ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    point = np.asarray(f.at, dtype=np.float64)

    def moved(v: Vec) -> Vec:
        found = fv.matmul(rows, np.asarray(v, dtype=np.float64))
        return float(found[0]) + 0.0, float(found[1]) + 0.0, float(found[2]) + 0.0

    steps: list[Step] = []
    for step in alone.steps:
        solid = step.solid
        if not isinstance(solid, Prism):
            raise DoesNotFitError(f"{f.id}: the generator puts a block or a cylinder at its own place")
        centre = tuple(float(x) + 0.0 for x in point + np.asarray(moved(solid.centre)))
        steps.append(Step(f.id, step.index, step.add, replace(solid, centre=centre, first=moved(solid.first),  # type: ignore[arg-type]
                                                            second=moved(solid.second), normal=moved(solid.normal))))  # fmt: skip
    if strict:
        first = plan[0].id
        for step in steps:
            lo, hi = bounds(step.solid)
            for item, _, a, b in _made_boxes(part):
                if item == first:
                    continue
                if np.all(lo < b + _AT_CLEAR) and np.all(a < hi + _AT_CLEAR):
                    raise DoesNotFitError(f"{f.id}, at its own place, comes near {item}")
            for zone_lo, zone_hi in part.zones:
                if np.all(lo < np.asarray(zone_hi) + _AT_CLEAR) and np.all(np.asarray(zone_lo) < hi + _AT_CLEAR):
                    raise DoesNotFitError(f"{f.id}, at its own place, comes near a rounding")
            grid = np.linspace(0.05, 0.95, 7)
            points = np.array([lo + (hi - lo) * np.array(t) for t in itertools.product(grid, grid, grid)])
            points = points[step.solid.contains(points)]
            made = Truth({}, tuple(part.steps)).inside(points)
            share = float(made.mean()) if len(points) else 0.0
            if not _AT_SHARE <= share <= 1.0 - _AT_SHARE:
                raise DoesNotFitError(f"{f.id}, at its own place, is {share:.0%} in the part made so far")
    part.copies[f.id] = [Copy(f.id, 0, None, (float(point[0]) + 0.0, float(point[1]) + 0.0, float(point[2]) + 0.0),
                              moved((0.0, 0.0, 1.0)), ("x", "y"))]  # fmt: skip
    part.steps += steps


#: Each face a shell may leave open, and its opposite (shell.md).
OPPOSITE = {
    "+x": "-x",
    "-x": "+x",
    "+y": "-y",
    "-y": "+y",
    "+z": "-z",
    "-z": "+z",
    "+end": "-end",
    "-end": "+end",
}


def _shell(f: Feature, plan: Plan, part: _Part) -> None:
    """A shell of the first body, or of a block standing on a face (shell.md; step 5.1): its hollow taken away just after it is made, before anything stands on it or cuts into it.

    Each closed face's wall is ``thickness`` thick, the floor (the wall
    opposite an open face) ``floor`` when given; the material under each
    closed face, and under each inside face of a block's or a cylinder's
    walls, is its wall, and a cut through it comes out into the hollow (on the
    inside face, which must take all of it). A face left open takes nothing.
    A cylinder's side becomes a tube's: a hole through it goes through its
    wall. A dome's flat face is its floor all across, no more than the dome
    near its rim. A cone's closed end is its wall, no more than the cone near
    its larger end's rim; a cut through it comes out on the hollow's section
    there (:func:`_hollow_cone`).
    """
    body = next((g for g in plan if g.id == f.of), None)
    standing = body is not None and body.on is not None  # a block standing on a face (step 5.1)
    if (
        body is None
        or not _draw(body.kind).openable
        or not _draw(body.kind).may_hollow(body)
    ):
        raise DoesNotFitError(
            f"{f.id}: the generator hollows its first body: a block, a cylinder, a cone or a dome"
        )
    t = f.sizes["thickness"]
    opened = set(f.faces or ())
    if not opened <= set(_draw(body.kind).openable):
        raise DoesNotFitError(
            f"{f.id}: a {body.kind} may leave open {_draw(body.kind).openable}, not {sorted(opened)}"
        )
    floored = _draw(body.kind).floored(opened)
    if "floor" in f.sizes and not floored:
        raise DoesNotFitError(f"{f.id}: a floor is the wall opposite an opening")
    floor = f.sizes.get("floor", t)

    def wall(name: str) -> float:
        return 0.0 if name in opened else floor if OPPOSITE[name] in opened else t

    if standing:
        _draw(body.kind).hollow_standing(f, body, plan, part, t, floor, opened, wall)
        return
    _draw(body.kind).hollow(f, body, plan, part, t, floor, opened, wall)


def _hollow_cylinder(f: Feature, body: Feature, part: _Part, t: float, wall: Callable[[str], float],
                     opened: set[str]) -> None:  # fmt: skip
    """A cylinder's hollow (shell.md): a cylinder ``t`` less in radius, its ends in by their walls; its ends' inside faces
    discs; an open end's rim a ring ``t`` wide, the wall under it all its length, a cut through it coming out on its
    other end where that is a face (shell.md, "The rim")."""
    r, length = body.sizes["diameter"] / 2, body.sizes["length"]
    top, bottom = wall("+end"), wall("-end")
    inside = r - t
    if inside < 2 * GAP + 1.0 or length - top - bottom < 2 * GAP + 1.0:
        raise DoesNotFitError(f"{f.id}'s walls leave too little hollow in {body.id}")
    z = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    part.steps.append(Step(f.id, 0, False, Prism(*z, (inside, inside), inside, bottom, length - top),
                           (REACH if "-end" in opened else 0.0, REACH if "+end" in opened else 0.0)))  # fmt: skip
    key = (body.id, 0)
    for name, height, depth in (("+end", length - top, top), ("-end", bottom, bottom)):
        outer = (body.id, 0, name)
        if name in opened:
            rim = part.flats[outer]
            rim.shape, rim.inner = "ring", inside
            rim.exit = None if OPPOSITE[name] in opened else (body.id, 0, OPPOSITE[name])
            continue
        inner = (body.id, 0, f"inner {name}")
        face = part.flats[outer]
        face.material, face.exit = depth, inner
        room = math.inf if OPPOSITE[name] in opened else length - top - bottom
        part.flats[inner] = _Flat(inner, _v((0.0, 0.0, height)), -face.normal, ("x", "y"), "disc", (inside, inside),
                                  depth, outer, room=room, hollow=key)  # fmt: skip
    side = part.rounds[(body.id, 0, "side")]
    side.bore = inside
    side.bored = (
        -math.inf if "-end" in opened else bottom,
        math.inf if "+end" in opened else length - top,
    )


def _hollow_cone(f: Feature, body: Feature, part: _Part, t: float, wall: Callable[[str], float],
                 opened: set[str]) -> None:  # fmt: skip
    """A cone's hollow (shell.md, "cone"): a cone of its own, its side ``t`` in from the cone's square to it (its radius
    the cone's less ``t`` times the side's slant over its length), its ends in by their walls. A closed end's wall is
    the material under it, and the cone's own where that is less, near its larger end's rim (frame.md); a cut right
    through it comes out on the hollow's section there, which takes nothing else. Its side takes things to the hollow
    (revision 28, step 4), and an open end its rim; its inside takes nothing yet."""
    s = body.sizes
    rb, rt, length = s["base_diameter"] / 2, s["top_diameter"] / 2, s["length"]
    top, bottom = wall("+end"), wall("-end")
    slant = fs.hypot(length, rt - rb) / length

    def inside(z: float) -> float:
        return rb + (rt - rb) * z / length - t * slant

    if rt <= 0.0:  # it comes to a point, and so does its hollow, below it
        top = length * t * slant / rb
    low, high = inside(bottom), inside(length - top) if rt > 0.0 else 0.0
    if min(low, high if rt > 0.0 else low) < 2 * GAP + 1.0 or length - top - bottom < 2 * GAP + 1.0:
        raise DoesNotFitError(f"{f.id}'s walls leave too little hollow in {body.id}")
    part.steps.append(Step(f.id, 0, False, Frustum((0.0, 0.0, bottom), (0.0, 0.0, 1.0), (low, high),
                                                   length - top - bottom),
                           (REACH if "-end" in opened else 0.0, REACH if "+end" in opened else 0.0)))  # fmt: skip
    cone = part.cones.get((body.id, 0, "side"))
    if cone is not None:  # its side takes things to its hollow (revision 28, step 4's twenty-fifth part)
        cone.wall, cone.hollow = t, (bottom, length - top)
    for name, height, depth, radius in (("+end", length - top, top, high), ("-end", bottom, bottom, low)):
        outer = (body.id, 0, name)
        if name == "+end" and rt <= 0.0:
            continue
        if name in opened:
            rim = part.flats.get(outer)
            if rim is not None:  # a ring round its mouth; under its narrower end's, the hollow runs out
                rim.shape, rim.inner, rim.exit, rim.own, rim.level = "ring", radius, None, True, False
                rim.undercut = 0.0 if rim.flare[1] > 0 else abs(rb - rt) / length
            continue
        face, inner = part.flats[outer], (body.id, 0, f"inner {name}")
        edge, (smaller, own) = face.half[0], face.flare
        # Past where its flank is its wall's height, the cone's own, falling as before to nothing at its rim.
        face.flare = (edge - depth * (edge - smaller) / own, depth) if own > 0 else (0.0, 0.0)
        face.material, face.exit = depth, inner
        part.flats[inner] = _Flat(inner, _v((0.0, 0.0, height)), -face.normal, ("x", "y"), "disc", (radius, radius),
                                  depth, outer, room=0.0, hollow=(body.id, 0), takes=False)  # fmt: skip


def _hollow_dome(
    f: Feature, body: Feature, part: _Part, t: float, floor: float, opened: bool
) -> None:
    """A dome's hollow (shell.md): within ``t`` less than its radius of its flat face's centre, above its floor (from its flat face when that is open, carried on out through it)."""
    r = body.sizes["diameter"] / 2
    inside = r - t
    base = -REACH if opened else floor
    if inside - max(base, 0.0) < 2 * GAP + 1.0:
        raise DoesNotFitError(f"{f.id}'s walls leave too little hollow in {body.id}")
    rim = (math.sqrt(inside * inside - base * base), base)
    hollow = Outline2(
        (0.0, base),
        (
            (rim, None, False),
            ((0.0, inside), (0.0, 0.0), False),
            ((0.0, base), None, False),
        ),
    )
    part.steps.append(
        Step(f.id, 0, False, Turned((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), hollow))
    )
    flat = (body.id, 0, "-end")
    if opened:  # a ring round its mouth, the dome over it
        rim_ = part.flats[flat]
        rim_.shape, rim_.inner, rim_.exit, rim_.own, rim_.level = "ring", inside, None, True, False
        return
    # Its floor all across (shell.md), and no more than the dome over it near its rim (frame.md).
    part.flats[flat].material = floor


# ----------------------------------------------------------------------
# Roundings and chamfers (fillet.md, chamfer.md, edges.md)
# ----------------------------------------------------------------------
#: A rounded corner holds all a bevel of a corner takes when its radius is this many times the bevel's legs
#: (1 + 1/sqrt 2, and room).
_BEVEL = 1.75
#: How far a zone where roundings meet reaches from the corner: this many times the roundings' size, and
#: :data:`_ZONE` more (a mesh of the part may leave the corner a little past the size unrounded).
_CORNER = 1.25
_ZONE = 0.1


def _rounding(f: Feature, plan: Plan, part: _Part, strict: bool) -> None:
    """A rounding or a bevel of an item's edge set, on every copy of it (fillet.md, chamfer.md).

    Its pieces are made last, in the plan's order (frame.md): exact along a
    straight edge between faces at right angles (:class:`Corner`) and round
    a rim (:class:`RingCorner`); where two rounded straight edges meet at a
    corner the definitions bound the shape rather than give it, and the
    truth leaves a zone there. From then on the faces it takes keep the
    rest clear of it: a rounded edge's face keeps things further in, a
    rounded joint, mouth or rim takes up room round what it rounds.
    """
    target = next((g for g in plan if g.id == f.of), None)
    which = f.choices["which"]
    if target is None or (not _draw(target.kind).edges_listed(target) if _listed(which) else
                          which not in _draw(target.kind).roundable(target.on is None)):  # fmt: skip
        raise DoesNotFitError(
            f"{f.id}: the generator doesn't round {which!r} edges of {f.of}"
        )
    if _draw(target.kind).round_rim and (
        target.recess is not None or target.on is None or target.on[1] == "side"
    ):
        raise DoesNotFitError(
            f"{f.id}: the generator rounds a plain cut's rim on a flat face"
        )
    for shell in (g for g in plan if _draw(g.kind).hollows and g.of == target.id):
        # A hollowed body's own vertical edges, rounded or bevelled before its hollow, whose walls follow them
        # (frame.md); nothing else of a body it hollows, for now.
        if which != "vertical" or set(shell.faces or ()) - {"+z", "-z"}:
            raise DoesNotFitError(
                f"{f.id}: the generator rounds only the vertical edges of a body it hollows"
            )
    size = f.sizes[_draw(f.kind).rounding_size]
    made = len(part.late)
    for copy in part.copies.get(target.id, []):
        host = part.flats.get(copy.host) if copy.host is not None else None
        if copy.host is not None and (host is None or host.hollow is not None):
            raise DoesNotFitError(
                f"{f.id}: the generator rounds only what stands on, or is cut in, a flat face out of any hollow"
            )
        _draw(target.kind).rounded(
            f, target, copy, which, size, part, host, strict, plan
        )
    _draw(target.kind).after_rounding(f, target, part, made, strict)
    # What it rounds stays clear of everything else made, before it and after: what it rounds, and what that
    # stands on or is cut into, and so on down to the first body, apart.
    own = {target.id, *(g.id for g in plan if _draw(g.kind).hollows and g.of == target.id),
           *(g.id for g in plan[: plan.index(f)] if _draw(g.kind).rounds_edges and g.of == target.id)}  # fmt: skip
    below = target
    while below.on is not None:
        below = next(g for g in plan if g.id == below.on[0])
        own.add(below.id)
    for lo, hi in (room for step in part.late[made:] for room in _rooms(step.solid)):
        lo, hi = lo - GAP / 2, hi + GAP / 2
        if strict:
            for other in (*part.steps, *part.late[:made]):
                if other.item in own:
                    continue
                a, b = bounds(other.solid)
                if np.all(lo <= b) and np.all(a <= hi):
                    raise DoesNotFitError(f"{f.id} rounds an edge {other.item} reaches")
        part.kept.append((f"{f.id}'s rounding", lo, hi, None))


#: How far past a rounded box edge, outside both its faces, the part made so far is asked whether it is there (mm).
_COVER = 1e-3
#: At how many places along the edge.
_COVER_STATIONS = 21


def _drop_covered(
    f: Feature, target: Feature, part: _Part, made: int, strict: bool
) -> None:
    """Of the edges just rounded on a box (``part.late`` from ``made``), those the part made so far lies against: no edge of the part there, and nothing rounded.

    The definition rounds an item's edges on the part made so far (fillet.md),
    and an edge with something lying flush against it, outside both its
    faces, is no edge of the part: a post lying along a cylinder's end, its
    two lower edges on the end (generated part 9906). Asked just outside the
    edge, past both its faces, at places all along it. Where something lies
    against only part of an edge, the rounding ends where it does, which the
    truth doesn't follow: a strict plan draws something else.
    """
    so_far = Truth({}, tuple(part.steps))
    at = (np.arange(_COVER_STATIONS) + 0.5) / _COVER_STATIONS
    kept: list[Step] = []
    for step in part.late[made:]:
        piece = step.solid
        plane = piece if isinstance(piece, Kept) else None  # a leaning item's: asked past its face's plane
        if plane is not None:
            piece = plane.solid
        if step.add or not isinstance(piece, Corner):
            kept.append(step)
            continue
        start, along, a, b = (
            np.asarray(v, dtype=float)
            for v in (piece.start, piece.along, piece.a, piece.b)
        )
        out = -(a + b) / fv.norm(a + b)
        asked = start + np.outer(at * piece.length, along) + _COVER * out
        if plane is not None:
            asked = asked[fv.matmul(asked - np.asarray(plane.origin), np.asarray(plane.normal)) > _COVER]
        covered = so_far.inside(asked)
        if covered.all():
            continue
        if covered.any() and strict:
            raise DoesNotFitError(
                f"{f.id}: something lies against part of an edge of {target.id} it rounds"
            )
        kept.append(step)
    part.late[made:] = kept


def _corner_zone(part: _Part, at: Array, size: float, more: float = 0.0, ways: Sequence[Array] = ()) -> None:
    """A zone round a corner where roundings meet: a cube a little more than ``size`` (and ``more``) each way; where its
    two edges go other ``ways`` than the part's axes, as far as the square between them reaches along those (a tab
    turned 31.5 degrees, its joint bevelled: a corner of it ran out of its zone by 0.2 mm, generated part 2028)."""
    across = max((float(sum(abs(way[k]) for way in ways)) for k in range(3)), default=0.0)
    reach = _CORNER * size + more
    if across > 1.0 + 1e-9:
        reach = max(reach, across * (size + more))
    reach += _ZONE
    part.zones.append((_t(at - reach), _t(at + reach)))


def _keep_clear(f: Feature, face: _Flat, old: _Foot, new: _Foot, strict: bool) -> None:
    """What a rounding fills or takes round something on a face: its footprint grown, on the face and clear of the rest there."""
    if strict:
        others = [foot for foot in face.taken if foot != old]
        if not face.holds(new) or any(not new.clear_of(other, GAP) for other in others):
            raise DoesNotFitError(
                f"{f.id} runs into something else on {face.key}, or off it"
            )
    face.taken[face.taken.index(old)] = new


def _margin(face: _Flat, axis: str, sign: float, by: float) -> None:
    """A rectangle's side along ``axis`` (its ``sign`` end) taken ``by`` further in."""
    if axis not in face.axes:
        return
    k = 2 * face.axes.index(axis) + (1 if sign > 0 else 0)
    margin = list(face.margin)
    margin[k] = max(margin[k], by)
    face.margin = (margin[0], margin[1], margin[2], margin[3])


def _earlier_vertical(f: Feature, target: Feature, plan: Plan) -> float:
    """The radius a box's vertical edges are rounded by before ``f`` (0: they are sharp); a :class:`DoesNotFitError` where an earlier rounding of the box already has edges ``f`` rounds, or bevels its vertical edges and ``f`` would round those it joins."""
    which = f.choices["which"]
    edges = {"all": {"vertical", "top", "bottom"}}
    mine = edges.get(which, {which})
    radius = 0.0
    for g in plan[: plan.index(f)]:
        if not _draw(g.kind).rounds_edges or g.of != target.id:
            continue
        if _listed(g.choices["which"]):
            raise DoesNotFitError(f"{f.id}: the generator rounds edges by their set before it rounds them one by one")
        theirs = edges.get(g.choices["which"], {g.choices["which"]})
        if theirs & mine:
            raise DoesNotFitError(
                f"{f.id}: {g.id} rounds those edges of {target.id} already"
            )
        if "vertical" in theirs:
            if _draw(g.kind).bevels:
                raise DoesNotFitError(
                    f"{f.id}: the generator rounds what meets bevelled edges only where they meet no corner"
                )
            radius = g.sizes["radius"]
    return radius


def _round_box(f: Feature, target: Feature, copy: Copy, which: str, size: float, part: _Part,
               host: _Flat | None, strict: bool, plan: Plan,
               box: tuple[tuple[float, float], float] | None = None) -> None:  # fmt: skip
    """A box's edges (block.md, post.md): ``vertical`` along its up, ``top`` round its far face, ``bottom`` round its base (a first body's), ``all`` (a first body's twelve), ``joint`` the inside corner round its foot.

    Where its vertical edges are rounded already (``rounded``, the radius),
    the top's, the bottom's or the joint's edges follow the face's edge as
    that rounding left it (edges.md): straight runs, and round each corner a
    quarter of a ring about the corner's rounding's axis, smaller than it:
    all exact, the runs and the rings running on into each other. ``box``: its half sizes along its own ways and its
    height, where its sizes go by other names (a tab's).
    """
    if _listed(which):
        _round_listed(f, target, copy, which, size, part, host, strict, plan, box)
        return
    if copy.lean is not None and which == "joint":
        assert host is not None
        _round_leaning_foot(f, target, copy, size, part, host, plan, strict)
        return
    rounded = _earlier_vertical(f, target, plan)
    round_ = not _draw(f.kind).bevels
    if rounded and strict and size > rounded - 0.2:
        raise DoesNotFitError(
            f"{f.id}: rounding round {target.id}'s rounded corners, smaller than they are"
        )
    p, n = _v(copy.point), _v(copy.direction)
    axes = copy.axes or ("x", "y")
    e1, e2 = (_v(unit_of("+" + a)) for a in axes)
    if host is not None:  # its own ways, turned with it where it is turned (edges.md, "A turned item's edges")
        e1, e2 = _turned_frame(target, host.frame.u, host.frame.v)
    starts: dict[tuple[float, float], float] = {}
    keep: tuple[Array, Array] | None = None  # leaning: the face's plane its roundings stop at
    if copy.lean is not None:  # leaning (step 5.3): its ways leaned with it, its long edges from the face's plane
        if which not in ("top", "vertical"):
            raise DoesNotFitError(f"{f.id}: a leaning box's {which} edges aren't rounded at once")
        u = _v(copy.lean)
        hinge = np.asarray(np.cross(n, u), dtype=np.float64)
        hinge = hinge / fs.hypot(fs.hypot(float(hinge[0]), float(hinge[1])), float(hinge[2]))
        cos_t = float(fv.matmul(n, u))
        sin_t = math.sqrt(max(1.0 - cos_t * cos_t, 0.0))

        def leaned(d: Array) -> Array:
            return d * cos_t + np.asarray(np.cross(hinge, d)) * sin_t + hinge * float(fv.matmul(hinge, d)) * (1.0 - cos_t) + 0.0

        e1, e2 = leaned(e1), leaned(e2)
        n0, n = n, u
        keep = (p, n0)
        half_ = (target.sizes["length"] / 2, target.sizes["width"] / 2)
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                off = s1 * half_[0] * e1 + s2 * half_[1] * e2
                starts[(s1, s2)] = -float(fv.matmul(n0, off)) / cos_t
    if box is None:
        box = (target.sizes["length"] / 2, target.sizes["width"] / 2), target.sizes["height"]
    half, height = box
    up = _named(n)
    down = ("-" if up[0] == "+" else "+") + up[1]

    def corner(s1: float, s2: float, t: float) -> Array:
        return p + s1 * half[0] * e1 + s2 * half[1] * e2 + t * n

    def faces(name: str) -> _Flat | None:
        return part.flats.get((target.id, copy.index, name))

    sets = {"all": ("vertical", "top", "bottom")}.get(which, (which,))
    if "vertical" in sets:
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                t0 = starts.get((s1, s2), 0.0)  # leaning: where it meets the face's plane
                into1, into2 = -s2 * e2, -s1 * e1  # each face's way from the edge into it
                if keep is None:
                    part.late.append(Step(f.id, copy.index, False, Corner(_t(corner(s1, s2, t0)), _t(n), height - t0,
                                                                          _t(into1), _t(into2), size, round_),
                                          (REACH if host is None else 0.0, REACH)))  # fmt: skip
                    continue
                if height - t0 < 2 * size + GAP:
                    raise DoesNotFitError(f"{f.id}: {target.id} leans so far a long edge of it all but stays in its face")
                # Leaning: its round runs on down to the face's plane (edges.md, "A leaning item's edges"), from where
                # all of its section is past that plane, kept on the plane's open side.
                back = size * (abs(float(fv.matmul(into1, keep[1]))) + abs(float(fv.matmul(into2, keep[1])))) / cos_t
                part.late.append(_kept_open(Step(f.id, copy.index, False,
                                                 Corner(_t(corner(s1, s2, t0 - back)), _t(n), height - t0 + back,
                                                        _t(into1), _t(into2), size, round_), (0.0, REACH)), keep))  # fmt: skip
        for name in (up, down):
            face = faces(name)
            if face is not None:
                k = size if round_ else _BEVEL * size
                face.corners = (k, k, k, k)
        for k, axis in enumerate(axes):
            other = axes[1 - k]
            for sign in (-1.0, 1.0):
                face = faces(("+" if sign > 0 else "-") + axis)
                if face is not None:
                    _margin(face, other, -1.0, size)
                    _margin(face, other, 1.0, size)
    for name, t, b in (("top", height, -1.0), ("bottom", 0.0, 1.0)):
        if name not in sets:
            continue
        _run_round(
            f,
            copy.index,
            part,
            corner,
            (e1, e2, n),
            half,
            t,
            size,
            round_,
            rounded,
            False,
            b,
            keep,
        )
        face = faces(up if name == "top" else down)
        if face is not None:
            face.margin = tuple(max(m, size) for m in face.margin)  # type: ignore[assignment]
        for axis in axes:
            for sign in (-1.0, 1.0):
                face = faces(("+" if sign > 0 else "-") + axis)
                if face is not None:
                    _margin(face, up[1], (1.0 if up[0] == "+" else -1.0) * (-b), size)
    if which == "joint":
        assert host is not None
        at = host.frame.plane(p)
        old = host.foot(target, (at[0], at[1]))
        if _flush(target, host) or _overhang(target, host, [old], False):
            # A side flush with the face's edge has no corner along it, and under an overhang the corner is
            # between the overhang and the host's side (edges.md): the generator doesn't round those, for now.
            raise DoesNotFitError(
                f"{f.id}: {target.id} stands flush with an edge of the face, or over it"
            )
        # Round its rounded corners as far again out; at a sharp one a rounding's joint keeps within its size of
        # the corner, a bevel's may reach the corner of the box round it.
        grown = rounded + size if rounded else size if round_ else 0.0
        new = _Foot(old.at, (old.half[0] + size, old.half[1] + size), grown)
        _keep_clear(f, host, old, new, strict)
        _run_round(
            f,
            copy.index,
            part,
            corner,
            (e1, e2, n),
            half,
            0.0,
            size,
            round_,
            rounded,
            True,
            1.0,
        )
        for axis in axes:
            for sign in (-1.0, 1.0):
                face = faces(("+" if sign > 0 else "-") + axis)
                if face is not None:
                    _margin(face, up[1], -1.0 if up[0] == "+" else 1.0, size)


def _others_listed(which: str) -> list[str]:
    """Edges named one by one, as other edges of the same box: each across it along one axis; none of a set's name."""
    found = []
    for axis in "xyz" if _listed(which) else "":
        moved = ["".join(({"+": "-", "-": "+"}[face[0]] if face[1] == axis else face[0]) + face[1] for face in edge)
                 for edge in _listed(which)]  # fmt: skip
        if sorted(moved) != sorted(which.split(",")):
            found.append(",".join(moved))
    return found


#: How far past a bevelled corner a zone where an edge's rounding ends at it reaches, of the rounding's size.
_BESIDE_BEVEL = 1.5


def _listed(which: str) -> tuple[tuple[str, str], ...]:
    """The two faces each edge lies between, of edges named one by one (schema 1.17); none of an edge set's name."""
    if which[:1] not in ("+", "-"):
        return ()
    return tuple((e[:2], e[2:]) for e in which.split(","))


def _box_edges_of(which: str, axes: tuple[str, str], up: str) -> dict[frozenset[str], None]:
    """A box's edges an edge set names, or those listed, each its two faces: ``axes`` its own across, ``up`` the way it rises."""
    if _listed(which):
        return {frozenset(pair): None for pair in _listed(which)}
    down = ("-" if up[0] == "+" else "+") + up[1]
    sides = [s + a for a in axes for s in "+-"]
    along = [frozenset({s + axes[0], t + axes[1]}) for s in "+-" for t in "+-"]
    found = {"vertical": along, "top": [frozenset({up, s}) for s in sides], "bottom": [frozenset({down, s}) for s in sides]}
    found["all"] = [*along, *found["top"], *found["bottom"]]
    return dict.fromkeys(found.get(which, ()))


def _round_listed(f: Feature, target: Feature, copy: Copy, which: str, size: float, part: _Part, host: _Flat | None,
                  strict: bool, plan: Plan, box: tuple[tuple[float, float], float] | None) -> None:  # fmt: skip
    """A box's edges named one by one (schema 1.17; edges.md, "Edges named one by one"), each between two of its faces.

    Each is taken corner to corner, exact, but for a zone at an end where
    another of the rounding's ends. At a corner an earlier fillet rounded
    (one of the two other edges there), it runs on round it into the edge
    beyond, a quarter of a ring about the corner's axis, and that edge has to
    be the rounding's too; where a bevel cut the corner, it stops there, in a
    zone. Where both of the others are rounded already, the generator draws
    something else.
    """
    if copy.lean is not None:
        raise DoesNotFitError(f"{f.id}: the generator rounds a leaning box's edges by their sets")
    p, n, axes = _v(copy.point), _v(copy.direction), copy.axes or ("x", "y")
    e1, e2 = (_v(unit_of("+" + a)) for a in axes)
    if host is not None:
        e1, e2 = _turned_frame(target, host.frame.u, host.frame.v)
    if box is None:
        box = (target.sizes["length"] / 2, target.sizes["width"] / 2), target.sizes["height"]
    (h1, h2), height = box
    up, round_ = _named(n), not _draw(f.kind).bevels
    down = ("-" if up[0] == "+" else "+") + up[1]
    middle = p + height / 2 * n
    way = {"+" + axes[0]: e1, "-" + axes[0]: -e1, "+" + axes[1]: e2, "-" + axes[1]: -e2, up: n, down: -n}
    out = {axes[0]: h1, axes[1]: h2, up[1]: height / 2}

    def across(face: str) -> str:
        return ("-" if face[0] == "+" else "+") + face[1]

    mine = _box_edges_of(which, axes, up)
    if any(down in edge for edge in mine) and host is not None:
        raise DoesNotFitError(f"{f.id}: {target.id}'s foot is its joint's")
    earlier: dict[frozenset[str], tuple[float, bool]] = {}
    for g in plan[: plan.index(f)]:
        if not _draw(g.kind).rounds_edges or g.of != target.id:
            continue
        if g.choices["which"] == "joint" and any(up not in edge for edge in mine):
            raise DoesNotFitError(f"{f.id}: edges of {target.id} that run down to its joint, which {g.id} rounds")
        theirs = _box_edges_of(g.choices["which"], axes, up)
        if any(edge in mine for edge in theirs):
            raise DoesNotFitError(f"{f.id}: {g.id} rounds those edges of {target.id} already")
        earlier.update(dict.fromkeys(theirs, (g.sizes[_draw(g.kind).rounding_size], not _draw(g.kind).bevels)))
    sizes = {**{edge: s for edge, (s, _) in earlier.items()}, **dict.fromkeys(mine, size)}
    ringed: set[tuple[frozenset[str], str]] = set()
    for edge in mine:
        a, b = sorted(edge)
        for face, far in ((a, b), (b, a)):  # each of its faces is wide enough for it and what is across from it
            if size + sizes.get(frozenset({face, across(far)}), 0.0) > 2 * out[far[1]] - GAP:
                raise DoesNotFitError(f"{f.id} doesn't fit on {target.id}'s {face} face")
        along = next(k for k in out if k not in (a[1], b[1]))
        start, end = -out[along], out[along]
        reach = [REACH, REACH]
        for side, sign in enumerate((-1.0, 1.0)):
            stop = ("+" if sign > 0 else "-") + along
            there = [(on, wall) for on, wall in ((a, b), (b, a)) if frozenset({wall, stop}) in earlier]
            corner = middle + out[a[1]] * way[a] + out[b[1]] * way[b] + out[along] * way[stop]
            if len(there) == 2:
                raise DoesNotFitError(f"{f.id}: an edge of {target.id} that ends where two earlier roundings meet")
            if not there:
                if any(frozenset({face, stop}) in mine for face in edge):
                    _corner_zone(part, corner, size, ways=(way["+" + axes[0]], way["+" + axes[1]]))
                elif host is not None and stop == down:
                    reach[side] = 0.0
                continue
            ((on, wall),) = there  # on this face, the corner between the wall the edge runs along and the one it stops at
            radius, fillet = earlier[frozenset({wall, stop})]
            beyond = frozenset({on, stop}) in mine
            if beyond and not fillet:
                raise DoesNotFitError(f"{f.id}: the generator rounds what meets bevelled edges only where they meet no corner")
            if fillet and not beyond:
                raise DoesNotFitError(f"{f.id}: the edge runs on round {target.id}'s rounded corner into one it doesn't round")
            if strict and size > radius - 0.2:
                raise DoesNotFitError(f"{f.id}: rounding round {target.id}'s rounded corners, smaller than they are")
            if not beyond:
                _corner_zone(part, corner - radius * way[stop], _BESIDE_BEVEL * size)
                continue
            reach[side] = 0.0
            if sign > 0:
                end -= radius
            else:
                start += radius
            if (frozenset({wall, stop}), on) not in ringed:
                ringed.add((frozenset({wall, stop}), on))
                axis = corner - radius * (way[wall] + way[stop])
                part.late.append(Step(f.id, copy.index, False, RingCorner(
                    _t(axis), _t(way[on]), radius, 0.0, (-1.0, 0.0), (0.0, -1.0), size, round_, _t(way[wall]),
                    _quarter(way[on], way[wall], way[wall] + way[stop]))))  # fmt: skip
        if end - start > 1e-9:
            ahead = way["+" + along]
            first = middle + out[a[1]] * way[a] + out[b[1]] * way[b] + start * ahead
            part.late.append(Step(f.id, copy.index, False, Corner(_t(first), _t(ahead), end - start, _t(-way[b]), _t(-way[a]),
                                                                  size, round_), (reach[0], reach[1])))  # fmt: skip
        for face, far in ((a, b), (b, a)):
            flat = part.flats.get((target.id, copy.index, face))
            if flat is not None:
                _margin(flat, far[1], 1.0 if far[0] == "+" else -1.0, size)


def _round_tab_rim(f: Feature, target: Feature, copy: Copy, size: float, part: _Part) -> None:
    """A round-ended tab's rim (tab.md, "Edges"): its vertical edges run on smoothly into the half-circles round its top,
    so either names all of them: round each broad face, up one side from its foot, half a ring round its end, and down
    the other side."""
    p, round_ = _v(copy.point), not _draw(f.kind).bevels
    stands = next(s.solid for s in part.steps if s.item == target.id and s.index == copy.index and isinstance(s.solid, Prism))
    n, across, thin = _v(stands.first), _v(stands.second), _v(stands.normal)  # as _round_tab makes it
    r, t = target.sizes["width"] / 2, target.sizes["thickness"] / 2
    straight = target.sizes["length"] - r
    for sign in (-1.0, 1.0):
        into = -sign * thin
        for side in (-1.0, 1.0):
            if straight > 1e-9:
                part.late.append(Step(f.id, copy.index, False, Corner(_t(p + side * r * across + sign * t * thin), _t(n),
                                                                      straight, _t(-side * across), _t(into), size, round_)))  # fmt: skip
        part.late.append(Step(f.id, copy.index, False,
                              RingCorner(_t(p + straight * n + sign * t * thin), _t(thin), r, 0.0, (-1.0, 0.0), (0.0, -sign),
                                         size, round_, _t(np.cross(n, thin)), (0.0, math.pi))))  # fmt: skip
    # Each broad face keeps things further in, all round but at its foot; each narrow side, across it.
    for end in "+-":
        for axis in "xyz":
            face = part.flats.get((target.id, copy.index, end + axis))
            if face is not None and abs(float(fv.matmul(face.normal, thin))) > 0.5:
                face.margin = tuple(max(m, size) for m in face.margin)  # type: ignore[assignment]
            elif face is not None:
                for other, way in ((a, w) for a in face.axes for w in (-1.0, 1.0)):
                    if abs(float(fv.matmul(_v(unit_of("+" + other)), thin))) > 0.5:
                        _margin(face, other, way, size)


def _rooms(solid: Any) -> list[tuple[Array, Array]]:
    """The boxes round what a rounding takes or fills: the box round it; round half a ring and more (a round-ended tab's
    end), one round each short length of it, for what lies well within it is clear of it (a hole through the tab)."""
    if not isinstance(solid, RingCorner) or solid.turn is None or solid.turn[1] - solid.turn[0] < 2.0:
        return [bounds(solid)]
    w, e1 = _v(solid.axis), _v(solid.first)
    e2 = np.asarray(np.cross(w, e1), dtype=np.float64)
    count = 12
    step = (solid.turn[1] - solid.turn[0]) / count
    out = sorted((solid.radius, solid.radius + solid.a[0] * solid.size))
    up = (solid.height, solid.height + solid.b[1] * solid.size)
    boxes = []
    for k in range(count):
        a = solid.turn[0] + k * step
        places = [(q, a + j * step) for q in out for j in (0, 1)] + [(out[1] / fs.cos(step / 2), a + step / 2)]
        corners = [_v(solid.centre) + q * (fs.cos(g) * e1 + fs.sin(g) * e2) + h * w for q, g in places for h in up]
        boxes.append((np.min(corners, axis=0), np.max(corners, axis=0)))
    return boxes


def _run_round(f: Feature, index: int, part: _Part, corner: Callable[[float, float, float], Array],
               frame: tuple[Array, Array, Array], half: tuple[float, float], t: float, size: float, round_: bool,
               rounded: float, inside: bool, b: float, keep: tuple[Array, Array] | None = None) -> None:  # fmt: skip
    """The pieces of a rounding round a box's face ``t`` along its up (its top, its base, its foot's joint), ``b`` the way along its up into its sides from the edge.

    Its four straight runs; where the box's vertical edges are rounded by
    ``rounded``, they stop where those roundings start, and a quarter of a
    ring about each corner's axis joins them (exact, no zone); else they run
    corner to corner, carried on into the zone round each corner where they
    meet (no end of one lies in a face of the box's). A leaning box's
    (``keep``, its face's plane): each kept on the plane's open side, where
    its far end dips to it (:func:`_kept_open`).
    """
    made = len(part.late)
    _run_round_pieces(f, index, part, corner, frame, half, t, size, round_, rounded, inside, b)
    if keep is not None:
        part.late[made:] = [_kept_open(step, keep) for step in part.late[made:]]


def _kept_open(step: Step, plane: tuple[Array, Array]) -> Step:
    """A leaning item's rounding kept on its face's open side (edges.md, "A leaning item's edges"; :class:`Kept`): what
    it takes stops at the face's plane. As it is where all of it is past the plane, as the box round it says."""
    origin, normal = plane
    lo, hi = bounds(step.solid)
    heights = [float(fv.matmul(np.array([x, y, z]) - origin, normal))
               for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]  # fmt: skip
    if min(heights) >= 0.0:
        return step
    assert isinstance(step.solid, (Corner, RingCorner))
    return replace(step, solid=Kept(step.solid, _t(origin), _t(normal), 0.0, max(heights) + 1.0))


def _run_round_pieces(f: Feature, index: int, part: _Part, corner: Callable[[float, float, float], Array],
                      frame: tuple[Array, Array, Array], half: tuple[float, float], t: float, size: float,
                      round_: bool, rounded: float, inside: bool, b: float) -> None:  # fmt: skip
    """:func:`_run_round`'s pieces, as they are upright."""
    e1, e2, n = frame
    sign = (
        1.0 if inside else -1.0
    )  # from the edge along the face: out over the host, or in over the box's own
    reach = (0.0, 0.0) if rounded else (REACH, REACH)
    for s2 in (-1.0, 1.0):
        if half[0] - rounded > 1e-9:
            part.late.append(Step(f.id, index, inside, Corner(_t(corner(-1.0, s2, t) + rounded * e1), _t(e1),
                                                              2 * (half[0] - rounded), _t(sign * s2 * e2), _t(b * n),
                                                              size, round_), reach))  # fmt: skip
    for s1 in (-1.0, 1.0):
        if half[1] - rounded > 1e-9:
            part.late.append(Step(f.id, index, inside, Corner(_t(corner(s1, -1.0, t) + rounded * e2), _t(e2),
                                                              2 * (half[1] - rounded), _t(sign * s1 * e1), _t(b * n),
                                                              size, round_), reach))  # fmt: skip
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            if not rounded:
                _corner_zone(part, corner(s1, s2, t), size, ways=(e1, e2))
                continue
            axis = corner(s1, s2, t) - rounded * (s1 * e1 + s2 * e2)
            part.late.append(Step(f.id, index, inside, RingCorner(_t(axis), _t(n), rounded, 0.0, (sign, 0.0), (0.0, b),
                                                                  size, round_, _t(e1), _quarter(n, e1, s1 * e1 + s2 * e2))))  # fmt: skip


#: How near a ball that rounds where a leaning round side meets its face may be to one the curve bends too tightly for.
_ROLLS = 0.8


def _far_end_rounded(target: Feature, f: Feature, plan: Plan) -> float:
    """How far a leaning item's far end's rounding made before ``f`` comes down its sides."""
    found = 0.0
    for g in plan[: plan.index(f)]:
        if not _draw(g.kind).rounds_edges or g.of != target.id:
            continue
        if g.choices["which"] != "top":  # the edges running down into its joint: Forge rounds the joint only alone, yet
            raise DoesNotFitError(f"{f.id}: {g.id} rounds edges of {target.id} its joint's meet")
        found = max(found, g.sizes[_draw(g.kind).rounding_size])
    return found


def _over_its_face(f: Feature, copy: Copy, host: _Flat, reach: _Foot, high: float, part: _Part, strict: bool) -> None:
    """A leaning item's joint's (or rim's) rounding's room on its face: the box round what the item covers seen square
    to the face, and round the rounding, on the face and clear of the rest there; on a leaning box's side, up to
    ``high`` off it clear of the face that box leans on."""
    mine = min(host.taken, key=lambda foot: fs.dist(foot.at, reach.at) + fs.dist(foot.half, reach.half)
               if all(abs(a - b) <= h for a, b, h in zip(foot.at, reach.at, foot.half, strict=True)) else math.inf)  # fmt: skip
    lo = [min(foot.at[k] - foot.half[k] for foot in (mine, reach)) for k in (0, 1)]
    hi = [max(foot.at[k] + foot.half[k] for foot in (mine, reach)) for k in (0, 1)]
    new = _Foot(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2), ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2), 0.0)
    _keep_clear(f, host, mine, new, strict)
    if strict and host.leans:
        p = _v(copy.point)
        x, y = host.frame.plane(p)
        ends = [p + (reach.at[0] + i * reach.half[0] - x) * host.frame.u + (reach.at[1] + j * reach.half[1] - y) * host.frame.v
                + h * host.normal for i in (-1, 1) for j in (-1, 1) for h in (0.0, high)]  # fmt: skip
        _leaning_side_clear(f, host, ends, part)


def _round_leaning_side(f: Feature, target: Feature, copy: Copy, size: float, part: _Part, host: _Flat | None,
                        plan: Plan, strict: bool, cut: bool = False) -> None:  # fmt: skip
    """Where a leaning boss's or cylinder's side meets its face, or a leaning hole's (``cut``), rounded (edges.md, "A
    leaning item's edges"): what a ball rolled round it leaves of the corner (:class:`OvalRing`), added, or taken.

    The ball rests on the face as far out from the item's axis, ``size`` up
    from the face, as the item's radius and its own, longer along the lean
    by 1 / cos; and up the side, at most ``(size + (R + size) sin) / cos``
    along it, under where it leans over the face.
    """
    if _draw(f.kind).bevels:
        raise DoesNotFitError(f"{f.id}: where {target.id} leaning meets its face is an ellipse, not bevelled yet")
    assert host is not None and copy.lean is not None and target.tilt is not None
    lean = _lean_of(target, host.axes)
    radius = target.sizes["diameter"] / 2
    up = (size + (radius + size) * lean.s) / lean.c
    if cut:
        if not host.uniform:
            raise DoesNotFitError(f"{f.id}: {target.id} leans where the material under its face isn't the same")
        depth = (host.material - radius * lean.s) / lean.c if target.depth is None else part.resolved.get(target.id, target.depth)
    else:
        depth = target.sizes[_draw(target.kind).stand_height] - _far_end_rounded(target, f, plan)
    if up > depth - GAP:
        raise DoesNotFitError(f"{f.id} doesn't fit up {target.id}'s side")
    if size * (1.0 - lean.c) > _ROLLS * radius * lean.c:
        raise DoesNotFitError(f"{f.id}: {target.id}'s foot bends too tightly for it")
    p, n = _v(copy.point), _v(copy.direction)
    sign = -1.0 if cut else 1.0
    ring = OvalRing(copy.point, _t(sign * n), _t(sign * _v(copy.lean)), radius, size)
    out = radius + size
    at = host.frame.plane(p)
    _over_its_face(f, copy, host, _lean_box(lean, (at[0], at[1]), sign * size * lean.tan, out / lean.c, out),
                   size * (1.0 + lean.s), part, strict)  # fmt: skip
    part.late.append(Step(f.id, copy.index, not cut, ring))


def _round_leaning_foot(f: Feature, target: Feature, copy: Copy, size: float, part: _Part, host: _Flat,
                        plan: Plan, strict: bool) -> None:  # fmt: skip
    """Where a leaning box's four sides meet its face, rounded or bevelled (edges.md, "A leaning item's edges"): each a
    straight edge at an angle of its own (:class:`Wedge`), exact but at the foot's corners, zones."""
    assert copy.lean is not None
    lean = _lean_of(target, host.axes)
    above = _far_end_rounded(target, f, plan)
    p, n = _v(copy.point), _v(copy.direction)
    way = lean.in_part(host)
    tilted = lean.c * way - lean.s * n
    side = np.asarray(np.cross(n, way), dtype=np.float64)
    along, across = _own_halves(target, host.axes, lean)
    height = target.sizes[_draw(target.kind).stand_height]
    # Its corners on the face, anticlockwise from above: each of its long edges where it meets the face's plane.
    corners = [p + i * along / lean.c * way + j * across * side for i, j in QUADRANTS]
    outs = (side, -tilted, -side, tilted)  # each side's own way out, from the first corner's to the next's
    round_ = not _draw(f.kind).bevels
    most = size * (1.0 + lean.s) / lean.c  # the farthest any of it reaches from an edge: under where it leans over
    if (height - above - along * lean.tan) * lean.c < most + GAP:
        raise DoesNotFitError(f"{f.id} doesn't fit up {target.id}'s sides")
    for k, out in enumerate(outs):
        start, end = corners[k], corners[(k + 1) % 4]
        length = float(fv.norm(end - start))
        edge = (end - start) / length
        away = np.cross(edge, n)
        away = away if float(fv.matmul(away, out)) > 0 else -away
        rising = np.cross(edge, out)
        rising = rising if float(fv.matmul(rising, n)) > 0 else -rising
        part.late.append(Step(f.id, copy.index, True, Wedge(_t(start), _t(edge), length, _t(away), _t(rising), size, round_),
                              (REACH, REACH)))  # fmt: skip
        _corner_zone(part, start, most, ways=(edge, np.cross(n, edge)))
    at = host.frame.plane(p)
    _over_its_face(f, copy, host, _lean_box(lean, (at[0], at[1]), 0.0, along / lean.c + most, across + most), most, part, strict)


def _round_rod(f: Feature, target: Feature, copy: Copy, which: str, size: float, part: _Part,
               host: _Flat | None, strict: bool, plan: Plan) -> None:  # fmt: skip
    """A rod's rims (cylinder.md, boss.md): ``top`` round its +end, ``bottom`` round its -end, ``both``; a boss's ``joint`` round its foot. Each a ring, exact (a leaning one's joint: :func:`_round_leaning_side`)."""
    if copy.lean is not None and which == "joint":
        _round_leaning_side(f, target, copy, size, part, host, plan, strict)
        return
    round_ = not _draw(f.kind).bevels
    p, n = _v(copy.point), _v(copy.direction)
    far_is_high = n[int(np.argmax(np.abs(n)))] > 0  # by its face's normal: leaning, its side runs as upright
    keep: tuple[Array, Array] | None = None
    if copy.lean is not None:  # leaning (step 5.3): its rim round its far end, square to its lean
        if which != "top":
            raise DoesNotFitError(f"{f.id}: a leaning rod's rim is rounded at its far end only, for now")
        keep = (p, n)  # its face's plane: where its far end dips to it, the rim's rounding stops there
        n = _v(copy.lean)
    r = target.sizes["diameter"] / 2
    height = target.sizes[_draw(target.kind).rod_length]
    side = part.rounds.get((target.id, copy.index, "side"))
    for name, t, b in (("top", height, -1.0), ("bottom", 0.0, 1.0)):
        if which not in (name, "both"):
            continue
        ring = Step(f.id, copy.index, False, RingCorner(_t(p), _t(n), r, t, (-1.0, 0.0), (0.0, b), size, round_))
        part.late.append(ring if keep is None else _kept_open(ring, keep))
        if keep is not None:
            _dipping_rim_zones(part, p + t * n, n, r, keep, size)
        face = part.flats.get(
            (target.id, copy.index, "+end" if name == "top" else "-end")
        )
        if face is not None:
            face.rim = max(face.rim, size)
        if side is not None:
            k = 1 if (name == "top") == far_is_high else 0
            if strict and any(
                (lo < size + GAP) if k == 0 else (hi > side.length - size - GAP)
                for lo, hi in side.standing
            ):
                raise DoesNotFitError(
                    f"{f.id} would round under something standing round {target.id}'s side"
                )
            side.margin = (
                (max(side.margin[0], size), side.margin[1])
                if k == 0
                else (side.margin[0], max(side.margin[1], size))
            )
    if which == "joint":
        assert host is not None
        at = host.frame.plane(p)
        old = host.foot(target, (at[0], at[1]))
        _keep_clear(f, host, old, _Foot(old.at, (r + size, r + size), r + size), strict)
        part.late.append(
            Step(
                f.id,
                copy.index,
                True,
                RingCorner(_t(p), _t(n), r, 0.0, (1.0, 0.0), (0.0, 1.0), size, round_),
            )
        )


#: Points round a leaning rod's rounded rim that :func:`_dipping_rim_zones` asks how near its face's plane they are.
_RIM_ROUND = 720


def _dipping_rim_zones(part: _Part, centre: Array, axis: Array, radius: float, plane: tuple[Array, Array],
                       size: float) -> None:  # fmt: skip
    """Zones where a leaning rod's rounded rim dips to its face's plane: its rounding, kept on the plane's open side,
    ends there against the face, where the round itself is bounded, not given (fillet.md), as where roundings meet.

    Each stretch of the rim within twice the rounding's size of the plane, a box round it a little more than the size
    each way (generated part 6872: a boss leaning 60 degrees, its far rim 0.13 mm under its face, its rounding there
    built otherwise than the truth's, 0.2 mm from where the rim crosses the plane).
    """
    origin, normal = plane
    helper = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 = e1 / float(fv.norm(e1))
    e2 = np.cross(axis, e1)
    turn = 2 * math.pi * np.arange(_RIM_ROUND) / _RIM_ROUND
    rim = centre + radius * (fv.cos(turn)[:, None] * e1 + fv.sin(turn)[:, None] * e2)
    near = np.abs(fv.matmul(rim - origin, normal)) <= 2 * size
    if not near.any():
        return
    reach = _CORNER * size + _ZONE
    if near.all():
        part.zones.append((_t(rim.min(axis=0) - reach), _t(rim.max(axis=0) + reach)))
        return
    # Round the rim from a point not near, each run of near ones a stretch.
    start = int(np.argmin(near))
    order = [(start + k) % _RIM_ROUND for k in range(_RIM_ROUND)]
    run: list[int] = []
    for k in [*order, start]:
        if near[k]:
            run.append(k)
        elif run:
            points = rim[run]
            part.zones.append((_t(points.min(axis=0) - reach), _t(points.max(axis=0) + reach)))
            run = []


def _quarter(n: Array, e1: Array, d: Array) -> tuple[float, float]:
    """The quarter turn about ``n`` round the way ``d``, as angles from ``e1`` anticlockwise about ``n``."""
    angle = fs.atan2(float(fv.matmul(d, np.cross(n, e1))), float(fv.matmul(d, e1)))
    return angle - math.pi / 4, angle + math.pi / 4


def _round_cut(f: Feature, target: Feature, copy: Copy, which: str, size: float, part: _Part, host: _Flat,
               strict: bool) -> None:  # fmt: skip
    """A cut's rims (hole.md, pocket.md): ``top`` its mouth's (an outside edge, taken), ``bottom`` round a pocket's floor (an inside edge, filled). Straight runs and round corners exact; a sharp corner a zone. A leaning hole's: :func:`_round_leaning_side`."""
    if copy.lean is not None:
        if which != "top":
            raise DoesNotFitError(f"{f.id}: the generator rounds a leaning cut's mouth only")
        _round_leaning_side(f, target, copy, size, part, host, (), strict, cut=True)
        return
    round_ = not _draw(f.kind).bevels
    p, n = _v(copy.point), _v(copy.direction)
    depth = host.material if target.depth is None else part.resolved.get(target.id, target.depth)
    if strict and size > depth / 2:
        raise DoesNotFitError(f"{f.id} is too big for the cut it rounds")
    at = host.frame.plane(p)
    circle = _draw(target.kind).round_mouth(target)
    if which == "bottom" and target.depth is None:
        raise DoesNotFitError(f"{f.id}: a pocket through has no floor")
    t, a, b, add = (
        (0.0, 1.0, -1.0, False) if which == "top" else (-depth, -1.0, 1.0, True)
    )
    if circle:
        r = target.sizes["diameter"] / 2
        if which == "bottom" and strict and size > r / 2:
            raise DoesNotFitError(f"{f.id} is too big for the pocket's floor")
        part.late.append(
            Step(
                f.id,
                copy.index,
                add,
                RingCorner(_t(p), _t(n), r, t, (a, 0.0), (0.0, b), size, round_),
            )
        )
    elif (copy.axes is not None and _draw(target.kind).own_outline(target, copy.axes) is not None
          and _draw(target.kind).corners(target, copy.axes) is None):  # fmt: skip
        raise DoesNotFitError(f"{f.id}: the generator doesn't round the rims of a pocket of its own outline")
    elif copy.axes is not None and _draw(target.kind).corners(target, copy.axes) is not None:
        # An outline of straight sides (a hexagon): each side's straight run exact, carried on into its sharp
        # corners, which the definitions bound, zones.
        e1, e2 = _turned_frame(target, host.frame.u, host.frame.v)
        corners = [p + c1 * e1 + c2 * e2 for c1, c2 in _draw(target.kind).corners(target, copy.axes) or ()]
        runs = list(itertools.pairwise([*corners, corners[0]]))
        inradius = min(float(fv.matmul(np.cross(n, q1 - q0), p - q0)) / float(fv.norm(q1 - q0)) for q0, q1 in runs)
        if which == "bottom" and strict and size > inradius / 2:
            raise DoesNotFitError(f"{f.id} is too big for the pocket's floor")
        for q0, q1 in runs:
            along = (q1 - q0) / float(fv.norm(q1 - q0))
            out = np.cross(along, n)  # anticlockwise about n: out of the outline
            part.late.append(Step(f.id, copy.index, add, Corner(_t(q0 + t * n), _t(along), float(fv.norm(q1 - q0)),
                                                                _t(a * out), _t(b * n), size, round_), (REACH, REACH)))  # fmt: skip
            _corner_zone(part, q0 + t * n, size)
    else:
        axes = copy.axes
        assert axes is not None
        e1, e2 = _turned_frame(target, host.frame.u, host.frame.v)  # turned with it, where it is turned
        (h1, h2), rc = _footprint(target, axes)
        if which == "bottom" and strict and (size > min(h1, h2) / 2 or 0 < rc < size):
            # Round a rounded corner, a floor's rounding is no bigger than the corner (its ball can't reach
            # past the corner's axis).
            raise DoesNotFitError(f"{f.id} is too big for the pocket's floor")
        # A corner's ring rounds a rounded corner where the ring is a whole one (on a floor, its radius past the
        # rounding's), and the straight runs end where it starts; else the definitions bound the corner, a zone,
        # and the runs are carried on into it.
        ringed = rc > 0 and (which == "top" or rc > size + 0.2)
        reach = (0.0, 0.0) if ringed else (REACH, REACH)
        for s2 in (-1.0, 1.0):
            if h1 - rc > 1e-9:
                part.late.append(Step(f.id, copy.index, add, Corner(_t(p - (h1 - rc) * e1 + s2 * h2 * e2 + t * n), _t(e1),
                                                                    2 * (h1 - rc), _t(a * s2 * e2), _t(b * n), size, round_), reach))  # fmt: skip
        for s1 in (-1.0, 1.0):
            if h2 - rc > 1e-9:
                part.late.append(Step(f.id, copy.index, add, Corner(_t(p + s1 * h1 * e1 - (h2 - rc) * e2 + t * n), _t(e2),
                                                                    2 * (h2 - rc), _t(a * s1 * e1), _t(b * n), size, round_), reach))  # fmt: skip
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                centre = p + s1 * (h1 - rc) * e1 + s2 * (h2 - rc) * e2 + t * n
                if ringed:
                    part.late.append(Step(f.id, copy.index, add, RingCorner(_t(centre), _t(n), rc, 0.0, (a, 0.0), (0.0, b), size,
                                                                            round_, _t(e1), _quarter(n, e1, s1 * e1 + s2 * e2))))  # fmt: skip
                else:
                    _corner_zone(
                        part, p + s1 * h1 * e1 + s2 * h2 * e2 + t * n, size, rc, (e1, e2)
                    )
    if which == "top":
        # Round a round corner, as far again out; at a sharp one the mouth's two roundings meet in a mitre, and
        # what they take may reach the corner of the box round them.
        old = host.foot(target, (at[0], at[1]))
        grown = old.corner + size if old.corner > 0 else 0.0
        _keep_clear(
            f,
            host,
            old,
            _Foot(old.at, (old.half[0] + size, old.half[1] + size), grown),
            strict,
        )


#: ISO 261's coarse pitches (mm), the generator's own copy: a plain metric size's (thread.md).
COARSE = {
    "M3": 0.5,
    "M4": 0.7,
    "M5": 0.8,
    "M6": 1.0,
    "M8": 1.25,
    "M10": 1.5,
    "M12": 1.75,
}
#: The fine pitches a generated thread may name instead (ISO 261).
FINE = {"M8": 1.0, "M10": 1.25, "M12": 1.25}


def _thread_sizes(f: Feature) -> tuple[float, float]:
    """A thread's nominal diameter and pitch, from its designation (M8, M8x1)."""
    assert f.words is not None
    size, _, named = f.words.partition("x")
    if size not in COARSE:
        raise DoesNotFitError(f"{f.id}: the generator threads M3 to M12, not {f.words}")
    return float(size[1:]), float(named) if named else COARSE[size]


def _thread_on(f: Feature, plan: Plan, part: _Part, strict: bool) -> None:
    """A thread on every copy of its rod (thread.md): over its length from the rod's free end, the ring between the basic profile's minor radius and the rod's taken from what the part must hold (:class:`~forge_eval.truth.Threaded`)."""
    target = next((g for g in plan if g.id == f.of), None)
    if target is None or not _draw(target.kind).threadable:
        raise DoesNotFitError(f"{f.id}: a thread goes on a boss or a cylinder")
    nominal, pitch = _thread_sizes(f)
    radius = target.sizes["diameter"] / 2
    if strict and abs(2 * radius - nominal) > 1e-9:
        raise DoesNotFitError(
            f"{f.id}: an {f.words} thread goes on a rod {nominal:g} mm across"
        )
    whole = target.sizes[_draw(target.kind).rod_length]
    length = f.sizes.get("length", whole)
    if strict and length > whole + 1e-9:
        raise DoesNotFitError(f"{f.id} is longer than {target.id}")
    hand = 1 if f.choices.get("hand", "right") == "right" else -1
    for copy in part.copies.get(target.id, []):
        side = part.rounds.get((target.id, copy.index, "side"))
        if strict and side is not None and side.standing:
            raise DoesNotFitError(f"{f.id}: something stands round {target.id}'s side")
        if strict:
            _threaded_clear(
                f,
                target,
                copy,
                radius - 0.3 * pitch,
                (whole - length, whole),
                pitch,
                part,
            )
        part.late.append(Step(f.id, copy.index, False, Threaded(copy.point, copy.direction, radius, pitch, hand,
                                                                whole - length, whole)))  # fmt: skip


#: How far in from a rod's surface a basic thread's root is, in pitches (ISO 68-1: 5/8 of the sharp triangle's height).
_ROOT = 5 / 8 * math.sqrt(3) / 2


def _threaded_clear(f: Feature, rod: Feature, copy: Copy, rho: float, stretch: tuple[float, float], pitch: float,
                    part: _Part) -> None:  # fmt: skip
    """Nothing but the rod copy's own solid is where its thread's groove goes: points round it ``rho`` from its axis, along the threaded stretch (generated part 886: a boss on one of a row of blocks ran through the next, and the groove would have cut that too); and nothing cut into the rod there, from a wall's width in from the thread's root out."""
    w = _v(copy.direction)
    e1 = _v(unit_of("+" + "xyz"[int(np.argmin(np.abs(w)))]))
    e1 = e1 - (fv.matmul(e1, w)) * w
    e1 /= fv.norm(e1)
    e2 = np.cross(w, e1)
    angles = 2 * math.pi * np.arange(36) / 36
    along = np.linspace(stretch[0] + 0.1 * pitch, stretch[1] - 0.1 * pitch, 24)
    ring = rho * (fv.cos(angles)[:, None] * e1 + fv.sin(angles)[:, None] * e2)
    points = (_v(copy.point) + along[:, None, None] * w + ring[None, :, :]).reshape(
        -1, 3
    )
    # The part as made so far, the rod's own solid left out: its material there is something else's.
    others = tuple(
        s
        for s in (*part.steps, *part.late)
        if (s.item, s.index) != (rod.id, copy.index)
    )
    if np.any(Truth({}, others).inside(points)):
        raise DoesNotFitError(f"{f.id}: something else is where {rod.id}'s thread goes")
    # And the rod's own material is all there, from a wall in from the thread's root out to its crests: nothing
    # is cut into the stretch the thread is cut into (generated part 1574: a letter engraved in a stud's end
    # reached past the root, and its walls stood among the thread's flanks).
    root = rod.sizes["diameter"] / 2 - _ROOT * pitch
    rings = np.linspace(max(root - GAP, 0.25 * root), rho, 5)
    middle = _v(copy.point) + along[:, None, None] * w
    solid = np.concatenate([(middle + r / rho * ring).reshape(-1, 3) for r in rings])
    if not np.all(Truth({}, (*part.steps, *part.late)).inside(solid)):
        raise DoesNotFitError(f"{f.id}: something is cut where {rod.id}'s thread goes")
    part.threads.append((f.id, solid))


def _round_solids(
    steps: list[Step],
) -> list[tuple[str, Array, Array, float, float, float]]:
    """Each step's solid that is a round rod (a disc's prism): its item, a point on its axis and the axis, its radius, and how far along the axis it runs from that point."""
    found = []
    for step in steps:
        s = step.solid.solid if isinstance(step.solid, Kept) else step.solid  # a leaning one's whole rod
        if isinstance(s, Prism) and all(s.rounded) and s.corner >= max(s.half):
            found.append(
                (step.item, _v(s.centre), _v(s.normal), s.corner, s.low, s.high)
            )
    return found


def _cross_cleanly(steps: list[Step]) -> None:
    """Round solids of different items that meet cross cleanly (a :class:`DoesNotFitError` where they don't): their surfaces apart by ``GAP``, or one passing wholly within the other, ``GAP`` in.

    Where two round surfaces meet all but tangentially (two rods of about
    one size crossing, or one just grazing another), their intersection is
    steep to place: a mesh's polygons cross far from where the surfaces do,
    and no deflection their sag gives holds there.
    """
    rods = _round_solids(steps)
    for i, (item1, p1, w1, r1, lo1, hi1) in enumerate(rods):
        for item2, p2, w2, r2, lo2, hi2 in rods[i + 1 :]:
            if item1 == item2:
                continue
            across = np.cross(w1, w2)
            size = float(fv.norm(across))
            gap = p2 - p1
            if size < 1e-9:  # parallel: how far apart the axes are
                d = float(fv.norm(gap - (fv.matmul(gap, w1)) * w1))
                s1, s2 = (
                    (lo1, hi1),
                    (
                        float(fv.matmul(gap, w1)) + lo2 * float(fv.matmul(w1, w2)),
                        float(fv.matmul(gap, w1)) + hi2 * float(fv.matmul(w1, w2)),
                    ),
                )
                overlap = min(max(s1), max(s2)) > max(min(s1), min(s2))
            else:  # crossing: where the axes come nearest
                d = abs(float(fv.matmul(gap, across))) / size
                m = np.array(
                    [[1.0, -float(fv.matmul(w1, w2))], [float(fv.matmul(w1, w2)), -1.0]]
                )
                t1, t2 = fv.solve(
                    m, [float(fv.matmul(gap, w1)), float(fv.matmul(gap, w2))]
                )
                overlap = lo1 - r2 <= t1 <= hi1 + r2 and lo2 - r1 <= t2 <= hi2 + r1
            if not overlap:
                continue
            if abs(r1 - r2) - GAP < d < r1 + r2 + GAP:
                raise DoesNotFitError(f"{item1} and {item2} cross all but tangentially")


def _segment_gap(p1: Array, w1: Array, lo1: float, hi1: float, p2: Array, w2: Array, lo2: float,
                 hi2: float) -> float:  # fmt: skip
    """How near two stretches of line come: ``p1 + s w1`` for ``s`` from ``lo1`` to ``hi1``, and ``p2 + t w2`` for ``t``
    from ``lo2`` to ``hi2`` (unit ``w``): the least distance between them, each end where it is (Ericson, Real-Time
    Collision Detection, 5.1.9)."""
    a, b = p1 + lo1 * w1, p2 + lo2 * w2
    d1, d2 = (hi1 - lo1) * w1, (hi2 - lo2) * w2
    r = a - b
    e1, e2, f = float(fv.matmul(d1, d1)), float(fv.matmul(d2, d2)), float(fv.matmul(d2, r))
    c, cross = float(fv.matmul(d1, r)), float(fv.matmul(d1, d2))
    denominator = e1 * e2 - cross * cross
    s = min(max((cross * f - c * e2) / denominator, 0.0), 1.0) if denominator > 1e-12 * e1 * e2 else 0.0
    t = (cross * s + f) / e2
    if t < 0.0:
        t, s = 0.0, min(max(-c / e1, 0.0), 1.0)
    elif t > 1.0:
        t, s = 1.0, min(max((cross - c) / e1, 0.0), 1.0)
    return float(fv.norm((a + s * d1) - (b + t * d2)))


def _leaning_rods_cross_cleanly(steps: list[Step]) -> None:
    """A leaning rod (a hole's or a boss's, run along its direction: :func:`_on_flat_leaning`) and another item's round
    rod cross cleanly (:func:`_cross_cleanly`), measured between the stretches of their axes each runs along: the
    lines' nearest points may lie far past their ends where they are all but parallel (generated part 134, a hole
    leaning 1 degree beside one drilled from the face across, crossing it all but tangentially along 20 mm), and
    there it is the stretches that come near. A part with nothing leaning has no such rod: it is as it was."""
    leaning = {id(step.solid.solid) for step in steps if isinstance(step.solid, Kept)}
    if not leaning:
        return
    found = []
    for step in steps:
        s = step.solid.solid if isinstance(step.solid, Kept) else step.solid
        if isinstance(s, Prism) and all(s.rounded) and s.corner >= max(s.half):
            found.append((step.item, id(s) in leaning, _v(s.centre), _v(s.normal), s.corner, s.low, s.high))
    for i, (item1, lean1, p1, w1, r1, lo1, hi1) in enumerate(found):
        for item2, lean2, p2, w2, r2, lo2, hi2 in found[i + 1 :]:
            if item1 == item2 or not (lean1 or lean2):
                continue
            d = _segment_gap(p1, w1, lo1, hi1, p2, w2, lo2, hi2)
            if abs(r1 - r2) - GAP < d < r1 + r2 + GAP:
                raise DoesNotFitError(f"{item1} and {item2} cross all but tangentially")


#: How near a round surface may come to another item's flat wall it runs along, either side of it, and be taken
#: as touching it along a line (mm): far above OpenCascade's 1e-4 mm and the 5e-4 mm the sizes are written to.
_TOUCHING = 0.01


def _walls_crossed(plan: Plan, steps: list[Step]) -> None:
    """A round rod of one item and a flat wall of another's prism it runs along are apart, or cross (a :class:`DoesNotFitError` where they touch).

    Tangent to the wall along a stretch they both have, within
    :data:`_TOUCHING`, the rod leaves the part touching itself along a line,
    no solid at all (held-out seed 10849: a hole drilled down from a block's
    top, its side exactly on the wall of a pocket bored in from a boss's
    end). A boss flush with its own host's side is meant (_flushed), and
    stays. A wall a little thicker, or a crossing a little deeper, is a part,
    and is built and judged as such.
    """
    hosts = {f.id: (f.on[0] if f.on else None) for f in plan}
    adds = {step.item: step.add for step in steps}
    rods = _round_solids(steps)
    for step in steps:
        s = step.solid.solid if isinstance(step.solid, Kept) else step.solid  # a leaning one's whole prism
        if isinstance(s, Pushed):  # its straight sides (an arc's touching a rod waits)
            c, walls = _v(s.origin), _pushed_walls(s)
        elif not isinstance(s, Prism) or (all(s.rounded) and s.corner >= max(s.half)):
            continue
        else:
            c, e1, e2, n = (_v(x) for x in (s.centre, s.first, s.second, s.normal))
            h1, h2 = s.half
            across1, across2, along = (e2, -h2, h2), (e1, -h1, h1), (n, s.low, s.high)
            walls = [(e1, h1, across1, along), (e1, -h1, across1, along), (e2, h2, across2, along),
                     (e2, -h2, across2, along), (n, s.low, across2, across1), (n, s.high, across2, across1)]  # fmt: skip
        # An end it may be carried past into air isn't the part's (a keyway's mouth, on the plane touching the rod
        # along the line through its point: slot.md, "Round a side").
        last = len(walls) - 1  # its two ends last: low, then high
        walls = [wall for k, wall in enumerate(walls) if not (k == last - 1 and step.reach[0] > 0)
                 and not (k == last and step.reach[1] > 0)]  # fmt: skip
        for item, p, w, r, lo, hi in rods:
            if item == step.item or (adds.get(item) and hosts.get(item) == step.item):
                continue
            t = np.linspace(lo, hi, 64)
            for a, at, (b1, l1, u1), (b2, l2, u2) in walls:
                # From the wall's plane to the rod's axis:
                away = abs(float(fv.matmul(p - c, a)) - at)
                if abs(float(fv.matmul(w, a))) > 1e-9 or abs(away - r) >= _TOUCHING:
                    continue
                x1 = float(fv.matmul(p - c, b1)) + t * float(fv.matmul(w, b1))
                x2 = float(fv.matmul(p - c, b2)) + t * float(fv.matmul(w, b2))
                if np.any((x1 > l1) & (x1 < u1) & (x2 > l2) & (x2 < u2)):
                    where = f"{step.item}'s wall"
                    raise DoesNotFitError(f"{item} touches {where} along a line")


def _pushed_walls(s: Pushed) -> list[tuple[Array, float, tuple[Array, float, float], tuple[Array, float, float]]]:
    """An outline of straight sides pushed along its normal, as :func:`_walls_crossed` reads a prism's walls: each
    side's way out, and where its plane is along it from the outline's origin; along it, and along the normal, how
    far it runs; then its two ends, as a prism's (the box round its outline, across them)."""
    e1, e2, n = (_v(x) for x in (s.first, s.second, s.normal))
    found = []
    for a, b, centre, *_ in s.outline.pieces():
        if centre is not None:
            continue
        length = fs.dist(a, b)
        d = ((b[0] - a[0]) / length) * e1 + ((b[1] - a[1]) / length) * e2
        out = np.cross(d, n)
        p = a[0] * e1 + a[1] * e2
        at = float(fv.matmul(p, out))
        start = float(fv.matmul(p, d))
        found.append((out, at, (d, start, start + length), (n, s.low, s.high)))
    (l1, l2), (u1, u2) = s.outline.box()
    found += [(n, s.low, (e1, l1, u1), (e2, l2, u2)), (n, s.high, (e1, l1, u1), (e2, l2, u2))]
    return found


#: How far apart the points under a line of letters are looked at, at most (mm), and in how many layers.
_UNDER_STEP = 0.1
_UNDER_LAYERS = 6
#: How far under a line's floor its first layer is: off the floor itself, which is the letters' surface (mm).
_UNDER_OFF = 0.01


def _letters_stand(truth: Truth) -> None:
    """Each line of letters stands on material (a :class:`DoesNotFitError` where it doesn't): ``GAP`` of the part under its ink, under an engraving's floor or an embossed line's foot.

    A letter's inside (an O's, a D's) is held by what is under it alone:
    a cut from another face that breaks into the material there, or all but
    does, leaves it loose, or on a skin too thin to hold (generated part
    2511: a line engraved 1.363 mm into a block's top over round pockets
    from the block's side, their crests 0.53 mm under the top; each D's
    inside came away, the part four solids). The rules each cut is placed
    by keep it within its own face and clear of what is on that face; what
    is under a line, whatever made it, is looked at here: on a grid at most
    0.1 mm apart over the ink's box, in layers from just under the floor to
    ``GAP`` under it, every point in the part.
    """
    from forge_spec.font import CAP_HEIGHT

    for step in truth.steps:
        s = step.solid
        if not isinstance(s, Letters):
            continue
        box = ink_box(s.text, s.height)
        if box is None:
            continue
        (x0, y0), (x1, y1) = box
        middle = line_pieces(s.text)[1] * s.height / CAP_HEIGHT / 2
        u = np.linspace(x0, x1, max(2, math.ceil((x1 - x0) / _UNDER_STEP) + 1)) - middle
        v = (
            np.linspace(y0, y1, max(2, math.ceil((y1 - y0) / _UNDER_STEP) + 1))
            - s.height / 2
        )
        t = s.low - np.linspace(_UNDER_OFF, GAP, _UNDER_LAYERS)
        uu, vv, tt = (a.ravel() for a in np.meshgrid(u, v, t, indexing="ij"))
        way, up, n = (
            np.asarray(w, dtype=np.float64) for w in (s.right, s.up, s.normal)
        )
        points = (
            np.asarray(s.centre)
            + uu[:, None] * way
            + vv[:, None] * up
            + tt[:, None] * n
        )
        air = points[~truth.inside(points)]
        if len(air):
            by = sorted(
                {
                    o.item
                    for o in truth.steps
                    if not o.add and o.solid.contains(air).any()
                }
            )
            raise DoesNotFitError(
                f"{step.item}: what is under its letters is cut into"
                + (f" by {', '.join(by)}" if by else "")
                + ": their insides would come loose"
            )


#: How far past a cut's side the points asked whether it is built are (mm), and how many of them: round it, and
#: through its depth, in layers.
_SIDE_OFF = 0.02
_SIDE_ROUND = 64
_SIDE_LAYERS = 8
#: The least share of them that must be in the part.
_SIDE_BUILT = 0.1
#: How far apart the points round an outline of its own are spread (mm): its arcs followed by chords that short.
_SIDE_STEP = 0.25


def _cuts_sided(plan: Plan, truth: Truth) -> None:
    """Each hole's, pocket's and slot's side is built (a :class:`DoesNotFitError` where it isn't): a tenth at least of points just past it, spread round it and through its depth, in the part.

    Its diameter, its length and width, its place are measured on its side;
    where another cut from another face takes all but none of it (generated
    part 3151: a counterbored hole into a post's side, past its counterbore
    wholly within a pocket cut deep into the post from another side), none
    of it is built, and nothing measures the item. A hole's counterbore
    takes the side by its mouth, and is its own step after the hole's.
    """
    kinds = {f.id: f.kind for f in plan}
    seen: set[tuple[str, int]] = set()
    for step in truth.steps:
        s = step.solid
        kind = kinds.get(step.item)
        if (
            step.add
            or kind is None
            or not _truth(kind).sided
            or not isinstance(s, (Prism, Kept, Pushed))
        ):
            continue
        if (step.item, step.index) in seen:
            continue  # a counterbore, after its hole's own step
        seen.add((step.item, step.index))
        if isinstance(s, Pushed):  # an outline of straight sides (a hexagonal pocket's)
            points = _past_sides(s)
        elif isinstance(s, Kept):  # leaning: its rod's side, where it is kept
            assert isinstance(s.solid, Prism)
            points = _past_side(s.solid)
            height = fv.matmul(points - np.asarray(s.origin), np.asarray(s.normal))
            points = points[(height > s.low) & (height < s.high)]
        else:
            points = _past_side(s)
        if float(np.mean(truth.inside(points))) < _SIDE_BUILT:
            raise DoesNotFitError(
                f"{step.item}'s side is all but nowhere built: what else is cut there takes it"
            )


def _past_sides(s: Pushed) -> Array:
    """Points :data:`_SIDE_OFF` past an outline of lines and arcs pushed along its normal, spread round it (each
    between two of its points the same way along it, carried out square to the chord between them, to whichever side
    is out of it) and through its height."""
    ring = s.outline.followed(_SIDE_STEP)
    found: list[tuple[float, float]] = []
    for (x0, y0), (x1, y1) in itertools.pairwise(ring.tolist()):
        length = fs.dist((x0, y0), (x1, y1))
        if length <= 1e-9:
            continue
        mx, my, dx, dy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / length, (y1 - y0) / length
        out = (mx + _SIDE_OFF * dy, my - _SIDE_OFF * dx)
        found.append(out if not bool(s.outline.inside(np.array([out[0]]), np.array([out[1]]))[0])
                     else (mx - _SIDE_OFF * dy, my + _SIDE_OFF * dx))  # fmt: skip
    u, v = np.array([p[0] for p in found]), np.array([p[1] for p in found])
    t = s.low + (np.arange(_SIDE_LAYERS) + 0.5) / _SIDE_LAYERS * (s.high - s.low)
    first, second, normal = (np.asarray(w, dtype=np.float64) for w in (s.first, s.second, s.normal))
    uu, tt = np.meshgrid(u, t, indexing="ij")
    vv, _ = np.meshgrid(v, t, indexing="ij")
    return np.asarray(np.asarray(s.origin) + uu.reshape(-1, 1) * first + vv.reshape(-1, 1) * second
                      + tt.reshape(-1, 1) * normal, dtype=np.float64)  # fmt: skip


def _past_side(s: Prism) -> Array:
    """Points :data:`_SIDE_OFF` past a prism's side, spread evenly round its outline and through its height."""
    h1, h2 = s.half
    r = s.corner
    # The outline grown by the offset: its four corners' quarter circles (a sharp corner's, the offset's own) in
    # turn, counterclockwise, the straight sides running between them.
    pieces: list[Array] = []
    for k, ((q1, q2), on) in enumerate(zip(QUADRANTS, s.rounded, strict=True)):
        cr = r if on else 0.0
        centre = np.array([q1 * (h1 - cr), q2 * (h2 - cr)])
        a = k * math.pi / 2 + np.linspace(0.0, math.pi / 2, 9)
        pieces.append(
            centre + (cr + _SIDE_OFF) * np.stack([fv.cos(a), fv.sin(a)], axis=1)
        )
    ring = np.concatenate(pieces)
    # Even spacing along the closed polygon.
    closed = np.vstack([ring, ring[:1]])
    lengths = fv.norm(np.diff(closed, axis=0), axis=1)
    at = np.concatenate([[0.0], np.cumsum(lengths)])
    want = np.linspace(0.0, at[-1], _SIDE_ROUND, endpoint=False)
    u = fv.interp(want, at, closed[:, 0])
    v = fv.interp(want, at, closed[:, 1])
    t = s.low + (np.arange(_SIDE_LAYERS) + 0.5) / _SIDE_LAYERS * (s.high - s.low)
    first, second, normal = (
        np.asarray(w, dtype=np.float64) for w in (s.first, s.second, s.normal)
    )
    uu, tt = np.meshgrid(u, t, indexing="ij")
    vv, _ = np.meshgrid(v, t, indexing="ij")
    return (
        np.asarray(s.centre)
        + uu.reshape(-1, 1) * first
        + vv.reshape(-1, 1) * second
        + tt.reshape(-1, 1) * normal
    )


def render(plan: Plan, strict: bool = True) -> Case:
    """The part a plan makes: every copy, the solids in the order made, and the draft; a :class:`DoesNotFitError` if it isn't valid (``strict``)."""
    part = _build(plan, strict)
    if strict:
        late = {f.id for f in plan if not _draw(f.kind).order_rank}  # (made after a rounding, some of them)
        steps = [*part.steps, *(step for step in part.late if step.item in late)]
        _cross_cleanly(steps)
        _leaning_rods_cross_cleanly(steps)
        _walls_crossed(plan, steps)
    truth = Truth(
        {k: tuple(v) for k, v in part.copies.items()},
        (*part.steps, *part.late),
        tuple(part.zones),
        _turned_rows(plan[0].turns) if plan and plan[0].turns else None,
    )
    if strict:
        _letters_stand(truth)
        _cuts_sided(plan, truth)
    names = _names(plan)
    w = Writer()
    drafts = [_draft(f, w, names) for f in sorted(plan, key=lambda f: plan.index(f) if f.listed is None else f.listed)]
    brief, items = w.finish(drafts)
    return Case(plan, brief, items, truth)


def _turned_rows(turns: Sequence[tuple[str, float]]) -> tuple[Vec, Vec, Vec]:
    """The generator's own reckoning of the part turned (schema 1.12): the turn matrix, by rows, of the turns in order,
    each about one of the part's axes through the origin, anticlockwise seen from its + end; quarter turns exact."""
    rows = np.eye(3)
    for about, degrees in turns:
        c, s = _cos_sin(degrees)
        k = "xyz".index(about)
        i, j = (k + 1) % 3, (k + 2) % 3
        one = np.eye(3)
        one[i, i], one[i, j], one[j, i], one[j, j] = c, -s, s, c
        rows = fv.matmul(one, rows)
    first, second, third = ((float(r[0]) + 0.0, float(r[1]) + 0.0, float(r[2]) + 0.0) for r in rows)
    return first, second, third


#: How often the whole part is turned (schema 1.12), from a stream of its own; and how often then by a second turn.
_PART_TURNED, _TURNED_TWICE = 0.12, 0.3


def _part_turned_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then the whole part turned (schema 1.12), from a stream of its own: one turn or two about the part's
    axes, a quarter or half turn, or an angle between, either way."""
    if rng.random() >= _PART_TURNED:
        return
    turns: list[tuple[str, float]] = []
    for _ in range(2 if rng.random() < _TURNED_TWICE else 1):
        about = rng.choice([a for a in "xyz" if not turns or turns[-1][0] != a])
        roll = rng.random()
        degrees = rng.choice((90.0, -90.0, 180.0)) if roll < 0.5 else _q(rng.uniform(5.0, 85.0), 0.5) * rng.choice((1, -1))
        turns.append((about, degrees))
    plan[0] = replace(plan[0], turns=tuple(turns))


def _names_own_axes(item: Mapping[str, Any]) -> bool:
    """Whether a drafted item names its face's axes by the face's own, ``u`` and ``v`` (schema 1.4)."""
    own = {"u", "v"}
    place = item.get("place")
    if isinstance(place, Mapping):
        if own & set(place):
            return True
        for body in (place.get("pattern") or {}).values():
            if any(k.rpartition("_")[2] in own for k in body) or (body.get("axis") or {}).get("choose") in own:
                return True
    return any((item.get(name) or {}).get("choose", " ")[-1] in own
               for name in ("along", "thickness_along", "tilt_towards"))  # fmt: skip


def _option_since(item: Mapping[str, Any]) -> tuple[int, int]:
    """The latest schema version an option an item chooses arrived in (forge_spec.schema, FieldSpec.since)."""
    from forge_spec.schema import KINDS

    spec = KINDS.get(str(item.get("kind")))
    latest = (1, 0)
    for field_spec in spec.fields if spec is not None else ():
        given = item.get(field_spec.name)
        chosen = given.get("choose") if isinstance(given, Mapping) else None
        latest = max(latest, (field_spec.since or {}).get(str(chosen), (1, 0)))
    return latest


def draft_of(items: Iterable[Mapping[str, Any]], name: str = "generated") -> dict[str, Any]:
    """A generated part's draft: its items, in the least schema version that reads them (forge_spec.versions):
    1.19 where an item says what it is made after, or a cut takes the part as it stood, 1.17 where a rounding names edges one by one, 1.16 where an item starts off its face, 1.15 where a cut goes on out of its face, 1.14 where a body goes on behind its face, 1.13 where a body is at its own
    place, 1.12 where the whole part is turned, 1.9 where it chooses an option 1.9 added (a hexagonal pocket), 1.8 where a cut goes through the next face, 1.7 where one goes through everything or up to a face, 1.6 where an
    item is on a ball's surface (place.latitude), 1.5 where a body leans on its face, 1.4 where an item names its face's own axes (u and v), 1.3 where one leans
    on its face (tilt), 1.2 where one is
    turned in it (place.turn), else the first, so a part that does none of these is read, and its spec's digest
    made, as it always was."""
    found = list(items)
    if any("after" in item or (isinstance(item.get("depth"), Mapping) and "as_of" in item["depth"]) for item in found):
        return {"schema_version": "1.19", "name": name, "items": found}  # what it is made after; the part as it stood
    if any(isinstance(item.get("edges"), Mapping) and "every" in item["edges"] for item in found):
        return {"schema_version": "1.18", "name": name, "items": found}  # edges by a rule
    if any(isinstance(item.get("edges"), Mapping) and isinstance(item["edges"].get("which"), list) for item in found):
        return {"schema_version": "1.17", "name": name, "items": found}  # edges named one by one
    if any("start" in item for item in found):
        return {"schema_version": "1.16", "name": name, "items": found}  # where an item starts, off its face
    if any("second" in item and _draw(str(item.get("kind"))).cut_out for item in found):
        return {"schema_version": "1.15", "name": name, "items": found}  # a cut's second direction
    if any("second" in item for item in found):
        return {"schema_version": "1.14", "name": name, "items": found}  # a body's second direction
    if any("at" in item for item in found):
        return {"schema_version": "1.13", "name": name, "items": found}  # a body at its own place
    if any("orientation" in item for item in found):
        return {"schema_version": "1.12", "name": name, "items": found}  # the whole part turned
    if any(_option_since(item) >= (1, 9) for item in found):
        return {"schema_version": "1.9", "name": name, "items": found}  # a hexagonal pocket
    if any(isinstance(item.get("depth"), Mapping) and "through_next" in item["depth"] for item in found):
        return {"schema_version": "1.8", "name": name, "items": found}  # through the next face (item 2b's second step)
    if any(isinstance(item.get("depth"), Mapping) and {"through_all", "up_to"} & set(item["depth"]) for item in found):
        return {"schema_version": "1.7", "name": name, "items": found}  # through everything, up to a face (item 2b)
    if any(isinstance(item.get("place"), Mapping) and "latitude" in item["place"] for item in found):
        return {"schema_version": "1.6", "name": name, "items": found}  # on a ball's surface (item 3b's second step)
    if any("tilt" in item and "kind" in item and _draw(item["kind"]).leans_since >= (1, 5) for item in found):
        return {"schema_version": "1.5", "name": name, "items": found}
    if any(_names_own_axes(item) for item in found):
        return {"schema_version": "1.4", "name": name, "items": found}
    if any("tilt" in item for item in found):
        return {"schema_version": "1.3", "name": name, "items": found}
    if any(isinstance(item.get("place"), Mapping) and "turn" in item["place"] for item in found):
        return {"schema_version": "1.2", "name": name, "items": found}
    return {"spec_format": 1, "name": name, "items": found}


# ----------------------------------------------------------------------
# Choosing a plan
# ----------------------------------------------------------------------
#: How often where something leans meets its face is rounded, after the rest; how often then more than a little.
_LEANING_ROUNDED, _LEANING_LARGE = 0.5, 0.3


def _leaning_rounded_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, last, from a stream of its own (a seed that draws none stays as it was drawn): where what leans
    meets its face rounded, a box's now and then bevelled, and a leaning hole's mouth (edges.md, "A leaning item's
    edges"). Kept only if the part it makes is valid."""
    for target in list(plan):
        if target.tilt is None or target.on is None or rng.random() >= _LEANING_ROUNDED:
            continue
        sets = [which for which in _draw(target.kind).roundable(False) if _meets_its_face(target, which)]
        if not sets:
            continue
        which, most = _draw(target.kind).most_rounding(target, sets[0])
        kind = "chamfer" if not _draw(target.kind).leans_round and rng.random() < 0.25 else "fillet"
        choices = {"which": which}
        if which == "joint":
            choices["where_meets"] = target.on[0]
        for share in (1.0, 0.5, 0.25) if rng.random() < _LEANING_LARGE else (0.25,):
            size = _q(rng.uniform(0.3, max(0.35, share * most)))
            rounding = Feature(f"foot_{target.id}", kind, {_draw(kind).rounding_size: size}, of=target.id, choices=choices)
            try:
                render((*plan, rounding))
            except DoesNotFitError:
                continue
            plan.append(rounding)
            break


#: How often the generator rounds the edges of what it rounds last (:func:`_rounded_last_now_and_then`), and how often
#: by more than a quarter of the most that fits.
_LAST_ROUNDED, _LAST_LARGE = 0.35, 0.4


def _rounded_last_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, from a stream of its own (a seed that draws none stays as it was drawn): the edges of what the
    generator rounded none of at first (``DrawKind.rounded_last``: a tab's, square or round-ended), rounded or bevelled.
    Kept only if the part it makes is valid."""
    for target in list(plan):
        if not _draw(target.kind).rounded_last or target.on is None or rng.random() >= _LAST_ROUNDED:
            continue
        which, most = _draw(target.kind).most_rounding(target, rng.choice(_draw(target.kind).roundable(False)))
        kind = "fillet" if rng.random() < 0.7 else "chamfer"
        choices = {"which": which} | ({"where_meets": target.on[0]} if which == "joint" else {})
        for share in (1.0, 0.5, 0.25) if rng.random() < _LAST_LARGE else (0.25,):
            size = _q(rng.uniform(0.3, max(0.35, share * most)))
            rounding = Feature(f"edge_{target.id}", kind, {_draw(kind).rounding_size: size}, of=target.id, choices=choices)
            try:
                render((*plan, rounding))
            except DoesNotFitError:
                continue
            plan.append(rounding)
            break


#: How often some of a box's edges are rounded one by one, after the rest; how often then first a corner or two it then
#: runs round; and how often by more than a quarter of the most that fits.
_LISTED, _LISTED_ROUND, _LISTED_LARGE = 0.25, 0.4, 0.3


def _listed_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, from a stream of its own (a seed that draws none stays as it was drawn): one to three of a box's
    edges, each named by its two faces (schema 1.17), rounded or bevelled; or one or two of them rounded, and then edges
    that run on round those corners. Each kept only if the part it makes is valid."""
    for target in list(plan):
        if not _draw(target.kind).edges_listed(target) or rng.random() >= _LISTED:
            continue
        if any(x is not None for x in (target.tilt, target.second, target.start)):  # (their edges aren't rounded, for now)
            continue
        truth = render(tuple(plan), strict=False).truth
        assert truth is not None
        copy = truth.copies[target.id][0]
        axes, up = copy.axes or ("x", "y"), _named(_v(copy.direction))
        if {*axes, up[1]} != {*"xyz"}:  # round a side, on a ball or on a cone: its edges aren't rounded, for now
            continue
        down = ("-" if up[0] == "+" else "+") + up[1]
        every = [edge for edge in _box_edges_of("all", axes, up) if target.on is None or down not in edge]
        first = _some_edges(rng, plan, target, rng.sample(every, rng.choice((1, 1, 2, 2, 3))), "some", 0.7)
        if first is None or _draw(first.kind).bevels or rng.random() >= _LISTED_ROUND:
            continue
        mine = {frozenset(pair) for pair in _listed(first.choices["which"])}
        beyond: set[frozenset[str]] = set()
        for corner in sorted(mine, key=sorted):
            a, b = sorted(corner)
            along = next(k for k in "xyz" if k not in (a[1], b[1]))
            for end in rng.sample(("+" + along, "-" + along), rng.choice((1, 2))):
                beyond |= {frozenset({a, end}), frozenset({b, end})}
        beyond = {edge for edge in beyond - mine if edge in every}
        if beyond:
            _some_edges(rng, plan, target, sorted(beyond, key=sorted), "beyond", 0.75, first.sizes["radius"] - 0.25)


#: How often a cut right through the first body stops where that ended, a boss standing over its end made before it; and
#: how often by all there was of it, not the next face.
_AS_IT_STOOD, _ALL_THERE_WAS = 0.15, 0.4


def _as_it_stood_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, after a part's other items, from a stream of its own (a seed that draws none stays as it was drawn): a
    boss on a face of a first body that isn't hollow, and a hole into the face opposite that ends in the plane the boss
    stands on: through the next face, or everything, of the part as it stood before the boss (schema 1.19; sizes.md, "As
    of an item"). As of the first body, or of any item before the boss: the hole meets none of them, or comes out of the
    first body alone all the same. Kept only if the part it makes is valid, and the hole without the boss goes as deep."""
    first = plan[0]
    if rng.random() >= _AS_IT_STOOD or any(_draw(g.kind).hollows and g.of == first.id for g in plan):
        return
    part = _build(tuple(plan), True)
    faces = [(key, face) for key, face in part.flats.items()
             if key[:2] == (first.id, 0) and face.exit is not None and face.exit in part.flats and face.level]  # fmt: skip
    if not faces:
        return
    key, face = rng.choice(sorted(faces, key=lambda one: one[0]))
    assert face.exit is not None
    wide = min(face.half)
    for _ in range(6):
        across = _q(rng.uniform(4.0, max(4.5, min(20.0, 1.2 * wide))))
        d = _q(rng.uniform(1.0, across - 2 * GAP - 0.5))
        at = [rng.uniform(-1.0, 1.0) * max(half - across / 2 - GAP, 0.0) for half in face.half[: len(face.axes)]]
        off = (across - d) / 2 - GAP
        place = {axis: Position("offset", _q(x)) for axis, x in zip(face.axes, at, strict=False)}
        beside = {axis: Position("offset", _q(x + 0.6 * off * rng.uniform(-1.0, 1.0))) for axis, x in zip(face.axes, at, strict=False)}
        k = _next_index(plan)
        boss = Feature(f"i{k}", "boss", {"diameter": across, "height": _q(rng.uniform(2.0, 15.0))}, (first.id, face.exit[2]), place=place)
        nxt = rng.random() >= _ALL_THERE_WAS
        hole = Feature(f"i{k + 1}", "hole", {"diameter": d}, (first.id, key[2]), place=beside, end=End(next=nxt))
        stood = rng.choice([g.id for g in plan if not _draw(g.kind).order_rank and not _draw(g.kind).hollows])
        try:
            alone = _build((*plan, replace(hole, end=End(next=True))), True)
            if abs(alone.outs[hole.id] - face.material) > 1e-9:
                continue
            hole = replace(hole, end=End(next=nxt, as_of=stood))
            render((*plan, boss, hole))
        except DoesNotFitError:
            continue
        plan += [boss, hole]
        return


#: How often a cut is made across a rounded or bevelled edge of a face, after it.
_ACROSS_A_ROUND = 0.35


def _across_a_round_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, after a part's roundings, from a stream of its own (a seed that draws none stays as it was drawn): a
    hole or a pocket into a flat face, over the round or the bevel along one of its edges, made after it (schema 1.19):
    the part's own shape there is the rounded one, less the cut. Kept only if the part it makes is valid."""
    ids = tuple(g.id for g in plan if _draw(g.kind).order_rank and not _with_its_hollow(g, plan))
    if not ids or rng.random() >= _ACROSS_A_ROUND:
        return
    part = _build(tuple(plan), True)
    faces = [(key, face) for key, face in part.flats.items()
             if key[1] == 0 and face.takes and not face.turned and not face.leans and not face.footed and not face.own and face.slant is None
             and face.hollow is None and face.far_of is None
             and ((face.shape == "rect" and max(face.margin) > 2 * _LATE_GAP) or (face.shape == "disc" and face.rim > 2 * _LATE_GAP))]  # fmt: skip
    if not faces:
        return
    for _ in range(8):
        key, face = rng.choice(sorted(faces, key=lambda one: one[0]))
        square = face.shape != "disc" and rng.random() < 0.4
        most = min(12.0, 1.2 * min(face.half))
        sizes = {"diameter": _q(rng.uniform(1.0, max(1.2, most)))}
        half = (sizes["diameter"] / 2,) * 2
        if square:
            sizes = {"length": _q(rng.uniform(1.5, max(2.0, most))), "width": _q(rng.uniform(1.5, max(2.0, most)))}
            half = (sizes["length"] / 2, sizes["width"] / 2)
        if face.shape == "disc":
            out = face.half[0] - half[0] - rng.uniform(_LATE_GAP + 0.01, face.rim)
            turn = math.radians(rng.uniform(0.0, 360.0))
            at = [out * fs.cos(turn), out * fs.sin(turn)]
        else:
            side = rng.choice([n for n in range(4) if face.margin[n] > 2 * _LATE_GAP])
            axis = side // 2
            at = [rng.uniform(-1.0, 1.0) * max(h - mine - _LATE_GAP - 0.01, 0.0) for h, mine in zip(face.half, half, strict=True)]
            at[axis] = (1.0 if side % 2 else -1.0) * (face.half[axis] - half[axis] - rng.uniform(_LATE_GAP + 0.01, face.margin[side]))
        depth = None if rng.random() < 0.4 else _q(rng.uniform(1.0, max(1.5, 0.8 * face.material)))
        candidate = Feature(f"i{_next_index(plan)}", "pocket" if square else "hole", sizes, (key[0], key[2]), depth,
                            {"shape": "rectangle"} if square else {},
                            place={name: Position("offset", _q(x)) for name, x in zip(face.axes, at, strict=True)}, after=ids)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return


#: How often a part's items are listed out of the order they are made in.
_OUT_OF_ORDER = 0.3


def _with_its_hollow(f: Feature, plan: Sequence[Feature]) -> bool:
    """Whether it is made with the body it is of: a hollow, and a hollowed body's own roundings before it."""
    hollowed = {g.of for g in plan if _draw(g.kind).hollows}
    return _draw(f.kind).hollows or (_draw(f.kind).rounds_edges and f.of in hollowed and f.choices.get("which") != "joint")


def _listed_out_of_order(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, last, from a stream of its own (a seed that draws none stays as it was drawn): the draft's items listed
    in an order drawn at random, each made too early so said to be made after the one it should follow (schema 1.19): the
    part is the same. Whether one would be made too early is worked out here, by the order's rule (frame.md): each time
    the earliest listed of those whose own are all made, a rounding or a thread when nothing else can be."""
    if len(plan) < 3 or rng.random() >= _OUT_OF_ORDER:
        return
    late = {f.id for f in plan if _draw(f.kind).order_rank}
    for f in plan:
        if {*f.after} & late:
            late.add(f.id)
    placed = {f.id: k for k, f in enumerate(rng.sample(plan, len(plan)))}
    # A hollowed body's own roundings, and its hollow, are made with it, in the order listed.
    own = [f.id for f in plan if _with_its_hollow(f, plan)]
    placed |= dict(zip(own, sorted(placed[name] for name in own), strict=True))
    rest = [f for f in plan if f.id not in own]
    wanted = [f.id for f in rest if f.id not in late] + [f.id for f in rest if f.id in late]
    after = {f.id: list(f.after) for f in rest}
    while (made := _order_of(rest, placed, after)) != wanted:
        early, first = next((a, b) for a, b in zip(made, wanted, strict=True) if a != b)
        after[early].append(first)
    for k, f in enumerate(plan):
        plan[k] = replace(f, listed=placed[f.id], after=tuple(after.get(f.id, f.after)))


def _order_of(plan: Sequence[Feature], placed: Mapping[str, int], after: Mapping[str, Sequence[str]]) -> list[str]:
    """The order items are made in, listed as ``placed`` says and each made ``after`` what it says (frame.md, "The order the
    part is made in")."""
    waits = {f.id: {name for name in (*_draw(f.kind).acts_on(f), *after[f.id]) if name in after} for f in plan}
    rank = {f.id: _draw(f.kind).order_rank for f in plan}
    made: list[str] = []
    while len(made) < len(plan):
        ready = [name for name, needs in waits.items() if name not in made and needs <= {*made}]
        made.append(min(ready, key=lambda name: (rank[name], placed[name])))
    return made


#: How often a rounding whose edges a rule comes to is drafted by that rule.
_RULED = 0.5


def _ruled_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, from a stream of its own (a seed that draws none stays as it was drawn): a rounding drafted by a rule
    (schema 1.18) that comes to the edges its set names. The part is the same, and what the generator knows of it."""
    for k, f in enumerate(plan):
        if _draw(f.kind).rounds_edges and rng.random() < _RULED:
            rule = _rule_for(f, plan)
            if rule is not None:
                plan[k] = replace(f, rule=rule)


def _rule_for(f: Feature, plan: list[Feature]) -> dict[str, Any] | None:
    """A rule that comes to the edges a rounding's set names, whatever else is on the part; None where this can't say so."""
    target = next(t for t in plan if t.id == f.of)
    which, earlier = f.choices["which"], [g for g in plan[: plan.index(f)] if _draw(g.kind).rounds_edges]
    upright = target.tilt is None and target.second is None and target.start is None and target.at is None
    if not upright or any(_draw(g.kind).hollows and g.of == target.id for g in plan) or (which != "joint" and earlier):
        return None
    if target.on is not None and (target.on[0], 0, target.on[1]) not in _build(tuple(plan), False).flats:
        return None
    if which == "joint" and target.on is not None:
        rounds = {g.of for g in earlier} | {g.choices.get("where_meets") for g in earlier}
        return {"every": "inside", "between": [target.id, target.on[0]]} if not {target.id, target.on[0]} & rounds else None
    if _draw(target.kind).cut_out:
        if which != "top" or target.on is None:
            return None
        return {"every": "outside", "of": [target.id], "round": {"item": target.on[0], "face": target.on[1]}}
    # A box alone, or with nothing on it, through it or by it.
    if {"length", "width", "height"} - {*target.sizes} or which not in ("all", "top", "bottom", "vertical"):
        return None
    others = [g for g in plan if g not in (target, f) and not _draw(g.kind).rounds_edges]
    if len(others) > (0 if target.on is None else 1) or target.pattern is not None:
        return None
    if target.on is None:
        whole: dict[str, Any] = {"every": "outside"}
        sets = {"all": whole, "vertical": {**whole, "along": "z"}, "top": {**whole, "round": {"item": target.id, "face": "+z"}},
                "bottom": {**whole, "round": {"item": target.id, "face": "-z"}}}  # fmt: skip
        return sets[which]
    if which not in ("top", "vertical"):
        return None
    mine: dict[str, Any] = {"every": "outside", "of": [target.id]}
    if which == "top":
        return {**mine, "round": {"item": target.id, "face": target.on[1]}}
    return {**mine, "along": target.on[1][1]}


def _some_edges(rng: random.Random, plan: list[Feature], target: Feature, edges: Sequence[frozenset[str]], name: str,
                rounds: float, most: float = math.inf) -> Feature | None:  # fmt: skip
    """A rounding (``rounds`` of the time; else a bevel) of some of a box's edges, no bigger than ``most``, put after the
    rest where the part it makes is valid; and it, or None."""
    spelled = sorted((a, b) if a[1] < b[1] else (b, a) for a, b in map(sorted, edges))
    which = ",".join(a + b for a, b in sorted(spelled, key=lambda e: (e[0][1], e[1][1], e[0][0], e[1][0])))
    kind = "fillet" if rng.random() < rounds else "chamfer"
    most = min(most, min(v for k, v in target.sizes.items() if k in ("length", "width", "height", "thickness")))
    if most < 0.35:
        return None
    for share in (1.0, 0.5, 0.25) if rng.random() < _LISTED_LARGE else (0.25,):
        size = _q(rng.uniform(0.3, max(0.35, share * most)))
        found = Feature(f"{name}_{target.id}", kind, {_draw(kind).rounding_size: size}, of=target.id, choices={"which": which})
        try:
            render((*plan, found))
        except DoesNotFitError:
            continue
        plan.append(found)
        return found
    return None


def _meets_its_face(target: Feature, which: str) -> bool:
    """Whether an item's edge set is where it meets its face: its joint, or a cut's mouth."""
    return which == "joint" or (which == "top" and _draw(target.kind).cut_out)


def _choose_first(rng: random.Random) -> Feature:
    roll = rng.random()
    if roll < 0.7:
        return Feature("body", "block", {"length": _q(rng.uniform(40, 120)), "width": _q(rng.uniform(30, 90)),
                                         "height": _q(rng.uniform(5, 30))})  # fmt: skip
    if roll < 0.85:
        return Feature(
            "body",
            "cylinder",
            {"diameter": _q(rng.uniform(30, 90)), "length": _q(rng.uniform(10, 50))},
        )
    if roll < 0.93:
        return _choose_pushed(rng)
    return _choose_turned(rng)


def _choose_shell(rng: random.Random, body: Feature) -> Feature:
    """A shell of the first body: sealed, open on a face (a tray, a cup) or on two across from each other, its walls 1 mm thick or more, and now and then a floor of its own."""
    least, opened, across = _draw(body.kind).shell_opening(rng, body)
    sizes_ = {"thickness": _q(rng.uniform(1.0, max(1.2, least / 6)))}
    floored = _draw(body.kind).floor_opposite(body, opened)
    if floored and rng.random() < 0.5:
        sizes_["floor"] = _q(rng.uniform(1.0, max(1.2, across / 5)))
    return Feature("hollow", "shell", sizes_, of=body.id, faces=opened)


def _choose_rounding(rng: random.Random, name: str, target: Feature) -> Feature | None:
    """A rounding (three times in four) or a bevel of one of an item's edge sets, a quarter of the most it could be or less (and 0.3 mm or more)."""
    sets = _draw(target.kind).roundable(target.on is None)
    if not sets or _draw(target.kind).rounded_last:
        return None
    which = rng.choice(sets)
    which, most = _draw(target.kind).most_rounding(target, which)
    fillet = rng.random() < 0.75
    size = _q(rng.uniform(0.3, max(0.35, most / 4)))
    choices = {"which": which}
    if which == "joint":
        assert target.on is not None
        choices["where_meets"] = target.on[0]
    return Feature(name, "fillet" if fillet else "chamfer", {"radius" if fillet else "size": size}, of=target.id,
                   choices=choices)  # fmt: skip


def _round_now_and_then(
    seed: int, k: int | None, target: Feature, plan: list[Feature]
) -> None:
    """Now and then a rounding or a bevel of an item just drawn, from a stream of its own, kept where the part it makes is valid."""
    rng = random.Random(f"forge-eval roundings {seed}" + ("" if k is None else f" {k}"))
    if rng.random() >= _ROUNDED:
        return
    rounding = _choose_rounding(rng, "round_body" if k is None else f"round{k}", target)
    if rounding is None or (target.tilt is not None and _meets_its_face(target, rounding.choices["which"])):
        return  # (where what leans meets its face: _leaning_rounded_now_and_then's)
    try:
        render((*plan, rounding))
    except DoesNotFitError:
        return
    plan.append(rounding)
    # Now and then, a box's vertical edges rounded, the edges round its top (its base, or its joint) too: they
    # follow its rounded corners (edges.md).
    if (
        not _draw(rounding.kind).bevels
        and rounding.choices["which"] == "vertical"
        and rng.random() < 0.4
    ):
        radius = rounding.sizes["radius"]
        if radius < 0.65:
            return
        which = rng.choice(("top", "bottom") if target.on is None else ("top", "joint"))
        size = _q(rng.uniform(0.3, radius - 0.25))
        kind = "fillet" if rng.random() < 0.75 else "chamfer"
        choices = {"which": which}
        if which == "joint":
            assert target.on is not None
            choices["where_meets"] = target.on[0]
        second = Feature(rounding.id + "_also", kind, {_draw(kind).rounding_size: size},
                         of=target.id, choices=choices)  # fmt: skip
        try:
            render((*plan, second))
        except DoesNotFitError:
            return
        plan.append(second)


def _choose_dome(rng: random.Random) -> Feature:
    """A dome as the first body: 30 to 100 mm across."""
    return Feature(
        "body",
        "sphere",
        {"diameter": _q(rng.uniform(30, 100))},
        choices={"portion": "upper_half"},
    )


def _choose_cone(rng: random.Random) -> Feature:
    """A cone as the first body: 20 to 90 mm across its base, 15 to 60 mm long; its top a point one time in eight,
    else narrower or wider than its base (a cup, a funnel, a lamp shade), by 2 mm or more."""
    base = _q(rng.uniform(20, 90))
    roll = rng.random()
    if roll < 0.125:
        top = 0.0
    else:
        top = _q(rng.uniform(0.3, 1.7) * base)
        if abs(top - base) < 2.0:
            top = _q(base + 2.0 if top >= base else base - 2.0)
    return Feature("body", "cone", {"base_diameter": base, "top_diameter": top, "length": _q(rng.uniform(15, 60))})


def _choose_tube(rng: random.Random) -> Feature:
    """A tube as the first body: 30 to 90 mm across, its wall 3 mm or more and no more than 15, 10 to 50 mm long."""
    outer = _q(rng.uniform(30, 90))
    wall = _q(rng.uniform(3, max(3.5, min(15.0, outer / 2 - 6))))
    return Feature("body", "tube", {"outer_diameter": outer, "inner_diameter": _q(outer - 2 * wall),
                                    "length": _q(rng.uniform(10, 50))})  # fmt: skip


def _even(rng: random.Random, lo: float, hi: float) -> float:
    """A size on the 0.002 mm grid: its half is on the 0.001 grid too."""
    return _q(rng.uniform(lo, hi), 0.002)


def _choose_pushed(rng: random.Random) -> Feature:
    """An extrusion as the first body: an L, a T, a plate with round ends, or a plate with a corner rounded and one cut."""
    shape = rng.choice(PUSHED)
    if shape == "L":
        a, b = _q(rng.uniform(40, 100)), _q(rng.uniform(30, 80))
        values = {"a": a, "b": b, "t": _q(rng.uniform(8, min(a, b) / 2.5))}
    elif shape == "T":
        w, h = _even(rng, 40, 100), _even(rng, 30, 80)
        values = {
            "w": w,
            "h": h,
            "t": _even(rng, 8, h / 2.5),
            "s": _even(rng, 8, w / 2.5),
        }
    elif shape == "stadium":
        w = _even(rng, 20, 50)
        values = {"l": _even(rng, w + 10, w + 70), "w": w}
    else:
        a, b = _q(rng.uniform(40, 100)), _q(rng.uniform(30, 80))
        values = {
            "a": a,
            "b": b,
            "r": _q(rng.uniform(3, min(a, b) / 2.5)),
            "c": _q(rng.uniform(3, min(a, b) / 2.5)),
        }
    return Feature(
        "body",
        "extrusion",
        {"length": _q(rng.uniform(6, 30))},
        outline=(shape, tuple(values.items())),
    )


def _choose_turned(rng: random.Random) -> Feature:
    """A revolution as the first body: a flange, a knob with a rounded rim, or a pulley with a groove."""
    shape = rng.choice(TURNED)
    if shape == "flange":
        big = _q(rng.uniform(20, 45))
        rh = _q(rng.uniform(8, big - 4))
        h = _q(rng.uniform(15, 40))
        values = {"rb": _q(rng.uniform(2, rh - 3)) if rng.random() < 0.6 else 0.0, "R": big, "t": _q(rng.uniform(4, h / 2.5)),
                  "rh": rh, "h": h}  # fmt: skip
    elif shape == "knob":
        big = _q(rng.uniform(15, 40))
        c = _q(rng.uniform(1, 4))
        h1 = _q(rng.uniform(4, 15))
        values = {"rs": _q(rng.uniform(3, big - c - 3)), "h1": h1, "R": big, "c": c,
                  "h2": _q(h1 + 2 * c + rng.uniform(3, 15))}  # fmt: skip
    else:
        big = _q(rng.uniform(15, 40))
        h = _even(rng, 10, 30)
        g = _q(rng.uniform(1.5, h / 2 - 2))
        values = {"rb": _q(rng.uniform(2, big - g - 4)), "R": big, "g": g, "h": h}
    return Feature("body", "revolution", {}, outline=(shape, tuple(values.items())))


def _position(rng: random.Random, axis: str, room: float, whole: bool) -> Position:
    """A position along one axis, its distance a fair share of the room there is."""
    mode = rng.choice(["none", "centred", "offset", "offset", "side", "side"])
    if mode in ("none", "centred"):
        return Position(mode)
    if mode == "offset":
        return Position("offset", _q(rng.uniform(-room, room)))
    to = "centre" if whole or rng.random() < 0.5 else "edge"
    return Position(
        "side",
        _q(rng.uniform(GAP + 0.5, max(GAP + 1.0, room))),
        rng.choice(["+", "-"]) + axis,
        to,
    )


def _pattern(rng: random.Random, face: _Flat, size: float) -> Pattern | None:
    a1, a2 = face.axes
    roll = rng.random()
    if roll < 0.45:
        return None
    if roll < 0.62:
        axis = rng.choice(face.axes)
        return Pattern(
            "row",
            {"pitch": _q(size + rng.uniform(1.5, 8))},
            {"count": rng.randint(2, 4)},
            axis,
        )
    if roll < 0.72:
        return Pattern("grid", {f"pitch_{a1}": _q(size + rng.uniform(1.5, 6)), f"pitch_{a2}": _q(size + rng.uniform(1.5, 6))},
                       {f"count_{a1}": rng.randint(1, 3), f"count_{a2}": rng.randint(2, 3)})  # fmt: skip
    if roll < 0.80 and face.shape == "rect":
        # Each copy in its own corner: its inset less than half the face, less its own half size.
        insets = [_q(size / 2 + rng.uniform(1, 5)) for _ in (a1, a2)]
        if all(
            inset < h - size / 2 - GAP
            for inset, h in zip(insets, face.half, strict=True)
        ):
            return Pattern(
                "corners", {f"inset_{a1}": insets[0], f"inset_{a2}": insets[1]}, {}
            )
        return None
    if roll < 0.88:
        return Pattern(
            "rectangle",
            {a1: _q(size + rng.uniform(2, 15)), a2: _q(size + rng.uniform(2, 15))},
            {},
        )
    n = rng.randint(3, 6)
    d = _q(max(size / fs.sin(math.pi / n) + 2, rng.uniform(10, 40)))
    values: dict[str, float] = {"diameter": d}
    if rng.random() < 0.6:
        values["start"] = _q(rng.uniform(0, 90), 0.5)
    return Pattern("circle", values, {"count": n})


def _feature(
    rng: random.Random, k: int, host: str, face: _Flat, standing_ok: bool
) -> Feature:
    """A feature on a flat face, sized from it."""
    small = {
        "ring": (face.half[0] - face.inner) / 2,
        "disc": face.half[0],
        "profile": face.widest,
        "frame": min(face.half[0] - face.mouth[0], face.half[1] - face.mouth[1]),
    }.get(face.shape, min(face.half))
    kind = rng.choice(
        _weighted("flat_weight", "flat_rank", lambda e: standing_ok or e.cut_out)
    )
    sizes: dict[str, float] = {}
    choices: dict[str, str] = {}
    recess = None
    depth: float | None = None
    top = max(1.6, min(12.0, small / 2))
    recess = _draw(kind).draw_on_flat(rng, face, top, sizes, choices)
    if _draw(kind).cut_out:
        if rng.random() < 0.5 and face.exit is not None:
            depth = None
        else:
            least = 0.5
            if recess is not None and recess[0] == "counterbore":
                least += recess[2]
            elif recess is not None:
                least += (
                    (recess[1] - sizes["diameter"])
                    / 2
                    / fs.tan(math.radians(recess[2] / 2))
                )
            depth = _q(rng.uniform(least, max(least + 0.1, face.material - GAP - 0.1)))
    f = Feature(f"i{k}", kind, sizes, (host, face.key[2]), depth, choices, recess)
    (h1, h2), _ = _footprint(f, face.axes)
    size = 2 * max(h1, h2)
    pattern = _pattern(rng, face, size)
    place = {}
    fixed = (
        set(face.axes)
        if pattern is not None and _pattern_draw(pattern.kind).at_the_corners
        else set()
    )
    whole = pattern is not None and _pattern_draw(pattern.kind).round_whole
    for i, axis in enumerate(face.axes):
        if axis not in fixed:
            room = (
                face.half[i] if face.shape in ("rect", "profile", "frame") else face.half[0]
            ) * 0.6
            place[axis] = _position(rng, axis, room, whole)
    if face.shape == "frame" and not fixed:
        # On one of its walls: at its middle across it (shell.md, "The rim").
        i = rng.randrange(2)
        across = (face.half[i] + face.mouth[i]) / 2
        place[face.axes[i]] = Position("offset", _q(across if rng.random() < 0.5 else -across))
    return replace(f, place=place, pattern=pattern)


def _weighted(
    weight: str, rank: str, keep: Callable[[DrawKind], bool] | None = None
) -> list[str]:
    """The kinds a draw chooses among (those ``keep`` keeps), each as many times as its ``weight`` says, in its ``rank``'s order (today's): the list ``rng.choice`` takes, the same for every seed."""
    from .items.draw import DRAW

    entries = sorted(
        (e for e in DRAW.values() if getattr(e, weight) and (keep is None or keep(e))),
        key=lambda e: getattr(e, rank),
    )
    return [e.key for e in entries for _ in range(getattr(e, weight))]


def _standing_new(rng: random.Random, k: int, host: str, face: _Flat) -> Feature:
    """A rib, a cone or a tube standing on a flat face, sized from it: kinds stage 2 didn't draw (docs/V2-stage4.md, 12.2)."""
    small = {
        "ring": (face.half[0] - face.inner) / 2,
        "disc": face.half[0],
        "profile": face.widest,
    }.get(face.shape, min(face.half))
    top = max(1.6, min(12.0, small / 2))
    kind = rng.choice(_weighted("new_weight", "new_rank"))
    choices: dict[str, str] = {}
    sizes = _draw(kind).draw_new(rng, face, top, choices)
    place = {axis: _position(rng, axis, (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.6,
                             False) for i, axis in enumerate(face.axes)}  # fmt: skip
    return Feature(
        f"i{k}", kind, sizes, (host, face.key[2]), None, choices, None, place
    )


def _standing_profiled(rng: random.Random, k: int, host: str, face: _Flat) -> Feature:
    """An extrusion or a revolution standing on a flat face (docs/V2-stage4.md, 12.2): one of the outlines a first body is drawn with, sized from the face."""
    room = {
        "ring": ((face.half[0] - face.inner) / 2,) * 2,
        "disc": (0.7 * face.half[0],) * 2,
        "profile": (face.widest,) * 2,
    }.get(face.shape, face.half)
    if rng.random() < 0.5:
        shape = rng.choice(PUSHED)
        a, b = (_q(2 * h * rng.uniform(0.3, 0.8)) for h in room)
        if shape == "L":
            values = {
                "a": a,
                "b": b,
                "t": _q(rng.uniform(min(a, b) / 6, min(a, b) / 2.5)),
            }
        elif shape == "T":
            w, h = _q(a, 0.002), _q(b, 0.002)
            values = {
                "w": w,
                "h": h,
                "t": _even(rng, h / 6, h / 2.5),
                "s": _even(rng, w / 6, w / 2.5),
            }
        elif shape == "stadium":
            w = _even(rng, 0.4 * b, b)
            values = {"l": _even(rng, w + 1.5, max(w + 1.6, a)), "w": w}
        else:
            values = {"a": a, "b": b, "r": _q(rng.uniform(min(a, b) / 8, min(a, b) / 2.5)),
                      "c": _q(rng.uniform(min(a, b) / 8, min(a, b) / 2.5))}  # fmt: skip
        sizes = {"length": _q(rng.uniform(2, 15))}
        kind = "extrusion"
    else:
        shape = rng.choice(TURNED)
        big = _q(min(room) * rng.uniform(0.3, 0.8))
        if shape == "flange":
            rh, h = _q(rng.uniform(0.3 * big, big - 1.2)), _q(rng.uniform(3, 15))
            values = {"rb": _q(rng.uniform(0.5, rh - 1.5)) if rh > 2.5 and rng.random() < 0.5 else 0.0, "R": big,
                      "t": _q(rng.uniform(1, h / 2.5)), "rh": rh, "h": h}  # fmt: skip
        elif shape == "knob":
            c, h1 = (
                _q(rng.uniform(0.4, max(0.5, min(2.0, big / 4)))),
                _q(rng.uniform(1.5, 8)),
            )
            values = {"rs": _q(rng.uniform(1, big - c - 1.2)), "h1": h1, "R": big, "c": c,
                      "h2": _q(h1 + 2 * c + rng.uniform(1, 8))}  # fmt: skip
        else:
            h = _even(rng, 4, 15)
            g = _q(rng.uniform(0.5, h / 2 - 1))
            values = {
                "rb": _q(rng.uniform(0.5, big - g - 1.5)),
                "R": big,
                "g": g,
                "h": h,
            }
        sizes = {}
        kind = "revolution"
    place = {axis: _position(rng, axis, (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.4,
                             False) for i, axis in enumerate(face.axes)}  # fmt: skip
    return Feature(
        f"i{k}",
        kind,
        sizes,
        (host, face.key[2]),
        place=place,
        outline=(shape, tuple(values.items())),
    )


def _flushed(rng: random.Random, f: Feature, face: _Flat) -> Feature:
    """A box standing flush with one of a face's sides (place.md: 0 from that edge, to its own), or with two (in a corner); a boss so touches them."""
    axes = list(face.axes) if rng.random() < 0.3 else [rng.choice(face.axes)]
    place = dict(f.place)
    for axis in axes:
        place[axis] = Position("side", 0.0, rng.choice(["+", "-"]) + axis, "edge")
    return replace(f, place=place)


def _overhung(rng: random.Random, f: Feature, face: _Flat) -> Feature:
    """A block standing over one of a face's sides (frame.md: a body may overhang the face it stands on): offset along that axis so that it reaches past the edge by a fair share of itself, and stays over the face by more."""
    k = rng.randrange(2)
    axis = face.axes[k]
    half = _footprint(f, face.axes)[0][k]
    past = _q(
        rng.uniform(
            _OVERHANG[0] + 0.1, max(_OVERHANG[0] + 0.2, 0.6 * (2 * half - _OVERHANG[1]))
        )
    )
    sign = rng.choice([-1.0, 1.0])
    return replace(
        f,
        place={
            **f.place,
            axis: Position("offset", _q(sign * (face.half[k] - half + past))),
        },
    )


def _side_standing(rng: random.Random, k: int, host: str, side: _Round) -> Feature:
    """A boss or a post standing round a rod's side (place.md): out along a frame axis, one copy or (one in five) a circle of two or four, placed along the side's axis."""
    tall = _q(rng.uniform(2.0, max(2.5, min(12.0, side.radius))))
    if rng.random() < 0.6:
        kind = "boss"
        sizes = {
            "diameter": _q(
                rng.uniform(2.0, max(2.5, min(side.radius, side.length / 3)))
            ),
            "height": tall,
        }
    else:
        kind = "post"
        sizes = {"length": _q(rng.uniform(2.0, max(2.5, side.radius))),
                 "width": _q(rng.uniform(2.0, max(2.5, side.length / 3))), "height": tall}  # fmt: skip
    pattern = None
    if rng.random() < 0.2:
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 4])})
    pos = _position(rng, side.axis, side.length * 0.25, False)
    return Feature(f"i{k}", kind, sizes, (host, "side"), None, {}, None, {side.axis: pos},
                   rng.choice([0.0, 90.0, 180.0, 270.0]), pattern)  # fmt: skip


#: How often a boss or a post drawn standing round a rod's side is put at any angle round it (item 3b's first step).
_ANGLED = 0.5


def _angled_now_and_then(rng: random.Random, f: Feature) -> Feature | None:
    """Now and then a boss or a post standing round a rod's side at any angle round it, on a half-degree grid, and now
    and then a circle of three, five or six of them (item 3b's first step), from a stream of its own; None when it is
    left as drawn (at 0, 90, 180 or 270 degrees)."""
    if rng.random() >= _ANGLED:
        return None
    angle = _q(rng.uniform(0.0, 360.0), 0.5)
    pattern = Pattern("circle", {}, {"count": rng.choice([3, 5, 6])}) if rng.random() < 0.3 else f.pattern
    return replace(f, angle=angle, pattern=pattern)


#: How often a single hole drawn round a rod's side is a row of them along it instead (place.md, "On a round side").
_SIDE_ROWS = 0.25


def _row_now_and_then(rng: random.Random, f: Feature, side: _Round) -> Feature | None:
    """Now and then, from a stream of its own, a single hole round a rod's side made a row of two to four along the
    side's axis, its pitch its diameter and a little more; None where it isn't (a seed that draws none stays as it
    was)."""
    if rng.random() >= _SIDE_ROWS or f.pattern is not None or f.end is not None or side.half is not None:
        return None
    count = rng.choice([2, 3, 4])
    pitch = _q(f.sizes["diameter"] + rng.uniform(GAP + 0.5, 6.0))
    return replace(f, pattern=Pattern("row", {"pitch": pitch}, {"count": count}, side.axis))


def _side_hole(rng: random.Random, k: int, host: str, side: _Round) -> Feature:
    r = _q(rng.uniform(0.75, max(0.8, min(side.radius / 2.5, side.length / 6))))
    depth = None if rng.random() < 0.5 else _q(rng.uniform(0.5, side.radius * 0.8))
    pattern = None
    if (
        depth is not None and rng.random() < 0.4
    ):  # through, copies of one size would touch at the axis
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4, 6])})
    pos = _position(rng, side.axis, side.length * 0.25, False)
    return Feature(f"i{k}", "hole", {"diameter": _q(2 * r)}, (host, "side"), depth, {}, None,
                   {side.axis: pos}, _q(rng.uniform(0, 359), 0.5), pattern)  # fmt: skip


@cache
def _letters() -> tuple[str, ...]:
    """The letters a generated line is drawn from: the font's that have ink (a space goes only within a line)."""
    from forge_spec.font import ADVANCES
    from forge_spec.problems import clean_text

    return tuple(
        sorted(ch for ch in ADVANCES if ink_box(ch, 1.0) is not None and clean_text(ch))
    )


def _text(rng: random.Random, k: int, host: str, face: _Flat) -> Feature:
    """A line of 1 to 8 letters engraved or embossed on a flat face, a capital 3 to 10 mm tall and no taller than a fifth of the face's narrower way."""
    # Mostly capitals and figures, as most lettering is; now and then any letter the font has.
    letters = (
        _letters()
        if rng.random() < 0.3
        else tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    )
    count = rng.randint(1, 8)
    words = "".join(rng.choice(letters) for _ in range(count))
    if count >= 3 and rng.random() < 0.3:  # a space within the line, never at its ends
        at = rng.randint(1, count - 2)
        words = words[:at] + " " + words[at + 1 :]
    narrow = min(face.half) if face.shape in ("rect", "profile") else face.half[0]
    height = _q(rng.uniform(3.0, max(3.0, min(10.0, 0.4 * narrow))))
    engraved = rng.random() < 0.6
    most = max(0.3, min(1.5, face.material - GAP - 0.1)) if engraved else 1.5
    depth = _q(rng.uniform(0.3, most))
    place = {axis: _position(rng, axis, (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.3,
                             False) for i, axis in enumerate(face.axes)}  # fmt: skip
    return Feature(f"i{k}", "text", {"height": height, "depth": depth}, (host, face.key[2]), None,
                   {"mode": "engrave" if engraved else "emboss"}, None, place, words=words)  # fmt: skip


def _stud(rng: random.Random, k: int, host: str, face: _Flat) -> list[Feature]:
    """A threaded stud: a boss of a metric size standing on a flat face, and its thread (M3 to M12, coarse or now and then fine, either hand, over its whole height or part of it)."""
    size = rng.choice(sorted(COARSE, key=lambda m: float(m[1:])))
    fine = size in FINE and rng.random() < 0.25
    pitch = FINE[size] if fine else COARSE[size]
    height = _q(rng.uniform(max(4.0, 4 * pitch), 20.0))
    place = {axis: _position(rng, axis, (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.3,
                             False) for i, axis in enumerate(face.axes)}  # fmt: skip
    boss = Feature(
        f"i{k}",
        "boss",
        {"diameter": float(size[1:]), "height": height},
        (host, face.key[2]),
        place=place,
    )
    length = (
        {} if rng.random() < 0.4 else {"length": _q(rng.uniform(3 * pitch, height))}
    )
    thread = Feature(f"i{k + 1}", "thread", length, None, None, {"hand": "right" if rng.random() < 0.75 else "left"},
                     words=f"{size}x{pitch:g}" if fine else size, of=boss.id)  # fmt: skip
    return [boss, thread]


def _lettering(rng: random.Random, k: int, host: str, face: _Flat) -> list[Feature]:
    return [_text(rng, k, host, face)]


#: How often a generated part is lettered (one line, on a face of any item that takes things), and how often it has a threaded stud.
_LETTERED = 0.3
_STUDDED = 0.2


def _decorate(seed: int, plan: list[Feature], tries: int) -> None:
    """Items drawn after a part's others, from a stream of their own (so a seed's other items stay as they were drawn): a line of letters, a threaded stud, now and then.

    Each is placed on the part as made, clear of what is there, and kept
    only if the part it makes is valid.
    """
    rng = random.Random(f"forge-eval decorations {seed}")
    turns = random.Random(f"forge-eval decorations turned {seed}")
    lettered, studded = rng.random() < _LETTERED, rng.random() < _STUDDED
    for wanted, draw in ((studded, _stud), (lettered, _lettering)):
        if not wanted:
            continue
        part = _build(tuple(plan), True)
        # Not on a turned item's far face: what goes there is drawn from a stream of its own (_onto_turned).
        hosts = sorted(key for key, face in part.flats.items()
                       if key[1] == 0 and not face.turned and face.shape != "frame" and not face.own and face.takes)  # a rim's: _onto_rim
        for _ in range(tries if hosts else 0):
            key = rng.choice(hosts)
            candidates = draw(rng, _next_index(plan), key[0], part.flats[key])
            # A line of letters turned in its face now and then: tried first, and where it doesn't fit, as drawn.
            turned = [_turned_now_and_then(turns, c, part.flats[key]) if draw is _lettering else None
                      for c in candidates]  # fmt: skip
            if any(t is not None for t in turned):
                chosen = [t or c for t, c in zip(turned, candidates, strict=True)]
                try:
                    render((*plan, *chosen))
                except DoesNotFitError:
                    pass
                else:
                    plan.extend(chosen)
                    break
            try:
                render((*plan, *candidates))
            except DoesNotFitError:
                continue
            plan.extend(candidates)
            break


def _next_index(plan: list[Feature]) -> int:
    """The number of the next item's id: one past the greatest drawn (``i0``, ``i1``, ...; some numbers drawn found no place)."""
    return 1 + max(
        (int(f.id[1:]) for f in plan if f.id[:1] == "i" and f.id[1:].isdigit()),
        default=-1,
    )


#: How often the first body is a tube, or a dome; how often an item is a rib, a cone, a tube or a sphere standing
#: on a flat face, or (when it is none of those) an extrusion or a revolution; how often a first body that can
#: be is hollowed.
_TUBES = 0.08
_DOMES = 0.04
_CONES = 0.05
_NEW_STANDING = 0.12
_PROFILED = 0.07
_SHELLED = 0.15
#: How often a single block or post standing on a rectangle stands flush with one of its sides, or two (a corner).
_FLUSH = 0.25
#: How often a single block standing on a rectangle (and not flush with it) overhangs one of its sides.
_OVERHUNG = 0.35
#: How often a single boss standing on a rectangle touches one of its sides, or two (in a corner).
_TANGENT = 0.15
#: How often what is drawn round a rod's side is a boss or a post standing round it, not a hole.
_AROUND = 0.35
#: How often an item that can be (a box, a rod, a plain hole or pocket on a flat face) has an edge set rounded.
_ROUNDED = 0.15


def generate(seed: int, size: int = 6, tries: int = 12) -> Case:
    """A valid random part of up to ``size`` items besides its first body (and, now and then, a line of letters), from ``seed``."""
    rng = random.Random(seed)
    first = _choose_first(rng)
    # Kinds stage 2 didn't draw, chosen from a stream of their own: a seed they don't choose stays as it was.
    other = random.Random(f"forge-eval first bodies {seed}")
    roll = other.random()
    if roll < _TUBES:
        first = _choose_tube(other)
    elif roll < _TUBES + _DOMES:
        first = _choose_dome(other)
    elif roll < _TUBES + _DOMES + _CONES:
        first = _choose_cone(other)
    plan: list[Feature] = [first]
    # Its own roundings are made before its hollow (frame.md): drawn first, and a shell must agree with them.
    _round_now_and_then(seed, None, first, plan)
    hollowed = random.Random(f"forge-eval shells {seed}")
    # A block whose vertical edges are rounded or bevelled is hollowed half the time: its walls follow them.
    rounded = any(
        _draw(f.kind).rounds_edges and f.choices.get("which") == "vertical"
        for f in plan
    )
    if _draw(first.kind).openable and hollowed.random() < (
        0.5 if rounded else _draw(first.kind).shelled or _SHELLED
    ):
        shell = _choose_shell(hollowed, first)
        try:
            render((*plan, shell))
            plan.append(shell)
        except DoesNotFitError:
            pass
    for k in range(size):
        part = _build(tuple(plan), True)
        slot = random.Random(f"forge-eval items {seed} {k}")
        new = slot.random() < _NEW_STANDING
        profiles = random.Random(f"forge-eval profiles {seed} {k}")
        flush = random.Random(f"forge-eval flush {seed} {k}")
        hang = random.Random(f"forge-eval overhang {seed} {k}")
        touch = random.Random(f"forge-eval tangent {seed} {k}")
        around = random.Random(f"forge-eval round standing {seed} {k}")
        rows = random.Random(f"forge-eval side rows {seed} {k}")
        turns = random.Random(f"forge-eval turns {seed} {k}")
        leans = random.Random(f"forge-eval leans {seed} {k}")
        onto = random.Random(f"forge-eval turned faces {seed} {k}")
        spells = random.Random(f"forge-eval own axes {seed} {k}")
        angling = random.Random(f"forge-eval round angles {seed} {k}")
        outlined = not new and profiles.random() < _PROFILED
        if _onto_round_floor(random.Random(f"forge-eval round floors {seed} {k}"), k, plan, part):
            continue  # a hole into a pocket's floor round a rod's side (revision 28, step 4)
        if _onto_turned(onto, k, plan, part, len(plan) < size, random.Random(f"forge-eval profiles turned {seed} {k}")):
            # Right through what stands on a ball or a cone now and then (revision 28, step 4), from a stream of its own.
            _through_far_now_and_then(random.Random(f"forge-eval through curved far {seed} {k}"), len(plan) - 1, plan,
                                      part)  # fmt: skip
            # Through the next face now and then (item 2b's third step), from a stream of its own.
            _next_now_and_then(random.Random(f"forge-eval through next round {seed} {k}"), len(plan) - 1, plan, part)
            _everything_now_and_then(random.Random(f"forge-eval through everything round {seed} {k}"), len(plan) - 1,
                                     plan, part)  # fmt: skip
            continue
        if _onto_ball(random.Random(f"forge-eval on balls {seed} {k}"), k, plan, part, len(plan) < size):
            # Through the next face now and then (item 2b's third step), from a stream of its own.
            _next_now_and_then(random.Random(f"forge-eval through next round {seed} {k}"), len(plan) - 1, plan, part)
            _everything_now_and_then(random.Random(f"forge-eval through everything round {seed} {k}"), len(plan) - 1,
                                     plan, part)  # fmt: skip
            _curved_up_to_now_and_then(random.Random(f"forge-eval up to round {seed} {k}"), len(plan) - 1, plan)
            # Right through a dome now and then (revision 28, step 4), from a stream of its own.
            _right_through_now_and_then(random.Random(f"forge-eval through domes {seed} {k}"), len(plan) - 1, plan,
                                       _THROUGH_DOME)  # fmt: skip
            # A pocket in a blind hole's place now and then (revision 28, step 4's twenty-third part); a slot (its
            # twenty-seventh).
            _pocket_now_and_then(random.Random(f"forge-eval pockets on balls {seed} {k}"), len(plan) - 1, plan)
            _slot_now_and_then(random.Random(f"forge-eval slots on balls {seed} {k}"), len(plan) - 1, plan, part)
            # A rib or a tab in a post's place now and then (its twenty-ninth part).
            _rib_now_and_then(random.Random(f"forge-eval ribs on balls {seed} {k}"), len(plan) - 1, plan, part)
            # A block in a post's place, a cylinder in a boss's, now and then (its thirtieth part).
            _body_now_and_then(random.Random(f"forge-eval blocks on balls {seed} {k}"), len(plan) - 1, plan)
            continue
        if _onto_cone(random.Random(f"forge-eval on cones {seed} {k}"), k, plan, part, len(plan) < size):
            _next_now_and_then(random.Random(f"forge-eval through next round {seed} {k}"), len(plan) - 1, plan, part)
            _everything_now_and_then(random.Random(f"forge-eval through everything round {seed} {k}"), len(plan) - 1,
                                     plan, part)  # fmt: skip
            _curved_up_to_now_and_then(random.Random(f"forge-eval up to round {seed} {k}"), len(plan) - 1, plan)
            # Right through it now and then (revision 28, step 4), from a stream of its own.
            _right_through_now_and_then(random.Random(f"forge-eval through cones {seed} {k}"), len(plan) - 1, plan)
            # A pocket in a blind hole's place now and then (revision 28, step 4's twenty-fourth part); a slot (its
            # twenty-seventh).
            _pocket_now_and_then(random.Random(f"forge-eval pockets on cones {seed} {k}"), len(plan) - 1, plan)
            _slot_now_and_then(random.Random(f"forge-eval slots on cones {seed} {k}"), len(plan) - 1, plan, part)
            _rib_now_and_then(random.Random(f"forge-eval ribs on cones {seed} {k}"), len(plan) - 1, plan, part)
            _body_now_and_then(random.Random(f"forge-eval blocks on cones {seed} {k}"), len(plan) - 1, plan)
            continue
        if _onto_end(random.Random(f"forge-eval on round ends {seed} {k}"), k, plan, part, len(plan) < size,
                     random.Random(f"forge-eval cut round ends {seed} {k}")):  # fmt: skip
            # Right through it now and then (revision 28, step 4), from a stream of its own.
            _right_through_now_and_then(random.Random(f"forge-eval through round ends {seed} {k}"), len(plan) - 1,
                                        plan, _THROUGH_END)  # fmt: skip
            continue
        if _onto_leaning(random.Random(f"forge-eval leaning faces {seed} {k}"), k, plan, part, len(plan) < size):
            # Right through it now and then (revision 26, item 5), from a stream of its own.
            _through_leaning_now_and_then(random.Random(f"forge-eval through leaning far faces {seed} {k}"),
                                          len(plan) - 1, plan)  # fmt: skip
            _next_now_and_then(random.Random(f"forge-eval through next round {seed} {k}"), len(plan) - 1, plan, part)
            _everything_now_and_then(random.Random(f"forge-eval through everything round {seed} {k}"), len(plan) - 1,
                                     plan, part)  # fmt: skip
            continue
        if _onto_leaning_side(random.Random(f"forge-eval leaning sides {seed} {k}"), k, plan, part, len(plan) < size,
                              random.Random(f"forge-eval standing round leaning sides {seed} {k}")):  # fmt: skip
            _next_now_and_then(random.Random(f"forge-eval through next round {seed} {k}"), len(plan) - 1, plan, part)
            _everything_now_and_then(random.Random(f"forge-eval through everything round {seed} {k}"), len(plan) - 1,
                                     plan, part)  # fmt: skip
            continue
        if _onto_rim(random.Random(f"forge-eval box rims {seed} {k}"), k, plan, part, len(plan) < size):
            continue
        if _onto_mouth(random.Random(f"forge-eval round mouths {seed} {k}"), k, plan, part):
            continue
        if _onto_keyway(random.Random(f"forge-eval keyways {seed} {k}"), k, plan, part,
                        random.Random(f"forge-eval keyway ends {seed} {k}"),
                        random.Random(f"forge-eval round pockets {seed} {k}"),
                        random.Random(f"forge-eval slots round {seed} {k}"),
                        random.Random(f"forge-eval outlined round pockets {seed} {k}")):  # fmt: skip
            continue
        if _onto_bore(random.Random(f"forge-eval bores {seed} {k}"), k, plan, part,
                      random.Random(f"forge-eval bore keyways {seed} {k}")):  # fmt: skip
            continue
        if _onto_footed_side(random.Random(f"forge-eval footed sides {seed} {k}"), k, plan, part):
            continue  # blind or right through: through the next face or everything waits (generated part 2231)
        if _onto_footed_round(random.Random(f"forge-eval footed rounds {seed} {k}"), k, plan, part):
            continue
        if _onto_nut_trap(random.Random(f"forge-eval nut traps {seed} {k}"), k, plan, part):
            continue
        if _onto_outlined_pocket(random.Random(f"forge-eval outlined pockets {seed} {k}"), k, plan, part):
            continue
        before = len(plan)
        for _ in range(tries):
            # A turned item's far face takes things from a stream of its own (_onto_turned): a seed whose items
            # turn nothing, or put nothing on such a face, stays as it was drawn.
            hosts = [key for key, face in part.flats.items()
                     if key[1] == 0 and not face.turned and not face.footed and face.shape != "frame" and not face.own and face.takes] + [
                key for key, side in part.rounds.items() if key[1] == 0 and not side.leans and not side.footed
            ]
            if not hosts:  # a dome open underneath: nothing takes anything
                break
            key = rng.choice(hosts)
            standing_ok = _hosts_standing(part, key[0]) and len(plan) < size
            turned = leaned = None
            if key in part.rounds:
                candidate = _side_hole(rng, k, key[0], part.rounds[key])
                # Now and then a row of them along the side, from a stream of its own: tried first, as drawn else.
                row = _row_now_and_then(rows, candidate, part.rounds[key])
                if standing_ok and around.random() < _AROUND:
                    candidate = _side_standing(around, k, key[0], part.rounds[key])
                    # A block or a cylinder now and then, from a stream of its own (revision 28, step 4's thirtieth
                    # part).
                    candidate = _round_body_now_and_then(random.Random(f"forge-eval bodies round sides {seed} {k}"),
                                                         candidate)  # fmt: skip
                    # At any angle round it now and then, from a stream of its own (item 3b's first step): tried
                    # first, and where it doesn't fit, as drawn.
                    turned = _angled_now_and_then(angling, candidate)
                else:
                    turned = row
            else:
                candidate = _feature(rng, k, key[0], part.flats[key], standing_ok)
                # Flush with a side, over one or touching one, it isn't turned: it is placed by that side.
                plain = True
                if (
                    _draw(candidate.kind).drawn_flush
                    and candidate.pattern is None
                    and part.flats[key].shape == "rect"
                    and flush.random() < _FLUSH
                ):
                    candidate = _flushed(flush, candidate, part.flats[key])
                    plain = False
                elif (
                    _draw(candidate.kind).drawn_overhung
                    and candidate.pattern is None
                    and part.flats[key].shape == "rect"
                    and hang.random() < _OVERHUNG
                ):
                    candidate = _overhung(hang, candidate, part.flats[key])
                    plain = False
                elif (
                    _draw(candidate.kind).drawn_tangent
                    and candidate.pattern is None
                    and part.flats[key].shape == "rect"
                    and touch.random() < _TANGENT
                ):
                    candidate = _flushed(touch, candidate, part.flats[key])
                    plain = False
                # Drawn as stage 2 would, then one of the new kinds in its place.
                if new and standing_ok:
                    candidate = _standing_new(slot, k, key[0], part.flats[key])
                    plain = True
                elif outlined and standing_ok:
                    candidate = _standing_profiled(profiles, k, key[0], part.flats[key])
                # Turned in its face now and then, from a stream of its own: tried first, and where it
                # doesn't fit, the item as drawn (a seed that turns nothing stays as it was drawn).
                if plain:
                    turned = _turned_now_and_then(turns, candidate, part.flats[key])
                    # Leaning on its face now and then, from a stream of its own (turned too, where it is): tried
                    # before the rest, and where it doesn't fit, as it would be without it.
                    leaned = _leaned_now_and_then(leans, turned or candidate, part.flats[key])
            if leaned is not None:
                try:
                    render((*plan, leaned))
                except DoesNotFitError:
                    leaned = None
                else:
                    plan.append(leaned)
                    _round_now_and_then(seed, k, leaned, plan)  # its far end's edges leaned with it (edges.md)
                    break
            if turned is not None:
                try:
                    render((*plan, turned))
                except DoesNotFitError:
                    turned = None
                else:
                    plan.append(turned)
                    _round_now_and_then(seed, k, turned, plan)  # its edges turned with it (edges.md)
                    break
            try:
                render((*plan, candidate))
            except DoesNotFitError:
                continue
            plan.append(candidate)
            _round_now_and_then(seed, k, candidate, plan)
            break
        _spelled_now_and_then(spells, plan, part)
        if len(plan) > before:
            _ended_now_and_then(random.Random(f"forge-eval ends {seed} {k}"), before, plan, part)
            _next_now_and_then(random.Random(f"forge-eval through next {seed} {k}"), before, plan, part)
            # Round a side, through everything now and then (item 2b's third step), from a stream of its own.
            _everything_now_and_then(random.Random(f"forge-eval through everything round {seed} {k}"), before, plan,
                                     part)  # fmt: skip
            _curved_up_to_now_and_then(random.Random(f"forge-eval up to round {seed} {k}"), before, plan)
            _hollowed_now_and_then(seed, k, plan[before], plan, part)
    _decorate(seed, plan, tries)
    # A pin through a plate now and then (schema 1.14), after the rest: a seed that draws none stays as it was drawn.
    pins = random.Random(f"forge-eval pins {seed}")
    if pins.random() < _PIN:
        _onto_pin(pins, _next_index(plan), plan, _build(tuple(plan), True))
    # A hole through a plate and the boss over it now and then (schema 1.15), after the rest, so too.
    holes = random.Random(f"forge-eval out through {seed}")
    if holes.random() < _OUT_THROUGH:
        _onto_out_through(holes, plan)
    # A hole's mouth out of its face, or a pin sunk into it, now and then (schema 1.16), after the rest, so too.
    _started_now_and_then(random.Random(f"forge-eval starts {seed}"), plan)
    _at_its_place_now_and_then(random.Random(f"forge-eval at its own place {seed}"), plan)
    _leaning_rounded_now_and_then(random.Random(f"forge-eval leaning roundings {seed}"), plan)
    _rounded_last_now_and_then(random.Random(f"forge-eval last roundings {seed}"), plan)
    _listed_now_and_then(random.Random(f"forge-eval listed edges {seed}"), plan)
    _as_it_stood_now_and_then(random.Random(f"forge-eval as it stood {seed}"), plan)
    _ruled_now_and_then(random.Random(f"forge-eval edges by a rule {seed}"), plan)
    _across_a_round_now_and_then(random.Random(f"forge-eval across a round {seed}"), plan)
    _part_turned_now_and_then(random.Random(f"forge-eval part turned {seed}"), plan)
    _listed_out_of_order(random.Random(f"forge-eval order {seed}"), plan)
    return render(tuple(plan))


#: How often a body at its own place crosses the first body (schema 1.13), from a stream of its own; how often it is
#: a block (else a cylinder); how often it is turned; and how many tries it gets to fit.
_AT_ITS_PLACE, _AT_BLOCK, _AT_TURNED, _AT_TRIES = 0.1, 0.6, 0.5, 8


def _at_its_place_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then a body at its own place (schema 1.13), last, from a stream of its own (a seed that draws none stays
    as it was drawn): a block or a cylinder crossing the first body, its point within the box round it, now and then
    turned (a quarter turn or an angle between, about any axis). It is kept only if the part it makes is valid
    (:func:`_at_its_place`)."""
    if rng.random() >= _AT_ITS_PLACE:
        return
    part = _build(tuple(plan), True)
    made = [step for step in part.steps if step.item == plan[0].id and step.add]
    if not made:
        return
    lo = np.min([bounds(step.solid)[0] for step in made], axis=0)
    hi = np.max([bounds(step.solid)[1] for step in made], axis=0)
    n = sum(1 for f in plan if f.at is not None)
    for _ in range(_AT_TRIES):
        reach = float(np.max(hi - lo))
        if rng.random() < _AT_BLOCK:
            body = Feature(f"cross{n + 1}", "block", {"length": _q(rng.uniform(0.3, 1.0) * reach, 0.5),
                                                      "width": _q(rng.uniform(4.0, 20.0), 0.5),
                                                      "height": _q(rng.uniform(4.0, 20.0), 0.5)})  # fmt: skip
        else:
            body = Feature(f"cross{n + 1}", "cylinder", {"diameter": _q(rng.uniform(4.0, 20.0), 0.5),
                                                         "length": _q(rng.uniform(0.3, 1.0) * reach, 0.5)})  # fmt: skip
        point = tuple(_q(rng.uniform(lo[k] + 0.1 * (hi[k] - lo[k]), hi[k] - 0.1 * (hi[k] - lo[k])), 0.5) for k in range(3))
        turns: tuple[tuple[str, float], ...] = ()
        if rng.random() < _AT_TURNED:
            # Not about a round body's own axis, which turns it into itself (generated part 489's mutant).
            about = rng.choice("xy" if _brief(body.kind).axial else "xyz")
            degrees = rng.choice((90.0, -90.0)) if rng.random() < 0.5 else _q(rng.uniform(5.0, 85.0), 0.5) * rng.choice((1, -1))
            turns = ((about, degrees),)
        candidate = replace(body, at=point, turns=turns)  # type: ignore[arg-type]
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return


#: How often a cut just drawn on a flat face ends by a condition instead (schema 1.7; V2-stage4b-0c.md 3.5, item 2b's
#: first step), and how often then, blind, it goes through everything rather than up to a face behind it.
_ENDED, _BLIND_THROUGH = 0.35, 0.3


def _ended_now_and_then(rng: random.Random, at: int, plan: list[Feature], part: _Part) -> None:
    """Now and then a hole, a pocket or a slot just drawn square to a flat face ends by a condition (item 2b's first
    step), from a stream of its own (a seed that ends nothing so stays as it was drawn): one through goes through
    everything; a blind one up to a face behind it, as deep as drawn, its offset what is left (where a face is so
    placed), or now and then through everything too. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= _ENDED or not _draw(f.kind).cut_out or f.on is None or f.tilt is not None:
        return
    face = part.flats.get((f.on[0], 0, f.on[1]))
    if face is None or face.turned:
        return
    ended: Feature | None = None
    if f.depth is None or rng.random() < _BLIND_THROUGH:
        ended = replace(f, depth=None, end=End())
    else:
        targets = _up_to_targets(f, f.depth, face, part)
        if targets:
            (item, name), offset = rng.choice(targets)
            ended = replace(f, end=End((item, name), offset))
    if ended is None:
        return
    trial = [*plan]
    trial[at] = ended
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = ended


#: How often a hole, a pocket or a slot just drawn square to a flat face, and not ended so already, goes through the
#: next face instead (schema 1.8; item 2b's second step).
_NEXT = 0.3


def _next_now_and_then(rng: random.Random, at: int, plan: list[Feature], part: _Part) -> None:
    """Now and then a hole, a pocket or a slot just drawn square to a flat face, through or blind and not ended by a
    condition already, goes through the next face (item 2b's second step), from a stream of its own (a seed that
    sends none so stays as it was drawn): as far as where it first comes out of what is made before it, as the
    generator's own shape says. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= _NEXT or f.end is not None or not _draw(f.kind).cut_out or f.on is None or f.tilt is not None:
        return
    key = (f.on[0], 0, f.on[1])
    face = part.flats.get(key)
    hole = _draw(f.kind).on_curved and f.recess is None  # the one cut that goes on a curved face too
    # A hole there, or on a turned or leaning item's face (item 2b's third step).
    curved = key in part.balls or key in part.cones or (face is not None and face.turned and hole)
    if (face is None or face.turned) and not curved:
        return
    ended = replace(f, depth=None, end=End(next=True))
    trial = [*plan]
    trial[at] = ended
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = ended


#: How often a hole just drawn on a curved face or a turned item's face, not ended so already, goes through everything
#: instead (item 2b's third step).
_EVERYTHING_ROUND = 0.3


def _everything_now_and_then(rng: random.Random, at: int, plan: list[Feature], part: _Part) -> None:
    """Now and then a hole just drawn round a side, on a ball's surface or a cone's side, or a cut on a turned item's
    face or a leaning box's side, not ended by a condition already, goes through everything (item 2b's third step),
    from a stream of its own (a seed that sends none so stays as it was drawn): as far as everything made before it
    reaches along its axis from its point, as the generator's own shape says; a blind one on a flat face now and then
    up to a face behind it instead. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= _EVERYTHING_ROUND or f.end is not None or not _draw(f.kind).cut_out or f.on is None:
        return
    if f.tilt is not None:
        return
    key = (f.on[0], 0, f.on[1])
    face = part.flats.get(key)
    round_ = (key in part.balls or key in part.cones or key in part.rounds) and f.recess is None
    if not round_ and not (face is not None and face.turned and face.slant is None):
        return
    ended = replace(f, depth=None, end=End())
    if not round_ and f.depth is not None and rng.random() < _BLIND_UP_TO:
        # A blind one on a turned item's face or a leaning box's side now and then up to a face behind it instead, as
        # deep as drawn, its offset what is left (where a face is so placed).
        assert face is not None
        targets = _up_to_targets(f, f.depth, face, part)
        if targets:
            (item, name), offset = rng.choice(targets)
            ended = replace(f, end=End((item, name), offset))
    trial = [*plan]
    trial[at] = ended
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = ended


#: How often a blind hole just drawn round a rod's side, on a ball's surface or a cone's side goes up to a face instead,
#: where one is so placed (item 2b's fourth step).
_CURVED_UP_TO = 0.3


def _curved_up_to_now_and_then(rng: random.Random, at: int, plan: list[Feature]) -> None:
    """Now and then a blind hole just drawn round a rod's or a tube's side from outside, turned to the quarter turn
    nearest it, or at a ball's or a dome's pole, not on a turned or leaning item's, goes up to a face behind it
    instead (item 2b's fourth step), from a stream of its own (a seed that sends none so stays as it was drawn): as
    deep as drawn, its offset what is left, where a flat face is square to every copy's axis behind each by the same
    offset. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= _CURVED_UP_TO or f.end is not None or f.depth is None or f.recess is not None:
        return
    if not _draw(f.kind).cut_out or f.on is None or f.tilt is not None or f.outline is not None:
        return
    part = _build(tuple(plan), True)
    key = (f.on[0], 0, f.on[1])
    side = part.rounds.get(key)
    if key in part.balls:
        # On a ball only where it is drawn at its pole already: moved there, it crowds what is round the pole, where
        # OpenCascade's ball has its own, which the planner turns the ball to keep clear (forge_plan.seams), and
        # sometimes can't (generated parts 2624 and 4338: a hole moved to a dome's top among posts and bosses round
        # it, cut, left the part in two pieces).
        if f.latitude is None or abs(f.latitude - 90.0) > 1e-9:
            return
        squared = f
    elif side is not None and side.half is None and not side.leans and f.on[1] == "side":
        # Square to a face only along one of the part's axes: round a side at the quarter turn nearest it (a cone's
        # side faces none of them).
        squared = replace(f, angle=90.0 * round((f.angle or 0.0) / 90.0) % 360.0)
    else:
        return
    trial = [*plan]
    trial[at] = squared
    try:
        part = _build(tuple(trial), True)
    except DoesNotFitError:
        return
    f = squared
    copies = part.copies.get(f.id, [])
    if not copies or any(c.lean is not None for c in copies) or f.depth is None:
        return
    targets = _curved_targets(f.depth, copies, part)
    if not targets:
        return
    (item, name), offset, depth = rng.choice(targets)
    ended = replace(f, depth=depth, end=End((item, name), offset))
    trial = [*plan]
    trial[at] = ended
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = ended


def _curved_targets(depth: float, copies: Sequence[Copy], part: _Part) -> list[tuple[tuple[str, str], float, float]]:
    """The faces a hole ``depth`` deep from a curved face may be cut up to instead (item 2b's fourth step), each with
    its offset and the depth it then goes to: flat faces of items with one copy, not turned nor inside a hollow,
    square to every copy's axis and as far behind each copy's point, by at least ``depth``; the offset what is left,
    on the grid sizes are drawn on, the depth what is left of that (a point round a side or on a ball is off the
    grid)."""
    found = []
    for (item, index, name), g in part.flats.items():
        if index != 0 or g.turned or name.startswith("inner") or len(part.copies.get(item, ())) != 1:
            continue
        behind = []
        for c in copies:
            d = _v(c.direction)
            if abs(abs(float(fv.matmul(g.normal, d))) - 1.0) > 1e-9:
                break
            behind.append(float(fv.matmul(_v(c.point) - g.centre, d)))
        else:
            if max(behind) - min(behind) > 1e-9:
                continue
            offset = _q(behind[0] - depth)
            deep = behind[0] - offset
            if offset >= 0.0 and deep > GAP and abs(deep - depth) < 1e-3:
                found.append(((item, name), offset, deep))
    return found


def _curved_depths_hold(f: Feature, made: Sequence[Copy], part: _Part) -> None:
    """A hole up to a face from a curved face (item 2b's fourth step), as the generator reads its own faces: each
    copy's depth from its own point to that face's plane, square to it, less its offset, is the depth it was drawn
    with (a :class:`DoesNotFitError` where it isn't, or that face isn't one Forge cuts up to)."""
    assert f.end is not None and f.end.face is not None and f.depth is not None
    item, name = f.end.face
    target = part.flats.get((item, 0, name))
    if target is None or target.turned or name.startswith("inner") or len(part.copies.get(item, ())) != 1:
        raise DoesNotFitError(f"{f.id}: the generator cuts up to a flat face of an item with one copy, not {item}'s {name}")
    for c in made:
        d = _v(c.direction)
        if abs(abs(float(fv.matmul(target.normal, d))) - 1.0) > 1e-9:
            raise DoesNotFitError(f"{f.id}: {item}'s {name} isn't square to copy {c.index + 1}")
        deep = float(fv.matmul(_v(c.point) - target.centre, d)) - f.end.offset
        if abs(deep - f.depth) > 1e-6:
            raise DoesNotFitError(f"{f.id}: copy {c.index + 1} goes {deep:g} mm up to {item}'s {name}, not {f.depth:g}")


#: How often a blind cut on a turned item's face or a leaning box's side that :func:`_everything_now_and_then` ends is
#: cut up to a face behind it, rather than through everything (item 2b's third step).
_BLIND_UP_TO = 0.5


def _up_to_targets(f: Feature, depth: float, face: _Flat, part: _Part) -> list[tuple[tuple[str, str], float]]:
    """The faces a cut ``depth`` deep into ``face`` may be cut up to instead (item 2b's first step), each with its
    offset: flat faces of items with one copy, not turned nor inside a hollow, parallel to ``face`` and behind it
    by at least ``depth``, by an offset on the grid sizes are drawn on; in the order they were made."""
    n = face.normal
    found = []
    for (item, index, name), g in part.flats.items():
        if index != 0 or g.turned or name.startswith("inner") or len(part.copies.get(item, ())) != 1:
            continue
        if abs(abs(float(fv.matmul(g.normal, n))) - 1.0) > 1e-9:
            continue
        behind = float(fv.matmul(face.centre - g.centre, n))
        offset = _q(behind - depth)
        if offset >= 0.0 and abs(offset - (behind - depth)) < 1e-6:
            found.append(((item, name), offset))
    return found


#: How often a block just drawn standing on a face is hollowed (V2-stage4b-0c.md, step 5.1).
_STANDING_SHELLED = 0.5


def _hollowed_now_and_then(seed: int, k: int, body: Feature, plan: list[Feature], part: _Part) -> None:
    """Now and then a block just drawn standing on a face hollowed, upright or turned in it (V2-stage4b-0c.md, step
    5.1), from a stream of its own (a seed that hollows nothing standing stays as it was drawn): sealed or open on
    its far face; kept where the part it makes is valid."""
    rng = random.Random(f"forge-eval standing shells {seed} {k}")
    face = part.flats.get((body.on[0], 0, body.on[1])) if body.on is not None else None
    if face is None or rng.random() >= _STANDING_SHELLED:
        return
    drawn = _draw(body.kind).standing_shell(rng, body, _named(face.normal))
    if drawn is None:
        return
    shell = Feature(f"hollow{k}", "shell", drawn[0], of=body.id, faces=drawn[1])
    try:
        render((*plan, shell))
    except DoesNotFitError:
        return
    plan.append(shell)


# ----------------------------------------------------------------------
# A face's own axes, and a turned item's far face (place.md; V2-stage4b-0c.md 3.3, 1b's third move)
# ----------------------------------------------------------------------
#: How often the generator puts an item on a turned item's far face, where there is one, and turns it there too.
_ON_TURNED = 0.7
#: How often what it puts there is an extrusion or a revolution standing on it (revision 26, item 7), from a stream
#: of its own.
_PROFILED_ON_TURNED = 0.3
#: How often the generator names an item's face's axes by the face's own, u and v, where it may (any flat face).
_SPELLED = 0.04


#: How often the generator puts a hole, a boss or a post on a ball's or a dome's surface, where there is one (item 3b's
#: second step).
_ON_BALL = 0.6


def _onto_ball(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool) -> bool:
    """Now and then, from a stream of its own, a hole, a boss or a post on a ball's or a dome's surface (item 3b's second
    step), where the part has one: at a latitude and an angle round its pole, or a circle of them. Whether one was added
    to the plan."""
    balls = [key for key in part.balls if key[1] == 0]
    if not balls or rng.random() >= _ON_BALL:
        return False
    key = rng.choice(balls)
    ball = part.balls[key]
    for _ in range(10):
        candidate = _ball_item(rng, k, key[0], ball, standing_ok)
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _ball_item(rng: random.Random, k: int, host: str, ball: _Ball, standing_ok: bool) -> Feature:
    """A hole (blind), a boss or a post on a ball's surface, sized to it: at a latitude from just clear of where its
    surface ends up to its pole, at an angle round its pole on a half-degree grid; one copy, or (one in four) a circle
    of two to six."""
    r = ball.radius
    kind = rng.choice(_weighted("curved_weight", "curved_rank", None if standing_ok else (lambda e: e.cut_out)))
    sizes, depth, reach = _draw(kind).curved_sizes(rng, r)
    spread = math.degrees(fs.asin(min(reach / r, 1.0)))
    low = min(ball.lowest + spread + 3.0, 89.0)
    latitude = _q(rng.uniform(low, 90.0), 0.5)
    angle = _q(rng.uniform(0.0, 360.0), 0.5)
    pattern = None
    if latitude < 80.0 and rng.random() < 0.25:
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4, 6])})
    return Feature(f"i{k}", kind, sizes, (host, "surface"), depth, {}, None, {}, angle, pattern, latitude=latitude)


#: How often a blind hole just drawn on a ball's or a dome's surface, or a cone's side, is a pocket instead (revision
#: 28, step 4's twenty-third and twenty-fourth parts).
_POCKET_ON_CURVED = 0.35
#: How often such a pocket goes right through, where one alone does.
_THROUGH_POCKET = 0.3


def _pocket_now_and_then(rng: random.Random, at: int, plan: list[Feature]) -> None:
    """Now and then (:data:`_POCKET_ON_CURVED`) a blind hole just drawn on a ball's or a dome's surface, or on a cone's
    side, its copies as drawn, left blind by the streams that send one on (through the next face, through everything,
    up to a face, right through), is a pocket instead, from a stream of its own (a seed that makes none so stays as it
    was drawn): a round one as wide, or a rectangular one, its length round the pole (round the cone) one to two times
    the hole's diameter, its width along its meridian (up its slope) a half to one time, its corners rounded now and
    then; as deep, or (now and then, one alone) right through. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= _POCKET_ON_CURVED or not _draw(f.kind).cut_out or f.depth is None or f.end is not None:
        return
    d = f.sizes["diameter"]
    if rng.random() < 0.25:
        sizes, shape = {"diameter": d}, "circle"
    else:
        wide = _q(rng.uniform(0.5 * d, d))
        sizes, shape = {"length": _q(rng.uniform(d, 2 * d)), "width": wide}, "rectangle"
        if rng.random() < 0.6:
            sizes["corner_radius"] = _q(rng.uniform(0.1 * wide, 0.45 * wide))
    trial = [*plan]
    trial[at] = replace(f, kind="pocket", sizes=sizes, choices={"shape": shape})
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = trial[at]
    if rng.random() < _THROUGH_POCKET and f.pattern is None:
        trial[at] = replace(trial[at], depth=None)
        try:
            render(tuple(trial))
        except DoesNotFitError:
            return
        plan[at] = trial[at]


#: How often a blind hole just drawn on a ball's or a dome's surface, or a cone's side, left a hole by the streams before
#: it, is a slot instead (revision 28, step 4's twenty-seventh part); it goes right through as a pocket there does.
_SLOT_ON_CURVED = 0.3


def _slot_now_and_then(rng: random.Random, at: int, plan: list[Feature], part: _Part) -> None:
    """Now and then (:data:`_SLOT_ON_CURVED`) a blind hole just drawn on a ball's or a dome's surface, or on a cone's
    side, its copies as drawn, left a hole by the streams before it (a pocket's among them), is a slot instead, from a
    stream of its own (a seed that makes none so stays as it was drawn): as wide as the hole, one and a quarter to two
    and a half times as long, its ends round or square, running along the host's axis (along its meridian, up its
    slope) or round it; as deep, or (now and then, one alone) right through. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    entry = _draw(f.kind)
    if rng.random() >= _SLOT_ON_CURVED or not (entry.cut_out and entry.on_curved) or f.on is None \
            or f.depth is None or f.end is not None or f.recess is not None:  # fmt: skip
        return
    key = (f.on[0], 0, f.on[1])
    ball, cone = part.balls.get(key), part.cones.get(key)
    axis = ball.up[1] if ball is not None else cone.axis if cone is not None else None
    if axis is None:
        return
    d = f.sizes["diameter"]
    runs = axis if rng.random() < 0.5 else rng.choice([a for a in "xyz" if a != axis])
    trial = [*plan]
    trial[at] = replace(f, kind="slot", sizes={"length": _q(rng.uniform(1.25 * d, 2.5 * d)), "width": d},
                        choices={"along": runs, "ends": rng.choice(["round", "square"])})  # fmt: skip
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = trial[at]
    if rng.random() < _THROUGH_POCKET and f.pattern is None:
        trial[at] = replace(trial[at], depth=None)
        try:
            render(tuple(trial))
        except DoesNotFitError:
            return
        plan[at] = trial[at]


#: How often a post just drawn on a ball's or a dome's surface, or a cone's side, is a rib or a tab instead (revision 28,
#: step 4's twenty-ninth part).
_RIB_ON_CURVED = 0.3


def _rib_now_and_then(rng: random.Random, at: int, plan: list[Feature], part: _Part) -> None:
    """Now and then (:data:`_RIB_ON_CURVED`) a post just drawn on a ball's or a dome's surface, or on a cone's side,
    its copies as drawn, is a rib or a square-ended tab instead, from a stream of its own (a seed that makes none so
    stays as it was drawn): a rib as long as the post, a third to two thirds as thick as it is wide, as tall; a tab as
    wide as the post is long, as thick as it is wide, as long as it is tall; along the host's axis (its meridian, up
    its slope) or round it. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    entry = _draw(f.kind)
    if rng.random() >= _RIB_ON_CURVED or not entry.on_curved or entry.cut_out or entry.round_foot or f.on is None \
            or f.recess is not None or f.tilt is not None:  # fmt: skip
        return
    key = (f.on[0], 0, f.on[1])
    ball, cone = part.balls.get(key), part.cones.get(key)
    axis = ball.up[1] if ball is not None else cone.axis if cone is not None else None
    if axis is None:
        return
    s = f.sizes
    runs = axis if rng.random() < 0.5 else rng.choice([a for a in "xyz" if a != axis])
    trial = [*plan]
    if rng.random() < 0.5:
        thick = _q(max(0.5, rng.uniform(s["width"] / 3, 2 * s["width"] / 3)), 0.1)
        trial[at] = replace(f, kind="rib", sizes={"length": s["length"], "thickness": thick, "height": s["height"]},
                            choices={"along": runs})  # fmt: skip
    else:
        trial[at] = replace(f, kind="tab", sizes={"width": s["length"], "thickness": s["width"], "length": s["height"]},
                            choices={"thickness_along": runs, "end": "square"})  # fmt: skip
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = trial[at]


#: How often a post or a boss just drawn on a ball's or a dome's surface, or a cone's side, left so by the streams
#: before it, is a block or a cylinder instead (revision 28, step 4's thirtieth part); and one drawn round a rod's side.
_BODY_ON_CURVED, _BODY_ROUND_SIDE = 0.25, 0.25


#: How often a boss left so is a ball instead, of its diameter (revision 28, step 4's thirty-third part).
_BALL_ON_CURVED = 0.25


def _body_now_and_then(rng: random.Random, at: int, plan: list[Feature]) -> None:
    """Now and then (:data:`_BODY_ON_CURVED`) a post or a boss just drawn on a ball's or a dome's surface, or on a
    cone's side, its copies as drawn, left so by the streams before it (a rib's or a tab's), is a body standing there
    as it does, from a stream of its own (:func:`_as_body`): a block as long, as wide and as tall; a cylinder as wide,
    as long as it was tall. A boss left so, now and then (:data:`_BALL_ON_CURVED`), is a ball (:func:`_as_ball`).
    Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if f.on is None:
        return
    if rng.random() >= _BODY_ON_CURVED:
        if rng.random() < _BALL_ON_CURVED:
            pick = rng.random()
            body = _as_revolution(f, pick) or _as_ball(f, pick) or _as_extrusion(f)
        else:
            body = None
    else:
        body = _as_body(f, rng.random())
    if body is None:
        return
    trial = [*plan]
    trial[at] = body
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = body


def _round_body_now_and_then(rng: random.Random, f: Feature) -> Feature:
    """Now and then (:data:`_BODY_ROUND_SIDE`) a post or a boss drawn standing round a rod's side a block or a cylinder
    there (:func:`_as_body`), from a stream of its own; a boss left so, now and then (:data:`_BALL_ON_CURVED`), a ball
    (:func:`_as_ball`); else as drawn."""
    if rng.random() >= _BODY_ROUND_SIDE:
        if rng.random() >= _BALL_ON_CURVED:
            return f
        pick = rng.random()
        return _as_revolution(f, pick) or _as_ball(f, pick) or _as_extrusion(f) or f
    return _as_body(f, rng.random()) or f


def _as_extrusion(f: Feature) -> Feature | None:
    """A post drawn standing round a side, on a ball or on a cone as an extrusion as tall, its outline a stadium as long
    and as wide (revision 28, step 4's thirty-fourth part), drawn as on a flat face facing its way out there; None for
    anything else, or a post too near square."""
    entry = _draw(f.kind)
    if not entry.on_curved or entry.cut_out or entry.round_foot or set(f.sizes) != {"length", "width", "height"}:
        return None
    long, wide = f.sizes["length"], f.sizes["width"]
    if not (long > wide + 1.0 and wide > 1.0):
        return None
    return replace(f, kind="extrusion", sizes={"length": f.sizes["height"]}, outline=("stadium", (("l", long), ("w", wide))),
                   choices={})  # fmt: skip


def _as_revolution(f: Feature, pick: float) -> Feature | None:
    """A boss drawn standing round a side, on a ball or on a cone, by ``pick`` a third of the time, as a revolution: a
    flange as wide and as tall, its disc a third of its height thick, its hub half as wide, now and then with a bore a
    quarter as wide (revision 28, step 4's thirty-fifth part), its foot its disc's or ring's, carried into what it
    stands on; or, the last twelfth of the time, a spire, its foot as wide narrowing to half as wide two thirds of the
    way up (its thirty-ninth part: round a side and on a cone's side its foot following its slope); None for anything
    else, or one too small for either."""
    entry = _draw(f.kind)
    if pick < 2 / 3 or not entry.on_curved or entry.cut_out or not entry.round_foot \
            or set(f.sizes) != {"diameter", "height"}:  # fmt: skip
        return None
    big, tall = f.sizes["diameter"] / 2, f.sizes["height"]
    if pick >= 11 / 12:
        spire = (("R", _q(big)), ("rt", _q(big / 2)), ("h1", _q(2 * tall / 3)), ("h", _q(tall)))
        try:
            outline_of("spire", dict(spire))
        except DoesNotFitError:
            return None
        return replace(f, kind="revolution", sizes={}, outline=("spire", spire), choices={})
    for rb in (_q(big / 4), 0.0) if pick >= 5 / 6 else (0.0,):  # a bore where it fits, else none
        outline = (("rb", rb), ("R", _q(big)), ("t", _q(tall / 3)), ("rh", _q(big / 2)), ("h", _q(tall)))
        try:
            outline_of("flange", dict(outline))
        except DoesNotFitError:
            continue
        return replace(f, kind="revolution", sizes={}, outline=("flange", outline), choices={})
    return None


def _bored_carry(f: Feature, entry: Any, carry: float, radius: float) -> float:
    """How deep what stands round a side or on a cone's side ``radius`` across its curve is carried, its foot's bore
    following its slope from its inner rim too (a revolution's: revision 28, step 4's fortieth part): ``carry``, or
    :data:`REACH` past where that bore meets the side all round, deeper; a :class:`DoesNotFitError` where it doesn't, or
    closes, or runs out through the foot's wall, there."""
    bore = entry.bore_taper(f)
    taper = entry.taper_foot(f)
    if bore is None or taper is None:
        return carry
    inner, narrower, along = bore
    meets = _taper_meets(inner, narrower, along, radius)
    if meets is None:
        raise DoesNotFitError(f"{f.id}: its bore following its slope into its foot would outgrow what it stands on")
    deep = max(carry, meets + REACH)
    reach = taper[0] + (taper[0] - taper[1]) / taper[2] * deep
    bored = bore[0] + (bore[0] - bore[1]) / bore[2] * deep
    if not REACH <= bored <= reach - REACH:
        raise DoesNotFitError(f"{f.id}: its bore following its slope into its foot closes or runs through its wall")
    return deep


def _taper_meets(base: float, top: float, length: float, radius: float) -> float | None:
    """How far below its point a cone's foot, following its taper, first meets all round a round side ``radius`` from its
    axis (revision 28, step 4's thirty-seventh part), the generator's way: the depth ``d`` where the side has fallen
    away as far as the foot reaches off its axis there, ``base + k d``; None where the foot outgrows the side first,
    or would come out of it again within twice :data:`REACH` (all but along it)."""
    k = (base - top) / length
    b = radius - base * k
    c = b * b - (1.0 + k * k) * base * base
    if b <= 0.0 or c < 0.0 or math.sqrt(c) < REACH * (1.0 + k * k):
        return None
    return (b - math.sqrt(c)) / (1.0 + k * k)


def _as_ball(f: Feature, pick: float) -> Feature | None:
    """A boss drawn standing round a side, on a ball or on a cone as a ball of its diameter centred on its point
    (revision 28, step 4's thirty-third part), or by ``pick`` a dome: on a ball its flat face's disc carried into the
    ball as a boss's foot is, round a side and on a cone's side its foot following its curve, the ball it is half of
    (its thirty-eighth part: on a ball alone before); None for anything else."""
    entry = _draw(f.kind)
    if not entry.on_curved or entry.cut_out or not entry.round_foot or set(f.sizes) != {"diameter", "height"}:
        return None
    portion = "upper_half" if pick < 0.5 else "whole"
    return replace(f, kind="sphere", sizes={"diameter": f.sizes["diameter"]}, choices={"portion": portion})


def _as_body(f: Feature, pick: float) -> Feature | None:
    """A post or a boss drawn standing round a side, on a ball or on a cone, as a body standing there as it does
    (revision 28, step 4's thirtieth, thirty-second and thirty-seventh parts), or None: a post (its foot a box) a block
    as long, as wide and as tall; a boss (its foot round), by ``pick``, a cylinder as wide, as long as it was tall, or
    one 3 mm across or more a tube, its bore half as wide, or a cone, its top half as wide (on a ball alone, before its
    foot followed its taper round a side and on a cone)."""
    entry = _draw(f.kind)
    if not entry.on_curved or entry.cut_out:
        return None
    if entry.round_foot and set(f.sizes) == {"diameter", "height"}:
        across, long = f.sizes["diameter"], f.sizes["height"]
        if pick < 1 / 3 or across < 3.0:
            return replace(f, kind="cylinder", sizes={"diameter": across, "length": long})
        if pick < 2 / 3:
            return replace(f, kind="tube", sizes={"outer_diameter": across, "inner_diameter": _q(across / 2),
                                                  "length": long})  # fmt: skip
        return replace(f, kind="cone", sizes={"base_diameter": across, "top_diameter": _q(across / 2), "length": long})
    if not entry.round_foot and set(f.sizes) == {"length", "width", "height"}:
        return replace(f, kind="block")
    return None


#: How often the generator puts a hole, a boss or a post on a cone's side, where there is one (item 3b's third step).
_ON_CONE = 0.6
#: How often a blind hole just drawn there, one copy, not ended so already, goes right through the cone instead
#: (revision 28, step 4); and so on a dome's surface, right through it (and on through what it stands on), and into a
#: round-ended tab's end, out of its side.
_THROUGH_CONE, _THROUGH_DOME, _THROUGH_END = 0.3, 0.3, 0.3


#: How often a blind hole just drawn on the axis of the far face of what stands on a ball or a cone goes right through
#: it, on through the ball or the cone (revision 28, step 4), from a stream of its own.
_THROUGH_FAR = 0.4


def _through_far_now_and_then(rng: random.Random, at: int, plan: list[Feature], part: _Part) -> None:
    """Now and then (:data:`_THROUGH_FAR`) a blind hole just drawn alone on the far face of a boss or a post standing on
    a ball's surface or a cone's side goes right through it on its axis, centred on the face, on through the ball or
    the cone (revision 28, step 4's twenty-first part: :func:`_through_curved_far`), from a stream of its own. Where
    that doesn't fit, it is as drawn."""
    f = plan[at]
    face = part.flats.get((f.on[0], 0, f.on[1])) if f.on is not None else None
    if face is None or face.far_of is None or rng.random() >= _THROUGH_FAR or not _draw(f.kind).cut_out \
            or f.depth is None or f.end is not None or f.pattern is not None or f.recess is not None:  # fmt: skip
        return
    trial = [*plan]
    trial[at] = replace(f, depth=None, place={axis: Position("centred") for axis in face.axes})
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = trial[at]


def _right_through_now_and_then(rng: random.Random, at: int, plan: list[Feature], often: float = _THROUGH_CONE) -> None:
    """Now and then (``often``) a blind hole just drawn on a cone's side, one copy, not ended by a condition already,
    goes right through the cone (revision 28, step 4), from a stream of its own (a seed that sends none so stays as it
    was drawn): out of it all across, by its far side or an end, a cone that is the first body; or on through the foot
    of one standing on a level face and that face, all of it (its eighteenth part). On a dome's surface so
    too, right through it, out of its flat face or on through the level face it stands on; and into a round-ended
    tab's end, out of the tab's far flat side. Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= often or not _draw(f.kind).cut_out or f.depth is None or f.end is not None \
            or f.pattern is not None:  # fmt: skip
        return
    trial = [*plan]
    trial[at] = replace(f, depth=None)
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = trial[at]


def _onto_cone(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool) -> bool:
    """Now and then, from a stream of its own, a hole, a boss or a post on a cone's side (item 3b's third step), where
    the part has one: at an angle round it and a place along it, or a circle of them. Whether one was added to the
    plan."""
    cones = [key for key in part.cones if key[1] == 0]
    if not cones or rng.random() >= _ON_CONE:
        return False
    key = rng.choice(cones)
    cone = part.cones[key]
    for _ in range(10):
        candidate = _cone_item(rng, k, key[0], cone, standing_ok)
        if candidate is None:
            continue
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _cone_item(rng: random.Random, k: int, host: str, cone: _Cone, standing_ok: bool) -> Feature | None:
    """A hole (blind), a boss or a post on a cone's side, sized to it where it goes: halfway along it, offset from its
    middle or measured from an end (to its centre or its edge), at an angle round it on a half-degree grid; one copy,
    or (one in four) a circle of two to six. None where the cone is too short or too narrow there."""
    axis = cone.axis
    roll = rng.random()
    along = rng.uniform(0.25, 0.75) * cone.length
    if roll < 0.25:
        place, along = {}, cone.length / 2
    elif roll < 0.85:
        place = {axis: Position("offset", _q(along - cone.length / 2, 0.5))}
        along = cone.length / 2 + place[axis].distance
    else:
        side = rng.choice("+-") + axis
        near = cone.length - along if side[0] == "+" else along
        place = {axis: Position("side", _q(near, 0.5), side, "centre")}
        along = cone.length - place[axis].distance if side[0] == "+" else place[axis].distance
    r = cone.radius_at(along)
    if r < 2.0 or not 0.0 < along < cone.length:
        return None
    kind = rng.choice(_weighted("curved_weight", "curved_rank", None if standing_ok else (lambda e: e.cut_out)))
    sizes, depth, _ = _draw(kind).curved_sizes(rng, r)
    angle = _q(rng.uniform(0.0, 360.0), 0.5)
    pattern = None
    if rng.random() < 0.25:
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4, 6])})
    return Feature(f"i{k}", kind, sizes, (host, "side"), depth, {}, None, place, angle, pattern)


#: How often the generator puts a hole, a boss or a post on a round-ended tab's end, where there is one (item 3b's
#: fourth step).
_ON_END = 0.5


def _onto_end(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool,
              flats: random.Random | None = None) -> bool:  # fmt: skip
    """Now and then, from a stream of its own, a hole, a boss or a post on a round-ended tab's end (item 3b's fourth
    step), where the part has one whose edges nothing rounds: at an angle round it within its half, halfway through
    its thickness; now and then, from another (``flats``), a keyway or a pocket there instead (revision 28, step 4:
    :func:`_onto_end_flat`), or the rest where none fits. Whether one was added to the plan."""
    rounded = {f.of for f in plan if _draw(f.kind).rounds_edges}
    ends = [key for key in part.ends if key[1] == 0 and key[0] not in rounded]
    if not ends or rng.random() >= _ON_END:
        return False
    key = rng.choice(ends)
    end = part.ends[key]
    assert end.half is not None
    if flats is not None and flats.random() < _END_FLAT and _onto_end_flat(flats, k, plan, key, end):
        return True
    for _ in range(10):
        kind = rng.choice(_weighted("curved_weight", "curved_rank", None if standing_ok else (lambda e: e.cut_out)))
        sizes, depth, _ = _draw(kind).curved_sizes(rng, min(end.radius, end.length))
        angle = _q(end.half + rng.uniform(-60.0, 60.0), 0.5)
        candidate = Feature(f"i{k}", kind, sizes, key[::2], depth, {}, None, {}, angle)
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where the generator puts something on a round-ended tab's end (:func:`_onto_end`), it cuts a keyway or a
#: pocket there instead, from a stream of its own; and how often that goes right through.
_END_FLAT, _END_FLAT_THROUGH = 0.3, 0.2


def _onto_end_flat(rng: random.Random, k: int, plan: list[Feature], key: tuple[str, int, str], end: _Round) -> bool:
    """A keyway or a pocket into a round-ended tab's end (slot.md, pocket.md, "Round a side"; V2-stage4b-0c.md 3.5,
    revision 28, step 4), drawn from ``rng``: a slot along the end's axis (across the tab's thickness) or running round
    it, or a rectangular pocket, at an angle round it within its half, blind or (now and then) right through, out of
    the tab's far flat side. Whether one was added."""
    assert end.half is not None
    for _ in range(10):
        wide = _q(rng.uniform(1.0, max(1.1, end.radius / 2.5)))
        long = _q(wide + rng.uniform(0.5, max(0.6, min(end.length, 2 * end.radius) / 2)))
        through = rng.random() < _END_FLAT_THROUGH
        depth = None if through else _q(rng.uniform(0.6, max(0.7, 0.6 * end.radius)))
        angle = _q(end.half + rng.uniform(-60.0, 60.0) if through else end.half + rng.uniform(-30.0, 30.0), 0.5)
        if rng.random() < 0.6:
            along = end.axis if rng.random() < 0.6 else rng.choice(TURN_AXES[end.axis])
            candidate = Feature(f"i{k}", "slot", {"length": long, "width": wide}, key[::2], depth,
                                {"along": along, "ends": "round" if rng.random() < 0.5 else "square"}, None, {}, angle)  # fmt: skip
        else:
            candidate = Feature(f"i{k}", "pocket", {"length": wide, "width": long}, key[::2], depth,
                                {"shape": "rectangle"}, None, {}, angle)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where the part has a pocket's floor round a rod's side, a hole is drawn into it, from a stream of its own
#: (revision 28, step 4); and how often that goes right through.
_ON_ROUND_FLOOR, _ROUND_FLOOR_THROUGH = 0.5, 0.4


def _onto_round_floor(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """Now and then, from a stream of its own, a hole into a pocket's floor round a rod's side (pocket.md, "Round a
    side"; V2-stage4b-0c.md 3.5, revision 28, step 4): placed along the floor's own axes, u round the side and v along
    its axis, from its middle; blind, or right through (out of a solid rod's far side, or into a tube's bore). Whether
    one was added to the plan."""
    floors = [key for key in part.floors if key[1] == 0]
    if not floors or rng.random() >= _ON_ROUND_FLOOR:
        return False
    key = rng.choice(floors)
    floor = part.floors[key]
    names = (TURN_AXES[floor.side.axis][1], floor.side.axis)
    h1, h2 = floor.half
    for _ in range(10):
        r = _q(rng.uniform(0.5, max(0.6, min(h1, h2) - GAP) / 1.5), 0.25)
        through = rng.random() < _ROUND_FLOOR_THROUGH
        u = 0.0 if through or rng.random() < 0.5 else _q(rng.uniform(-(h1 - r), h1 - r) / 1.5)
        v = 0.0 if rng.random() < 0.5 else _q(rng.uniform(-(h2 - r), h2 - r) / 1.5)
        least = floor.least(u, r)
        depth = None if through else _q(rng.uniform(0.5, max(0.6, least - 1.0)))
        place = {names[0]: Position("offset", u) if u else Position("centred"),
                 names[1]: Position("offset", v) if v else Position("none")}  # fmt: skip
        candidate = Feature(f"i{k}", "hole", {"diameter": 2 * r}, (key[0], "bottom"), depth, place=place,
                            own_axes=names)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _onto_turned(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool,
                 profiled: random.Random) -> bool:  # fmt: skip
    """Now and then, from a stream of its own, an item on a turned item's far face (place.md, "A turned item's far
    face"): placed along the face's own axes, u and v, turned with it, and now and then turned or leaning there too;
    now and then, from ``profiled``, an extrusion or a revolution standing there, turned with it, an extrusion now and
    then turned there too (V2-stage4b-0c.md 3.5, revision 26, item 7; where none fits, as it would be without it).
    Whether one was added to the plan."""
    faces = [key for key, face in part.flats.items() if key[1] == 0 and face.turned and face.slant is None
             and not face.leans and not face.footed]  # fmt: skip
    if not faces or rng.random() >= _ON_TURNED:
        return False
    key = rng.choice(faces)
    face = part.flats[key]
    standing_ok = standing_ok and _hosts_standing(part, key[0])
    if standing_ok and profiled.random() < _PROFILED_ON_TURNED:
        for _ in range(5):
            drawn = replace(_standing_profiled(profiled, k, key[0], face), own_axes=face.axes)
            for found in (_turned_now_and_then(profiled, drawn, face), drawn):
                if found is None:
                    continue
                try:
                    render((*plan, found))
                except DoesNotFitError:
                    continue
                plan.append(found)
                return True
    for _ in range(10):
        candidate = replace(_feature(rng, k, key[0], face, standing_ok), own_axes=face.axes)
        for more in (_leaned_now_and_then(rng, candidate, face), _turned_now_and_then(rng, candidate, face), None):
            try:
                render((*plan, more or candidate))
            except DoesNotFitError:
                continue
            plan.append(more or candidate)
            return True
    return False


#: How often, where the part has a leaning item's far face, a hole, a pocket, a slot or what stands is drawn on it (1b's
#: step 5, with item 2b), from a stream of its own.
_ON_LEANING = 0.6


def _onto_leaning(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool) -> bool:
    """Now and then, from a stream of its own, a hole, a pocket or a slot on a leaning item's far face (1b's step 5,
    with item 2b), or what stands there: placed along the face's own axes, u and v, as with the item upright; a cut
    blind (no cut goes right through it). Whether one was added to the plan."""
    faces = [key for key, face in part.flats.items() if key[1] == 0 and face.slant is not None]
    if not faces or rng.random() >= _ON_LEANING:
        return False
    key = rng.choice(faces)
    face = part.flats[key]
    standing_ok = standing_ok and _hosts_standing(part, key[0])
    for _ in range(10):
        candidate = replace(_feature(rng, k, key[0], face, standing_ok), own_axes=face.axes)
        if _draw(candidate.kind).cut_out and candidate.depth is None:
            continue
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often a cut just drawn blind on a leaning item's far face goes right through instead (revision 26, item 5).
_THROUGH_LEANING = 0.35


def _through_leaning_now_and_then(rng: random.Random, at: int, plan: list[Feature]) -> None:
    """Now and then a hole, a pocket or a slot just drawn blind on a leaning item's far face goes right through it
    instead, and on through what the item leans on (V2-stage4b-0c.md 3.5, revision 26, item 5), from a stream of its
    own (a seed that sends none so stays as it was drawn). Where that doesn't fit, it is as drawn."""
    f = plan[at]
    if rng.random() >= _THROUGH_LEANING or f.end is not None or f.depth is None or not _draw(f.kind).cut_out:
        return
    ended = replace(f, depth=None)
    trial = [*plan]
    trial[at] = ended
    try:
        render(tuple(trial))
    except DoesNotFitError:
        return
    plan[at] = ended


#: How often, where the part has a leaning item's side, a hole, a pocket or a slot is cut square into one, or what
#: stands is put on a box's (V2-stage4b-0c.md 3.3, a leaning item's sides), from a stream of its own.
_ON_LEANING_SIDE = 0.5


def _onto_leaning_side(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool,
                       around: random.Random | None = None) -> bool:  # fmt: skip
    """Now and then, from a stream of its own, a hole, a pocket or a slot on a leaning box's side, or what stands
    there clear of the face it leans on, or a hole round a leaning boss's or cylinder's, or (from ``around``, a stream
    of its own: revision 26, item 5) a boss or a post standing round it, at any angle now and then, or what goes on a
    box's side leaning on it now and then, clear of the face it leans on (V2-stage4b-0c.md 3.3, a leaning item's
    sides): placed along the face's own axes, u and v, or along its
    axis and round it, as on its upright side where that is clear of its foot; a cut blind or right through it.
    Whether one was added to the plan."""
    faces = [key for key, face in part.flats.items() if key[1] == 0 and face.leans]
    faces += [key for key, side in part.rounds.items() if key[1] == 0 and side.leans]  # a boss's or a cylinder's
    if not faces or rng.random() >= _ON_LEANING_SIDE:
        return False
    key = rng.choice(faces)
    for _ in range(10):
        if key in part.rounds:  # a hole round it, along its axis and at an angle round it
            candidate = _side_hole(rng, k, key[0], part.rounds[key])
            if around is not None and standing_ok and _hosts_standing(part, key[0]) and around.random() < _AROUND:
                candidate = _side_standing(around, k, key[0], part.rounds[key])
                candidate = _angled_now_and_then(around, candidate) or candidate
        else:
            candidate = replace(_feature(rng, k, key[0], part.flats[key], standing_ok
                                         and _hosts_standing(part, key[0])), own_axes=part.flats[key].axes)
            if around is not None:  # leaning on it now and then (revision 26, item 5), from the same stream of its own
                candidate = _leaned_now_and_then(around, candidate, part.flats[key]) or candidate
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where the part has a flat side of a post standing round a rod's side, a hole, a pocket or a slot is cut
#: square into one (place.md, "Round a side"), from a stream of its own.
_ON_FOOTED_SIDE = 0.5


def _onto_footed_side(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """Now and then, from a stream of its own, a hole, a pocket or a slot cut square into a flat side of a post
    standing round a rod's side (place.md, "Round a side"): placed along the face's own axes, u and v, blind or right
    through it. Whether one was added to the plan."""
    faces = [key for key, face in part.flats.items() if key[1] == 0 and face.footed]
    if not faces or rng.random() >= _ON_FOOTED_SIDE:
        return False
    key = rng.choice(faces)
    face = part.flats[key]
    for _ in range(10):
        candidate = replace(_feature(rng, k, key[0], face, False), own_axes=face.axes)
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _onto_footed_round(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """Now and then, from a stream of its own, a hole into the round side of a boss standing round a rod's side
    (place.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 3), from its point out, where it is clear of
    the rod: along its axis and at an angle round it, blind or right through it. Whether one was added to the plan."""
    sides = [key for key, side in part.rounds.items() if key[1] == 0 and side.footed]
    if not sides or rng.random() >= _ON_FOOTED_SIDE:
        return False
    key = rng.choice(sides)
    for _ in range(10):
        candidate = _side_hole(rng, k, key[0], part.rounds[key])
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where the part has an open box's rim, something is cut into or stands on it (shell.md, "The rim"), from a
#: stream of its own.
_ON_RIM = 0.5


def _onto_rim(rng: random.Random, k: int, plan: list[Feature], part: _Part, standing_ok: bool) -> bool:
    """Now and then, from a stream of its own, a hole, a pocket, a slot or what stands on an open box's rim (shell.md,
    "The rim"): on one of its walls, blind, right through and out of its far face, or standing on it; or on a hollow
    cone's or an open dome's, somewhere round it. Whether one was added to the plan."""
    faces = [key for key, face in part.flats.items() if key[1] == 0 and (face.shape == "frame" or face.own)]
    if not faces or rng.random() >= _ON_RIM:
        return False
    key = rng.choice(faces)
    face = part.flats[key]
    for _ in range(10):
        candidate = _feature(rng, k, key[0], face, standing_ok and _hosts_standing(part, key[0]))
        if face.own and candidate.pattern is None:  # in the middle of its wall, somewhere round it
            at, way = (face.half[0] + face.inner) / 2, rng.uniform(0.0, math.tau)
            candidate = replace(candidate, place={axis: Position("offset", _q(at * c))
                                                  for axis, c in zip(face.axes, (fs.cos(way), fs.sin(way)), strict=True)})  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where the part has a rim, or a tube's end, with nothing on it yet, a pocket is cut round its mouth
#: (pocket.md, "Over a hole"), from a stream of its own.
_ROUND_MOUTH = 0.3


def _onto_mouth(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """Now and then, from a stream of its own, a pocket round the mouth of an open hollow or a tube's bore: a rebate in a
    box's walls, a counterbore, round or square, in a ring. Whether one was added to the plan."""
    faces = [key for key, face in part.flats.items()
             if key[1] == 0 and face.shape in ("frame", "ring") and not face.turned and face.takes and not face.taken]  # fmt: skip
    if not faces or rng.random() >= _ROUND_MOUTH:
        return False
    key = rng.choice(faces)
    face = part.flats[key]
    inner = face.mouth if face.shape == "frame" else (face.inner, face.inner)
    for _ in range(10):
        share = rng.uniform(0.2, 0.8)
        half = [i + share * (o - i) for i, o in zip(inner, face.half, strict=True)]
        place: dict[str, Position] = {}
        if face.shape == "ring" and rng.random() < 0.75:
            sizes, choices = {"diameter": _q(2 * half[0])}, {"shape": "circle"}
            if rng.random() < 0.4:
                place[face.axes[0]] = Position("offset", _q(rng.uniform(-1.0, 1.0) * (half[0] - inner[0])))
        else:
            if face.shape == "ring":
                half = [h / math.sqrt(2.0) for h in half]
            sizes, choices = {"length": _q(2 * half[0]), "width": _q(2 * half[1])}, {"shape": "rectangle"}
        depth = _q(rng.uniform(0.5, max(0.6, min(face.material, 4.0) - GAP - 0.1)))
        candidate = Feature(f"i{k}", "pocket", sizes, (key[0], key[2]), depth, choices, place=place)
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, at each item drawn, a hexagonal pocket is cut into a flat face (pocket.md: a nut trap; schema 1.9), from a
#: stream of its own.
_NUT_TRAP = 0.04


def _onto_nut_trap(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """Now and then, from a stream of its own, a hexagonal pocket in a flat face (pocket.md): sized from the face, blind
    or right through, now and then a pattern of them, turned in the face now and then. What fits and keeps clear of
    the rest by the box round it; its solid, its side and its rims by its own outline (DrawKind.corners). Whether one
    was added to the plan."""
    hosts = [key for key, face in part.flats.items()
             if key[1] == 0 and not face.turned and not face.footed and face.shape != "frame" and not face.own and face.takes]  # fmt: skip
    if not hosts or rng.random() >= _NUT_TRAP:
        return False
    key = rng.choice(hosts)
    face = part.flats[key]
    small = {
        "ring": (face.half[0] - face.inner) / 2,
        "disc": face.half[0],
        "profile": face.widest,
    }.get(face.shape, min(face.half))
    top = max(1.6, min(12.0, small / 2))
    for _ in range(10):
        flats = _q(rng.uniform(2.0, top * 1.3))
        depth = (None if face.exit is not None and rng.random() < 0.3
                 else _q(rng.uniform(0.5, max(0.6, face.material - GAP - 0.1))))  # fmt: skip
        f = Feature(f"i{k}", "pocket", {"across_flats": flats}, (key[0], key[2]), depth, {"shape": "hexagon"})
        pattern = _pattern(rng, face, 2 * flats) if rng.random() < 0.3 else None
        fixed = (set(face.axes) if pattern is not None and _pattern_draw(pattern.kind).at_the_corners
                 else set())  # fmt: skip
        whole = pattern is not None and _pattern_draw(pattern.kind).round_whole
        place = {}
        for i, axis in enumerate(face.axes):
            if axis not in fixed:
                room = (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.6
                place[axis] = _position(rng, axis, room, whole)
        candidate = replace(f, place=place, pattern=pattern)
        candidate = _turned_now_and_then(rng, candidate, face) or candidate
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, at each item drawn, a pocket of an outline of its own is cut into a flat face (pocket.md; schema 1.9),
#: from a stream of its own.
_OUTLINED = 0.03


def _onto_outlined_pocket(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """Now and then, from a stream of its own, a pocket of one of the outlines an extrusion is drawn with (an L, a T, a
    stadium, a plate's corner: pocket.md), in a flat face, sized from it, blind or right through, now and then a
    pattern of them. What fits, and keeps clear, by the box round its outline; its solid and its side by its outline
    (DrawKind.own_outline). Whether one was added to the plan."""
    hosts = [key for key, face in part.flats.items()
             if key[1] == 0 and not face.turned and not face.footed and face.shape in ("rect", "disc", "profile")
             and face.takes]  # fmt: skip
    if not hosts or rng.random() >= _OUTLINED:
        return False
    key = rng.choice(hosts)
    face = part.flats[key]
    room = (face.widest,) * 2 if face.shape == "profile" else (0.7 * face.half[0],) * 2 if face.shape == "disc" \
        else face.half
    for _ in range(10):
        shape = rng.choice(PUSHED)
        a, b = (_q(2 * h * rng.uniform(0.2, 0.6)) for h in room)
        if shape == "L":
            values = {"a": a, "b": b, "t": _q(rng.uniform(min(a, b) / 6, min(a, b) / 2.5))}
        elif shape == "T":
            w, h = _q(a, 0.002), _q(b, 0.002)
            values = {"w": w, "h": h, "t": _even(rng, h / 6, h / 2.5), "s": _even(rng, w / 6, w / 2.5)}
        elif shape == "stadium":
            w = _even(rng, 0.4 * b, b)
            values = {"l": _even(rng, w + 1.5, max(w + 1.6, a)), "w": w}
        else:
            values = {"a": a, "b": b, "r": _q(rng.uniform(min(a, b) / 8, min(a, b) / 2.5)),
                      "c": _q(rng.uniform(min(a, b) / 8, min(a, b) / 2.5))}  # fmt: skip
        depth = (None if face.exit is not None and rng.random() < 0.3
                 else _q(rng.uniform(0.5, max(0.6, face.material - GAP - 0.1))))  # fmt: skip
        f = Feature(f"i{k}", "pocket", {}, (key[0], key[2]), depth, {"shape": "profile"},
                    outline=(shape, tuple(values.items())))  # fmt: skip
        try:
            (h1, h2), _ = _footprint(f, face.axes)
        except DoesNotFitError:
            continue
        pattern = _pattern(rng, face, 2 * max(h1, h2)) if rng.random() < 0.2 else None
        fixed = (set(face.axes) if pattern is not None and _pattern_draw(pattern.kind).at_the_corners
                 else set())  # fmt: skip
        whole = pattern is not None and _pattern_draw(pattern.kind).round_whole
        place = {axis: _position(rng, axis, (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.4,
                                 whole) for i, axis in enumerate(face.axes) if axis not in fixed}  # fmt: skip
        candidate = replace(f, place=place, pattern=pattern)
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where the part has a rod's side, a keyway is cut along it (slot.md, "Round a side"), from a stream of its
#: own; and how often one through goes through everything (revision 28, step 4), from another.
_KEYWAY, _KEYWAY_EVERYTHING = 0.15, 0.3


def _onto_keyway(rng: random.Random, k: int, plan: list[Feature], part: _Part, ends: random.Random | None = None,
                 pockets: random.Random | None = None, rounds: random.Random | None = None,
                 outlined: random.Random | None = None) -> bool:  # fmt: skip
    """Now and then, from a stream of its own, a keyway along a rod's side (slot.md, "Round a side"): a slot along its
    axis, at an angle round it (now and then a circle of them), blind or right through; one through, now and then,
    from a stream of its own (``ends``), through everything (revision 28, step 4); now and then, from another
    (``pockets``), a pocket there instead (:func:`_onto_round_pocket`; now and then, from another, ``outlined``, a
    hexagonal one or one of a drawn outline, :func:`_onto_outlined_round_pocket`), or, from another (``rounds``), a
    slot running round the side (:func:`_onto_round_slot`), or the keyway where none fits. Whether one was added."""
    sides = [key for key, side in part.rounds.items() if key[1] == 0 and key[2] == "side" and not side.leans
             and side.half is None and not side.footed]  # fmt: skip
    if not sides or rng.random() >= _KEYWAY:
        return False
    key = rng.choice(sides)
    if pockets is not None and pockets.random() < _ROUND_POCKET:
        if outlined is not None and outlined.random() < _ROUND_POCKET_OUTLINED \
                and _onto_outlined_round_pocket(outlined, k, plan, part, key):  # fmt: skip
            return True
        if _onto_round_pocket(pockets, k, plan, part, key):
            return True
    if rounds is not None and rounds.random() < _SLOT_ROUND and _onto_round_slot(rounds, k, plan, part, key):
        return True
    side = part.rounds[key]
    for _ in range(10):
        wide = _q(rng.uniform(1.5, max(1.6, min(side.radius / 1.5, 8.0))))
        long = _q(wide + rng.uniform(1.0, max(1.2, side.length / 2)))
        depth = None if rng.random() < 0.3 else _q(rng.uniform(0.5, max(0.6, 0.6 * side.radius)))
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4])}) if depth is not None and rng.random() < 0.2 \
            else None
        end = End() if depth is None and ends is not None and ends.random() < _KEYWAY_EVERYTHING else None
        candidate = Feature(f"i{k}", "slot", {"length": long, "width": wide}, (key[0], "side"), depth,
                            {"along": side.axis, "ends": "round" if rng.random() < 0.7 else "square"}, None,
                            {side.axis: _position(rng, side.axis, side.length * 0.25, False)},
                            _q(rng.uniform(0, 359), 0.5), pattern, end=end)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where a keyway would be cut (:func:`_onto_keyway`) and no pocket is, a slot running round the rod's side
#: is cut instead (slot.md, "Round a side"), from a stream of its own; and how often it goes right through.
_SLOT_ROUND, _SLOT_ROUND_THROUGH = 0.3, 0.3


def _onto_round_slot(rng: random.Random, k: int, plan: list[Feature], part: _Part, key: tuple[str, int, str]) -> bool:
    """A slot running round a rod's side (slot.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 4), drawn
    from ``rng``: along an axis square to the side's, its length round the side and its width along its axis, round or
    square ended, at an angle round it (now and then a circle of them), blind or right through (across a solid rod; a
    window in a tube's wall). Whether one was added."""
    side = part.rounds[key]
    for _ in range(10):
        wide = _q(rng.uniform(1.5, max(1.6, min(side.length / 3, 8.0))))
        long = _q(wide + rng.uniform(0.5, max(0.6, min(side.radius, 12.0))))
        depth = None if rng.random() < _SLOT_ROUND_THROUGH else _q(rng.uniform(0.5, max(0.6, 0.5 * side.radius)))
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4])}) if depth is not None and rng.random() < 0.2 \
            else None
        candidate = Feature(f"i{k}", "slot", {"length": long, "width": wide}, (key[0], "side"), depth,
                            {"along": rng.choice(TURN_AXES[side.axis]), "ends": "round" if rng.random() < 0.6 else "square"},
                            None, {side.axis: _position(rng, side.axis, side.length * 0.25, False)},
                            _q(rng.uniform(0, 359), 0.5), pattern)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often, where a keyway would be cut (:func:`_onto_keyway`), a pocket is cut into the rod's side instead
#: (pocket.md, "Round a side"), from a stream of its own; and how often one is round, how often right through, how
#: often through everything.
_ROUND_POCKET, _ROUND_POCKET_CIRCLE, _ROUND_POCKET_THROUGH, _ROUND_POCKET_EVERYTHING = 0.4, 0.3, 0.25, 0.1


#: How often, where a pocket would be cut into a rod's side (:func:`_onto_round_pocket`), it is a hexagonal one or one of
#: a drawn outline instead, from a stream of its own (revision 28, step 4).
_ROUND_POCKET_OUTLINED = 0.3


def _onto_outlined_round_pocket(rng: random.Random, k: int, plan: list[Feature], part: _Part,
                                key: tuple[str, int, str]) -> bool:  # fmt: skip
    """A hexagonal pocket, or one of the outlines an extrusion is drawn with (an L, a T, a stadium, a plate's corner),
    into a rod's side (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 4), drawn from ``rng``: its
    first axis round the side, its second along it, at an angle round it (now and then a circle of them), blind or
    right through. Whether one was added."""
    side = part.rounds[key]
    for _ in range(10):
        reach = rng.uniform(1.0, max(1.1, side.radius / 2.5))
        depth = None if rng.random() < 0.25 else _q(rng.uniform(0.5, max(0.6, 0.45 * side.radius)))
        if rng.random() < 0.5:
            sizes: dict[str, float] = {"across_flats": _q(reach * math.sqrt(3.0))}  # its corners round the side
            candidate = Feature(f"i{k}", "pocket", sizes, (key[0], "side"), depth, {"shape": "hexagon"})
        else:
            shape = rng.choice(PUSHED)
            a, b = _q(2 * reach), _q(rng.uniform(1.5, max(1.6, min(side.length / 3, 12.0))))
            if shape == "L":
                values = {"a": a, "b": b, "t": _q(rng.uniform(min(a, b) / 6, min(a, b) / 2.5))}
            elif shape == "T":
                w, h = _q(a, 0.002), _q(b, 0.002)
                values = {"w": w, "h": h, "t": _even(rng, h / 6, h / 2.5), "s": _even(rng, w / 6, w / 2.5)}
            elif shape == "stadium":
                w = _even(rng, 0.4 * b, b)
                values = {"l": _even(rng, w + 1.5, max(w + 1.6, a)), "w": w}
            else:
                values = {"a": a, "b": b, "r": _q(rng.uniform(min(a, b) / 8, min(a, b) / 2.5)),
                          "c": _q(rng.uniform(min(a, b) / 8, min(a, b) / 2.5))}  # fmt: skip
            candidate = Feature(f"i{k}", "pocket", {}, (key[0], "side"), depth, {"shape": "profile"},
                                outline=(shape, tuple(values.items())))  # fmt: skip
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3])}) if depth is not None and rng.random() < 0.2 \
            else None
        candidate = replace(candidate, place={side.axis: _position(rng, side.axis, side.length * 0.25, False)},
                            angle=_q(rng.uniform(0, 359), 0.5), pattern=pattern)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _onto_round_pocket(rng: random.Random, k: int, plan: list[Feature], part: _Part, key: tuple[str, int, str]) -> bool:
    """A pocket into a rod's side (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 4), drawn from
    ``rng``: rectangular (its length round the side, its width along its axis, its corners now and then rounded) or
    round, at an angle round it (now and then a circle of them), blind, right through (a window in a tube's wall) or,
    from a solid rod, through everything. Whether one was added."""
    side = part.rounds[key]
    for _ in range(10):
        roll = rng.random()
        sizes: dict[str, float] = {}
        if rng.random() < _ROUND_POCKET_CIRCLE:
            shape = "circle"
            sizes["diameter"] = _q(rng.uniform(1.5, max(1.6, min(side.radius, 12.0))))
        else:
            shape = "rectangle"
            sizes["length"] = _q(rng.uniform(1.5, max(1.6, min(side.radius, 12.0))))
            sizes["width"] = _q(rng.uniform(1.5, max(1.6, min(side.length / 2, 20.0))))
            if rng.random() < 0.4:
                sizes["corner_radius"] = _q(rng.uniform(0.2, max(0.3, min(sizes["length"], sizes["width"]) / 2)))
        through = roll < _ROUND_POCKET_THROUGH + _ROUND_POCKET_EVERYTHING
        depth = None if through else _q(rng.uniform(0.3, max(0.4, 0.4 * side.radius)))
        end = End() if roll < _ROUND_POCKET_EVERYTHING else None
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4])}) if depth is not None and rng.random() < 0.2 \
            else None
        candidate = Feature(f"i{k}", "pocket", sizes, (key[0], "side"), depth, {"shape": shape}, None,
                            {side.axis: _position(rng, side.axis, side.length * 0.25, False)},
                            _q(rng.uniform(0, 359), 0.5), pattern, end=end)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


#: How often a part gets a pin through a plate, after its other items, where the first body has a face a cut right
#: through comes out of the far side of (schema 1.14), from a stream of its own; how often its length is half each way
#: from the face; and how far it comes out of the far side, at least (mm).
_PIN, _PIN_SYMMETRIC, _PIN_OUT = 0.15, 0.3, 1.0
#: The most material a pin is drawn through (mm): a plate's, not a block's length.
_PIN_THROUGH = 30.0


def _onto_pin(rng: random.Random, k: int, plan: list[Feature], part: _Part) -> bool:
    """A pin through a plate (schema 1.14; V2-stage4b-0c.md 3.5, revision 22), drawn after a part's other items now and
    then, from a stream of its own:
    a cylinder, a boss or a post standing on a face of the first body that a cut right through comes out of the far
    side of, going on behind its foot through all the material under it and out of the far face by 1 to 8 mm (its
    second direction), or, now and then, its length half each way from the face, long enough to come out so. Whether
    one was added."""
    first = plan[0].id
    faces = [key for key, g in part.flats.items() if key[0] == first and key[1] == 0 and not g.turned and g.takes
             and g.hollow is None and g.exit is not None and g.exit in part.flats and g.level and g.dome <= 0
             and g.flare[1] <= 0 and g.slant is None and not g.leans and g.material <= _PIN_THROUGH]  # fmt: skip
    if not faces:
        return False
    key = rng.choice(faces)
    face = part.flats[key]
    narrow = min(face.half) if face.shape in ("rect", "profile") else face.half[0]
    from forge_spec.schema import KINDS

    kinds = sorted(name for name in KINDS if _draw(name).pins)
    for _ in range(10):
        kind = rng.choice(kinds)
        across = _q(rng.uniform(2.0, max(2.5, min(12.0, narrow / 2))))
        out = _q(rng.uniform(_PIN_OUT, 8.0))
        symmetric = rng.random() < _PIN_SYMMETRIC
        length = _q(2 * (face.material + out)) if symmetric else _q(rng.uniform(3.0, 25.0))
        sizes = _draw(kind).pin_sizes(rng, across, length, min(12.0, narrow / 2))
        place = {axis: _position(rng, axis, (face.half[i] if face.shape in ("rect", "profile") else face.half[0]) * 0.3,
                                 False) for i, axis in enumerate(face.axes)}  # fmt: skip
        candidate = Feature(f"i{k}", kind, sizes, (key[0], key[2]), place=place,
                            second="symmetric" if symmetric else _q(face.material + out))  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _made_boxes(part: _Part) -> list[tuple[str, bool, Array, Array]]:
    """What is made so far, as the solver keeps a body made after it clear of it (placement._in_its_way): each solid
    added, by its own box; each copy of a cut, by the box round all its solids together (its counterbore's width the
    whole of its way, as the solver takes its widest outline: generated parts 2209 and 3381, a pin through a plate
    beside a counterbored hole through everything, or through the next face). Each by its item, and whether added."""
    found: list[tuple[str, bool, Array, Array]] = []
    cuts: dict[tuple[str, int], tuple[Array, Array]] = {}
    for step in (*part.steps, *part.late):
        lo, hi = bounds(step.solid)
        if step.add:
            found.append((step.item, True, lo, hi))
            continue
        key = (step.item, step.index)
        if key in cuts:
            a, b = cuts[key]
            cuts[key] = (np.minimum(a, lo), np.maximum(b, hi))
        else:
            cuts[key] = (lo, hi)
    found += [(item, False, lo, hi) for (item, _), (lo, hi) in cuts.items()]
    return found


def _through_its_face(f: Feature, copy_index: int, p: Array, n: Array, e1: Array, e2: Array, face: _Flat,
                      part: _Part, strict: bool, foot: _Foot, height: float, round_far_end: bool) -> None:  # fmt: skip
    """One copy of a body with a second direction standing on a flat face (schema 1.14): from its far end behind the
    face to its far face in front, as one solid (its length so much more; symmetric, half each way; its foot sunk into
    the face, schema 1.16, so much further behind it and less far in front). The generator
    draws it only going on through all the material under its foot and out of the far face, wholly on it, clear of
    what is there and of everything made before it but what it stands on; what is put on the far face after keeps
    clear of where it comes out. Only its far face takes things, the material under it its own whole length."""
    behind, front = (f.second, height) if isinstance(f.second, float) else (height / 2, height / 2) \
        if f.second == "symmetric" else (0.0, height)  # fmt: skip
    if f.start is not None:  # its foot off the face (schema 1.16): so much less behind it, so much more in front
        behind, front = behind - f.start, front + f.start
    (h1, h2), r = _footprint(f, face.axes)
    solid = Prism(_t(p), _t(e1), _t(e2), _t(n), (h1, h2), r, -behind, front)
    out = part.flats.get(face.exit) if face.exit is not None else None
    mine = _on_exit(face, out, foot) if out is not None else None
    if strict:
        if out is None or mine is None or face.hollow is not None or f.turn is not None or f.tilt is not None:
            raise DoesNotFitError(f"{f.id}: the generator draws a pin through a plate that comes out of its far face")
        if behind < face.material_under(foot) + _PIN_OUT - 1e-9 or behind < face.material + _PIN_OUT - 1e-9:
            raise DoesNotFitError(f"{f.id} doesn't come out of the far side of {face.key[0]}")
        if not out.holds(mine) or any(not mine.clear_of(other, GAP) for other in out.taken):
            raise DoesNotFitError(f"{f.id} comes out of {face.exit} where something is, or off it")
        lo, hi = bounds(replace(solid, high=0.0))
        for item, added, its_lo, its_hi in _made_boxes(part):
            if item == face.key[0] and added:
                continue  # what it stands on, which it goes through
            if np.all(lo < its_hi + GAP) and np.all(its_lo < hi + GAP):
                raise DoesNotFitError(f"{f.id} goes on behind its face into {item}")
    part.steps.append(Step(f.id, copy_index, True, solid, (0.0, 0.0)))
    up = _named(n)
    far = (f.id, copy_index, "+end" if round_far_end else up)
    part.flats[far] = _Flat(far, p + front * n, n.copy(), _flat_axes(up), "disc" if round_far_end else "rect",
                            (h1, h1) if round_far_end else (h1, h2), front + behind, None)  # fmt: skip
    if out is not None and mine is not None:
        out.taken.append(mine)


#: How often a part gets a hole through a plate and the boss or the cylinder standing over it, cut from the plate's
#: face (schema 1.15), after its other items, from a stream of its own; and how often it goes out through everything.
_OUT_THROUGH, _OUT_EVERYTHING = 0.3, 0.3


def _onto_out_through(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, after a part's other items, from a stream of its own: a hole cut into a face of the first body
    under a boss or a cylinder standing on it (round, square to it, untouched, one copy), at its point, narrower than
    it, blind or right through the material under the face, and going on out of the face (its second direction,
    schema 1.15) through the boss and out of its far end, flush with it or past it, or out through everything. Kept
    only if the part it makes is valid (:func:`_out_through`)."""
    first = plan[0].id
    flats = _build(tuple(plan), True).flats
    over = [g for g in plan if g.on is not None and g.on[0] == first and (first, 0, g.on[1]) in flats
            and _draw(g.kind).round_far_end
            and _draw(g.kind).stands(g) and g.pattern is None and g.turn is None and g.tilt is None
            and g.second is None and "diameter" in g.sizes and not any(h.of == g.id for h in plan)]  # fmt: skip
    if not over:
        return
    g = rng.choice(over)
    height = g.sizes[_draw(g.kind).stand_height]
    d = _q(rng.uniform(1.5, max(1.6, g.sizes["diameter"] - 2 * GAP - 1.0)))
    everything = rng.random() < _OUT_EVERYTHING
    second: float | str = "everything" if everything else _q(height + (0.0 if rng.random() < 0.4 else rng.uniform(0.5, 4.0)))
    depth = None if rng.random() < 0.5 else _q(rng.uniform(0.5, 6.0))
    # At its point: placed as it is, from an edge to its near edge the difference of their radii further.
    wider = (g.sizes["diameter"] - d) / 2
    place = {axis: replace(pos, distance=_q(pos.distance + wider)) if pos.mode == "side" and pos.to == "edge" else pos
             for axis, pos in g.place.items()}  # fmt: skip
    candidate = Feature(f"i{_next_index(plan)}", "hole", {"diameter": d}, g.on, depth, place=place,
                        second=second)  # fmt: skip
    try:
        render((*plan, candidate))
    except DoesNotFitError:
        return
    plan.append(candidate)


#: How often a part gets a hole's mouth out of its face, or a pin's foot sunk into it (schema 1.16), after its other
#: items, from a stream of its own; how often a pin, where there is one; and how far out or in, at most (mm).
_STARTED, _STARTED_PIN, _STARTED_MOST = 0.15, 0.5, 3.0


def _started_now_and_then(rng: random.Random, plan: list[Feature]) -> None:
    """Now and then, after a part's other items, from a stream of its own (schema 1.16; V2-stage4b-0c.md 3.5, revision
    24): a pin through a plate (:func:`_onto_pin`) sunk into its face, its far end behind as far again further out of
    the far side; or a plain hole square to a flat face, blind or right through, its mouth out of the face through
    the air there, as deep into the face as it was. Kept only if the part it makes is valid."""
    if rng.random() >= _STARTED:
        return
    flats = _build(tuple(plan), True).flats
    # Nothing rounds, chamfers or threads it (edges.md): Forge does neither to an item that starts off its face, yet.
    free = [k for k, g in enumerate(plan) if g.start is None and not any(h.of == g.id for h in plan)]
    pins = [k for k in free if isinstance(plan[k].second, float) and _draw(plan[k].kind).stands(plan[k])]
    holes = [k for k in free if _draw(plan[k].kind).starts_out and (g := plan[k]).on is not None
             and (g.on[0], 0, g.on[1]) in flats and g.tilt is None and g.second is None and g.recess is None
             and g.end is None and g.angle is None and g.latitude is None]  # fmt: skip
    pin = bool(pins) and (not holes or rng.random() < _STARTED_PIN)
    if not pins and not holes:
        return
    k = rng.choice(pins if pin else holes)
    g = plan[k]
    if pin:
        height = g.sizes[_draw(g.kind).stand_height]
        most = min(_STARTED_MOST, height / 2)
        if most < 0.5:
            return
        candidate = replace(g, start=-_q(rng.uniform(0.5, most)))
    else:
        candidate = replace(g, start=_q(rng.uniform(0.5, _STARTED_MOST)))
    try:
        render((*plan[:k], candidate, *plan[k + 1 :]))
    except DoesNotFitError:
        return
    plan[k] = candidate


def _out_clear(f: Feature, solid: Prism | Pushed, face: _Flat, part: _Part) -> None:
    """A cut whose mouth is out of its face (schema 1.16): where it runs through the air in front of the face, clear
    of everything made before it but what it is cut into (:func:`_started_now_and_then`). A DoesNotFitError where it
    isn't, or where its face is turned, or slants."""
    if face.turned or face.slant is not None or face.hollow is not None:
        raise DoesNotFitError(f"{f.id}: the generator starts a hole off a plain flat face")
    lo, hi = bounds(replace(solid, low=0.0))
    for earlier in (*part.steps, *part.late):
        if earlier.item == face.key[0] or not earlier.add:
            continue
        its_lo, its_hi = bounds(earlier.solid)
        if np.all(lo < its_hi + GAP) and np.all(its_lo < hi + GAP):
            raise DoesNotFitError(f"{f.id}'s mouth, out of its face, meets {earlier.item}")


def _out_through(f: Feature, face: _Flat, index: int, part: _Part, strict: bool) -> list[Copy]:
    """A hole on a flat face going on out of it (schema 1.15; :func:`_onto_out_through`): one copy, at its point, under
    a round item standing there, its mouth wholly within that item's foot and clear of its edge; blind (no deeper than
    the material under it) or right through it (out of the far face, wholly on it, clear of what is there); and out
    of the face as far as its second direction says, out of that item's far end all across its mouth (flush with it,
    or past it into the air), or out through everything made before it in front of the face. Nothing else made before
    it is in its way. What is put on that item's far end after keeps clear of where it comes out."""
    if f.pattern is not None or f.recess is not None or f.end is not None or f.turn is not None or f.outline is not None:
        raise DoesNotFitError(f"{f.id}: the generator cuts one plain hole out of its face")
    (at,) = _flat_spots(f, face)
    p = _point(face, at)
    n = face.normal
    e1, e2 = face.frame.u, face.frame.v
    r = f.sizes["diameter"] / 2
    over = None
    for step in part.steps:  # the round item standing over its mouth: its own solid, from the face out
        s = step.solid
        if not step.add or not isinstance(s, Prism) or step.item == face.key[0]:
            continue
        if fs.dist(_t(_v(s.centre)), _t(p)) < 1e-6 and abs(float(fv.matmul(_v(s.normal), n)) - 1.0) < 1e-9 \
                and s.corner >= min(s.half) - 1e-9:  # fmt: skip
            over = step
    if over is None:
        raise DoesNotFitError(f"{f.id}: nothing round stands over its mouth")
    s = over.solid
    assert isinstance(s, Prism)
    if r > s.half[0] - GAP:
        raise DoesNotFitError(f"{f.id} isn't within the foot of {over.item}")
    top = s.high
    if f.second == "everything":
        reach = 0.0
        for step in (*part.steps, *part.late):
            if step.add:
                lo, hi = bounds(step.solid)
                for j in range(8):
                    corner = np.array([(lo, hi)[(j >> i) & 1][i] for i in range(3)])
                    reach = max(reach, float(fv.matmul(corner - p, n)))
        out = reach + _PAST_ALL
    else:
        assert isinstance(f.second, float)
        out = f.second
    if strict and out < top - 1e-9:
        raise DoesNotFitError(f"{f.id} ends within {over.item}")
    material = face.material_under(face.foot(f, at))
    through = f.depth is None
    depth = material if through else float(f.depth or 0.0)
    if strict:
        if not through and depth > material - GAP:
            raise DoesNotFitError(f"{f.id} is deeper than the material under {face.key}")
        outer = part.flats.get(face.exit) if through and face.exit is not None else None
        if through:
            if outer is None:
                raise DoesNotFitError(f"{f.id} can't go right through {face.key}")
            mine = _on_exit(face, outer, face.foot(f, at))
            if not outer.holds(mine) or any(not mine.clear_of(o, GAP) for o in outer.taken):
                raise DoesNotFitError(f"{f.id} comes out through {face.exit} where something is, or off it")
        solid = Prism(_t(p), _t(e1), _t(e2), _t(n), (r, r), r, -depth, out)
        lo, hi = bounds(solid)
        for earlier in (*part.steps, *part.late):
            if earlier.item in (face.key[0], over.item):
                continue
            its_lo, its_hi = bounds(earlier.solid)
            if np.all(lo < its_hi + GAP) and np.all(its_lo < hi + GAP):
                raise DoesNotFitError(f"{f.id} goes into {earlier.item}")
    part.steps.append(Step(f.id, index, False, Prism(_t(p), _t(e1), _t(e2), _t(n), (r, r), r, -depth, out),
                           (REACH if through else 0.0, REACH)))  # fmt: skip
    far = part.flats.get((over.item, over.index, "+end"))
    if far is not None:  # what is put on its far end after keeps clear of where it comes out
        far.taken.append(_Foot(far.frame.plane(p + top * n), (r, r), r))
    if through and face.exit is not None and face.exit in part.flats:
        part.flats[face.exit].taken.append(_on_exit(face, part.flats[face.exit], face.foot(f, at)))
    return [Copy(f.id, index, face.key, _t(p), _t(n), face.axes)]


#: How often a hole goes inside a tube's bore, where there is one (item 2b's fourth step), from a stream of its own;
#: and how it ends: blind, out through the wall, through the next face, through everything, or up to a face.
_BORE = 0.2
_BORE_ENDS = (("blind", 0.3), ("through", 0.2), ("next", 0.15), ("everything", 0.15), ("up to", 0.2))


#: How often, where a hole would be cut out of a bore (:func:`_onto_bore`), a keyway or a pocket is cut there instead
#: (slot.md, pocket.md, "Round a side"), from a stream of its own; and how often a pocket, how often right through.
_BORE_KEYWAY, _BORE_POCKET, _BORE_THROUGH = 0.4, 0.3, 0.25


def _onto_bore_keyway(rng: random.Random, k: int, plan: list[Feature], key: tuple[str, int, str], side: _Round) -> bool:
    """A keyway along a bore's axis, or a pocket, cut out of it (an inside keyway: revision 28, step 4), drawn from
    ``rng``: at an angle round it (now and then a circle of them, blind), along it from its ends; blind or out through
    the wall. Whether one was added."""
    wall = side.radius - side.bore
    for _ in range(10):
        wide = _q(rng.uniform(1.5, max(1.6, min(side.bore / 1.5, 8.0))))
        long = _q(wide + rng.uniform(1.0, max(1.2, side.length / 2)))
        through = rng.random() < _BORE_THROUGH
        depth = None if through else _q(rng.uniform(0.5, max(0.6, wall - 2 * GAP)))
        pattern = Pattern("circle", {}, {"count": rng.choice([2, 3, 4])}) if depth is not None and rng.random() < 0.2 \
            else None
        place = {side.axis: _position(rng, side.axis, side.length * 0.25, False)}
        angle = _q(rng.uniform(0, 359), 0.5)
        if rng.random() < _BORE_POCKET:
            sizes = {"length": wide, "width": long}
            if rng.random() < 0.4:
                sizes["corner_radius"] = _q(rng.uniform(0.2, max(0.3, wide / 2)))
            candidate = Feature(f"i{k}", "pocket", sizes, (key[0], "bore"), depth, {"shape": "rectangle"}, None, place,
                                angle, pattern)  # fmt: skip
        else:
            candidate = Feature(f"i{k}", "slot", {"length": long, "width": wide}, (key[0], "bore"), depth,
                                {"along": side.axis, "ends": "round" if rng.random() < 0.5 else "square"}, None, place,
                                angle, pattern)  # fmt: skip
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _onto_bore(rng: random.Random, k: int, plan: list[Feature], part: _Part, keyways: random.Random | None = None) -> bool:
    """Now and then, from a stream of its own, a hole from inside a tube's bore (hole.md, "On a round side"; item 2b's
    fourth step): at an angle round it (now and then a circle of them), along it from its ends; blind, out through the
    wall, through the next face, through everything, or (squared to a quarter turn, blind, then) up to a flat face
    square to it behind it, as deep as drawn, its offset what is left (:func:`_curved_targets`). Whether one was
    added."""
    bores = [key for key in part.bores if key[1] == 0]
    if not bores or rng.random() >= _BORE:
        return False
    key = rng.choice(bores)
    side = part.bores[key]
    wall = side.radius - side.bore
    # Now and then, from a stream of its own, a keyway or a pocket out of the bore instead (revision 28, step 4), or the
    # hole where none fits.
    if keyways is not None and keyways.random() < _BORE_KEYWAY and _onto_bore_keyway(keyways, k, plan, key, side):
        return True
    for _ in range(10):
        r = _q(rng.uniform(0.75, max(0.8, min(side.bore / 3, side.length / 6, 4.0))))
        roll, how = rng.random(), _BORE_ENDS[-1][0]
        for name, share in _BORE_ENDS:
            if roll < share:
                how = name
                break
            roll -= share
        blind = how in ("blind", "up to")
        depth = _q(rng.uniform(0.5, max(0.6, wall - 2 * GAP))) if blind else None
        end = End() if how == "everything" else End(next=True) if how == "next" else None
        angle = _q(rng.uniform(0, 359), 0.5)
        pattern = (Pattern("circle", {}, {"count": rng.choice([2, 3, 4, 6])})
                   if how != "up to" and rng.random() < 0.3 else None)  # fmt: skip
        if how == "up to":  # square to a face only along one of the part's axes: at a quarter turn
            angle = 90.0 * round(angle / 90.0) % 360.0
        candidate = Feature(f"i{k}", "hole", {"diameter": _q(2 * r)}, (key[0], "bore"), depth, {}, None,
                            {side.axis: _position(rng, side.axis, side.length * 0.25, False)}, angle, pattern,
                            end=end)  # fmt: skip
        try:
            built = _build((*plan, candidate), True)
        except DoesNotFitError:
            continue
        if how == "up to":
            assert depth is not None
            targets = _curved_targets(depth, built.copies.get(candidate.id, []), built)
            if not targets:
                continue
            (item, name), offset, deep = rng.choice(targets)
            candidate = replace(candidate, depth=deep, end=End((item, name), offset))
        try:
            render((*plan, candidate))
        except DoesNotFitError:
            continue
        plan.append(candidate)
        return True
    return False


def _spelled_now_and_then(rng: random.Random, plan: list[Feature], part: _Part) -> None:
    """Now and then, from a stream of its own, the item just added named along its flat face's own axes, u and v
    (schema 1.4): the same part, said otherwise."""
    f = plan[-1]
    if f.on is None or f.own_axes is not None or rng.random() >= _SPELLED:
        return
    face = part.flats.get((f.on[0], 0, f.on[1]))
    if face is not None:
        plan[-1] = replace(f, own_axes=face.axes)


# ----------------------------------------------------------------------
# Impossible on purpose
# ----------------------------------------------------------------------
def _deep_is_impossible(f: Feature, face: _Flat, part: _Part) -> bool:
    """Whether a cut made deeper than the material under it, by a millimetre, would be impossible: where that is known
    to the millimetre (through to the face a cut right through comes out on), and nothing is there where it would come
    out.

    Something standing on that face over where it comes out takes it on into itself (a blind cut stays in its body
    and what that stands on: the writer is told to make the standing thing first and stand the body on it), and a
    face pressed against another takes it on into that (generated parts 2780 and 2960's impossible parts, a hole
    1 mm past its body's floor into a post standing under it, were told as the writer's to restructure, not as
    impossible). The face keeps what takes it, not what each is, so anything there (another cut coming out too) leaves
    it out.
    """
    if face.exit is None:
        return False
    out = part.flats.get(face.exit)
    if out is None:
        return False
    for at in _flat_spots(f, face):
        mine = _on_exit(face, out, face.foot(f, at))
        if any(not mine.clear_of(foot, GAP) for foot in out.taken):
            return False
    return True


def impossible(seed: int) -> Case:
    """A valid part with one item made not to fit, and why: off its face, deeper than its material, or its copies overlapping."""
    rng = random.Random(seed)
    for attempt in range(40):
        case = generate(seed * 1000 + attempt, 4)
        # On flat faces only: not round a side, on a ball's surface, or at an angle round a round tab's end.
        # Nor one going on out of its face through what stands over its mouth (schema 1.15), which isn't made off its
        # place or in a row (generated parts 1680, 1720: their impossible parts, not drawn at all).
        cuts = [f for f in case.plan if _draw(f.kind).misfits and f.on is not None and f.pattern is None
                and f.on[1] not in ("side", "surface", "bore") and not (f.angle is not None and f.on[1][0] in "+-")
                and f.turn is None and f.tilt is None and f.end is None and f.second is None]  # fmt: skip
        if not cuts:
            continue
        f = rng.choice(cuts)
        part = _build(case.plan[: case.plan.index(f)], True)
        face = part.flats.get((f.on[0], 0, f.on[1]))  # type: ignore[index]
        if face is None:
            # A pocket's floor round a rod's side (revision 28, step 4: generator._onto_round_floor) is no flat face
            # of the part's (generated parts 1720, 2050, 2130, 2810, 3090, 3490, 3740 and 4750: their impossible
            # parts, a KeyError).
            continue
        if face.far_of is not None and f.depth is None:
            # Right through the far face of what stands on a ball or a cone: one plain hole on its axis only, never
            # off it or in a row (revision 28, step 4's twenty-first part; generated part 10's impossible part).
            continue
        # Deeper than the material under it only where that is known to the millimetre: through to the face a
        # cut right through comes out on. Elsewhere the face's material is only how deep cuts are drawn (a
        # boss's far end round a tube's side, its height: the tube's wall is under it too, generated
        # part 870's impossible part, built).
        ways = ["off", "overlap"] if not _deep_is_impossible(f, face, part) else ["off", "deep", "overlap"]
        how = rng.choice(ways)
        (h1, _), _ = _footprint(f, face.axes)
        if how == "off":
            room = face.half[0]
            broken = replace(
                f,
                place={
                    **f.place,
                    face.axes[0]: Position("offset", _q(room - h1 + 1.0)),
                },
            )
            why = "it runs off its face"
        elif how == "deep":
            broken = replace(f, depth=_q(face.material + 1.0))
            why = "it is deeper than the material under it"
        else:
            broken = replace(
                f, pattern=Pattern("row", {"pitch": _q(h1)}, {"count": 2}, face.axes[0])
            )
            why = "its copies overlap"
        plan = tuple(broken if g.id == f.id else g for g in case.plan)
        try:
            render(plan)
        except DoesNotFitError:
            loose = render(plan, strict=False)
            return Case(plan, loose.brief, loose.items, None, why)
    raise RuntimeError(f"no impossible part found from seed {seed}")


# ----------------------------------------------------------------------
# One leaf changed
# ----------------------------------------------------------------------
_LINEAR = (
    (0.5, 0.05),
    (3, 0.1),
    (6, 0.1),
    (30, 0.2),
    (120, 0.3),
    (400, 0.5),
    (1000, 0.8),
)
_ANGLES = ((10, 1.0), (50, 0.5), (120, 1 / 3), (400, 1 / 6), (math.inf, 1 / 12))


def _general(value: float) -> float:
    """ISO 2768-m's linear tolerance for a size (sizes.md), and 0.05 under 0.5 mm."""
    v = abs(value)
    if v < 0.5:
        return 0.05
    for bound, t in _LINEAR[1:]:
        if v <= bound:
            return t
    return 1.2


def _general_angle(side: float) -> float:
    for bound, t in _ANGLES:
        if side <= bound:
            return t
    return 1 / 12


def mutants(case: Case) -> Iterator[tuple[tuple[str, str], Case]]:
    """For every leaf field of every item, the part with that one value changed beyond its tolerance, where some change of it still makes a valid part.

    Each change is tried in turn (a size or a place moved three times its
    general tolerance and 0.3 mm more, one way, the other, then twice as
    far; a count one fewer, or one more; a choice the other way; an item on
    another face of its host; through made blind) until one makes a valid
    part. A pocket's shape isn't changed (a circle has a diameter where a
    rectangle has a length and width), nor a pitch along which a grid has
    one copy (it moves nothing).
    """
    for f in case.plan:
        for leaf, changes in _changes(f, case.plan):
            made = _changed(case, f, changes)
            if made is not None:
                yield (f.id, leaf), made


def _changed(case: Case, f: Feature, changes: Iterable[Feature]) -> Case | None:
    """The first of an item's changes that makes a valid part."""
    for changed in changes:
        with contextlib.suppress(DoesNotFitError):
            return render(tuple(changed if g.id == f.id else g for g in case.plan))
    return None


def one_mutant(case: Case, seed: int) -> tuple[tuple[str, str], Case] | None:
    """One of a part's :func:`mutants`, each as likely as another (None where it has none), without making the rest: its
    leaves are tried in an order drawn from the seed until one has a change that makes a valid part. (A part's mutants
    are some forty, each made anew: making all of them to take one was an eighth of an exit's time.)"""
    leaves = [(f, leaf, changes) for f in case.plan for leaf, changes in _changes(f, case.plan)]
    random.Random(f"forge-eval one mutant {seed}").shuffle(leaves)
    for f, leaf, changes in leaves:
        made = _changed(case, f, changes)
        if made is not None:
            return (f.id, leaf), made
    return None


def _by(value: float) -> list[float]:
    """How far to move a size: beyond its general tolerance, both ways, then twice as far."""
    by = 3 * _general(value) + 0.3
    return [by, -by, 2 * by, -2 * by]


def _changes(f: Feature, plan: Plan) -> Iterator[tuple[str, list[Feature]]]:
    """Each leaf of a feature, and the changes of it to try in turn (an outline: each of its sizes moved, one at a time)."""
    if f.outline is not None:
        shape, values = f.outline
        yield (
            "profile",
            [replace(f, outline=(shape, tuple((k, _q(v + d) if k == name else v) for k, v in values)))
             for name, value in values if value > 0 for d in _by(value)],
        )  # fmt: skip
    for name, value in f.sizes.items():
        yield (
            name,
            [replace(f, sizes={**f.sizes, name: _q(value + d)}) for d in _by(value)],
        )
    for k, (about, degrees) in enumerate(f.turns):  # the whole part turned (schema 1.12): an angle, or its axis
        angles = [_q(degrees + m, 0.5) for m in (8.0, -8.0, 16.0, -16.0)]
        yield (f"orientation.turns.{k}.angle",
               [replace(f, turns=(*f.turns[:k], (about, a), *f.turns[k + 1 :])) for a in angles if 0.0 < abs(a) < 360.0])  # fmt: skip
        neighbours = {f.turns[j][0] for j in (k - 1, k + 1) if 0 <= j < len(f.turns)}
        yield (f"orientation.turns.{k}.about",
               [replace(f, turns=(*f.turns[:k], (other, degrees), *f.turns[k + 1 :]))
                for other in "xyz" if other != about and other not in neighbours])  # fmt: skip
    if isinstance(f.second, float):  # its second direction (schema 1.14): further behind its face, or less far
        yield "second", [replace(f, second=_q(f.second + d)) for d in _by(f.second) if f.second + d > 0]
    if f.start is not None and _draw(f.kind).stands(f):  # its foot sunk into its face (schema 1.16): deeper, or less
        yield "start.offset", [replace(f, start=_q(f.start + d)) for d in _by(abs(f.start)) if f.start + d < 0]
    if f.at is not None:  # a body at its own place (schema 1.13): its point moved along each axis
        for k, axis in enumerate("xyz"):
            yield (f"at.{axis}", [replace(f, at=tuple(_q(v + d) if j == k else v for j, v in enumerate(f.at)))  # type: ignore[arg-type]
                                  for d in _by(abs(f.at[k]))])  # fmt: skip
    if f.end is not None and f.end.face is not None and f.depth is not None:
        # Up to a face: less far short of it, or further (its depth as drawn with it).
        end = f.end
        yield "depth", [replace(f, depth=_q(f.depth + d), end=replace(end, offset=_q(end.offset - d)))
                        for d in _by(f.depth) if end.offset - d >= 0]  # fmt: skip
    elif f.depth is not None:
        yield "depth", [replace(f, depth=_q(f.depth + d)) for d in _by(f.depth)]
    elif _draw(f.kind).cut_out:  # through (everything) made blind
        if f.end is not None and f.end.as_of:  # through what stands over its end too
            yield "depth.as_of", [replace(f, end=replace(f.end, as_of=""))]
        below = _recess_depth(f) + GAP
        yield "depth", [replace(f, depth=_q(below + d), end=None) for d in (0.5, 0.1)]
    if f.recess is not None:
        what, d, third = f.recess
        yield (
            f"{what}.diameter",
            [replace(f, recess=(what, _q(d + m), third)) for m in _by(d)],
        )
        if what == "counterbore":
            yield (
                f"{what}.depth",
                [replace(f, recess=(what, d, _q(third + m))) for m in _by(third)],
            )
        else:
            yield (
                f"{what}.angle",
                [
                    replace(f, recess=(what, d, _q(third + m, 0.5)))
                    for m in (8.0, -8.0, 16.0, -16.0)
                ],
            )
    if _draw(f.kind).rounds_edges:
        # Another of the edge sets of what it rounds (a joint's needs what it meets; so none goes to or from one; nor
        # where either names the same rim).
        target = next(g for g in plan if g.id == f.of)
        sets = _draw(target.kind).roundable(target.on is None)
        current = f.choices["which"]
        yield (
            "edges",
            [
                replace(f, choices={"which": w})
                for w in sets
                if w not in (current, "joint") and current != "joint" and not _draw(target.kind).one_rim(target)
            ] + [replace(f, choices={"which": w}) for w in _others_listed(current)],
        )
    for name, choice in f.choices.items():
        if name == "shape" or _draw(f.kind).rounds_edges:
            continue
        others = {
            "ends": ["round", "square"],
            "end": ["round", "square"],
            "along": ["x", "y", "z"],
            "thickness_along": ["x", "y", "z"],
            "mode": ["engrave", "emboss"],
            "hand": ["right", "left"],
            "portion": ["whole", "upper_half"],
        }[name]
        yield (
            name,
            [replace(f, choices={**f.choices, name: o}) for o in others if o != choice],
        )
    yield from _draw(f.kind).own_changes(f, plan)
    # (Where a rounding's rule names the face it is on, or which way that faces, the rule would be of another edge than
    # the rounding with it: two things changed, not one.)
    if f.on is not None and not any(g.of == f.id and g.rule is not None and {"round", "along"} & {*g.rule} for g in plan):
        host = next(g for g in plan if g.id == f.on[0])
        yield (
            "on",
            [
                replace(f, on=(host.id, face))
                for face in _faces_of(host)
                if face != f.on[1]
            ],
        )
    for axis, pos in f.place.items():
        if pos.mode in ("offset", "side"):
            moved = [
                replace(pos, distance=_q(pos.distance + d)) for d in _by(pos.distance)
            ]
        else:  # centred, said or assumed: moved off the centre
            moved = [Position("offset", _q(d)) for d in _by(0.0)]
        yield f"place.{axis}", [replace(f, place={**f.place, axis: m}) for m in moved]
    if f.turn is not None:
        # Turned a little more or less in its face, or a quarter turn (unless it is the same so turned).
        turned = [f.turn + d for d in (5.0, -5.0, 20.0, -20.0)]
        most = 360.0 if _draw(f.kind).turns_all_round else 180.0
        yield "place.turn", [replace(f, turn=_q(t, 0.5)) for t in turned if 0.0 < t < most]
    if f.tilt is not None:
        # Leaning a little more or less (within what Forge leans), or another way along the face's axes.
        tilt, towards = f.tilt
        more = [tilt + d for d in (5.0, -5.0, 15.0, -15.0)]
        yield "tilt", [replace(f, tilt=(_q(t, 0.5), towards)) for t in more if 0.0 < t <= _MOST_LEAN]
        ways = [("-" if towards[0] == "+" else "+") + towards[1], *(s + a for a in "xyz" if a != towards[1]
                                                                     for s in "+-")]  # fmt: skip
        yield "tilt_towards", [replace(f, tilt=(tilt, way)) for way in ways]
    if f.latitude is not None:
        # On a ball's surface: a little further up or down it, and a little further round its pole.
        yield "place.latitude", [replace(f, latitude=_q(f.latitude + d, 0.5)) for d in (8.0, -8.0, 16.0, -16.0)]
        if abs(f.latitude - 90.0) > 1e-9:  # at its pole, round it is where it is
            yield "place.angle", [replace(f, angle=_q((f.angle or 0.0) + d, 0.5)) for d in (15.0, -15.0, 40.0, -40.0)]
    elif f.angle is not None:
        # A hole turned a little round its side; something standing round it, a quarter or a half.
        turned = _draw(f.kind).turned(f.angle)
        yield "place.angle", [replace(f, angle=_q(a, 0.5)) for a in turned]
    if f.pattern is not None:
        yield from _pattern_changes(f, f.pattern)


def _faces_of(f: Feature) -> tuple[str, ...]:
    """The faces of an item that may take things, by name (frame.md and each kind's page)."""
    return _draw(f.kind).faces_of(f)


def _pattern_changes(f: Feature, p: Pattern) -> Iterator[tuple[str, list[Feature]]]:
    prefix = f"place.pattern.{p.kind}"
    for name, value in p.values.items():
        if (
            _pattern_draw(p.kind).counted_per_axis
            and p.counts.get("count_" + name[len("pitch_") :], 2) == 1
        ):
            continue  # one copy along it: its pitch moves nothing
        if name == "start":
            changes = [_q(value + d, 0.5) for d in (6.0, -6.0, 12.0, -12.0)]
        else:
            changes = [_q(value + d) for d in _by(value)]
        yield (
            f"{prefix}.{name}",
            [
                replace(f, pattern=replace(p, values={**p.values, name: v}))
                for v in changes
            ],
        )
    for name, n in p.counts.items():
        counts = [m for m in (n - 1, n + 1) if m >= 1]
        yield (
            f"{prefix}.{name}",
            [
                replace(f, pattern=replace(p, counts={**p.counts, name: m}))
                for m in counts
            ],
        )
    if p.axis:
        yield (
            f"{prefix}.axis",
            [replace(f, pattern=replace(p, axis=a)) for a in "xyz" if a != p.axis],
        )

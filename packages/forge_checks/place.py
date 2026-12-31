"""Where the definitions put every item: the judge's own placement.

The oracle and the checks never use the placement solver's coordinates
(:mod:`forge_spec.placement`); they place every item again here, from the
spec's fields and the written definitions (docs/definitions: frame.md,
place.md and each kind's page), sharing no code with the solver (rule R2,
docs/V2-stage2.md section 5.1). At confirmation the two layouts are compared
(:func:`compare_layouts`), and any difference is a Forge bug: the part is
held, with both answers.

What it works out, for every copy of every item:

- its **frame**: the point it stands on or cuts in at, the way it grows or
  the way the face it cuts into faces, and the frame axes its sizes run
  along;
- its **faces**, each with its outline and the **material** under it, and
  the faces it doesn't have or that can't take anything, with the reason;
- for a cut, how deep it goes, ``through`` worked out from the material;
- for a hollowed body, its hollow;

and, for the whole part, the hole diameters the standard tables give and
the **order** the part is made in.

It is written for confirmed specs. Anything the definitions don't place (a
face the item lacks, an axis not on the face, a pattern missing a value) is
a :class:`PlaceError`, never a guess.

Lengths are in millimetres in the frame, angles in degrees.
"""

from __future__ import annotations

import functools
import heapq
import itertools
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from forge_numeric import scalar as fs
from forge_spec.draft import (
    AxisPosition,
    Choice,
    Countersink,
    EdgeSet,
    Faces,
    Fit,
    Item,
    On,
    PartSpec,
    Pattern,
    Place,
    Profile,
    Start,
    Symmetric,
    Text,
    Through,
    axis_names,
)
from forge_spec.ends import (
    Blind,
    ThroughAll,
    ThroughEverything,
    ThroughNext,
    UpToFace,
    end_of,
)
from forge_spec.font import missing_letters, text_width
from forge_spec.schema import KINDS
from forge_spec.tables import lookup_fit
from forge_spec.values import Count, Value

from .outlines import (
    TOL,
    Arc,
    Outline,
    Piece,
    Segment,
    crossed_past,
    nearest_common,
    overlap,
    turned_range,
)

__all__ = [
    "DIRECTIONS",
    "FLAT_AXES",
    "TURN_AXES",
    "Copy",
    "Difference",
    "Dome",
    "Face",
    "FlatFace",
    "Hollow",
    "Less",
    "Material",
    "Over",
    "PlaceError",
    "Placed",
    "RoundBall",
    "RoundCone",
    "RoundSide",
    "Solid",
    "Step",
    "Taper",
    "Turned",
    "body_edges",
    "compare_layouts",
    "in_axes",
    "least",
    "material_at",
    "most",
    "part_turn",
    "place",
    "same_under",
    "section_of",
    "turn",
]

Vec = tuple[float, float, float]
Point = tuple[float, float]

_INDEX = {"x": 0, "y": 1, "z": 2}
DIRECTIONS = ("+x", "-x", "+y", "-y", "+z", "-z")
if TYPE_CHECKING:
    from .items.place.pattern import PatternPlace
    from .items.place.protocol import PlaceKind

#: A flat face's first and second axes, by the frame axis it faces along (frame.md, "Faces").
FLAT_AXES: Mapping[str, tuple[str, str]] = {
    "z": ("x", "y"),
    "x": ("y", "z"),
    "y": ("x", "z"),
}
#: Round a side, the axes 0 and 90 degrees point along, by the side's axis (place.md).
TURN_AXES: Mapping[str, tuple[str, str]] = {
    "z": ("x", "y"),
    "x": ("y", "z"),
    "y": ("z", "x"),
}
#: An angle this close to a quarter turn (in degrees) is the quarter turn.
QUARTER_SNAP = 1e-9


class PlaceError(ValueError):
    """Something the definitions don't place; ``at`` is the item."""

    def __init__(self, at: str, message: str) -> None:
        super().__init__(f"{at}: {message}")
        self.at = at
        self.message = message


# ----------------------------------------------------------------------
# Directions and turns
# ----------------------------------------------------------------------
def unit(direction: str) -> Vec:
    v = [0.0, 0.0, 0.0]
    v[_INDEX[direction[1]]] = 1.0 if direction[0] == "+" else -1.0
    return (v[0], v[1], v[2])


def opposite(direction: str) -> str:
    return ("-" if direction[0] == "+" else "+") + direction[1]


def direction_of(v: Vec) -> str | None:
    """The frame direction ``v`` is, if it is one exactly."""
    for direction in DIRECTIONS:
        if v == unit(direction):
            return direction
    return None


def turn(degrees: float) -> tuple[float, float]:
    """The cosine and sine of an angle, exact at quarter turns and accurate between them.

    >>> turn(90), turn(-180), turn(450)
    ((0.0, 1.0), (-1.0, 0.0), (0.0, 1.0))
    >>> turn(60)[0] == 0.5 or abs(turn(60)[0] - 0.5) < 1e-16
    True
    """
    if not math.isfinite(degrees):
        raise ValueError(f"an angle is a finite number, not {degrees}")
    reduced = math.fmod(degrees, 360.0)
    quarters = round(reduced / 90.0)
    rest = reduced - 90.0 * quarters
    if abs(rest) <= QUARTER_SNAP:
        rest = 0.0
    c, s = (
        (1.0, 0.0)
        if rest == 0.0
        else (fs.cos(math.radians(rest)), fs.sin(math.radians(rest)))
    )
    for _ in range(quarters % 4):
        c, s = -s, c
    return (c + 0.0, s + 0.0)


def _add(a: Vec, b: Vec, scale: float = 1.0) -> Vec:
    return (a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2])


def _scale(a: Vec, k: float) -> Vec:
    return (k * a[0] + 0.0, k * a[1] + 0.0, k * a[2] + 0.0)


def in_axes(name: str, axes: tuple[str, str]) -> str:
    """An axis of a flat face as the frame names it: its own first, ``u``, and second, ``v``, are ``axes``' (place.md,
    "On a flat face"); the part's names are themselves."""
    return axes[0] if name == "u" else axes[1] if name == "v" else name


def _on_axis(point: Vec, axis: str, value: float) -> Vec:
    v = list(point)
    v[_INDEX[axis]] = value
    return (v[0], v[1], v[2])


def _in_plane(point: Vec, axes: tuple[str, str]) -> Point:
    return (point[_INDEX[axes[0]]], point[_INDEX[axes[1]]])


def _aligned(vector: Vec) -> tuple[int, bool] | None:
    """(which coordinate, whether the + way) of a vector that is exactly one of +-x, +-y, +-z; else None."""
    for k in range(3):
        if abs(vector[k]) == 1.0 and all(vector[j] == 0.0 for j in range(3) if j != k):
            return k, vector[k] > 0.0
    return None


@dataclass(frozen=True)
class FaceFrame:
    """A face's frame as the judge's placement reads it (4b.0c item 1a; V2-stage4b-0c.md, 3.3).

    ``origin`` is on the face; ``u`` and ``v`` its first and second axes
    (frame.md's table; round a side, the ways out at 0 and 90 degrees) and
    ``n`` its normal (round a side, its axis). Coordinates in its plane are
    measured along ``u`` and ``v`` from the part's origin, as the judge's
    outlines are, so a face's outline is centred on its centre's own; a
    point placed in the plane keeps the face's level along ``n``. An aligned
    frame is applied by choosing coordinates and their signs, never a product
    with 0 or 1, so its numbers are those the axis names gave; any other by
    its products (item 1b). The judge's own, made from the definitions (R2).
    """

    origin: Vec
    u: Vec
    v: Vec
    n: Vec

    @staticmethod
    def of_names(origin: Vec, u: str, v: str, n: str) -> FaceFrame:
        return FaceFrame(
            origin,
            unit(u if u[0] in "+-" else "+" + u),
            unit(v if v[0] in "+-" else "+" + v),
            unit(n if n[0] in "+-" else "+" + n),
        )

    @functools.cached_property
    def _axes(self) -> tuple[tuple[int, bool], ...] | None:
        found = (_aligned(self.u), _aligned(self.v), _aligned(self.n))
        return None if None in found else found  # type: ignore[return-value]

    def _along(self, point: Vec, j: int) -> float:
        axes = self._axes
        if axes is not None:
            k, plus = axes[j]
            return point[k] if plus else -point[k]
        d = (self.u, self.v, self.n)[j]
        return point[0] * d[0] + point[1] * d[1] + point[2] * d[2]

    def plane(self, point: Vec) -> Point:
        """Where ``point`` is in the face's plane: along ``u`` and ``v``, from the part's origin."""
        return (self._along(point, 0), self._along(point, 1))

    def level(self, point: Vec) -> float:
        """How far along ``n`` ``point`` is, from the part's origin."""
        return self._along(point, 2)

    def _set(self, point: Vec, j: int, value: float) -> Vec:
        axes = self._axes
        if axes is not None:
            k, plus = axes[j]
            found = list(point)
            found[k] = value if plus else -value
            return (found[0], found[1], found[2])
        d = (self.u, self.v, self.n)[j]
        return _add(point, d, value - self._along(point, j))

    def point(self, p1: float, p2: float) -> Vec:
        """The point of the face's plane at ``(p1, p2)`` in it (:meth:`plane`'s inverse there)."""
        return self._set(self._set(self.origin, 0, p1), 1, p2)

    def at_level(self, point: Vec, level: float) -> Vec:
        """``point`` moved along ``n`` to ``level``."""
        return self._set(point, 2, level)


@dataclass(frozen=True)
class Motion:
    """A rigid motion, the judge's own: a turn about the part's origin (its matrix, by rows), then a shift. A turned
    item's faces, and what is on them, are placed as with the item upright, then moved by it (place.md, "A turned
    item's faces")."""

    rows: tuple[Vec, Vec, Vec]
    shift: Vec

    @staticmethod
    def about(point: Vec, axis: Vec, by: Point) -> Motion:
        """The turn about the line through ``point`` along the unit ``axis``, by the angle whose cosine and sine are
        ``by``, right-handed about it."""
        c, s = by
        x, y, z = axis
        k = 1.0 - c
        rows = ((c + x * x * k, x * y * k - z * s, x * z * k + y * s),
                (y * x * k + z * s, c + y * y * k, y * z * k - x * s),
                (z * x * k - y * s, z * y * k + x * s, c + z * z * k))  # fmt: skip
        turned = Motion(rows, (0.0, 0.0, 0.0)).vector(point)
        return Motion(rows, (point[0] - turned[0], point[1] - turned[1], point[2] - turned[2]))

    def vector(self, d: Vec) -> Vec:
        r = self.rows
        return (r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2] + 0.0,
                r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2] + 0.0,
                r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2] + 0.0)  # fmt: skip

    def point(self, p: Vec) -> Vec:
        return _add(self.vector(p), self.shift)

    def after(self, first: Motion) -> Motion:
        """This motion after ``first``."""
        r, q = self.rows, first.rows
        rows = tuple(tuple(r[i][0] * q[0][k] + r[i][1] * q[1][k] + r[i][2] * q[2][k] + 0.0 for k in range(3))
                     for i in range(3))  # fmt: skip
        return Motion(rows, self.point(first.shift))  # type: ignore[arg-type]

    def inverse(self) -> Motion:
        """The motion back: its turn's transpose, then back by its shift turned so."""
        r = self.rows
        rows = ((r[0][0], r[1][0], r[2][0]), (r[0][1], r[1][1], r[2][1]), (r[0][2], r[1][2], r[2][2]))
        back = Motion(rows, (0.0, 0.0, 0.0)).vector(self.shift)
        return Motion(rows, (-back[0] + 0.0, -back[1] + 0.0, -back[2] + 0.0))

    def frame(self, f: FaceFrame) -> FaceFrame:
        return FaceFrame(self.point(f.origin), self.vector(f.u), self.vector(f.v), self.vector(f.n))

    def box(self, lo: Vec, hi: Vec) -> tuple[Vec, Vec]:
        corners = [self.point((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        return ((min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners)),
                (max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners)))  # fmt: skip


# ----------------------------------------------------------------------
# The material under a flat face (frame.md, "The material under a face")
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Solid:
    """The same depth of material everywhere under the face."""

    depth: float


@dataclass(frozen=True)
class Taper:
    """A cone's end: ``own`` deep out to radius ``flat`` from ``centre``, falling straight to 0 at ``edge``."""

    centre: Point
    flat: float
    edge: float
    own: float

    def at(self, radius: float) -> float:
        if radius <= self.flat:
            return self.own
        return max(self.own * (self.edge - radius) / (self.edge - self.flat), 0.0)


@dataclass(frozen=True)
class Dome:
    """A dome's flat face: the dome's height over each point, √(radius² - distance²)."""

    centre: Point
    radius: float

    def at(self, distance: float) -> float:
        return math.sqrt(max(self.radius * self.radius - distance * distance, 0.0))


@dataclass(frozen=True)
class Turned:
    """A turned part's flat end: at each distance from ``centre`` (its axis), from the end down the line there to where it leaves the half outline ``section`` (distance, height), the end at ``height``.

    Where that line runs right through, what the part stands on is under it
    too: at least ``extra`` and at most ``most_extra`` (the least and most of
    its host's material under its foot).
    """

    centre: Point
    section: Outline
    height: float
    top: bool
    extra: float = 0.0
    most_extra: float = 0.0

    def at(self, distance: float) -> float:
        return self.range(distance, distance)[0]

    def whole(self, down: float) -> bool:
        """Whether it is solid just past ``down`` under the end, from its axis to the edge of the end's opening."""
        level = self.height + (-1.0 if self.top else 1.0) * (down + 1e-7)
        edge = max(self.mouth - TOL, 0.0)
        sides = self.section.pieces()
        first, last = (crossed_past(sides, (rho, level)) for rho in (TOL, edge))
        return first == last and first % 2 == 1

    @functools.cached_property
    def mouth(self) -> float:
        """How far from its axis the opening in the middle of the end reaches; 0 for none."""
        end = _turned_end(self.section, self.top)
        return 0.0 if end is None else end[1]

    def range(self, near: float, far: float) -> tuple[float, float]:
        near = max(near, self.mouth)  # none is under the end's opening
        far = max(near, far)
        lo, hi = turned_range(
            self.section, self.height, self.top, near, far, self.extra
        )
        if self.most_extra != self.extra:
            hi = turned_range(
                self.section, self.height, self.top, near, far, self.most_extra
            )[1]
        return lo, hi


@dataclass(frozen=True)
class Over:
    """The far face of a standing item: its own material, and where it is over its host's face, the host's.

    The host's adds where the item's own runs right down to its foot: within
    ``over`` for a block's, a cylinder's or an extrusion's (a cone stands on
    its host only within its smaller end, one of ``over``, where its own
    height is whole); for a revolution's, where the line runs right through
    it besides (its :class:`Turned`'s ``extra``). A turned item's far face
    is turned from its host's axes by ``turn`` degrees (V2-stage4b-0c.md 3.3,
    step 5): its ``over`` along its own, its host's material along the
    host's, a point or an outline on it turned so to be read there.
    """

    own: Solid | Taper | Turned
    over: tuple[Outline, ...]
    host: Material
    turn: float = 0.0
    #: Going on this far behind its host's face (a body's second direction, schema 1.14): its own material runs into
    #: its host's, whose adds only past it.
    behind: float = 0.0

    def past(self, host: float) -> float:
        """What of the host's material adds to the item's own: past where the item's own ends behind the face."""
        return max(host - self.behind, 0.0)


def _plus(own: Solid | Taper | Turned, host: float) -> Solid | Turned:
    """An item's own material with ``host`` more under it where it runs right down to its foot, within its ``over``."""
    if isinstance(own, Turned):
        return replace(own, extra=own.extra + host, most_extra=own.most_extra + host)
    return Solid((own.depth if isinstance(own, Solid) else own.own) + host)


@dataclass(frozen=True)
class Less:
    """A pocket's floor: the material under the face it was cut into, less its depth. A turned pocket's floor is turned
    from that face's axes by ``turn`` degrees (V2-stage4b-0c.md 3.5, revision 26, item 6): a point or an outline on
    it turned so to be read there, as on a turned item's far face (:class:`Over`)."""

    base: Material
    depth: float
    turn: float = 0.0


@dataclass(frozen=True)
class Slant:
    """A leaning item's far face (V2-stage4b-0c.md 3.3, 1b's step 5, with item 2b): its own material, from each point
    back along its axis to the face it leans on: ``depth`` at ``centre`` (on its axis), ``tan`` (its tilt's) less for
    each millimetre along ``way`` (a unit vector in the face's coordinates, the way it leans)."""

    centre: Point
    way: Point
    tan: float
    depth: float

    def at(self, p: Point) -> float:
        along = (p[0] - self.centre[0]) * self.way[0] + (p[1] - self.centre[1]) * self.way[1]
        return max(self.depth - self.tan * along, 0.0)

    def reach(self, outline: Outline, sign: float) -> float:
        """How far ``outline`` reaches from the centre along the way it leans, at most (``sign`` 1), or against it
        (-1): from its sides, and an arc's farthest point that way where its sweep passes it."""
        w = (sign * self.way[0], sign * self.way[1])
        found = -math.inf
        for side in outline.pieces():
            if isinstance(side, Arc):
                points = side.ends()
                angle = fs.atan2(w[1], w[0])
                if side.holds(angle):
                    points.append(side.at(angle))
            else:
                points = [side.a, side.b]
            for p in points:
                found = max(found, (p[0] - self.centre[0]) * w[0] + (p[1] - self.centre[1]) * w[1])
        return found


@dataclass(frozen=True)
class Across:
    """The plane a pocket round a side is measured from (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28,
    step 4), the judge's way: it touches the side along the line through the pocket's point, which is its first
    axis's 0; along each line square to it, ``s`` off that line round the side, the material from it is to where the
    line leaves the side's section (its outside ``outer`` round, its bore ``inner``, 0 a solid rod's), as far beyond
    the side's axis as ``sqrt(outer^2 - s^2)``, or to the bore, ``sqrt(inner^2 - s^2)`` short of it, where the line
    crosses it; out of a bore (not ``inward``), from the bore's radius out to its outside. A pocket's floor is so much
    less (:class:`Less`). ``line`` is where that line through its point is along the face's first axis (in its plane's
    coordinates, from the part's origin). In a hollowed body the bore (its hollow) runs only so far along the second
    (``span``, in those coordinates); past it the side is solid."""

    line: float
    outer: float
    inner: float
    inward: bool
    span: tuple[float, float] | None = None
    #: Into a round-ended tab's end (revision 28, step 4's forty-ninth part): how far round from its half's middle
    #: (degrees) the plane touches it, and how far the tab runs on behind the end's axis to its foot; each line read
    #: across the tab's section (:func:`_tab_out`) to where it leaves it, by the tab's sides or its foot.
    half: float | None = None
    behind: float = 0.0
    #: The face's second axis is the one round the side (its first along it: a far face's of what stands round a side
    #: along x): lines and runs read along that, the hollow's along the first.
    second: bool = False

    def _tab_line(self, s: float) -> tuple[float, float, float, float]:
        """In the tab's section (across its thickness, ``y`` the way its half faces), where the line ``s`` along the
        face's first axis starts on the plane, and its way in."""
        assert self.half is not None
        c, sn = turn(self.half)
        off = s - self.line
        return self.outer * sn + off * c, self.outer * c - off * sn, -sn, -c

    def bored(self, below: float, above: float) -> tuple[Across, bool]:
        """Under the run from ``below`` to ``above`` along the second axis: as a solid side where it is all past the
        hollow, else as bored; and whether it is some over the hollow and some past it."""
        if self.span is None or not self.inward or self.inner <= 0.0:
            return self, False
        lo, hi = self.span
        if above <= lo + TOL or below >= hi - TOL:
            return replace(self, inner=0.0, span=None), False
        return self, below < lo - TOL or above > hi + TOL

    def at(self, s: float) -> float:
        """The material under the line at ``s`` along the face's first axis."""
        if self.half is not None:
            return _tab_out(self.outer, self.behind, *self._tab_line(s))
        a = abs(s - self.line)
        beyond = math.sqrt(max(self.outer * self.outer - a * a, 0.0))
        if not self.inward:
            return beyond - self.inner
        return self.outer - math.sqrt(self.inner * self.inner - a * a) if a < self.inner else self.outer + beyond

    def least(self, low: float, high: float) -> float:
        """The least under the lines from ``low`` to ``high`` along the face's first axis: over a tube's bore, nearest
        the line through the point; else farthest from it."""
        if self.half is not None:  # across a convex section: least at an end of the run
            return min(self.at(low), self.at(high))
        near, far = _run_off(low - self.line, high - self.line)
        return self.at(self.line + (near if self.inward and near < self.inner else far))

    def most(self, low: float, high: float) -> float:
        """The most under them: over a tube's bore, farthest from that line; else nearest it (past a bore, nearest
        past it)."""
        if self.half is not None:  # across a convex section: rising, then falling; its top found by thirds
            a, b = low, high
            for _ in range(120):
                if b - a <= 1e-12:
                    break
                m1, m2 = a + (b - a) / 3, b - (b - a) / 3
                a, b = (m1, b) if self.at(m1) < self.at(m2) else (a, m2)
            return max(self.at(low), self.at(high), self.at((a + b) / 2))
        near, far = _run_off(low - self.line, high - self.line)
        if self.inward and self.inner > 0.0:
            return self.at(self.line + (far if far < self.inner else max(near, self.inner)))
        return self.at(self.line + near)

    def down_the_tab(self, low: float, high: float) -> bool:
        """Into a tab's round end, whether a line of the run from ``low`` to ``high`` leaves the tab by its foot."""
        if self.half is None:
            return False

        def foot(s: float) -> float | None:  # across the tab where the line meets its foot's plane, if it goes down
            x0, y0, dx, dy = self._tab_line(s)
            return None if dy >= -TOL else x0 + dx * (-self.behind - y0) / dy

        a, b = foot(low), foot(high)
        return a is not None and b is not None and min(a, b) <= self.outer - TOL and max(a, b) >= -self.outer + TOL

    def crosses(self, low: float, high: float) -> bool:
        """Whether the lines from ``low`` to ``high`` are some over a tube's bore and some past it."""
        near, far = _run_off(low - self.line, high - self.line)
        return self.inward and near < self.inner - TOL and far > self.inner + TOL


def _to_the_side(material: Material, mouth: Outline) -> tuple[Across, Outline] | None:
    """The plane touching a side that the material under a mouth comes down to: under a pocket's floor what it was cut
    into, under a standing item's far face, the mouth all over its host, its host's; and the mouth as read there. None
    where it comes down to none."""
    while isinstance(material, (Less, Over)):
        if isinstance(material, Over) and not all(mouth.within(o) for o in material.over):
            return None
        mouth = _host_outline(material, mouth)
        material = material.base if isinstance(material, Less) else material.host
    return (material, mouth) if isinstance(material, Across) else None


def _over_bore_and_past(material: Material, mouth: Outline) -> bool:
    """Whether the material under a mouth comes down to the plane a cut round a side is measured from (an
    :class:`Across`: a pocket's floor round a tube's or a hollowed body's side) where some of it is over the bore and
    some past it, round the side or along it (revision 28, step 4's twenty-eighth part): there right through comes out
    into the bore and goes on through the far wall at once."""
    met = _to_the_side(material, mouth)
    if met is None:
        return False
    side, mouth = met
    bored, astride = side.bored(*_first_run(mouth, not side.second))
    return astride or bored.crosses(*_first_run(mouth, side.second))


def _tab_out(radius: float, behind: float, x0: float, y0: float, dx: float, dy: float) -> float:
    """How far from (x0, y0) along the unit (dx, dy) a line goes until it leaves a round-ended tab's section across its
    thickness, the judge's way: the half-disc of ``radius`` on the side of +y and the strip as wide behind it,
    ``behind`` down to its foot. The section is convex: where the line leaves it is the farthest of where it crosses
    its edge (the arc above, the two sides beside the strip, the foot below), 0 where it misses it."""
    hits = []
    b, cc = x0 * dx + y0 * dy, x0 * x0 + y0 * y0 - radius * radius
    if b * b - cc >= 0.0:
        t = -b + math.sqrt(b * b - cc)
        if y0 + t * dy >= -TOL:
            hits.append(t)
    for edge in (-radius, radius):
        if abs(dx) > 1e-15:
            t = (edge - x0) / dx
            if -behind - TOL <= y0 + t * dy <= TOL:
                hits.append(t)
    if abs(dy) > 1e-15:
        t = (-behind - y0) / dy
        if abs(x0 + t * dx) <= radius + TOL:
            hits.append(t)
    return max([0.0, *hits])


def _down_the_tab(material: Material, mouth: Outline) -> bool:
    """Whether the material under a mouth comes down to the plane a cut into a round-ended tab's end is measured from
    (a pocket's floor there: revision 28, step 4's forty-ninth part) where a line of it would leave the tab by its foot:
    right through would go on into what the tab stands on."""
    met = _to_the_side(material, mouth)
    return met is not None and met[0].down_the_tab(*_first_run(met[1], met[0].second))


def _run_off(low: float, high: float) -> tuple[float, float]:
    """The nearest and the farthest of the run from ``low`` to ``high`` from 0."""
    return (0.0 if low <= 0.0 <= high else min(abs(low), abs(high))), max(abs(low), abs(high))


def _first_run(outline: Outline, second: bool = False) -> tuple[float, float]:
    """How far an outline reaches along its face's first axis (its ``second``), each way: from its sides, and each
    arc's farthest point that way where its sweep passes it."""
    k = 1 if second else 0
    low, high = math.inf, -math.inf
    for side in outline.pieces():
        if isinstance(side, Arc):
            points = side.ends()
            for angle in ((0.5 * math.pi, 1.5 * math.pi) if second else (0.0, math.pi)):
                if side.holds(angle):
                    points.append(side.at(angle))
        else:
            points = [side.a, side.b]
        for p in points:
            low, high = min(low, p[k]), max(high, p[k])
    return low, high


Material = Solid | Taper | Dome | Turned | Over | Less | Slant | Across


def _on_host(material: Over | Less, p: Point) -> Point:
    """A point of a standing item's far face where its host's material is read: turned by its ``turn``."""
    if material.turn == 0.0:
        return p
    c, s = turn(material.turn)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1])


def _host_outline(material: Over | Less, outline: Outline) -> Outline:
    """An outline on a standing item's far face where its host's material is read: turned by its ``turn``."""
    return outline if material.turn == 0.0 else _turned_outline(outline, turn(material.turn))


def _turned_outline(outline: Outline, by: Point) -> Outline:
    """An outline turned about the origin of its face's coordinates, by the angle whose cosine and sine are ``by``:
    a disc or a ring about its centre turned so, any other side by side."""
    c, s = by

    def at(p: Point) -> Point:
        return (c * p[0] - s * p[1], s * p[0] + c * p[1])

    if outline.shape in ("disc", "ring"):
        return replace(outline, centre=at(outline.centre))
    angle = fs.atan2(s, c)
    return Outline.profile([Segment(at(q.a), at(q.b)) if isinstance(q, Segment)
                            else Arc(at(q.centre), q.radius, q.start + angle, q.sweep) for q in outline.pieces()])  # fmt: skip


def same_under(face: FlatFace) -> float | None:
    """The material under a flat face where it is the same under all of it (frame.md): its own, or a standing item's
    own height and its host's, wholly over a host with the same under all of it (that standing on another so, too: a
    hole leaning in a boss on a rib on a tube's end); None where it isn't."""
    return _same(face.material, face.outline)


def _same(material: Material, outline: Outline) -> float | None:
    """:func:`same_under` of a face of that outline."""
    if isinstance(material, Solid):
        return material.depth
    if isinstance(material, Over) and isinstance(material.own, Solid) and any(outline.within(o) for o in material.over):
        # Its host's face is the last of what it is over (:func:`_far`), in this face's coordinates.
        host = _same(material.host, _host_outline(material, material.over[-1]))
        return None if host is None else material.own.depth + material.past(host)
    return None


def material_at(material: Material, p: Point) -> float:
    """The material under one point of a face."""
    if isinstance(material, Solid):
        return material.depth
    if isinstance(material, (Taper, Dome, Turned)):
        return material.at(fs.dist(p, material.centre))
    if isinstance(material, Slant):
        return material.at(p)
    if isinstance(material, Across):
        return material.at(p[1 if material.second else 0])
    if isinstance(material, Less):
        return material_at(material.base, _on_host(material, p)) - material.depth
    if all(o.contains(p) for o in material.over):
        return material_at(_plus(material.own, material.past(material_at(material.host, _on_host(material, p)))), p)
    return material_at(material.own, p)


def most(material: Material, mouth: Sequence[Outline]) -> float:
    """The most material anywhere in the region every outline of ``mouth`` covers: how deep ``through`` goes."""
    if isinstance(material, Solid):
        return material.depth
    if isinstance(material, (Taper, Dome)):
        near = nearest_common(material.centre, mouth)
        if near is None:
            raise ValueError("most() of an empty region")
        return material.at(near)
    if isinstance(material, Turned):
        near = nearest_common(material.centre, mouth)
        if near is None:
            raise ValueError("most() of an empty region")
        far = min(m.farthest(material.centre) for m in mouth)
        return material.range(near, max(far, near))[1]
    if isinstance(material, Slant):  # least far along its lean, over the first outline: the region is within it
        return max(material.depth + material.tan * material.reach(mouth[0], -1.0), 0.0)
    if isinstance(material, Across):  # over the run along its first axis every outline covers
        runs = [_first_run(m, material.second) for m in mouth]
        levels = [_first_run(m, not material.second) for m in mouth]
        bored, _ = material.bored(max(lo for lo, _ in levels), min(hi for _, hi in levels))
        return bored.most(max(lo for lo, _ in runs), min(hi for _, hi in runs))
    if isinstance(material, Less):
        return most(material.base, [_host_outline(material, o) for o in mouth]) - material.depth
    found = most(material.own, mouth)
    region = [*mouth, *material.over]
    if overlap(region):
        host = most(material.host, [_host_outline(material, o) for o in region])
        found = max(found, most(_plus(material.own, material.past(host)), region))
    return found


def least(material: Material, mouth: Outline) -> float:
    """The least material anywhere under ``mouth``: whether a blind cut fits, or breaks through."""
    if isinstance(material, Solid):
        return material.depth
    if isinstance(material, (Taper, Dome)):
        return material.at(mouth.farthest(material.centre))
    if isinstance(material, Turned):
        return material.range(
            mouth.nearest(material.centre), mouth.farthest(material.centre)
        )[0]
    if isinstance(material, Slant):
        return max(material.depth - material.tan * material.reach(mouth, 1.0), 0.0)
    if isinstance(material, Across):
        bored = material.bored(*_first_run(mouth, not material.second))[0]
        return bored.least(*_first_run(mouth, material.second))
    if isinstance(material, Less):
        return least(material.base, _host_outline(material, mouth)) - material.depth
    if all(mouth.within(o) for o in material.over):
        return least(_plus(material.own, material.past(least(material.host, _host_outline(material, mouth)))), mouth)
    return least(material.own, mouth)


# ----------------------------------------------------------------------
# Faces
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class FlatFace:
    """A flat face: where it is, which way it faces, its axes, its outline, and the material under it.

    The outline is in the frame's coordinates along the face's two axes, so
    it is centred on the face's centre there.
    """

    name: str
    centre: Vec
    normal: str
    axes: tuple[str, str]
    outline: Outline
    material: Material
    #: A turned item's far face, and what stands on or is cut in one (place.md, "A turned item's far face"): its axes
    #: turned in its plane by this many degrees from the part's ``axes``, the first towards the second; its outline
    #: and positions on it are along them.
    turn: float = 0.0
    #: How far down the opening in the middle of it runs (a tube's bore, a hollow under its rim), and whether a wall is
    #: under it there; where the material under it is a :class:`Turned`, that says instead.
    run: float = math.inf
    floored: bool = False
    #: A turned item's other faces, and those of what is on them (place.md, "A turned item's faces"): everything above
    #: is the face with its item upright, and this motion moves it onto the part.
    local: Motion | None = None

    @property
    def half(self) -> Point:
        return self.outline.half

    @property
    def placed_frame(self) -> FaceFrame:
        """Its frame on the part: its own, moved by its item's motion where it has one."""
        return self.frame if self.local is None else self.local.frame(self.frame)

    @functools.cached_property
    def frame(self) -> FaceFrame:
        """Its centre, its first and second axes and its outward normal, turned in its plane by its ``turn``."""
        frame = FaceFrame.of_names(self.centre, self.axes[0], self.axes[1], self.normal)
        if self.turn == 0.0:
            return frame
        c, s = turn(self.turn)
        u, v = frame.u, frame.v
        return FaceFrame(frame.origin, _add(_scale(u, c), v, s), _add(_scale(u, -s), v, c), frame.n)

    def frame_at(self, at: Point) -> FaceFrame:
        """The face's frame at the point of its plane at ``at`` (item 3a's placeable face)."""
        frame = self.frame
        return FaceFrame(frame.point(*at), frame.u, frame.v, frame.n)

    # Item 3a's placeable face, second part (V2-stage4b-0c.md, 3.4): where on the face a foot lies (its outline), and
    # the material under one, asked of the face itself. A foot is an item's outline in the face's coordinates, placed.
    def holds(self, foot: Outline) -> bool:
        """Whether a foot lies wholly within the face's outline."""
        return foot.within(self.outline)

    def still_open(self, down: float) -> bool | None:
        """Whether the opening in the middle of it goes on past ``down`` under it (False: solid there, all across it);
        None where that isn't told by the item that has it."""
        material, by = self.material, down
        while isinstance(material, Less):
            by += material.depth
            material = material.base
        own = material.own if isinstance(material, Over) else material
        if isinstance(own, Turned):
            return None if own.whole(by) else True
        if down < self.run - TOL:
            return True
        return False if self.floored else None

    @property
    def same_under(self) -> float | None:
        """The material under it where it is the same under all of it; None where it isn't (:func:`same_under`)."""
        return same_under(self)

    def material_at(self, at: Point) -> float:
        """The material under one point of it."""
        return material_at(self.material, at)

    def most_under(self, mouth: Sequence[Outline]) -> float:
        """The most material anywhere in the region every outline of ``mouth`` covers: how deep ``through`` goes."""
        return most(self.material, mouth)

    def least_under(self, mouth: Outline) -> float:
        """The least material anywhere under ``mouth``: whether a blind cut fits, or breaks through."""
        return least(self.material, mouth)


@dataclass(frozen=True)
class RoundSide:
    """A round side: the outside of a rod or tube (``outward``), or a bore or a hollow's inside.

    ``start`` is the centre of its end at the smaller coordinate along its
    axis. ``other`` is the radius of the wall's other surface: a tube's bore
    from outside, its outside from the bore; 0 for a solid rod.
    """

    name: str
    axis: str
    start: Vec
    length: float
    radius: float
    outward: bool
    other: float
    #: The side of an item standing on a turned item's face (place.md, "A turned item's faces"): kept as with that item
    #: upright, and the motion onto the part.
    local: Motion | None = None
    #: A round-ended tab's end (item 3b's fourth step; tab.md): the half of the side facing this way; None for a whole
    #: side.
    half: str | None = None
    #: Behind such a half, how far the tab runs on, as wide as it, to its foot.
    behind: float = 0.0

    @property
    def middle(self) -> float:
        """A half's middle: the angle round its axis (degrees) of the way it faces."""
        assert self.half is not None
        u, v = TURN_AXES[self.axis]
        return {("+", u): 0.0, ("+", v): 90.0, ("-", u): 180.0, ("-", v): 270.0}[(self.half[0], self.half[1])]

    @property
    def placed_frame(self) -> FaceFrame:
        """Its frame on the part: its own, moved by its item's motion where it has one."""
        return self.frame if self.local is None else self.local.frame(self.frame)

    @functools.cached_property
    def frame(self) -> FaceFrame:
        """The centre of its end at the smaller coordinate; the ways out at 0 and 90 degrees round it; its axis."""
        u, v = TURN_AXES[self.axis]
        return FaceFrame.of_names(self.start, u, v, self.axis)

    def frame_at(self, turn: Point, along: float) -> FaceFrame:
        """The side's frame at a point on it (item 3a): ``turn`` its angle's cosine and sine, ``along`` from its middle.

        Its origin is on the side; ``n`` the way out of the material (out of a
        rod, into a bore), ``v`` the axis and ``u`` round it.
        """
        frame = self.frame
        c, s = turn
        radial = _add(_add((0.0, 0.0, 0.0), frame.u, c), frame.v, s)
        middle = frame.level(self.start) + self.length / 2 + along
        point = _add(frame.at_level(self.start, middle), radial, self.radius)
        direction = (
            radial
            if self.outward
            else (-radial[0] + 0.0, -radial[1] + 0.0, -radial[2] + 0.0)
        )
        around = _add(_add((0.0, 0.0, 0.0), frame.u, -s), frame.v, c)
        if not self.outward:
            around = (-around[0] + 0.0, -around[1] + 0.0, -around[2] + 0.0)
        return FaceFrame(point, around, frame.n, direction)

    @property
    def material(self) -> float:
        """The material a cut along the radius meets: a solid rod's diameter, or the wall."""
        if self.outward and self.other == 0.0:
            return 2 * self.radius
        return abs(self.radius - self.other)


@dataclass(frozen=True)
class RoundBall:
    """A ball's or a dome's curved surface (item 3b's second step; sphere.md): its centre, the way its pole lies from it
    (``up``), its radius; a dome's (the half on its pole's side) or a whole ball's, and whether it stands on a face (a
    whole ball so has its lower half in what it stands on). A point on it is at a latitude from its equator towards its
    pole and an angle round its pole from its frame's ``u``."""

    name: str
    centre: Vec
    up: str
    radius: float
    dome: bool
    standing: bool
    #: Kept as with the item it is on upright, and the motion onto the part (as a round side's).
    local: Motion | None = None
    #: Hollowed (revision 28, step 4's twenty-second part): its hollow's radius (0: solid), and a hollowed dome's
    #: floor, how far over its flat face its hollow begins (0: open there).
    inner: float = 0.0
    floor: float = 0.0

    @property
    def placed_frame(self) -> FaceFrame:
        return self.frame if self.local is None else self.local.frame(self.frame)

    def into_hollow(self, reach: float, latitude: float) -> bool:
        """Whether every line of a radial cut ``reach`` round at ``latitude`` (degrees) meets the hollow, over a dome's
        floor: on its line nearest the rim, where it meets the hollow's sphere, no lower than the floor."""
        if self.inner <= reach + TOL:
            return False
        if not self.dome:
            return True
        c, s = turn(latitude)
        return s * math.sqrt(self.inner * self.inner - reach * reach) - reach * c >= self.floor + TOL

    @functools.cached_property
    def frame(self) -> FaceFrame:
        """Its centre; ``u`` its zero meridian's way out at its equator, ``v`` a quarter round its pole, ``n`` its pole's way
        (right-handed)."""
        u, v = TURN_AXES[self.up[1]]
        return FaceFrame.of_names(self.centre, "+" + u, self.up[0] + v, self.up)

    def frame_at(self, longitude: Point, latitude: Point) -> FaceFrame:
        """Its frame at a point on it (item 3a): ``longitude`` and ``latitude`` the cosines and sines of the angles round
        its pole and up from its equator; ``n`` the way out, ``u`` east, ``v`` north."""
        frame = self.frame
        (cl, sl), (cp, sp) = longitude, latitude
        level = _add(_scale(frame.u, cl), frame.v, sl)
        out = _add(_scale(level, cp), frame.n, sp)
        east = _add(_scale(frame.u, -sl), frame.v, cl)
        north = _add(_scale(level, -sp), frame.n, cp)
        return FaceFrame(_add(frame.origin, out, self.radius), east, north, out)

    @property
    def material(self) -> float:
        """The material a cut along its radius meets at its pole: a ball's diameter, a dome's radius."""
        return self.radius if self.dome else 2 * self.radius

    @property
    def lowest(self) -> float:
        """How far down (latitude, degrees) what is on it may reach: a dome's rim, a standing ball's equator."""
        return 0.0 if self.dome or self.standing else -90.0


@dataclass(frozen=True)
class RoundCone:
    """A cone's tapered side (item 3b's third step; cone.md): its axis, the centre of its end at the smaller coordinate
    along it (``start``), its length, and its radius at that end and at the other, either of which may be 0; the end
    it stands on (``joined``: ``"start"`` or ``"end"``), None for the first body. A point on it is at an angle round
    its axis, from its frame's ``u``, and a distance from its middle along it; its normal leans from the radius there,
    towards its narrower end, by its half angle."""

    name: str
    axis: str
    start: Vec
    length: float
    start_radius: float
    end_radius: float
    joined: str | None = None
    #: Kept as with the item it is on upright, and the motion onto the part (as a round side's).
    local: Motion | None = None
    #: Hollowed (revision 28, step 4's twenty-fifth part): its side wall's thickness square to it (0: solid), and the
    #: hollow's stretch along its axis from ``start``.
    wall: float = 0.0
    hollow: Point | None = None

    @property
    def placed_frame(self) -> FaceFrame:
        return self.frame if self.local is None else self.local.frame(self.frame)

    def into_hollow(self, along: float, radius: float) -> bool:
        """Whether every line of a cut ``radius`` round along its normal at ``along`` meets a hollowed cone's hollow
        through its side, the judge's way: in the plane through its point and the axis, the hollow's side parallel to
        the cone's ``wall`` in, its lines meet it ``wall`` times the half angle's sine on along the axis, its edges
        there the farthest up and down it."""
        if self.hollow is None:
            return False
        lc, ls = self.lean
        z = self.length / 2 + along + self.wall * ls
        return self.hollow[0] + TOL <= z - radius * lc and z + radius * lc <= self.hollow[1] - TOL

    def hollow_through(self, along: float, radius: float) -> float:
        """How far a cut ``radius`` round along its normal at ``along`` goes into a hollowed cone's hollow all across,
        the judge's way: each rim line's way in, where it first meets the hollow's cone (a quadratic along it), the most
        round the rim, asked every degree and then by thirds about the most."""
        assert self.hollow is not None
        frame = self.frame
        here = self.frame_at((1.0, 0.0), along)
        a, n = frame.n, here.n
        k = self.slope
        inner0 = self.start_radius - self.wall * math.sqrt(1.0 + k * k)  # the hollow's cone's radius at ``start``
        na = n[0] * a[0] + n[1] * a[1] + n[2] * a[2]
        m = _add(n, a, -na)

        def deep(angle: float) -> float:
            c, s = turn(angle)
            p0 = _add(_add(here.origin, here.u, radius * c), here.v, radius * s)
            d0 = _add(p0, frame.origin, -1.0)
            z0 = d0[0] * a[0] + d0[1] * a[1] + d0[2] * a[2]
            p = _add(d0, a, -z0)
            e, f = inner0 + k * z0, k * na
            qa = m[0] * m[0] + m[1] * m[1] + m[2] * m[2] - f * f
            qb = -2.0 * (p[0] * m[0] + p[1] * m[1] + p[2] * m[2]) + 2.0 * e * f
            qc = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - e * e
            roots = [-qc / qb] if abs(qa) < 1e-15 else []
            if abs(qa) >= 1e-15 and qb * qb - 4.0 * qa * qc >= 0.0:
                root = math.sqrt(qb * qb - 4.0 * qa * qc)
                roots = [(-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)]
            found = [t for t in roots if t >= 0.0 and e - f * t >= 0.0]  # on the hollow's own cone, not its mirror
            return min(found) if found else self.wall

        degrees = [float(d) for d in range(360)]
        best = max(degrees, key=deep)
        lo, hi = best - 1.0, best + 1.0
        for _ in range(60):
            one, two = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (one, hi) if deep(one) < deep(two) else (lo, two)
        return max(self.wall, deep(best), deep((lo + hi) / 2))

    @functools.cached_property
    def frame(self) -> FaceFrame:
        """The centre of its end at ``start``; ``u`` and ``v`` the ways out at 0 and 90 degrees round it; ``n`` its axis."""
        u, v = TURN_AXES[self.axis]
        return FaceFrame.of_names(self.start, u, v, self.axis)

    @property
    def slope(self) -> float:
        """How fast its radius grows along its axis."""
        return (self.end_radius - self.start_radius) / self.length

    @property
    def lean(self) -> Point:
        """The cosine and sine of the turn from a radius's way out to its normal, about its way round there."""
        q = math.sqrt(1.0 + self.slope * self.slope)
        return 1.0 / q, self.slope / q

    def radius_at(self, along: float) -> float:
        """Its radius ``along`` from its middle."""
        return self.start_radius + self.slope * (self.length / 2 + along)

    def frame_at(self, turn: Point, along: float) -> FaceFrame:
        """Its frame at a point on it: ``turn`` its angle's cosine and sine round the axis, ``along`` from its middle;
        ``n`` its normal, out of the cone; ``u`` round it, as a round side's; ``v`` up its slope (``u x v = n``)."""
        frame = self.frame
        c, s = turn
        radial = _add(_scale(frame.u, c), frame.v, s)
        around = _add(_scale(frame.u, -s), frame.v, c)
        lc, ls = self.lean
        point = _add(_add(frame.origin, frame.n, self.length / 2 + along), radial, self.radius_at(along))
        normal = _add(_scale(radial, lc), frame.n, -ls)
        slant = _add(_scale(frame.n, lc), radial, ls)
        return FaceFrame(point, around, slant, normal)

    @property
    def material(self) -> float:
        """The most material a cut along a radius of it meets: its diameter at its wider end."""
        return 2 * max(self.start_radius, self.end_radius)


Face = FlatFace | RoundSide | RoundBall | RoundCone


# ----------------------------------------------------------------------
# What is placed
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Copy:
    """One copy of one item, placed.

    ``point``: a body's base centre (its -end's, or a ball's lowest point
    when it is the first body); a feature's centre on the face it is on
    (round a side, the point of the side's surface). ``direction``: the way
    a body or standing feature grows, or the way the face a cut goes into
    faces (along the radius, round a side). ``axes``: the frame axes its
    length and width run along (round a side, around it and along it), or
    None for a hole round a side. ``lo``, ``hi``: the box round what a body
    or standing feature adds. ``span``: how far a cut reaches along
    -``direction`` from its point, from where it starts (0, or the side's
    axis inside a bore) to its depth, ``through`` worked out. ``foot``: how
    far a feature standing on a rod's outside reaches back past its point,
    its foot following the curve under its edges (in its box).
    """

    item: str
    index: int
    host: tuple[str, int, str] | None
    point: Vec
    direction: Vec
    axes: tuple[str, str] | None
    lo: Vec | None = None
    hi: Vec | None = None
    span: tuple[float, float] | None = None
    foot: float = 0.0
    #: Turned in its face's plane (``place.turn``): the cosine and sine of the turn from the face's first axis.
    turn: Point | None = None
    #: Leaning from square to its flat face (``tilt``): its own direction, the face's normal turned towards the lean
    #: (``direction`` stays the face's); a cut's ``span`` is along it, from its point.
    lean: Vec | None = None
    #: On a turned item's face (place.md, "A turned item's faces"): the motion that takes it as placed upright
    #: (``local``) onto the part; its point, direction, box and lean are the part's.
    frame: Motion | None = None
    local: Copy | None = None
    #: A body with a second direction (schema 1.14): how far behind the face it stands its far end behind is (its
    #: ``point`` stays on the face), and how much longer than its length it is made there.
    behind: float = 0.0
    longer: float = 0.0
    #: A cut whose end doesn't follow the material under its face (through everything, up to a face; item 2b): how
    #: far in from its mouth that material surely goes, the least under its mouth. Its side is measured there: on
    #: past it, it may run through a hollow, where it has no side (generated part 127, a ring of round pockets
    #: through everything from a hollow box's inner floor, 1 mm thick, past a block under it).
    wall: float | None = None


@dataclass(frozen=True)
class Hollow:
    """The hollow a shell makes in one copy of a body.

    ``walls``: each closed face's wall thickness; an open face has none.
    ``lo``, ``hi``: the box round the hollow.
    """

    item: str
    index: int
    shell: str
    walls: Mapping[str, float]
    open: frozenset[str]
    lo: Vec
    hi: Vec


@dataclass(frozen=True)
class Step:
    """One step of making the part: an item, or for a rounding made in parts, its edges at this step.

    ``edges`` maps a copy of the rounded body to the edges (each named by its
    two faces) made at this step; None for every edge the item names.
    """

    item: str
    edges: Mapping[int, tuple[tuple[str, str], ...]] | None = None


@dataclass(frozen=True)
class Placed:
    """Every item placed as the definitions say."""

    kinds: Mapping[str, str]
    copies: Mapping[str, tuple[Copy, ...]]
    faces: Mapping[tuple[str, int], Mapping[str, Face]]
    closed: Mapping[tuple[str, int], Mapping[str, str]]
    order: tuple[Step, ...]
    diameters: Mapping[str, float]
    hollows: Mapping[tuple[str, int], Hollow]

    def face(self, host: tuple[str, int, str]) -> Face:
        return self.faces[(host[0], host[1])][host[2]]


# ----------------------------------------------------------------------
# Reading fields
# ----------------------------------------------------------------------
def _mm(item: Item, name: str, *, zero: bool = False) -> float:
    """A size of the item as it is made (the middle of its tolerance), in mm: more than 0 (a cone's top may be 0, a point)."""
    value = item.get(name)
    if not isinstance(value, Value):
        raise PlaceError(item.id, f"its {name} is not a length")
    size = value.made_in("mm")
    if not (size >= 0 if zero else size > 0) or not math.isfinite(size):
        raise PlaceError(item.id, f"its {name} is {size:g} mm: a size can't be 0")
    return size


def _mm_or(item: Item, name: str, default: float | None = None) -> float | None:
    value = item.get(name)
    return value.made_in("mm") if isinstance(value, Value) else default


def _length(value: Value) -> float:
    """A length as it is made: the middle of its tolerance (sizes.md)."""
    return value.made_in("mm")


def _angle(value: Value) -> float:
    """An angle as it is made: the middle of its tolerance."""
    return value.made_in("deg")


def _choice(item: Item, name: str) -> str | None:
    value = item.get(name)
    return value.value if isinstance(value, Choice) else None


def _place(item: Item) -> Place | None:
    value = item.get("place")
    return value if isinstance(value, Place) else None


def _on(item: Item) -> On | None:
    value = item.get("on")
    return value if isinstance(value, On) else None


def _through(item: Item) -> bool:
    return isinstance(end_of(item), ThroughAll)


def stood(order: Sequence[Step], once: str) -> tuple[Step, ...]:
    """What is made of a part, in its order, once an item is (schema 1.19): all up to it, and it; whole, where some of a
    rounding of a hollowed body is made with its hollow's rim."""
    last = max((n for n, step in enumerate(order) if step.item == once), default=None)
    if last is None:
        raise PlaceError(once, "the part is taken as it stood once this was made, and it isn't made")
    made = {step.item for step in order[: last + 1]}
    return tuple(step for step in order if step.item in made)


def _entry(kind: str) -> PlaceKind:
    """The kind's entry in the ``place`` registry, asked when placing, never when this module is imported: the kinds' modules use this module's own faces, copies and materials."""
    from .items.place import PLACE

    return PLACE[kind]


def _box_edges(which: str, up: str, bottom: bool) -> tuple[tuple[str, str], ...]:
    """A box's edges ``which`` (a block's, a post's, a rib's, a tab's), by the two faces each lies between; ``bottom``:
    its bottom edges too, and all twelve (a block's). Those named one by one (schema 1.17: "+x-y,+x+z") as named, but
    for what the box has no edge at: two faces that don't meet, and a standing one's foot, which is its joint's."""
    down = opposite(up)
    if which[:1] in ("+", "-"):
        listed = tuple((name[:2], name[2:]) for name in which.split(","))
        return tuple((a, b) for a, b in listed if {a, b} <= set(DIRECTIONS) and a[1] != b[1]
                     and (bottom or down not in (a, b)))  # fmt: skip
    sides = [d for d in DIRECTIONS if d[1] != up[1]]
    vertical = tuple(
        (a, b) for n, a in enumerate(sides) for b in sides[n + 1 :] if a[1] != b[1]
    )
    sets: dict[str, tuple[tuple[str, str], ...]] = {
        "vertical": vertical,
        "top": tuple((up, s) for s in sides),
    }
    if bottom:
        sets["bottom"] = tuple((down, s) for s in sides)
        sets["all"] = sets["vertical"] + sets["top"] + sets["bottom"]
    return sets.get(which, ())


def _box_body(
    item: Item,
    point: Vec,
    up: str,
    sizes: Mapping[str, float],
    height: float,
    under: tuple[tuple[Outline, ...], Material] | None,
    faces: dict[str, Face],
    faced: bool = True,
) -> tuple[Vec, Vec]:
    """A box standing on a face: ``sizes`` along the face's axes, ``height`` up; ``faced``, its six faces too (a region has none)."""
    lo, hi = _box(point, up, sizes, height)
    if faced:
        across = {**sizes, up[1]: height}
        faces.update(_box_faces(lo, hi, across))
        top = faces[up]
        assert isinstance(top, FlatFace)
        faces[up] = FlatFace(
            up, top.centre, up, top.axes, top.outline, _far(Solid(height), under)
        )
    return lo, hi


def _rod_body(item: Item, layout: _Layout, key: tuple[str, int], point: Vec, up: str, axes: tuple[str, str],
              under: tuple[tuple[Outline, ...], Material] | None, faces: dict[str, Face], length: float, base: float,
              top_r: float, inner: float, *, foot_face: bool = True, tapered: bool = False,
              bored: bool = False) -> tuple[Vec, Vec]:  # fmt: skip
    """A round body or boss: ``base`` its radius at its foot, ``top_r`` at its far end, ``inner`` its bore's, ``length`` along its axis; ``foot_face``, its foot a face of its own (not a boss's); ``tapered``, its side not round (a cone's: its own); ``bored``, a bore (a tube's)."""
    a1, a2 = axes
    u = unit(up)
    widest = max(base, top_r)
    lo, hi = _box(point, up, {a1: 2 * widest, a2: 2 * widest}, length)
    far_end = _add(point, u, length)
    plane = FLAT_AXES[up[1]]  # an end has the axes of the direction it faces
    small, large = min(base, top_r), max(base, top_r)

    def end_outline(centre: Vec, r: float) -> Outline:
        at = _in_plane(centre, plane)
        return Outline.ring(r, inner, at) if inner else Outline.disc(r, at)

    if top_r > 0:
        own: Solid | Taper = Solid(length)
        if top_r > base:
            own = Taper(_in_plane(far_end, plane), small, large, length)
        within = (
            (Outline.disc(small, _in_plane(far_end, plane)),) if top_r > base else ()
        )
        faces["+end"] = FlatFace("+end", far_end, up, plane, end_outline(far_end, top_r),
                                 _far(own, under, within), run=length)  # fmt: skip
    else:
        layout.close(key, "+end", "it comes to a point: it has no +end")
    if foot_face:  # a boss's foot is joined to the face, and is no face of its own
        bottom: Material = Solid(length)
        if base > top_r:
            bottom = Taper(_in_plane(point, plane), small, large, length)
        faces["-end"] = FlatFace(
            "-end", point, opposite(up), plane, end_outline(point, base), bottom, run=length
        )
    start = point if up[0] == "+" else far_end
    if not tapered:  # a cone's tapered side is its own (items/place/cone.py)
        faces["side"] = RoundSide("side", up[1], start, length, base, True, inner)
    if bored:
        faces["bore"] = RoundSide("bore", up[1], start, length, inner, False, base)
    return lo, hi


def _sequence(spec: PartSpec) -> list[Item]:
    """Every item but the shells, in the order made: each time, the earliest in the spec whose dependencies are all made
    of those that make something of their own; where none is left that can be made yet, the earliest that rounds or
    threads what there is."""
    makes = [i for i in spec.items if _entry(i.kind).made or _entry(i.kind).order_rank]
    late = [_entry(i.kind).order_rank for i in makes]
    position = {item.id: n for n, item in enumerate(makes)}
    known = {item.id for item in spec.items}
    waiting: dict[str, set[str]] = {}
    for item in makes:
        needs = (_entry(item.kind).acts_on(item) | {*item.after}) - {item.id}
        missing = needs - known if _entry(item.kind).made else {*item.after} - known  # (what a rounding is of: as it is made)
        if missing or item.id in item.after:
            raise PlaceError(
                item.id, f"it depends on {sorted(missing) or 'itself'}, which aren't in the spec"
            )
        waiting[item.id] = {n for n in needs if n in position}
    ready = [(late[position[i]], position[i]) for i, needs in waiting.items() if not needs]
    heapq.heapify(ready)
    done: list[Item] = []
    while ready:
        item = makes[heapq.heappop(ready)[1]]
        done.append(item)
        for other, needs in waiting.items():
            if item.id in needs:
                needs.discard(item.id)
                if not needs:
                    heapq.heappush(ready, (late[position[other]], position[other]))
    if len(done) < len(makes):
        loop = [i.id for i in makes if i not in done]
        raise PlaceError(loop[0], f"items depend on each other in a loop: {loop}")
    return done


def body_edges(kind: str, which: str, up: str) -> tuple[tuple[str, str], ...]:
    """The edges an edge set names on a body or standing feature, each by the two faces it lies between.

    ``up`` is the way the item rises. A ``joint`` isn't the item's alone and
    is not listed here.

    >>> body_edges("block", "top", "+z")
    (('+z', '+x'), ('+z', '-x'), ('+z', '+y'), ('+z', '-y'))
    >>> len(body_edges("block", "all", "-y"))
    12
    >>> body_edges("tube", "bore", "+z")
    (('+end', 'bore'), ('-end', 'bore'))
    """
    return _entry(kind).edges(which, up)


# ----------------------------------------------------------------------
# The placement
# ----------------------------------------------------------------------
class _Layout:
    """The placement being worked out."""

    def __init__(self, spec: PartSpec) -> None:
        self.spec = spec
        self.items = {item.id: item for item in spec.items}
        self.copies: dict[str, tuple[Copy, ...]] = {}
        self.faces: dict[tuple[str, int], dict[str, Face]] = {}
        self.closed: dict[tuple[str, int], dict[str, str]] = {}
        self.diameters: dict[str, float] = {}
        self.hollows: dict[tuple[str, int], Hollow] = {}
        self.shells: dict[str, Item] = {}
        #: The floor of a body hollowed round a side, on a ball or on a cone, over its solid foot: nothing goes right
        #: through it (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-sixth part).
        self.floors: set[tuple[str, int, str]] = set()
        #: Every item placed so far, in the order made: what a cut through the next face finds its way out of.
        self.made: list[Item] = []
        #: Placing on a face as it stands upright, before it is moved (a turned or leaning item's): a cut through the
        #: next face is found where it is moved to (item 2b's third step), not here.
        self.upright = False
        #: And the motion that takes it onto the part: a cut through everything or up to a face is worked out where it
        #: is (item 2b's third step).
        self.motion: Motion | None = None
        #: How far round from a round-ended tab's end's middle (degrees) what is being stood there is.
        self.round_at = 0.0

    def go_on(self, other: _Layout) -> None:
        """What is placed in another so far, placed in this (its own from here on)."""
        self.copies = dict(other.copies)
        self.faces = {key: dict(faces) for key, faces in other.faces.items()}
        self.closed = {key: dict(faces) for key, faces in other.closed.items()}
        self.hollows, self.floors, self.made = dict(other.hollows), set(other.floors), list(other.made)
        self.round_at = other.round_at

    def close(self, key: tuple[str, int], face: str, why: str) -> None:
        self.faces.setdefault(key, {}).pop(face, None)
        self.closed.setdefault(key, {})[face] = why


def part_turn(spec: PartSpec) -> Motion | None:
    """How the whole part is turned (schema 1.12; frame.md, "The part turned"), the judge's own reckoning: its first
    body's orientation's turns, in order, each about one of the part's axes through the origin, anticlockwise seen from
    its + end; None where it has none. The judge places, makes its oracle and compiles its checks as the part is
    drafted, and asks each view moved back by this motion's inverse."""
    from forge_spec.draft import Orientation

    for item in spec.items:
        if not (_entry(item.kind).is_body and _on(item) is None and item.get("at") is None):
            continue
        orientation = item.get("orientation")
        if not isinstance(orientation, Orientation):
            return None
        found = Motion(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0))
        for step in orientation.turns:
            along = unit("+" + step.about.value)
            found = Motion.about((0.0, 0.0, 0.0), along, turn(step.angle.made_in("deg"))).after(found)
        return found
    return None


#: What is placed so far after each item of the specs placed last (:func:`place`), the latest last, and how many are kept.
_SO_FAR: OrderedDict[tuple[int, ...], tuple[tuple[Item, ...], _Layout]] = OrderedDict()
_KEPT = 64


def place(spec: PartSpec) -> Placed:
    """Place every item of a confirmed spec as the definitions say.

    An item's place rests on the items made before it, and on what changes them (a shell, a rounding), never on one made
    after: so where a spec placed before is the same so far, item for item, this goes on from there (a judge tells a
    choice by placing the spec again with that one item changed)."""
    layout = _Layout(spec)
    for item in spec.items:
        _entry(item.kind).read(item, layout)
    whole = _sequence(spec)
    in_turn = {item.id for item in whole if _entry(item.kind).made}
    changes = [item for item in spec.items if item.id not in in_turn]
    sequence = whole[: 1 + max((n for n, item in enumerate(whole) if item.id in in_turn), default=-1)]
    looked = [(*changes, *sequence[: k + 1]) for k in range(len(sequence))]
    keys = [(len(changes), *map(id, items)) for items in looked]
    start = next((k + 1 for k in range(len(sequence) - 1, -1, -1) if keys[k] in _SO_FAR), 0)
    if start:
        _SO_FAR.move_to_end(keys[start - 1])
        layout.go_on(_SO_FAR[keys[start - 1]][1])
    first = not start
    for k, item in enumerate(sequence[start:], start):
        if item.id not in in_turn:  # a rounding something is made after: it has no place of its own
            layout.made.append(item)
            continue
        on = _on(item)
        if _entry(item.kind).is_body and on is None and item.get("at") is not None:
            if first:
                raise PlaceError(item.id, "the first body sits on the origin: it has no at")
            layout.copies[item.id] = (_at_its_place(item, layout),)
        elif _entry(item.kind).is_body and on is None:
            if not first:
                raise PlaceError(
                    item.id,
                    "only the first body sits on the origin; it must stand on a face",
                )
            layout.copies[item.id] = (_first_body(item, layout),)
        else:
            if first:
                raise PlaceError(
                    item.id, "the first item made is a body that sits on the origin"
                )
            if on is None:
                raise PlaceError(item.id, "it says no face it is on")
            layout.copies[item.id] = _on_hosts(item, on, layout)
        layout.made.append(item)
        first = False
        so_far = _Layout(spec)
        so_far.go_on(layout)
        _SO_FAR[keys[k]] = looked[k], so_far  # its items kept with it: no other is where they are
        if len(_SO_FAR) > _KEPT:
            _SO_FAR.popitem(last=False)
    return Placed(
        kinds={item.id: item.kind for item in spec.items},
        copies=dict(layout.copies),
        faces={k: dict(v) for k, v in layout.faces.items()},
        closed={k: dict(v) for k, v in layout.closed.items()},
        order=_order(whole, layout),
        diameters=dict(layout.diameters),
        hollows=dict(layout.hollows),
    )


def _read_shell(shell: Item, layout: _Layout) -> None:
    of = shell.get("of")
    target = layout.items.get(of) if isinstance(of, str) else None
    if target is None or not isinstance(of, str):
        raise PlaceError(shell.id, f"it hollows {of!r}, which isn't in the spec")
    if not _entry(target.kind).hollowable:
        raise PlaceError(
            shell.id,
            f"a shell hollows a block, a cylinder, a cone or a sphere, not a {target.kind}",
        )
    if of in layout.shells:
        raise PlaceError(
            shell.id, f"{of} is already hollowed by {layout.shells[of].id}"
        )
    layout.shells[of] = shell


def _hole_diameter(item: Item) -> float:
    diameter = item.get("diameter")
    if isinstance(diameter, Value):
        return _length(diameter)
    if isinstance(diameter, Fit):
        entry = lookup_fit(diameter.fit, diameter.for_, diameter.grade or "normal")
        if entry is None:
            raise PlaceError(
                item.id, f"no {diameter.fit} entry for {diameter.for_!r} in the tables"
            )
        return entry.size_mm
    raise PlaceError(item.id, "its diameter is neither a size nor a standard fit")


def _at_its_place(item: Item, layout: _Layout) -> Copy:
    """A body at its own place (schema 1.13; frame.md, "A body at its own place"), the judge's way: made as the first
    body is with its origin at its point (an axis not given at 0), then turned about that point by its own turns."""
    from forge_spec.draft import At, Orientation

    place_at = item.get("at")
    if not isinstance(place_at, At):
        raise PlaceError(item.id, "a body at its own place says where (at)")
    point = tuple(0.0 if v is None else _length(v) for _, v in place_at.axes())
    up = "+z"
    if _entry(item.kind).axial:
        up = "+" + (_choice(item, "axis") or "z")
    if item.get("start") is not None:
        raise PlaceError(item.id, "at its own place, its point is where it starts: it takes no start")
    behind, _ = _second_of(item)  # symmetric about its point (schema 1.14): made from half its length behind it
    if isinstance(item.get("second"), Value):
        raise PlaceError(item.id, "at its own place, a second direction is symmetric about its point, or none")
    base = _add((point[0], point[1], point[2]), unit(up), -behind)
    copy = _body(item, layout, 0, None, base, up, FLAT_AXES[up[1]], None)
    if behind > 0.0:
        copy = replace(copy, point=(point[0], point[1], point[2]), behind=behind)
    orientation = item.get("orientation")
    if not isinstance(orientation, Orientation):
        return copy
    motion = Motion(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0))
    for step in orientation.turns:
        motion = Motion.about(copy.point, unit("+" + step.about.value), turn(step.angle.made_in("deg"))).after(motion)
    return _moved_copy(copy, motion, layout)


def _first_body(item: Item, layout: _Layout) -> Copy:
    """The first body, on the origin (frame.md, "The frame")."""
    up = "+z"
    if _entry(item.kind).axial:
        up = "+" + (_choice(item, "axis") or "z")
    origin = (0.0, 0.0, 0.0)
    return _body(item, layout, 0, None, origin, up, FLAT_AXES[up[1]], None)


# ----------------------------------------------------------------------
# Positions on a face (place.md)
# ----------------------------------------------------------------------
def _footprint(
    item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
) -> Outline:
    """The item's outline on a flat face with these axes, centred on the origin of the face's coordinates (turned by its
    ``place.turn``).

    For a hole, its widest circle (its counterbore's or countersink's).
    """
    found = _entry(item.kind).footprint(item, diameters, axes)
    lean = _lean(item, axes)
    if lean is not None:
        return _leaning_foot(item, found, lean)
    turned = _turn_of(item)
    return found if turned is None else _turned(item, found, turned)


#: How far, at most, an item leans (place.md, "Leaning on the face"), for now (degrees).
_MOST_LEAN = 75.0
#: The sides of the polygon round a leaning round foot's ellipse (forge_spec.lean says why it is drawn so).
_LEAN_SIDES = 128


@dataclass(frozen=True)
class _Lean:
    """How an item leans: the cosine and sine of its tilt, its way in its face's coordinates (turned with it), and
    whether that is along its own first axis."""

    c: float
    s: float
    way: Point
    first: bool


def _lean(item: Item, axes: tuple[str, str]) -> _Lean | None:
    """How an item leans on a flat face with these axes; None if it says no tilt. Refused (PlaceError): a kind that
    doesn't lean, no way or a way off the face's axes, a tilt out of range, a countersink."""
    tilt = item.get("tilt")
    if not isinstance(tilt, Value):
        return None
    if not _entry(item.kind).leans:
        raise PlaceError(item.id, "a hole, a boss, a post, a block or a cylinder leans on its face, nothing else")
    towards = item.get("tilt_towards")
    if not isinstance(towards, Choice):
        raise PlaceError(item.id, "a tilt says which way it leans")
    axis, sign = in_axes(towards.value[1], axes), (1.0 if towards.value[0] == "+" else -1.0)
    if axis not in axes:
        raise PlaceError(item.id, f"it leans towards {towards.value}, which isn't one of the face's axes {axes}")
    degrees = _angle(tilt)
    if not 0.0 < degrees <= _MOST_LEAN + 1e-9:
        raise PlaceError(item.id, f"it leans {degrees:g} degrees: more than 0, at most {_MOST_LEAN:g}, for now")
    if isinstance(item.get("countersink"), Countersink):
        raise PlaceError(item.id, "a countersunk hole doesn't lean yet")
    first = axis == axes[0]
    way = (sign, 0.0) if first else (0.0, sign)
    place = _place(item)
    if place is not None and place.turn is not None:
        c, s = turn(_angle(place.turn))
        way = (c * way[0] - s * way[1], s * way[0] + c * way[1])
    c, s = turn(degrees)
    return _Lean(c, s, way, first)


def _leaning_foot(item: Item, found: Outline, lean: _Lean) -> Outline:
    """A leaning item's foot: its cross-section's section by its face, drawn out along its lean by 1 / cos(tilt); a
    round one's ellipse as the polygon of its tangents (evenly round it, and where it reaches farthest along each of
    the face's axes); a post's rectangle, turned with it."""
    if found.shape == "rect":
        h1, h2 = found.half
        h1, h2 = (h1 / lean.c, h2) if lean.first else (h1, h2 / lean.c)
        place = _place(item)
        by = turn(_angle(place.turn)) if place is not None and place.turn is not None else (1.0, 0.0)
        return _turned(item, Outline.rect(h1, h2), by)
    if found.shape != "disc":
        raise PlaceError(item.id, "only a round or a rectangular foot leans")
    r = found.half[0]
    a, b = r / lean.c, r
    w1, w2 = lean.way
    q1, q2 = -w2, w1
    full = 2.0 * math.pi
    params = [full * k / _LEAN_SIDES for k in range(_LEAN_SIDES)]
    for x, y in ((a * w1, b * q1), (a * w2, b * q2)):  # where each coordinate is at its most
        t = fs.atan2(y, x)
        params += [t % full, (t + math.pi) % full]
    params.sort()
    kept = [t for k, t in enumerate(params) if k == 0 or t - params[k - 1] > 1e-9]
    if full - kept[-1] + kept[0] <= 1e-9:
        kept.pop()
    corners: list[Point] = []
    for k, t in enumerate(kept):
        nxt = kept[k + 1] if k + 1 < len(kept) else kept[0] + full
        m, d = (t + nxt) / 2.0, (nxt - t) / 2.0
        x, y = a * fs.cos(m) / fs.cos(d), b * fs.sin(m) / fs.cos(d)
        corners.append((x * w1 + y * q1, x * w2 + y * q2))
    return Outline.profile([Segment(corners[k], corners[(k + 1) % len(corners)]) for k in range(len(corners))])


def _unturned_lean(item: Item, lean: _Lean) -> _Lean:
    """An item's lean as with it unturned in its face: its way along the face's own axes (turned in its face, it leans
    along its own turned axis: V2-stage4b-0c.md 3.5, revision 27, item 9)."""
    own = _turn_of(item)
    if own is None:
        return lean
    c, s = own
    w1, w2 = lean.way
    return replace(lean, way=(round(c * w1 + s * w2) + 0.0, round(c * w2 - s * w1) + 0.0))


def _turn_of(item: Item) -> Point | None:
    """The cosine and sine of an item's ``place.turn`` in its face's plane; None if it has none."""
    place = _place(item)
    if place is None or place.turn is None:
        return None
    if isinstance(item.get("tilt"), Value) and _entry(item.kind).leans:
        return turn(_angle(place.turn))  # it turns the way it leans
    if not _entry(item.kind).turnable(item):
        raise PlaceError(
            item.id,
            "a turn turns a slot, a pocket that isn't round, a rib, a tab, a block, a post, an extrusion or a line of "
            "letters in its face's plane",
        )
    return turn(_angle(place.turn))


def _turned(item: Item, outline: Outline, by: Point) -> Outline:
    """An outline turned about the origin of the face's coordinates: its sides and arcs, each turned."""
    if outline.shape not in ("rect", "profile"):
        raise PlaceError(item.id, "only a rectangle, rounded or not, or an outline of lines is turned")
    c, s = by
    angle = fs.atan2(s, c)

    def at(p: Point) -> Point:
        return (c * p[0] - s * p[1], s * p[0] + c * p[1])

    return Outline.profile([Segment(at(q.a), at(q.b)) if isinstance(q, Segment)
                            else Arc(at(q.centre), q.radius, q.start + angle, q.sweep) for q in outline.pieces()])  # fmt: skip


def _sized(
    item: Item, axes: tuple[str, str], along: str | None, long: float, short: float
) -> Outline:
    """A long box's footprint: ``long`` along ``along`` (one of the face's ``axes``), ``short`` across it."""
    a1, _ = axes
    along = None if along is None else in_axes(along, axes)
    if along not in axes:
        raise PlaceError(
            item.id,
            f"it runs along {along}, which isn't one of the face's axes {axes}",
        )
    return (
        Outline.rect(long / 2, short / 2)
        if along == a1
        else Outline.rect(short / 2, long / 2)
    )


def section_of(item: Item) -> Outline:
    """An extrusion's outline, or a revolution's half outline, as written: its sides in turn, an arc anticlockwise from where it starts turning."""
    profile = item.get("profile")
    if not isinstance(profile, Profile):
        raise PlaceError(item.id, "it has no outline")
    sides: list[Piece] = []
    here = profile.start
    for segment in profile.segments:
        if segment.centre is None:
            sides.append(Segment(here, segment.to))
        else:
            c = segment.centre
            first = fs.atan2(here[1] - c[1], here[0] - c[0])
            last = fs.atan2(segment.to[1] - c[1], segment.to[0] - c[0])
            sweep = ((first - last) if segment.clockwise else (last - first)) % (
                2 * math.pi
            )
            whole = (
                sweep <= 1e-12
            )  # an arc back to where it starts goes all the way round
            sweep = 2 * math.pi if whole else sweep
            start = last if segment.clockwise and not whole else first
            sides.append(Arc(c, fs.dist(here, c), start, sweep))
        here = segment.to
    return Outline.profile(sides)


def _turned_end(section: Outline, top: bool) -> tuple[float, float, float] | None:
    """A revolution's end: its height, inner and outer radius, where its half outline runs straight across the axis at its greatest (least) height and nothing else reaches it; None where it doesn't."""
    height = section.centre[1] + (section.half[1] if top else -section.half[1])
    flat = [q for q in section.pieces() if isinstance(q, Segment) and abs(q.a[1] - height) <= TOL
            and abs(q.b[1] - height) <= TOL and abs(q.a[0] - q.b[0]) > TOL]  # fmt: skip
    if len(flat) != 1:
        return None
    end = flat[0]
    for q in section.pieces():
        if q is end:
            continue
        points = [*q.ends(), *(q.quarters() if isinstance(q, Arc) else ())]
        if any(
            abs(p[1] - height) <= TOL and min(fs.dist(p, e) for e in end.ends()) > 1e-6
            for p in points
        ):
            return None
    inner, outer = sorted((end.a[0], end.b[0]))
    return height, max(inner, 0.0), outer


#: How much deeper than where a cone's foot, following its taper, first meets a side all round it is carried, and goes
#: on in at the least before it would come out again (half the way between the two), the judge's (revision 28, step
#: 4's thirty-seventh part).
_TAPER_ROOM = 0.05


def taper_meets(base: float, top: float, length: float, radius: float) -> float | None:
    """How far below its point a cone's foot, following its taper, first meets all round a round side or a cone's side
    ``radius`` from its axis (revision 28, step 4's thirty-seventh part), the judge's way: down ``d`` the foot reaches
    ``base + k d`` off its axis (``k`` its taper) and the side falls away ``radius - sqrt(radius^2 - r^2)`` at ``r`` off
    its axis, where they are the same; None where the foot outgrows the side first, or comes out of it again within
    twice :data:`_TAPER_ROOM` (all but along it)."""
    k = (base - top) / length
    b = radius - base * k
    c = b * b - (1.0 + k * k) * base * base
    if b <= 0.0 or c < 0.0 or math.sqrt(c) < _TAPER_ROOM * (1.0 + k * k):
        return None
    return (b - math.sqrt(c)) / (1.0 + k * k)


def bore_carried(taper: tuple[float, float, float], bore: tuple[float, float, float] | None,
                 radius: float) -> float | None:  # fmt: skip
    """How deep a foot following its taper (``taper``), with a ring's bore following its own (``bore``: a
    revolution's, revision 28, step 4's fortieth part), is carried into a round side or a cone's side ``radius`` from
    its axis, the judge's way: :data:`_TAPER_ROOM` past the deeper of where each meets it all round; None where one
    doesn't, or the bore closes, or runs out through the foot's wall, there."""
    outer = taper_meets(*taper, radius)
    inner = taper_meets(*bore, radius) if bore is not None else None
    if outer is None or (bore is not None and inner is None):
        return None
    deep = max(outer, inner or 0.0) + _TAPER_ROOM
    if bore is not None:
        reach = taper[0] + (taper[0] - taper[1]) / taper[2] * deep
        bored = bore[0] + (bore[0] - bore[1]) / bore[2] * deep
        if not _TAPER_ROOM <= bored <= reach - _TAPER_ROOM:
            return None
    return deep


def taper_carried(base: float, top: float, length: float, radius: float) -> float | None:
    """How deep a cone's foot, following its taper, is carried into a round side or a cone's side ``radius`` from its
    axis (revision 28, step 4's thirty-seventh part), the judge's way: :data:`_TAPER_ROOM` past where it meets the side
    all round, short of where a widening one would come out of it again (carried to a rod's axis, a steep one's hung
    out past its sides; past a cone's end, out of it); None where it doesn't meet it (:func:`taper_meets`)."""
    found = taper_meets(base, top, length, radius)
    return None if found is None else found + _TAPER_ROOM


def turned_rim_slopes(section: Outline) -> tuple[tuple[float, float], ...] | None:
    """A revolution's -end's rims off its axis, outermost first, each its radius and how fast its side, leaving it,
    narrows up its axis (``-dr/dh``, an arc's along its tangent there: 0 where it leaves it square, along its axis),
    the judge's way (revision 28, step 4's thirty-fifth and thirty-ninth parts): standing round a side or on a cone's
    side, its foot follows it from its outer rim, as a cone's its taper; None where it has no flat -end, or a side
    leaves a rim along the -end's plane."""
    end = _turned_end(section, False)
    if end is None:
        return None
    height = end[0]
    flat = next(q for q in section.pieces() if isinstance(q, Segment) and abs(q.a[1] - height) <= TOL
                and abs(q.b[1] - height) <= TOL and abs(q.a[0] - q.b[0]) > TOL)  # fmt: skip
    slopes: list[tuple[float, float]] = []
    for rim in flat.ends():
        if rim[0] <= TOL:
            continue  # on the axis: no rim there
        for q in section.pieces():
            if q is flat or not any(fs.dist(p, rim) <= TOL for p in q.ends()[:2]):
                continue
            if isinstance(q, Segment):
                far = q.b if fs.dist(q.a, rim) <= TOL else q.a
                along = (far[0] - rim[0], far[1] - rim[1])  # leaving the rim
            else:
                out = (rim[0] - q.centre[0], rim[1] - q.centre[1])
                along = (-out[1], out[0])  # its tangent there, up its axis (below)
                if along[1] < 0.0:
                    along = (-along[0], -along[1])
            size = fs.hypot(along[0], along[1])
            if along[1] <= 1e-9 * size:
                return None
            slopes.append((rim[0], 0.0 if abs(along[0]) <= 1e-9 * size else -along[0] / along[1]))
    return tuple(sorted(slopes, reverse=True))


def _base(item: Item) -> Outline:
    """What of a revolution meets the face it stands on: its end at height 0, a disc as wide as its outside."""
    end = _turned_end(section_of(item), False)
    if end is None or abs(end[0]) > TOL:
        raise PlaceError(item.id, "standing on a face, it must meet it: its outline runs straight across the axis "
                         "at height 0")  # fmt: skip
    return Outline.disc(end[2])


def _extent(
    item: Item, foot: Outline
) -> tuple[tuple[float, float], tuple[float, float]]:
    """How far an item reaches back and forth along a face's two axes from its point: its footprint's box (a revolution's: its widest)."""
    return _entry(item.kind).extent(item, foot)


def _covering(
    item: Item, diameters: Mapping[str, float], face: FlatFace
) -> Outline | None:
    """What an item covers on a flat face, centred on the origin of the face's coordinates: its footprint, or a line of letters' ink's box (None: spaces alone).

    A line of letters is placed by its box (text.md), but its ink reaches
    past it (a j's tail, an f's hook): its ink must lie on the face
    (docs/V2-stage4.md, 7.1). The letters run left to right along up (the
    face's second axis) cross outward.
    """
    if _lean(item, face.axes) is not None:  # leaning, it covers its foot: its section by the face
        return _footprint(item, diameters, face.axes)
    found = _entry(item.kind).covers(item, diameters, face)
    turned = _turn_of(item)
    if found is None or turned is None or found.shape == "profile":  # a kind's covering made of its footprint is turned
        return found
    return _turned(item, found, turned)


def _text_length(item: Item) -> float:
    """The length of a line of letters in the pinned font (text.md)."""
    text = item.get("text")
    if not isinstance(text, Text):
        raise PlaceError(item.id, "it has no letters")
    lacking = missing_letters(text.text)
    if lacking:
        raise PlaceError(item.id, f"the pinned font has no {lacking}")
    return text_width(text.text, _mm(item, "height"))


def _anchor(
    item: Item, position: AxisPosition | None, half: float, reach: tuple[float, float]
) -> float:
    """Where along one axis of the face (from its centre) a position puts an item's point, its outline reaching ``reach`` back and forth from it."""
    if position is None or position.mode == "centred":
        return 0.0
    if position.distance is None:
        raise PlaceError(item.id, f"a {position.mode} position needs its distance")
    distance = _length(position.distance)
    if position.mode == "offset":
        return distance
    if position.mode != "side" or position.side is None:
        raise PlaceError(
            item.id,
            f"a position is centred, offset or from a side, not {position.mode!r}",
        )
    back, forth = reach if position.to == "edge" else (0.0, 0.0)
    return (
        -half + distance - back if position.side[0] == "-" else half - distance - forth
    )


#: Pattern values and counts that run along a frame axis, named by it (place.md, "Patterns").
_ALONG: Mapping[str, str] = {
    **{f"{prefix}_{a}": a for prefix in ("inset", "pitch", "count") for a in "xyz"},
    **{a: a for a in "xyz"},
}


def _pattern_values(
    item: Item, pattern: Pattern
) -> tuple[dict[str, float], dict[str, int]]:
    values = {
        name: (_angle(v) if name in ("start", "step") else _length(v))
        for name, v in pattern.values.items()
    }
    counts = {name: c.n for name, c in pattern.counts.items()}
    if counts.get("each", 1) != 1:
        raise PlaceError(
            item.id, "a pattern places one copy at each of its points, for now"
        )
    return values, counts


def _needs(
    item: Item, pattern: Pattern, have: Mapping[str, object], *names: str
) -> None:
    missing = [n for n in names if n not in have]
    if missing:
        raise PlaceError(
            item.id, f"its {pattern.kind} pattern needs {missing} on this face"
        )


def _pattern_entry(mode: str) -> PatternPlace:
    """The pattern mode's entry in the ``place`` role's modes, asked when placing (as :func:`_entry`)."""
    from .items.place.pattern import PATTERN_PLACE

    return PATTERN_PLACE[mode]


def _flat_positions(item: Item, face: FlatFace, layout: _Layout) -> list[Point]:
    """Every copy's centre on a flat face, in the face's coordinates, in the order they are made."""
    place = _place(item)
    if place is not None:
        place = _named_by(place, face.axes)
    a1, a2 = face.axes
    axes_given = dict(place.axes) if place else {}
    pattern = place.pattern if place else None
    if place is not None and place.angle is not None:
        raise PlaceError(
            item.id, "an angle places an item round a round side, not on a flat face"
        )
    if place is not None and place.turn is not None and place.concentric:
        raise PlaceError(
            item.id, "a turned item is placed along the face's axes, not concentric"
        )
    for axis in axes_given:
        if axis not in face.axes:
            raise PlaceError(
                item.id, f"a position along {axis}, which face {face.name} doesn't have"
            )
    centre = face.frame.plane(face.centre)
    foot = _footprint(item, layout.diameters, face.axes)
    reach = _extent(item, foot)
    half = face.half
    if pattern is None:
        return [(
            centre[0] + _anchor(item, axes_given.get(a1), half[0], reach[0]),
            centre[1] + _anchor(item, axes_given.get(a2), half[1], reach[1]),
        )]  # fmt: skip
    values, counts = _pattern_values(item, pattern)
    for name in (*values, *counts):
        runs = _ALONG.get(name)
        if runs is not None and runs not in face.axes:
            raise PlaceError(
                item.id,
                f"its {pattern.kind} pattern's {name} runs along {runs}, which face {face.name} doesn't have",
            )
    mode = _pattern_entry(pattern.kind)
    fixed = mode.fixed_axes(pattern, a1, a2)
    clash = sorted(set(axes_given) & fixed)
    if clash:
        raise PlaceError(
            item.id,
            f"its {pattern.kind} pattern sets where copies are along {clash[0]}",
        )
    kind = pattern.kind
    if mode.rect_only and face.outline.shape != "rect":
        raise PlaceError(
            item.id, f"a {kind} pattern needs a rectangular face; {face.name} isn't one"
        )
    if mode.at_the_corners:
        return [
            (centre[0] + d1, centre[1] + d2)
            for d1, d2 in mode.offsets(item, pattern, values, counts, half, a1, a2)
        ]
    if mode.along_its_axis and pattern.axis not in face.axes:
        raise PlaceError(
            item.id,
            f"its {kind} runs along {pattern.axis}, which face {face.name} doesn't have",
        )
    if mode.round:
        for axis, position in axes_given.items():
            if position.mode == "side" and position.to == "edge":
                raise PlaceError(
                    item.id,
                    f"a {kind} of copies is measured to its centre along {axis}, not to an edge",
                )
    offsets = mode.offsets(item, pattern, values, counts, half, a1, a2)
    anchor = [0.0, 0.0]
    for k, axis in enumerate(face.axes):
        given = axes_given.get(axis)
        if mode.pinned_along_axis and axis == pattern.axis:
            continue
        anchor[k] = _anchor(item, given, half[k], reach[k])
        if given is not None and given.mode == "side" and mode.nearest_from_edge:
            # From an edge, measured to the nearest copy along that axis (place.md, "Patterns").
            along = [o[k] for o in offsets]
            anchor[k] -= (
                min(along) if given.side and given.side[0] == "-" else max(along)
            )
    return [
        (centre[0] + anchor[0] + d1, centre[1] + anchor[1] + d2) for d1, d2 in offsets
    ]


def _named_by(place: Place, axes: tuple[str, str]) -> Place:
    """A place along a face's axes as the frame names them (:func:`in_axes`): its positions, their sides, and its
    pattern's values, counts and axis."""

    def name(n: str) -> str:
        before, _, last = n.rpartition("_")
        return n if last not in ("u", "v") else (before + "_" if before else "") + in_axes(last, axes)

    pattern = place.pattern
    if pattern is not None:
        pattern = replace(pattern, values={name(k): v for k, v in pattern.values.items()},
                          counts={name(k): c for k, c in pattern.counts.items()},
                          axis=None if pattern.axis is None else in_axes(pattern.axis, axes))  # fmt: skip
    positions = {in_axes(a, axes): replace(p, side=None if p.side is None else p.side[0] + in_axes(p.side[1:], axes))
                 for a, p in place.axes.items()}  # fmt: skip
    return replace(place, axes=positions, pattern=pattern)


def _concentric(item: Item, face: FlatFace, host: tuple[str, int, str], host_copies: int,
                layout: _Layout) -> list[Point]:  # fmt: skip
    """Where a concentric item goes: where its partner's axis passes through the face (place.md)."""
    place = _place(item)
    assert place is not None and place.concentric is not None
    if place.axes or place.pattern or place.angle is not None:
        raise PlaceError(
            item.id,
            "concentric gives no position along the axes, no angle and no pattern",
        )
    partner = place.concentric
    others = layout.copies.get(partner)
    if not others:
        raise PlaceError(
            item.id, f"it is concentric with {partner!r}, which isn't placed"
        )
    if partner == host[0]:
        chosen = [others[host[1]]]
    elif host_copies == 1 or len(others) == 1:
        chosen = list(
            others
        )  # every copy of the partner on the one host, or the one partner on each
    elif len(others) == host_copies:
        chosen = [others[host[1]]]
    else:
        raise PlaceError(item.id, f"{partner} has {len(others)} copies and {host[0]} {host_copies}: "
                         "the spec must say which goes with which")  # fmt: skip
    normal = face.frame.n
    # On a turned item's face, placed on as with it upright (V2-stage4b-0c.md 3.5, revision 26, item 4): the
    # partner's axis where it would be so too, moved back by the face's motion.
    back = layout.motion.inverse() if layout.motion is not None else None
    found = []
    for other in chosen:
        point, axis = other.point, other.direction
        if back is not None:
            point, axis = back.point(point), back.vector(axis)
        if (
            abs(
                abs(sum(a * b for a, b in zip(axis, normal, strict=True)))
                - 1.0
            )
            > 1e-12
        ):
            raise PlaceError(
                item.id, f"{partner}'s axis isn't at right angles to face {face.name}"
            )
        found.append(face.frame.plane(point))
    return found


def _on_hosts(item: Item, on: On, layout: _Layout) -> tuple[Copy, ...]:
    """Every copy of an item, on every copy of the face it is on, numbered in the order made."""
    hosts = layout.copies.get(on.item)
    if hosts is None:
        raise PlaceError(item.id, f"it is on {on.item!r}, which isn't placed before it")
    declared = KINDS[layout.items[on.item].kind].faces
    if on.face not in declared:
        raise PlaceError(
            item.id, f"a {layout.items[on.item].kind} has no face {on.face!r}"
        )
    end = end_of(item)
    flat = any(isinstance(layout.faces.get((on.item, c.index), {}).get(on.face), FlatFace) for c in hosts)
    # Right through the far face of what stands on a ball's surface or a cone's side (revision 28, step 4's
    # twenty-first part): along its axis, on through the ball or the cone (:func:`_through_curved_far`).
    # Hollowed, right through its far face comes out into its hollow, as on a flat face (revision 28, step 4's 36th part).
    on_curved = _entry(item.kind).taken and isinstance(end, ThroughAll) and not isinstance(end, ThroughNext) and flat \
        and _on_a_ball(on.item, layout) and on.item not in layout.shells  # fmt: skip
    if on_curved and isinstance(item.get("tilt"), Value):
        raise PlaceError(item.id, "leaning right through what stands on a ball's surface or a cone's side: not yet")
    if (_entry(item.kind).taken and isinstance(end, ThroughAll) and not isinstance(end, (ThroughNext, ThroughEverything))
            and any((on.item, c.index, on.face) in layout.floors for c in hosts)):  # fmt: skip
        raise PlaceError(item.id, f"right through the floor of {on.item}, hollowed round a side, on a ball or on a cone, "
                         "over its solid foot: not yet")  # fmt: skip
    made: list[Copy] = []
    for host_copy in hosts:
        key = (on.item, host_copy.index)
        face = layout.faces.get(key, {}).get(on.face)
        if face is None:
            why = layout.closed.get(key, {}).get(on.face, "it has no such face")
            raise PlaceError(
                item.id, f"{on.item}'s {on.face} can't take anything: {why}"
            )
        host = (on.item, host_copy.index, on.face)
        _names_fit(item, face)
        if isinstance(item.get("tilt"), Value) and not isinstance(face, FlatFace):
            raise PlaceError(item.id, "a tilt leans an item from square to a flat face: round a side, on a ball or on a "
                             "cone, it stands square to it")  # fmt: skip
        motion = face.local
        if motion is None:
            made += _HOSTS[type(face)](item, face, host, len(hosts), layout, len(made))
            continue
        # A turned item's face, or the round side of what stands on one (place.md, "A turned item's faces"): placed on
        # as with that face upright, then moved.
        upright = replace(face, local=None)
        layout.upright, layout.motion = True, motion
        try:
            found = _HOSTS[type(face)](item, upright, host, len(hosts), layout, len(made))
        finally:
            layout.upright, layout.motion = False, None
        for copy in found:
            moved = _moved_copy(copy, motion, layout)
            if on_curved:  # right through the far face of what stands on a ball or a cone, on through it
                moved = _with_depth(moved, _through_curved_far(item, moved, layout))
            elif isinstance(end_of(item), ThroughNext) and _entry(item.kind).taken and isinstance(upright, FlatFace):
                # Through the next face (item 2b's third step): where it comes out, along its axis where it is moved.
                moved = _with_depth(moved, _next_moved(item, upright, copy.point, motion, layout))
            elif isinstance(end_of(item), ThroughNext) and _entry(item.kind).taken and item.id not in layout.diameters:
                # A keyway or a pocket round the side of what stands on one (revision 28, step 4): so, its side's axis
                # moved too; on a turned ball or cone, its outline as it is moved there (a fuzz's pocket on a turned ball
                # stopped the judge here: step 4's seventy-ninth part).
                if isinstance(upright, RoundSide):
                    depth = _next_floored(item, _round_mouth(item, layout, upright.axis), motion.vector(upright.frame.n),
                                          moved.point, moved.direction, layout)  # fmt: skip
                else:
                    assert moved.axes is not None and moved.frame is not None and not isinstance(upright, FlatFace)
                    pole = direction_of(upright.frame.n)
                    assert pole is not None
                    mouth = _footprint(curved_named(item, moved.axes, pole[1]), layout.diameters, moved.axes)
                    first_way, second_way = (moved.frame.vector(unit("+" + axis)) for axis in moved.axes)
                    depth = _next_outlined(item, mouth, first_way, second_way, moved.point, moved.direction, layout)
                moved = _with_depth(moved, depth)
            elif isinstance(end_of(item), ThroughNext) and _entry(item.kind).taken:
                # Round the side of what stands on one: from where it is moved to, round its mouth.
                moved = _with_depth(moved, _next_round(item, moved.point, moved.direction,
                                                       layout.diameters[item.id] / 2, layout))  # fmt: skip
            elif _through(item) and not isinstance(end_of(item), ThroughNext) and _entry(item.kind).taken \
                    and isinstance(face, FlatFace) and isinstance(upright, FlatFace) \
                    and (down := _slant_under(upright.material, _mouth(item, layout, upright, upright.frame.plane(
                        copy.point)))) is not None:  # fmt: skip
                # Right through a leaning item's far face (V2-stage4b-0c.md 3.5, revision 26, item 5), or what stands on
                # it or is cut into it: through its own material along its axis and on through what it leans on, as
                # through a standing item and its host.
                if isinstance(item.get("tilt"), Value):
                    raise PlaceError(item.id, "leaning right through what comes down to a leaning item's far face: not "
                                     "yet")  # fmt: skip
                leaner = host_copy
                for _ in range(down):
                    under = leaner.host
                    leaner = next(c for c in layout.copies[under[0]] if c.index == under[1]) if under is not None else leaner
                moved = _with_depth(moved, _through_leaning_far(item, moved, face, leaner, layout))
            elif isinstance(end_of(item), UpToFace) and _entry(item.kind).taken and not isinstance(upright, FlatFace):
                # Up to a face round the side of what stands on one, or on a ball or a cone there (revision 26, item
                # 7): to that face's plane from where it is moved to.
                moved = _with_depth(moved, _up_to_at(item, moved.point, moved.direction, layout))
            elif isinstance(end_of(item), ThroughEverything) and _entry(item.kind).taken \
                    and not isinstance(upright, FlatFace):  # fmt: skip
                # Through everything round the side of what stands on one (item 2b's third step): as far as everything
                # reaches from where it is moved to (on a flat face, _end_depth found that, upright).
                moved = _with_depth(moved, _everything_at(moved.point, moved.direction, layout))
            made.append(moved)
    if not _entry(item.kind).taken:
        _stands_into_bore_wall(item, made, layout)  # in a tube's bore, within it (revision 28, step 4's 47th part)
    count = item.get("count")
    if isinstance(count, Count) and count.n != len(made):
        raise PlaceError(
            item.id, f"its count is {count.n}, but it is placed {len(made)} times"
        )
    return tuple(made)


def _moved_copy(copy: Copy, motion: Motion, layout: _Layout) -> Copy:
    """A copy placed upright on a turned item's face, moved by that item's motion: its point, direction, box and lean
    on the part, and its own faces, flat or round, moved with it. A copy moved already (one standing round a side at
    an angle, item 3b) is moved on: its motion this one after its own, its box the upright copy's moved by both."""
    key = (copy.item, copy.index)
    for name, found in list(layout.faces.get(key, {}).items()):
        layout.faces[key][name] = replace(found, local=motion if found.local is None else motion.after(found.local))
    frame, upright = (motion, copy) if copy.frame is None or copy.local is None else (motion.after(copy.frame), copy.local)
    lo, hi = frame.box(upright.lo, upright.hi) if upright.lo is not None and upright.hi is not None else (None, None)
    return replace(copy, point=motion.point(copy.point), direction=motion.vector(copy.direction), lo=lo, hi=hi,
                   lean=None if copy.lean is None else motion.vector(copy.lean), frame=frame, local=upright)  # fmt: skip


def _names_fit(item: Item, face: Face) -> None:
    """A turned face's axes are named only by its own, u and v; a round side's by neither (place.md, "Where on the
    face")."""
    named = {axis for _, axis in axis_names(item)}
    if isinstance(face, FlatFace) and (face.turn != 0.0 or face.local is not None) and named - {"u", "v"}:
        raise PlaceError(item.id, f"its face is turned with what it is on: it names its axes by the part's {sorted(named)}")
    if isinstance(face, (RoundSide, RoundCone)) and named & {"u", "v"}:
        raise PlaceError(item.id, "u and v are a flat face's own axes, not a round side's or a cone's")


def _on_flat(item: Item, face: Face, host: tuple[str, int, str], host_copies: int, layout: _Layout,
             first: int) -> list[Copy]:  # fmt: skip
    assert isinstance(face, FlatFace)
    return _flat_copies(item, face, host, host_copies, layout, first)


def _on_round(item: Item, face: Face, host: tuple[str, int, str], host_copies: int, layout: _Layout,
              first: int) -> list[Copy]:  # fmt: skip
    assert isinstance(face, RoundSide)
    return _round_copies(item, face, host, layout, first)


def _on_ball(item: Item, face: Face, host: tuple[str, int, str], host_copies: int, layout: _Layout,
             first: int) -> list[Copy]:  # fmt: skip
    assert isinstance(face, RoundBall)
    return _ball_copies(item, face, host, layout, first)


def _on_cone(item: Item, face: Face, host: tuple[str, int, str], host_copies: int, layout: _Layout,
             first: int) -> list[Copy]:  # fmt: skip
    assert isinstance(face, RoundCone)
    return _cone_copies(item, face, host, layout, first)


#: Each kind of face an item can be put on (item 3a's placeable faces), by its class: how its copies are placed.
_HOSTS = {FlatFace: _on_flat, RoundSide: _on_round, RoundBall: _on_ball, RoundCone: _on_cone}


def _lies_on(item: Item, face: FlatFace, at: Point, layout: _Layout) -> None:
    """Refuse a cut or a standing feature that doesn't lie wholly on its face, and a body that doesn't meet it (place.md, "When it doesn't fit").

    On a ring, or the rim round a hollow's mouth, a cut may instead cover the
    whole opening in its middle (a recess round the bore's end, as a
    counterbore is; one round the mouth, for a lid), within its outside.
    """
    covering = _covering(item, layout.diameters, face)
    if covering is None:
        return  # no ink: nothing to lie on the face
    foot = covering.moved(*at)
    outline = face.outline
    if _entry(item.kind).is_body:
        if not overlap([foot, outline]):
            raise PlaceError(item.id, f"at {at}, it doesn't meet the face it stands on")
        return
    if face.holds(foot):
        return
    if outline.opened is not None and _entry(item.kind).taken:
        filled, opening = outline.opened
        if foot.within(filled) and opening.within(foot) and not foot.within(opening):
            return
    raise PlaceError(
        item.id,
        f"at {at}, it doesn't lie wholly on the face it is on: it runs past its edge",
    )


def _flat_copies(item: Item, face: FlatFace, host: tuple[str, int, str], host_copies: int,
                 layout: _Layout, first: int) -> list[Copy]:  # fmt: skip
    place = _place(item)
    turned = _turn_of(item)
    if place is not None and place.concentric:
        if turned is not None:
            raise PlaceError(
                item.id, "a turned item is placed along the face's axes, not concentric"
            )
        positions = _concentric(item, face, host, host_copies, layout)
    else:
        positions = _flat_positions(item, face, layout)
    taken = _entry(item.kind).taken
    made: list[Copy] = []
    for n, (p1, p2) in enumerate(positions):
        point = face.frame_at((p1, p2)).origin
        assert face.frame.level(point) == face.frame.level(face.centre)
        _lies_on(item, face, (p1, p2), layout)
        index = first + n
        if taken:
            made.append(_flat_cut(item, face, host, index, point, layout))
        else:
            made.append(
                _standing(
                    item, face, host, index, point, face.normal, face.axes, layout
                )
            )
        lean = _lean(item, face.axes)
        degrees = _as_placed(item, face)
        if lean is not None:
            made[-1] = replace(_leaning_copy(item, made[-1], face, lean, layout),
                               turn=None if degrees is None else turn(degrees))  # fmt: skip
        elif degrees is not None:
            made[-1] = _turned_copy(item, made[-1], face, (p1, p2), degrees, layout)
    return made


def _as_placed(item: Item, face: FlatFace) -> float | None:
    """An item's turn as placed, in degrees from its face's axes as the part names them: its own (``place.turn``) and,
    on a turned face, the face's besides (place.md, "A turned item's far face"); None if neither turns it."""
    place = _place(item)
    own = _angle(place.turn) if place is not None and place.turn is not None else None
    if face.turn == 0.0:
        return own
    return face.turn + (own or 0.0)


def _clear_of_foot(side: FlatFace, up: str, rise: float) -> FlatFace | None:
    """A leaning box's side (V2-stage4b-0c.md 3.3, a leaning item's sides): as it is upright, less the band along its
    foot as high as its foot rises on the low side (``rise``: the box's half size along its lean, times its tilt's
    tan); above that its cross-section is wholly clear of the face it leans on. None where that is all of it."""
    j = side.axes.index(up[1])
    half = side.outline.half
    if 2.0 * half[j] <= rise:
        return None
    lift = unit(up)
    centre = (side.centre[0] + lift[0] * rise / 2, side.centre[1] + lift[1] * rise / 2,
              side.centre[2] + lift[2] * rise / 2)  # fmt: skip
    trimmed = (half[0] - rise / 2, half[1]) if j == 0 else (half[0], half[1] - rise / 2)
    return replace(side, centre=centre, outline=Outline.rect(*trimmed, _in_plane(centre, side.axes)))


def _leaning_copy(item: Item, copy: Copy, face: FlatFace, lean: _Lean, layout: _Layout) -> Copy:
    """A copy leaning on its face (place.md, "Leaning on the face"), on a face with the same material under all of
    it, ``T`` deep: its own direction; a cut's span along it, from its point (right through, until its whole circle is
    past the far side: ``(T + r sin) / cos``); a standing one's box round its foot and its far end, and what it
    reaches back into the face from its foot (its half size along its lean times tan) held to ``T``. Every face it
    has is closed, as a turned item's is."""
    thick = face.same_under  # None: the material under it is each copy's, along its lean (V2-stage4b-0c.md 3.5, r. 25)
    at = face.frame.plane(copy.point)
    n = face.frame.n
    a1, a2 = face.frame.u, face.frame.v
    w = tuple(lean.way[0] * a1[k] + lean.way[1] * a2[k] for k in range(3))
    u = (lean.c * n[0] + lean.s * w[0], lean.c * n[1] + lean.s * w[1], lean.c * n[2] + lean.s * w[2])
    key = (item.id, copy.index)
    # Standing, not turned (1b's step 5, with item 2b): its far face placed on as with it upright, then leaned so, the
    # material under it its own, from each point back along its axis to the face it leans on; a block hollowed (step
    # 5.5), its hollow as with it upright (its floor raised clear of the face it leans on: _hollow), every face of it
    # then leaned so, the material under its inside floor its own back along its axis to that face.
    up = direction_of(copy.direction)
    far = _entry(item.kind).far(up) if up is not None and not _entry(item.kind).taken else None
    if far is not None and far not in layout.faces.get(key, {}) and "+end" in KINDS[item.kind].faces:
        far = "+end"  # a round body's far end, standing on a flat face (its far face round a side is as it stands)
    upright = layout.faces.get(key, {}).get(far) if far is not None else None
    hollow = layout.hollows.get(key) if item.id in layout.shells else None
    keeps = item.id not in layout.shells or hollow is not None
    if not (isinstance(upright, FlatFace) and upright.axes == face.axes and keeps):
        upright = None
    motion = None
    if keeps and (upright is not None or hollow is not None):
        axis = (n[1] * w[2] - n[2] * w[1], n[2] * w[0] - n[0] * w[2], n[0] * w[1] - n[1] * w[0])
        motion = Motion.about(copy.point, axis, (lean.c, lean.s))
        whole = _as_placed(item, face)
        own = None if whole is None else turn(whole)
        if own is not None:
            # Turned in its face too (V2-stage4b-0c.md 3.5, revision 27, item 9), or with a turned face it stands on (a
            # fuzz's hole round the side of a boss leaning on a rib turned 11.3 degrees: step 4's seventy-eighth part):
            # its faces placed on as with it upright and unturned, turned, then leaned along its turned axis.
            e1, e2 = unit("+" + face.axes[0]), unit("+" + face.axes[1])
            square = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
            motion = motion.after(Motion.about(copy.point, square, own))
    upright_lean = _unturned_lean(item, lean)  # as its faces are placed on, upright and unturned
    floor = None  # the material under its hollow's inside floor at its middle, back along its axis to its face
    # Its floor: a box's face it stands on; a cylinder's end opposite its far one (revision 26, item 3).
    floor_end = {"+end": "-end", "-end": "+end"}.get(far or "", opposite(up) if up is not None else "")
    if hollow is not None and up is not None and copy.lo is not None and copy.hi is not None:
        k = _INDEX[face.axes[0] if lean.first else face.axes[1]]
        sign = 1.0 if upright_lean.way[0] + upright_lean.way[1] > 0 else -1.0
        towards = ("+" if sign > 0 else "-") + "xyz"[k]
        wall = hollow.walls.get("side", 0.0) if _entry(item.kind).axial else hollow.walls.get(towards, 0.0)
        far_side = max((copy.hi[k] - copy.lo[k]) / 2 - wall, 0.0)
        middle = sign * ((hollow.lo[k] + hollow.hi[k]) / 2 - copy.point[k])
        floor = hollow.walls.get(floor_end, 0.0) + (far_side - middle) * lean.s / lean.c
    for name in list(layout.faces.get(key, {})) + [n_ for n_ in KINDS[item.kind].faces if n_ not in layout.faces.get(key, {})]:
        found = layout.faces.get(key, {}).get(name)
        if motion is not None and up is not None and isinstance(found, FlatFace) and name.startswith("inner ") \
                and name not in layout.closed.get(key, {}):  # fmt: skip
            # Inside its hollow (step 5.5): as upright, leaned so; under its floor, its own back along its axis.
            if name == f"inner {floor_end}" and floor is not None:
                found = replace(found, material=Slant(found.outline.centre, upright_lean.way, lean.s / lean.c, floor))
            layout.faces[key][name] = replace(found, local=motion)
        elif motion is not None and hollow is not None and isinstance(found, RoundSide) and not found.outward \
                and name.startswith("inner ") and name not in layout.closed.get(key, {}):  # fmt: skip
            # Inside a leaning cylinder's hollow (revision 26, item 3): its side as upright, above its raised floor and
            # so clear of the face it leans on, leaned so.
            layout.faces[key][name] = replace(found, local=motion)
        elif upright is not None and motion is not None and name == far and hollow is not None:
            if name in hollow.open:  # its rim: its walls, each point's back along its axis to the face it leans on
                assert isinstance(upright, FlatFace)
                axis_at = _in_plane(copy.point, upright.axes)
                upright = replace(upright, material=Slant(axis_at, upright_lean.way, lean.s / lean.c, _mm(item, _entry(item.kind).rise)))
            layout.faces[key][name] = replace(upright, local=motion)  # over its hollow, its wall
        elif motion is not None and hollow is not None and isinstance(found, FlatFace) and name in hollow.open:
            layout.faces[key][name] = replace(found, local=motion)  # a side's rim, clear of its foot (_hollow)
        elif upright is not None and motion is not None and name == far:
            assert isinstance(upright, FlatFace)
            height = _mm(item, _entry(item.kind).rise)
            layout.faces[key][name] = replace(upright, local=motion,
                                              material=Slant(upright.outline.centre, upright_lean.way, lean.s / lean.c, height))  # fmt: skip
        elif motion is not None and up is not None and isinstance(found, FlatFace) and up[1] in found.axes \
                and name != opposite(up) and name not in layout.closed.get(key, {}):  # fmt: skip
            # A side (V2-stage4b-0c.md 3.3, a leaning item's sides): its upright side where it is clear of its foot,
            # leaned so.
            foot = _entry(item.kind).footprint(item, layout.diameters, face.axes)
            side = _clear_of_foot(found, up, (foot.half[0] if lean.first else foot.half[1]) * lean.s / lean.c)
            if side is None:
                layout.close(key, name, "it leans so far that its foot reaches all the way up that side")
            else:
                layout.faces[key][name] = replace(side, local=motion)
        elif motion is not None and up is not None and isinstance(found, RoundSide) and found.outward \
                and found.half is None and found.axis == up[1] and name not in layout.closed.get(key, {}):  # fmt: skip
            # Its round side: as upright where it is clear of its foot, its radius times its tilt's tan up it, leaned
            # so.
            rise = found.radius * lean.s / lean.c
            if found.length <= rise:
                layout.close(key, name, "it leans so far that its foot reaches all the way up its side")
            else:
                lift = unit("+" + up[1])
                step = rise if up[0] == "+" else 0.0
                start = (found.start[0] + lift[0] * step, found.start[1] + lift[1] * step,
                         found.start[2] + lift[2] * step)  # fmt: skip
                layout.faces[key][name] = replace(found, start=start, length=found.length - rise, local=motion)
        elif name not in layout.closed.get(key, {}):
            layout.close(key, name, "it leans on its face: only a leaning item's far face and sides take anything, "
                         "for now")  # fmt: skip
    if _entry(item.kind).taken:
        r = layout.diameters[item.id] / 2
        if _through(item):
            depth = (thick + r * lean.s) / lean.c if thick is not None else _leaning_through(item, face, at, lean, r)
        else:
            depth = _mm(item, "depth")
            if thick is not None and depth * lean.c + r * lean.s > thick + TOL:
                raise PlaceError(item.id, "leaning, it is deeper than the material under it")
            if thick is None and any(deepest > face.least_under(strip) + TOL
                                     for strip, deepest in _lean_strips(lean, at, r, depth)):  # fmt: skip
                raise PlaceError(item.id, "leaning, it is deeper than the material under it, along its lean")
        return replace(copy, span=(0.0, depth), lean=u)
    height = _mm(item, _entry(item.kind).rise)
    foot = _entry(item.kind).footprint(item, layout.diameters, face.axes)
    across = (-lean.way[1], lean.way[0])
    q = tuple(across[0] * a1[k] + across[1] * a2[k] for k in range(3))
    p = copy.point
    top = tuple(p[k] + height * u[k] for k in range(3))
    if foot.shape == "rect":
        along, other = (foot.half[0], foot.half[1]) if lean.first else (foot.half[1], foot.half[0])
        if along * lean.s / lean.c > _foot_material(face, at, lean, along, other, thick) - TOL:
            raise PlaceError(item.id, "leaning, its foot reaches back into the face past the material under it")
        tilted = tuple(lean.c * w[k] - lean.s * n[k] for k in range(3))
        points = [tuple(c_[k] + i * h * x[k] + j * other * q[k] for k in range(3))
                  for c_, h, x in ((p, along / lean.c, w), (top, along, tilted)) for i in (-1, 1) for j in (-1, 1)]  # fmt: skip
        lo = tuple(min(pt[k] for pt in points) for k in range(3))
        hi = tuple(max(pt[k] for pt in points) for k in range(3))
    else:
        r = foot.half[0]
        if r * lean.s / lean.c > _foot_material(face, at, lean, r, r, thick) - TOL:
            raise PlaceError(item.id, "leaning, its foot reaches back into the face past the material under it")
        reach = [fs.hypot(r / lean.c * w[k], r * q[k]) for k in range(3)]
        cap = [r * math.sqrt(max(1.0 - u[k] * u[k], 0.0)) for k in range(3)]
        lo = tuple(min(p[k] - reach[k], top[k] - cap[k]) for k in range(3))
        hi = tuple(max(p[k] + reach[k], top[k] + cap[k]) for k in range(3))
    return replace(copy, lean=u, lo=(lo[0], lo[1], lo[2]), hi=(hi[0], hi[1], hi[2]))


#: A leaning cut's reach on a face without the same material under all of it, taken in so many strips square to its
#: lean (as the solver takes it: forge_spec.lean, STRIPS).
_STRIPS = 16


def _lean_box(at: Point, way: Point, a: float, b: float, across: float) -> Outline:
    """The rectangle from ``a`` to ``b`` along ``way`` from ``at`` on a face, ``across`` either side of it."""
    q = (-way[1], way[0])
    corners = [(at[0] + x * way[0] + y * q[0], at[1] + x * way[1] + y * q[1])
               for x, y in ((a, -across), (b, -across), (b, across), (a, across))]  # fmt: skip
    return Outline.profile([Segment(corners[k], corners[(k + 1) % 4]) for k in range(4)])


def _lean_strips(lean: _Lean, at: Point, radius: float, depth: float,
                 across: float | None = None) -> list[tuple[Outline, float]]:  # fmt: skip
    """A leaning cut's reach on its face, the judge's way: from its mouth's back edge, ``radius / cos`` back against
    its lean from ``at``, to its floor's front edge, ``depth sin + radius cos`` along it, in :data:`_STRIPS` strips
    square to it (``radius`` either side of it, or ``across``: a cut of another outline, by the box round it), each
    with the deepest the cut goes under it, at its deeper edge; ``depth cos + radius sin`` where it holds the floor's
    back edge (place.md, "Leaning on the face")."""
    c, s = lean.c, lean.s
    start, end = -radius / c, depth * s + radius * c
    peak = depth * s - radius * c

    def deep(x: float) -> float:
        return (min(depth, (x + radius * c) / s) - x * s) / c

    found = []
    for k in range(_STRIPS):
        a, b = start + (end - start) * k / _STRIPS, start + (end - start) * (k + 1) / _STRIPS
        deepest = depth * c + radius * s if a <= peak <= b else max(deep(a), deep(b))
        found.append((_lean_box(at, lean.way, a, b, radius if across is None else across), deepest))
    return found


def _leaning_through(item: Item, face: FlatFace, at: Point, lean: _Lean, radius: float,
                     across: float | None = None) -> float:  # fmt: skip
    """How far along its axis a leaning cut right through goes on a face without the same material under all of it:
    until its whole circle is past the material, where that is the same under all it crosses; a PlaceError where it
    isn't (not yet). ``across``: as :func:`_lean_strips`."""
    thick = min(face.least_under(strip) for strip, _ in _lean_strips(lean, at, radius, 0.0, across))
    for _ in range(8):
        depth = (thick + radius * lean.s) / lean.c
        reach = _lean_strips(lean, at, radius, depth, across)
        least_ = min(face.least_under(strip) for strip, _ in reach)
        most_ = max(face.most_under([strip]) for strip, _ in reach)
        if most_ - least_ > TOL:
            break
        if abs(most_ - thick) <= TOL:
            return depth
        thick = most_
    raise PlaceError(item.id, "leaning right through where the material under it isn't the same all along: not yet")


def _through_leaning_far(item: Item, copy: Copy, face: FlatFace, leaner: Copy, layout: _Layout) -> float:
    """How far along its axis a cut right through a leaning item's far face goes, from its point where it is moved to
    (V2-stage4b-0c.md 3.5, revision 26, item 5; place.md, "A leaning item's far face"), the judge's way: through the
    item's own material back along its axis to the face it leans on, then on through that face's material as a
    leaning cut right through it goes from where its axis meets it, as far along the lean as its outline reaches
    (a hole's bore's radius; any other cut's box) and as wide across it. A PlaceError where it leans on a turned or
    leaning item's face, or the material under all it crosses there isn't the same (not yet)."""
    host = leaner.host
    base = layout.faces.get((host[0], host[1]), {}).get(host[2]) if host is not None else None
    if not isinstance(base, FlatFace) or base.local is not None:
        raise PlaceError(item.id, "right through a leaning item's far face where it leans on a turned or leaning "
                         "item's face: not yet")  # fmt: skip
    lean = _lean(layout.items[leaner.item], base.axes)
    assert lean is not None
    frame, n, p = base.frame, copy.direction, copy.point

    def dot(a: Vec, b: Vec) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    if leaner.lean is None or dot(n, leaner.lean) < 1.0 - 1e-9:
        raise PlaceError(item.id, "right through what comes down to a leaning item's far face, at a slant to its axis: "
                         "not yet")  # fmt: skip
    square = dot(n, frame.n)
    own = dot(_add(p, frame.origin, -1.0), frame.n) / square
    meets = frame.plane(_add(p, n, -own))
    bore = layout.diameters.get(item.id)  # a hole's
    if bore is not None:
        half = (bore / 2, bore / 2)
    else:
        mouth = _mouth(item, layout, replace(face, local=None), (0.0, 0.0))
        (c1, c2), (h1, h2) = mouth.centre, mouth.half
        half = (abs(c1) + h1, abs(c2) + h2)
    w = _add(_scale(frame.u, lean.way[0]), frame.v, lean.way[1])
    tipped = _scale(_add(w, n, -dot(w, n)), 1.0 / square)
    placed = face.placed_frame
    way = (dot(tipped, placed.u), dot(tipped, placed.v))
    along = abs(way[0]) * half[0] + abs(way[1]) * half[1]
    across = abs(way[1]) * half[0] + abs(way[0]) * half[1]
    if bore is not None:  # a hole's circle reaches its radius every way, its face turned or not
        along = across = bore / 2
    thick = base.same_under
    on = (thick + along * lean.s) / lean.c if thick is not None else _leaning_through(item, base, meets, lean, along,
                                                                                         across)  # fmt: skip
    return own + on


def _slant_under(material: Material, mouth: Outline) -> int | None:
    """Whether the material under a cut's mouth comes down, under any of it, to a leaning item's far face (a
    :class:`Slant`; revision 26, item 5): down a pocket's floor to what it was cut into, a standing item's far face to
    its host's where its mouth is over it (each turned so). How many faces down (0: the face itself); None where it
    doesn't."""
    for down in range(64):
        if isinstance(material, Slant):
            return down
        if isinstance(material, Less):
            mouth, material = _host_outline(material, mouth), material.base
        elif isinstance(material, Over) and any(overlap([mouth, o]) for o in material.over):
            mouth, material = _host_outline(material, mouth), material.host
        else:
            return None
    return None


def _foot_material(face: FlatFace, at: Point, lean: _Lean, along: float, other: float, thick: float | None) -> float:
    """The material under a leaning item's foot: the face's, where it is the same under all of it; else the least
    under its foot's box, ``along / cos`` either way along its lean and ``other`` across it."""
    if thick is not None:
        return thick
    return face.least_under(_lean_box(at, lean.way, -along / lean.c, along / lean.c, other))


def _turned_copy(item: Item, copy: Copy, face: FlatFace, at: Point, degrees: float, layout: _Layout) -> Copy:
    """A copy turned in its face's plane by ``degrees`` as placed (its own turn and its face's): its turn kept, as on a
    plane along the part's axes; a standing one's box round its footprint turned so. A round one is the same turned:
    its faces turned with its face, its far face standing (place.md, "A turned item's far face"), its round side where
    it was, moved by its turn, its others closed. A
    box's far face is turned with it, its own height of material under it and, wholly over a host with the same
    material under all of it, the host's; anywhere else it is closed, as every other face of a turned item is."""
    key = (item.id, copy.index)
    by = turn(degrees)
    entry = _entry(item.kind)
    faces = layout.faces.setdefault(key, {})
    foot = entry.footprint(item, layout.diameters, face.axes)
    round_ = not entry.turnable(item)
    if round_ and foot.shape not in ("disc", "ring"):
        raise PlaceError(item.id, "it is on a turned face, and its outline, which isn't round, doesn't turn yet")
    up = direction_of(copy.direction)
    far = _entry(item.kind).far(up) if up is not None and copy.lo is not None else None
    if far is not None and far not in faces and "+end" in KINDS[item.kind].faces:
        far = "+end"  # a round body's far end, standing on a flat face (as leaning: _leaning_copy)
    kept: FlatFace | None = None
    if entry.taken:
        if round_:  # a round cut is the same turned: its floor is along its face's axes
            for name, found in list(faces.items()):
                if isinstance(found, FlatFace):
                    faces[name] = replace(found, turn=face.turn)
            return replace(copy, turn=by)
        kept = _turned_floor(item, faces, face, degrees, layout)
    elif far is not None and isinstance(faces.get(far), FlatFace) and (round_ or item.id not in layout.shells):
        if not round_ and foot.shape == "profile":
            # An outline's end (an extrusion's): the middle of the box round its outline turned with it about its
            # point (V2-stage4b-0c.md 3.5, revision 26, item 7).
            e1, e2 = unit("+" + face.axes[0]), unit("+" + face.axes[1])
            square = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
            end = faces[far]
            assert isinstance(end, FlatFace)
            faces[far] = replace(end, centre=Motion.about(copy.point, square, by).point(end.centre))
        kept = _turned_far(item, faces[far], face, at, degrees, round_)  # type: ignore[arg-type]
    motion = None
    hollowed = item.id in layout.shells
    if not entry.taken and copy.lo is not None:
        # A turned box's other faces are its own, turned with it: kept as they are upright, moved by its turn; hollowed
        # (step 5.1), its hollow made as it stands upright, its far face and its inside faces turned so too. A round
        # one's side (a tube's bore too) is where it was, placed on so, its angles round it from its turned axes
        # (V2-stage4b-0c.md 3.5, revision 26, item 2); hollowed (item 8), its hollow as unturned, which is the same,
        # its inside faces placed on so and moved, its far face over the hollow its wall, turned with it.
        e1, e2 = unit("+" + face.axes[0]), unit("+" + face.axes[1])
        square = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
        motion = Motion.about(copy.point, square, by)
    for name in list(faces) + [n for n in KINDS[item.kind].faces if n not in faces]:
        if (kept is not None and name == kept.name) or name in layout.closed.get(key, {}):
            continue
        own = faces.get(name)
        round_side = (round_ and isinstance(own, (RoundSide, RoundCone, RoundBall)) and own.local is None
                      and getattr(own, "half", None) is None)  # fmt: skip
        box_face = not round_ and isinstance(own, FlatFace) and (hollowed or (name != far and not name.startswith("inner ")))
        inside = round_ and hollowed and isinstance(own, FlatFace) and name.startswith("inner ")
        # A turned round-ended tab's end, half a rod (revision 28, step 4): placed on as upright, then turned.
        tab_end = not round_ and isinstance(own, RoundSide) and own.half is not None and own.local is None
        if motion is not None and own is not None and (round_side or box_face or inside or tab_end):
            faces[name] = replace(own, local=motion)
        else:
            layout.close(key, name, "it is turned in its face: only a turned box's faces, or a round item's far face, "
                         "take anything, for now")  # fmt: skip
    if kept is not None:
        faces[kept.name] = kept
    if copy.lo is None or copy.hi is None or round_:
        # A round one turned about its axis is the box it was: as wide as its widest (a flared cone's far end, wider
        # than its foot: a fuzz's on a turned post's far face, its box as narrow as its foot, the solver's as its far
        # end: V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-fifth part).
        return replace(copy, turn=by)
    foot = _turned(item, foot, by)
    lo, hi = list(copy.lo), list(copy.hi)
    middle = _in_plane(copy.point, face.axes)
    for k, axis in enumerate(face.axes):
        i = _INDEX[axis]
        lo[i] = middle[k] + foot.centre[k] - foot.half[k]
        hi[i] = middle[k] + foot.centre[k] + foot.half[k]
    return replace(copy, turn=by, lo=(lo[0], lo[1], lo[2]), hi=(hi[0], hi[1], hi[2]))


def _turned_floor(item: Item, faces: dict[str, Face], face: FlatFace, degrees: float, layout: _Layout) -> FlatFace | None:
    """A turned pocket's floor (pocket.md, place.md "A turned item's far face"): turned with it, its outline along its
    own axes about its centre, the material under its face less its depth under it: where its face has the same
    material under all of it, that; on any other, what is under its face there, read along its face's axes (Less's
    ``turn``: V2-stage4b-0c.md 3.5, revision 26, item 6). None (closed) where it has none."""
    floor = faces.get("bottom")
    host = face.same_under
    if not isinstance(floor, FlatFace) or not isinstance(floor.material, Less):
        return None
    turned = replace(floor, turn=degrees)
    own = _entry(item.kind).footprint(item, layout.diameters, face.axes)
    m1, m2 = own.centre  # its own box's middle, off its point (a pocket of its own outline), turned with it
    frame = turned.frame
    turned = replace(turned, centre=_add(_add(floor.centre, frame.u, m1), frame.v, m2))
    c1, c2 = turned.frame.plane(turned.centre)
    foot = own.moved(c1 - m1, c2 - m2)
    if floor.outline.opened is not None:  # the opening it goes round, turned back as it is seen along its own axes
        foot = foot.round_opening(_turned_outline(floor.outline.opened[1], turn(face.turn - degrees)))
    if host is None:
        return replace(turned, outline=foot, material=replace(floor.material, turn=degrees - face.turn))
    return replace(turned, outline=foot, material=Solid(host - floor.material.depth))


def _turned_far(item: Item, far: FlatFace, face: FlatFace, at: Point, degrees: float, round_: bool) -> FlatFace | None:
    """A turned item's far face, turned by ``degrees`` as it is: its outline moved to where its centre is along its
    turned axes. A round item's keeps the material its host gives it (it is turned as its host's face is); a box's has
    its own height and, wholly over a host with the same material under all of it, the host's too; over any other
    face, or partly off one, the host's where it is over it, read along the host's axes (V2-stage4b-0c.md 3.3, step
    5); on a turned or leaning item's face without the same material under all of it, None."""
    turned = replace(far, turn=degrees)
    c1, c2 = turned.frame.plane(far.centre)
    o1, o2 = far.outline.centre
    outline = far.outline.moved(c1 - o1, c2 - o2)
    if round_:
        return replace(turned, outline=outline)
    host = face.same_under
    own = _turn_of(item)
    foot = _entry(item.kind).footprint(item, {}, face.axes)
    if own is not None:
        foot = _turned(item, foot, own)
    height = far.material.own if isinstance(far.material, Over) else far.material
    assert isinstance(height, Solid)
    if host is None or not face.holds(foot.moved(*at)):
        if face.local is not None:
            return None
        d = degrees - face.turn  # its axes from its host's
        back = _turned_outline(face.outline, turn(-d))  # its host's outline along its own axes
        return replace(turned, outline=outline, material=Over(height, (back,), face.material, d))
    return replace(turned, outline=outline, material=Solid(height.depth + host))


# ----------------------------------------------------------------------
# Cuts
# ----------------------------------------------------------------------
def _mouth(item: Item, layout: _Layout, face: FlatFace, at: Point) -> Outline:
    """The outline a cut goes in through: a hole's own circle, a line of letters' ink's box, or the cut's outline."""
    return _entry(item.kind).mouth(item, layout, face, at)


#: How far past everything made so far a cut through everything is carried (mm), as the judge carries it.
_THROUGH_PAST = 2.0


def _end_depth(item: Item, face: FlatFace, point: Vec, layout: _Layout) -> float | None:
    """How deep a cut through everything or up to a face goes from its point (item 2b's first step), as the judge has
    it; None for any other. Through everything: as far as everything placed so far reaches behind its mouth, and on
    past it; up to a face: to that flat face's plane, square to the cut, less its offset."""
    end = end_of(item)
    n = face.frame.n
    if layout.motion is not None:  # a turned or leaning item's face, placed upright: where it is moved to (2b's third)
        n, point = layout.motion.vector(n), layout.motion.point(point)
    level = sum(point[k] * n[k] for k in range(3))
    if isinstance(end, ThroughEverything):
        reach = 0.0
        for corner in _placed_corners(layout):
            reach = max(reach, level - sum(corner[k] * n[k] for k in range(3)))
        return reach + _THROUGH_PAST
    if not isinstance(end, UpToFace):
        return None
    return _up_to_at(item, point, n, layout)


def _up_to_at(item: Item, point: Vec, n: Vec, layout: _Layout) -> float:
    """How deep a cut up to a face goes from ``point`` along ``-n`` (``n`` out of its face), as the judge has it: to
    that flat face's plane, square to the cut there, less its offset (item 2b's first step; from a curved face, each
    copy from its own point, its fourth)."""
    end = end_of(item)
    assert isinstance(end, UpToFace)
    target = layout.copies.get(end.face.item)
    if target is None or len(target) != 1:
        raise PlaceError(item.id, f"it is cut up to a face of {end.face.item}, which isn't one item placed before it")
    other = layout.faces.get((end.face.item, 0), {}).get(end.face.face)
    if not isinstance(other, FlatFace):
        raise PlaceError(item.id, f"{end.face.item}'s {end.face.face} isn't a flat face to cut up to")
    frame = other.placed_frame  # where it is on the part: a turned item's side moved with it (revision 26, item 7)
    m = frame.n
    if abs(abs(sum(m[k] * n[k] for k in range(3))) - 1.0) > TOL:
        raise PlaceError(item.id, f"{end.face.item}'s {end.face.face} face isn't square to it where it goes in")
    level = sum(point[k] * n[k] for k in range(3))
    depth = level - sum(frame.origin[k] * n[k] for k in range(3)) - (
        _length(end.offset) if end.offset is not None else 0.0
    )
    if depth <= TOL:
        raise PlaceError(item.id, f"the plane of {end.face.item}'s {end.face.face} face isn't behind its mouth")
    return depth


def _everything_at(point: Vec, direction: Vec, layout: _Layout) -> float:
    """How deep a cut through everything goes from a point along ``-direction`` (item 2b): as far as everything placed
    so far reaches behind it (each copy's box), and on past it, as :func:`_end_depth` on a flat face; from each copy's
    own point and way where they differ (round a side, on a ball or a cone, on a turned or leaning item's face)."""
    level = sum(point[k] * direction[k] for k in range(3))
    reach = 0.0
    for corner in _placed_corners(layout):
        reach = max(reach, level - sum(corner[k] * direction[k] for k in range(3)))
    return reach + _THROUGH_PAST


def _placed_corners(layout: _Layout) -> Iterator[Vec]:
    """The corners of the box round each copy placed so far that adds to the part, as far as a cut through everything
    goes, as the judge has them: a body's or what stands's; letters embossed on a flat face, as high as they stand
    over a square round their ink's box (turned in the face as they may be: V2-stage4b-0c.md 3.5, revision 28, step
    4's sixty-sixth part)."""
    for copies in layout.copies.values():
        for copy in copies:
            if copy.lo is not None and copy.hi is not None:
                yield from itertools.product(*zip(copy.lo, copy.hi, strict=True))
                continue
            item = layout.items.get(copy.item)
            if item is None or not _entry(item.kind).embossed(item) or copy.host is None:
                continue
            face = layout.faces.get(copy.host[:2], {}).get(copy.host[2])
            if not isinstance(face, FlatFace):
                continue
            entry = _entry(item.kind)
            covering = entry.covers(item, layout.diameters, face) or entry.footprint(item, layout.diameters, face.axes)
            r = covering.farthest((0.0, 0.0))
            frame, o, n = face.placed_frame, copy.point, copy.direction
            for a, b, t in itertools.product((-r, r), (-r, r), (0.0, _mm(item, "depth"))):
                yield (o[0] + a * frame.u[0] + b * frame.v[0] + t * n[0],
                       o[1] + a * frame.u[1] + b * frame.v[1] + t * n[1],
                       o[2] + a * frame.u[2] + b * frame.v[2] + t * n[2])


#: How far apart the judge asks along a cut through the next face whether its mouth is out of the part all across
#: (mm), how close it then finds where it first is (by halving), and how little material under it is some.
_NEXT_STEP, _NEXT_CLOSE, _NEXT_LEAST = 0.05, 1e-6, 1e-4
#: How far within a mouth's edge it is asked there (mm): on the edge itself it is on whatever goes on flush with the cut's
#: wall, which the cut takes nothing of (a fuzz's pocket as high as its post, its wall flush with what that stands on:
#: V2-stage4b-0c.md 3.5, revision 28, step 4's eightieth part).
_WITHIN = 1e-5
#: How many points round a hole's rim the judge asks where it comes out, through the next face from a curved face.
_RIM = 128


def _next_depth(item: Item, face: FlatFace, point: Vec, mouth: Outline, layout: _Layout) -> float:
    """How deep a cut through the next face goes from its point (item 2b's second step), as the judge finds it: on the
    oracle's shape of what is made before it, the first depth along its axis at which its mouth is out of the part all
    across (asked at points round its outline and within it, every :data:`_NEXT_STEP`, then found to
    :data:`_NEXT_CLOSE` between the last two). Where the spec records how deep the preview found it goes, the two
    must agree within the general tolerance for that depth."""
    import numpy as np

    from forge_checks.oracle import oracle

    made = _made_so_far(layout, item)
    across = [*_rim_of(mouth, 8)]
    (c1, c2), (h1, h2) = mouth.centre, mouth.half
    across += [(c1 + h1 * a, c2 + h2 * b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6)
               if mouth.contains((c1 + h1 * a, c2 + h2 * b))]  # fmt: skip
    shape = oracle(layout.spec, made)
    # A cone's point under its mouth: the last of the part there, which no line asked round it would meet (a fuzz's hole
    # 7 mm across up through a pointed cone's axis: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).
    across += [at for p in shape.apexes
               if mouth.contains(at := face.frame.plane((float(p[0]), float(p[1]), float(p[2]))))]  # fmt: skip
    def placed(points: Iterable[tuple[float, float]]) -> Any:
        return np.array([face.frame.point(u, v) for u, v in points], dtype=np.float64)

    return _comes_out(item, placed(across), np.asarray(face.frame.n, dtype=np.float64), shape, layout,
                      lambda: placed(_all_over(mouth)))  # fmt: skip


@functools.lru_cache(maxsize=256)
def _rim_of(mouth: Outline, each: int) -> tuple[tuple[float, float], ...]:
    """Points round a mouth, ``each`` along each side of it, just within it (:data:`_WITHIN`)."""
    from forge_checks.outlines import _at

    ways = [(_WITHIN * a, _WITHIN * b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    return tuple(min(((p[0] + a, p[1] + b) for a, b in ways), key=mouth.signed_distance)
                 for side in mouth.pieces() for p in (_at(side, k / each) for k in range(each)))  # fmt: skip


def _next_moved(item: Item, face: FlatFace, point: Vec, motion: Motion, layout: _Layout) -> float:
    """How deep a cut through the next face goes from its point on a turned or leaning item's face (item 2b's third
    step), as :func:`_next_depth` finds it: its mouth as on the face upright (``face``, ``point``), moved as the face
    is (``motion``)."""
    import numpy as np

    from forge_checks.oracle import oracle

    made = _made_so_far(layout, item)
    mouth = _mouth(item, layout, face, face.frame.plane(point))
    across = [*_rim_of(mouth, 32)]
    (c1, c2), (h1, h2) = mouth.centre, mouth.half
    across += [(c1 + h1 * a, c2 + h2 * b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6)
               if mouth.contains((c1 + h1 * a, c2 + h2 * b))]  # fmt: skip

    def placed(points: Iterable[tuple[float, float]]) -> Any:
        return np.array([motion.point(face.frame.point(u, v)) for u, v in points], dtype=np.float64)

    n = np.asarray(motion.vector(face.frame.n), dtype=np.float64)
    return _comes_out(item, placed(across), n, oracle(layout.spec, made), layout, lambda: placed(_all_over(mouth)))


def _made_so_far(layout: _Layout, item: Item) -> Placed:
    """What is placed so far, as the oracle makes it (its roundings made last not made yet, but those the cut is made
    after), or as it stood once an item was made (schema 1.19): what a cut through the next face is found on."""
    order, end = _order(layout.made, layout), end_of(item)
    if isinstance(end, ThroughNext) and end.as_of:
        order = stood(order, end.as_of)
        on = _on(item)
        if on is not None and all(step.item != on.item for step in order):
            raise PlaceError(item.id, f"{on.item}, which it is cut into, isn't made yet once {end.as_of} is")
    return Placed(kinds={i.id: i.kind for i in layout.spec.items}, copies=dict(layout.copies),
                  faces={k: dict(v) for k, v in layout.faces.items()},
                  closed={k: dict(v) for k, v in layout.closed.items()}, order=order,
                  diameters=dict(layout.diameters), hollows=dict(layout.hollows))  # fmt: skip


def _next_floored(item: Item, mouth: Outline, axis: Vec, point: Vec, direction: Vec, layout: _Layout) -> float:
    """How deep a keyway or a pocket through the next face goes from its point round a side (revision 28, step 4), as
    :func:`_next_round` finds a hole's: its outline ``mouth`` on the plane touching the side along the line through
    its point, its first axis round the side, its second along its axis (``axis``, where it is), asked round its rim
    and within it."""
    import numpy as np

    n = np.asarray(direction, dtype=np.float64)
    along = np.asarray(axis, dtype=np.float64)
    round_ = np.cross(along, n)
    return _next_outlined(item, mouth, (float(round_[0]), float(round_[1]), float(round_[2])), axis, point, direction,
                          layout)  # fmt: skip


def _next_outlined(item: Item, mouth: Outline, first: Vec, second: Vec, point: Vec, direction: Vec,
                   layout: _Layout) -> float:  # fmt: skip
    """How deep a cut of its own outline ``mouth`` through the next face goes from its point, its outline along
    ``first`` and ``second`` on the plane square to ``direction`` there: round a side (:func:`_next_floored`), or on a
    ball's surface or a cone's side, its axes moved with it (revision 28, step 4's twenty-third and twenty-fourth
    parts); asked round its rim and within it, as :func:`_next_round` asks a hole's."""
    import numpy as np

    from forge_checks.oracle import oracle

    across = [*_rim_of(mouth, 32)]
    (h1, h2) = mouth.half
    across += [(h1 * a, h2 * b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6)
               if mouth.contains((h1 * a, h2 * b))]  # fmt: skip
    n = np.asarray(direction, dtype=np.float64)
    e1, e2 = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    p = np.asarray(point, dtype=np.float64)

    def placed(points: Iterable[tuple[float, float]]) -> Any:
        return np.array([p + u * e1 + v * e2 for u, v in points], dtype=np.float64)

    return _comes_out(item, placed(across), n, oracle(layout.spec, _made_so_far(layout, item)), layout,
                      lambda: placed(_all_over(mouth)))  # fmt: skip


def _round_mouth(item: Item, layout: _Layout, axis: str) -> Outline:
    """A keyway's or a pocket's outline round a side (:func:`round_floored`): as its kind places it."""
    return _entry(item.kind).round_mouth(item, layout, axis)


def _next_round(item: Item, point: Vec, direction: Vec, radius: float, layout: _Layout) -> float:
    """How deep a hole through the next face goes from its point on a round side, a ball's surface or a cone's side
    (item 2b's third step), as :func:`_next_depth` finds it on a flat one: its mouth a disc square to its axis, asked
    round its rim and within it."""
    import numpy as np
    from forge_numeric import scalar as fs

    from forge_checks.oracle import oracle

    made = _made_so_far(layout, item)
    n = np.asarray(direction, dtype=np.float64)
    helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, n)
    e1 = e1 / fs.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e2 = np.cross(n, e1)
    # Round its rim every 2.8 degrees: where it comes out of a face at a slant (a dome's flat face, 16.5 degrees off
    # square, generated part 4599), the point of its rim out last lies between two asked, and sixteen of them found it
    # 4 micrometres short, its mouth 13 off where it leaves the face.
    rim = radius - _WITHIN
    across = [(rim * c, rim * s) for c, s in (fs.sincos(2.0 * math.pi * (k + 0.5) / _RIM)[::-1] for k in range(_RIM))]
    across += [(radius * a, radius * b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6)
               if a * a + b * b < 1.0]  # fmt: skip
    p = np.asarray(point, dtype=np.float64)

    def placed(points: Iterable[tuple[float, float]]) -> Any:
        return np.array([p + u * e1 + v * e2 for u, v in points], dtype=np.float64)

    return _comes_out(item, placed(across), n, oracle(layout.spec, made), layout,
                      lambda: placed(_all_over(Outline.disc(radius))))  # fmt: skip


#: Points along each side of a mouth it is asked at all over (:func:`_all_over`), and how many rings of them in from it,
#: this far apart (in parts of its size).
_FINELY, _RINGS, _RING = 512, 80, 0.0125


def _all_over(mouth: Outline) -> list[tuple[float, float]]:
    """Points all over a mouth: along its rim and in rings in from it to its middle, closely (what is left last may be a
    ridge between two of five slots, 0.35 mm past where it is out at the rim: the eighty-third part)."""
    rim = _rim_of(mouth, _FINELY)
    c1, c2 = mouth.centre
    return [(u, v) for ring in range(_RINGS) for a, b in rim
            if mouth.contains((u := c1 + (a - c1) * (1 - ring * _RING), v := c2 + (b - c2) * (1 - ring * _RING)))]  # fmt: skip


def _comes_out(item: Item, base: Any, n: Any, shape: Any, layout: _Layout, all_over: Callable[[], Any]) -> float:
    """The first depth along ``-n`` at which every point of ``base`` is out of ``shape`` (:func:`_next_depth`).

    Found less deep than the preview has it, the mouth is asked at
    ``all_over``'s points, close together, just short of the preview's depth
    and at it: what is in the part last may be the point between two cuts'
    rims, which no point of ``base`` is near (a fuzz's two holes 0.67 mm
    apart up through a dome: V2-stage4b-0c.md 3.5, revision 28, step 4's
    seventy-eighth part).

    Found deeper, it may be where the definitions leave the shape open (a
    corner two bevels meet at) that it isn't out: the preview's depth then
    lies between where it is out of all but that, and out of that too (a
    fuzz's slot into a block bevelled 7 mm and hollowed: the eighty-second
    part; a round pocket into one rounded 1.48 mm below, its mouth all within
    reach of the hollow's corners: the eighty-third)."""
    import numpy as np
    from forge_numeric import vector as fv

    from forge_checks.classes import general
    from forge_checks.view import Side

    def out_at(points: Any, t: float) -> bool:
        return bool(np.all(shape.classify(points - t * n[None, :]) == Side.OUT))

    corners = np.array([[(shape.lo, shape.hi)[(k >> j) & 1][j] for j in range(3)] for k in range(8)])
    reach = float(np.max(fv.matmul(base[0] - corners, n))) + _NEXT_STEP

    def out(t: np.ndarray, open_too: bool) -> np.ndarray:  # whether the mouth, ``t`` in, is out of the part all across
        points = (base[None, :, :] - t[:, None, None] * n[None, None, :]).reshape(-1, 3)
        sides = shape.classify(points).reshape(len(t), len(base))
        return np.all((sides == Side.OUT) | (open_too & (sides == Side.UNKNOWN)), axis=1)

    ts = _NEXT_STEP * np.arange(1, int(reach / _NEXT_STEP) + 2)

    end = end_of(item)
    last = isinstance(end, ThroughNext) and end.last  # of the part as it stood then, all of it (schema 1.19)

    def first(open_too: bool = False) -> float:
        clear = out(ts, open_too)
        if last:  # out from here on, however deep
            clear = np.logical_and.accumulate(clear[::-1])[::-1]
        if not clear.any():
            raise PlaceError(item.id, "it doesn't come out of the part")
        k = int(np.argmax(clear))
        if k == 0 and out(np.array([_NEXT_LEAST]), open_too)[0]:
            if open_too:  # a mouth wholly over what the definitions leave open: out of all else from the first
                return 0.0
            raise PlaceError(item.id, "there is no material under its mouth to cut through")
        # A wall thinner than a step (a fuzz's slot in a rib's end, 0.049 mm of it before another slot): out by the first.
        low, high = float(ts[k - 1]) if k > 0 else _NEXT_LEAST, float(ts[k])
        while high - low > _NEXT_CLOSE:
            middle = (low + high) / 2
            low, high = (low, middle) if out(np.array([middle]), open_too)[0] else (middle, high)
        return high

    found = first()
    reaches = end.reaches if isinstance(end, ThroughNext) else None
    if reaches is not None:
        band = general(found)
        if reaches - found > band.plus + TOL:
            finely = all_over()
            if not out_at(finely, reaches - band.plus) and out_at(finely, reaches + 2 * TOL):
                return float(reaches)
        if reaches - found < -band.minus - TOL and first(open_too=True) <= reaches + band.minus + TOL:
            return float(reaches)
        if not -band.minus - TOL <= reaches - found <= band.plus + TOL:
            raise PlaceError(item.id, f"the preview found it comes out {reaches:g} mm in; on the oracle's shape it "
                             f"comes out {found:.6g} mm in")  # fmt: skip
        # Agreeing, it is made as deep as the spec says: where it comes out across a face at a slant (round a side,
        # on a ball, item 2b's third step), the points asked round its mouth find a hair less than the deepest.
        return float(reaches)
    return found


def _flat_cut(item: Item, face: FlatFace, host: tuple[str, int, str], index: int, point: Vec,
              layout: _Layout) -> Copy:  # fmt: skip
    at = face.frame.plane(point)
    mouth = _mouth(item, layout, face, at)
    entry = _entry(item.kind)
    embossed = entry.embossed(item)
    resolved = _end_depth(item, face, point, layout)
    if isinstance(end_of(item), ThroughNext):  # item 2b's second step: where it comes out, on the oracle's shape
        end = end_of(item)
        assert isinstance(end, ThroughNext)
        # Upright, before it is moved: found where it is moved to (_next_moved), the spec's depth meanwhile.
        resolved = (end.reaches or 1.0) if layout.upright else _next_depth(item, face, point, mouth, layout)
    if isinstance(end_of(item), (ThroughEverything, ThroughNext)):
        entry.cut_through(item)
    if resolved is not None:
        depth = resolved
    elif _through(item):
        entry.cut_through(item)
        if _over_bore_and_past(face.material, mouth):
            raise PlaceError(item.id, "right through a pocket's floor round a tube's side where some of it is over the "
                             "bore and some past it: not yet")  # fmt: skip
        if _down_the_tab(face.material, mouth):
            raise PlaceError(item.id, "right through a pocket's floor in a round-ended tab's end where some of it would "
                             "go on down the tab, through its foot: not yet")  # fmt: skip
        depth = face.most_under([mouth])
        if depth <= TOL:
            raise PlaceError(
                item.id, "there is no material under its mouth to cut through"
            )
    else:
        blind = end_of(item)  # a symmetric cut's (schema 1.15): half its depth, in
        depth = _length(blind.depth) if isinstance(blind, Blind) else _mm(item, "depth")
    wall = face.least_under(mouth) if isinstance(end_of(item), (ThroughEverything, UpToFace)) else None
    out = 0.0 if embossed else _out_of_face(item, face, point, depth, layout)
    copy = Copy(item.id, index, host, point, face.frame.n, face.axes,
                span=(-depth, 0.0) if embossed else (-out, depth), wall=wall if wall and wall > TOL else None)  # fmt: skip
    entry.after_cut(item, face, index, point, mouth, depth, layout)
    return copy


def _out_of_face(item: Item, face: FlatFace, point: Vec, depth: float, layout: _Layout) -> float:
    """How far a cut goes on out of its face from its mouth (its second direction, schema 1.15), as the judge reads it:
    a size; symmetric, as far as it goes in (``depth``, half its own); out through everything, as far as all placed so
    far reaches in front of its face, and on past it (:data:`_THROUGH_PAST`); 0 for none. Its mouth off its face
    (schema 1.16), so much further."""
    second = item.get("second")
    start = item.get("start")
    off = _length(start.offset) if isinstance(start, Start) else 0.0  # its mouth off its face (schema 1.16)
    if off < -TOL:
        raise PlaceError(item.id, "its mouth is inside the material, which closes it")
    if isinstance(second, Value):
        return off + _length(second)
    if isinstance(second, Symmetric):
        return depth + 2 * off  # half its depth each way from its mouth, ``depth`` from the face in
    if isinstance(second, Through):
        n = face.frame.n
        if layout.upright and layout.motion is not None:  # on a turned item's face: where it is moved to
            point, n = layout.motion.point(point), layout.motion.vector(n)
        return _everything_at(point, (-n[0], -n[1], -n[2]), layout)
    return off


def _pocket_floor(item: Item, face: FlatFace, index: int, point: Vec, mouth: Outline, depth: float,
                  layout: _Layout) -> None:  # fmt: skip
    """A pocket's floor, a face of its own (pocket.md)."""
    key = (item.id, index)
    layout.faces.setdefault(key, {})
    if _through(item) or isinstance(end_of(item), ThroughEverything):
        layout.close(key, "bottom", "it goes through: it has no floor")
        return
    if depth >= face.least_under(mouth) - TOL:
        layout.close(
            key, "bottom", "it is as deep as the material under it: it has no floor"
        )
        return
    # Over the opening in the middle of its face: that goes on down through its floor, unless it is shut above it.
    opened = face.outline.opened
    around = None if opened is None or face.holds(mouth) else opened[1]
    still = around is not None and face.still_open(depth)
    if still is None:
        layout.close(key, "bottom", "it goes deeper than the opening in the middle of its face is known to run")
        return
    floor = mouth.round_opening(around) if around is not None and still else mouth
    centre = _add(point, face.frame.n, -depth)
    # Centred where its outline's box is (a pocket of its own outline may be off its point); turned, where its own
    # box is, turned with it (_turned_floor).
    if _turn_of(item) is None:
        at = face.frame.plane(point)
        frame = face.frame
        centre = _add(_add(centre, frame.u, mouth.centre[0] - at[0]), frame.v, mouth.centre[1] - at[1])
    layout.faces[key]["bottom"] = FlatFace(
        "bottom", centre, face.normal, face.axes, floor, Less(face.material, depth), run=face.run - depth, floored=face.floored
    )


def round_floor(item: Item, side: RoundSide, host: tuple[str, int, str], copy: Copy, mouth: Outline,
                layout: _Layout) -> None:  # fmt: skip
    """A pocket's floor round a side (pocket.md, "Round a side"; V2-stage4b-0c.md 3.5, revision 28, step 4), the
    judge's way: made as a pocket's floor on a flat face is (:func:`_pocket_floor`), on the plane touching the side
    along the line through its point as with that point at the side's frame's first axis's angle (out of a bore, half
    a turn round), the material under that plane read across the side's section (:class:`Across`); then turned with
    the side about its axis to its own angle. Over a tube's bore and past it, round the side or along it, it takes
    things, right through where all of it is over the bore or all past it (revision 28, step 4's twenty-eighth part:
    :func:`_over_bore_and_past`). Up to a face round the side of what stands on a turned or leaning item's face, as deep
    as from where it is moved to (:func:`round_floored`: its forty-eighth part). Into a round-ended tab's end, across
    the tab's section (its forty-ninth part: :func:`_tab_out`). Round a hollowed body's side whose hollow isn't round,
    it has none it takes anything on (a guard)."""
    key = (item.id, copy.index)
    hollow = layout.faces.get((host[0], host[1]), {}).get("inner side") if host[0] in layout.shells else None
    if host[0] in layout.shells and side.outward and not isinstance(hollow, RoundSide):
        layout.close(key, "bottom", "cut into a hollowed body's side: not yet")
        return
    assert copy.span is not None
    frame = side.frame
    a = frame.n
    out = copy.direction if side.outward else (-copy.direction[0], -copy.direction[1], -copy.direction[2])
    angle = math.degrees(fs.atan2(sum(out[k] * frame.v[k] for k in range(3)), sum(out[k] * frame.u[k] for k in range(3))))
    base = 0.0 if side.outward else 180.0
    point = side.frame_at(turn(base), frame.level(copy.point) - frame.level(side.start) - side.length / 2).origin
    u, v = TURN_AXES[side.axis]
    at = FaceFrame.of_names(point, v, side.axis, "+" + u).plane(point)  # its point, in that plane's coordinates
    span: tuple[float, float] | None = None
    if isinstance(hollow, RoundSide) and side.outward:  # bored only along its hollow
        plane_at = FaceFrame.of_names(point, v, side.axis, "+" + u)
        ends = (hollow.start, _add(hollow.start, hollow.frame.n, hollow.length))
        span = (min(plane_at.plane(e)[1] for e in ends), max(plane_at.plane(e)[1] for e in ends))
    material = (Across(at[0], side.radius, 0.0, True, half=angle - side.middle, behind=side.behind)
                if side.half is not None  # into a round-ended tab's end (revision 28, step 4's forty-ninth part)
                else Across(at[0], side.radius, side.other, True, span) if side.outward
                else Across(at[0], side.other, side.radius, False))  # fmt: skip
    plane = FlatFace("plane", point, "+" + u, (v, side.axis), Outline.rect(side.radius, side.length, at), material)
    mouth = mouth.moved(*at)
    _pocket_floor(item, plane, copy.index, point, mouth, copy.span[1], layout)
    floor = layout.faces.get(key, {}).get("bottom")
    if not isinstance(floor, FlatFace):
        return
    if abs(math.remainder(angle - base, 360.0)) > TOL:
        layout.faces[key]["bottom"] = replace(floor, local=Motion.about(frame.origin, a, turn(angle - base)))


def _side_through(item: Item, side: RoundSide, radius: float) -> float:
    """How deep a hole through a round side goes, from its point (hole.md)."""
    if side.outward and side.other == 0.0:
        return 2 * side.radius  # across the axis and out of the far side
    if side.outward:
        if radius >= side.other - TOL:
            raise PlaceError(
                item.id,
                "a hole as wide as the bore it goes into: through one wall, or both?",
            )
        return side.radius - math.sqrt(side.other * side.other - radius * radius)
    return side.other - side.radius  # out through the wall from inside


# ----------------------------------------------------------------------
# Round sides (place.md, "On a round side")
# ----------------------------------------------------------------------
def _one(kind: str) -> str:
    """A kind with its article: "a block", "an extrusion"."""
    return ("an " if kind[:1] in "aeiou" else "a ") + kind


def _round_copies(item: Item, side: RoundSide, host: tuple[str, int, str], layout: _Layout,
                  first: int) -> list[Copy]:  # fmt: skip
    entry = _entry(item.kind)
    if not entry.goes_round_side:
        raise PlaceError(
            item.id,
            f"only holes, keyways, pockets, bosses, posts, tabs, ribs, blocks, cylinders, tubes, cones, balls, "
            f"extrusions and revolutions go on a round side, not {_one(item.kind)}",
        )
    if entry.rim_on_straight(item):
        raise PlaceError(item.id, "round a side, along its axis, its foot's rim would touch it where its foot has no "
                         "height")  # fmt: skip
    taper = entry.taper_foot(item)
    if taper is not None and side.outward and taper_meets(*taper, side.radius) is None:
        raise PlaceError(item.id, "round a side, its foot, following its taper, would run out past it before meeting "
                         "it all round, or all but along it")  # fmt: skip
    bore = entry.bore_taper(item)
    if taper is not None and bore is not None and side.outward and bore_carried(taper, bore, side.radius) is None:
        raise PlaceError(item.id, "round a side, its bore, following its slope down into its foot, would run out past "
                         "it before meeting it all round, or close, or run through the foot's wall")  # fmt: skip
    place = _place(item)
    if place is not None and place.turn is not None:
        raise PlaceError(
            item.id, "a turn turns an item in a flat face's plane, not round a side"
        )
    axis = side.axis
    if place is not None and place.concentric:
        raise PlaceError(item.id, "nothing is concentric on a round side, for now")
    pattern = place.pattern if place else None
    row = pattern is not None and _pattern_entry(pattern.kind).along_a_side and side.half is None
    if pattern is not None and not _pattern_entry(pattern.kind).round and not row:
        raise PlaceError(
            item.id,
            f"round a side, only a circle or arc of copies or a row along it, not a {pattern.kind}",
        )
    positions = dict(place.axes) if place else {}
    others = sorted(a for a in positions if a != axis)
    if others:
        raise PlaceError(
            item.id,
            f"on a round side, a position along its axis {axis} only, not {others[0]}",
        )
    start = _angle(place.angle) if place and place.angle is not None else (0.0 if side.half is None else side.middle)
    angles = [start]
    steps = [0.0]  # a row's copies along the side, from its centre (place.md, "On a round side")
    if pattern is not None and row:
        values, counts = _pattern_values(item, pattern)
        if pattern.axis != axis:
            raise PlaceError(item.id, f"round a side, a row runs along the side's axis {axis}, not {pattern.axis}")
        extra = sorted(set(values) - {"pitch"})
        if extra:
            raise PlaceError(item.id, f"round a side, a row takes only a count and a pitch, not {extra}")
        _needs(item, pattern, {**values, **counts}, "count", "pitch")
        steps = [(k - (counts["count"] - 1) / 2) * values["pitch"] for k in range(counts["count"])]
    elif pattern is not None:
        values, counts = _pattern_values(item, pattern)
        if side.half is not None and "step" not in values:
            raise PlaceError(item.id, "round a tab's round end, copies go in an arc over its half: it gives a step")
        extra = sorted(
            set(values)
            - ({"step"} if _pattern_entry(pattern.kind).steps_round else set())
        )
        if extra:
            raise PlaceError(item.id, f"round a side, a {pattern.kind} takes only a count"
                             + (" and a step" if _pattern_entry(pattern.kind).steps_round else "") + f", not {extra}")  # fmt: skip
        _needs(
            item,
            pattern,
            {**values, **counts},
            "count",
            *(("step",) if _pattern_entry(pattern.kind).steps_round else ()),
        )
        step = _pattern_entry(pattern.kind).round_step(values, counts)
        angles = [start + k * step for k in range(counts["count"])]
    zero, quarter = side.frame.u, side.frame.v
    position = positions.get(axis)
    nearest = 0.0
    if position is not None and position.mode == "side" and position.side is not None:
        nearest = min(steps) if position.side[0] == "-" else max(steps)  # from an end, to the row's nearest copy
    made = []
    for n, (angle, step) in enumerate((a, s) for a in angles for s in steps):
        c, s = turn(angle)
        radial = _add(_add((0.0, 0.0, 0.0), zero, c), quarter, s)
        direction = (
            radial
            if side.outward
            else (-radial[0] + 0.0, -radial[1] + 0.0, -radial[2] + 0.0)
        )
        motion: Motion | None = None
        if not entry.taken and direction_of(direction) is None:
            # Standing at an angle that isn't a frame axis's (item 3b's first step; place.md, "Round a side"): placed
            # as at the frame axis at or below it, then turned with the side about its axis by the rest.
            below = 90.0 * math.floor(angle / 90.0)
            motion = Motion.about(side.frame.origin, side.frame.n, turn(angle - below))
            c, s = turn(below)
            radial = _add(_add((0.0, 0.0, 0.0), zero, c), quarter, s)
            direction = (
                radial
                if side.outward
                else (-radial[0] + 0.0, -radial[1] + 0.0, -radial[2] + 0.0)
            )
        layout.round_at = angle - side.middle if side.half is not None else 0.0
        up, axes, reach_along = entry.round_frame(item, direction, axis, layout)
        if side.half is not None:  # on a round-ended tab's end, all of it on its half
            across = (_footprint(item, layout.diameters, axes).half[0] if axes is not None
                      else entry.footprint(item, layout.diameters, (axis, axis)).farthest((0.0, 0.0))
                      if item.id in layout.diameters
                      else abs(_round_mouth(item, layout, axis).centre[0]) + _round_mouth(item, layout, axis).half[0])  # fmt: skip
            spread = math.degrees(fs.asin(min(across / side.radius, 1.0)))
            if abs(math.remainder(angle - side.middle, 360.0)) + spread > 90.0 + TOL:
                raise PlaceError(item.id, f"at {angle:g} degrees, it runs off the round end it is on")
        along = _anchor(
            item, positions.get(axis), side.length / 2, (-reach_along, reach_along)
        ) - nearest + step
        if abs(along) + reach_along > side.length / 2 + TOL:
            raise PlaceError(
                item.id,
                f"{along:g} mm along the side from its middle, it runs past the side's end",
            )
        point = side.frame_at((c, s), along).origin
        index = first + n
        copy = entry.round_copy(item, side, host, index, point, direction, up, axes, layout)
        made.append(copy if motion is None else _moved_copy(copy, motion, layout))
    return made


def _ball_copies(item: Item, ball: RoundBall, host: tuple[str, int, str], layout: _Layout,
                 first: int) -> list[Copy]:  # fmt: skip
    """On a ball's or a dome's surface (item 3b's second step; place.md, "On a ball's surface"): a hole, a boss or a post,
    placed as at its pole (standing there on it as on a face facing that way), then turned about its centre, down to its
    latitude and round its pole to its angle."""
    entry = _entry(item.kind)
    if not entry.goes_on_ball:
        raise PlaceError(item.id, f"only holes, pockets, slots, bosses, posts, ribs, tabs, blocks, cylinders, tubes, "
                         f"cones, balls, extrusions and revolutions go on a ball's surface, not "
                         f"{_one(item.kind)}")  # fmt: skip
    place = _place(item)
    if place is not None and (place.turn is not None or place.concentric or place.axes):
        raise PlaceError(item.id, "on a ball's surface, a latitude and an angle round its pole only")
    pattern = place.pattern if place else None
    if pattern is not None and not _pattern_entry(pattern.kind).round:
        raise PlaceError(item.id, f"round a ball's pole, only a circle or arc of copies, not a {pattern.kind}")
    latitude = _angle(place.latitude) if place is not None and place.latitude is not None else 90.0
    if not -90.0 - TOL <= latitude <= 90.0 + TOL:
        raise PlaceError(item.id, f"a latitude is from -90 to 90 degrees, not {latitude:g}")
    start = _angle(place.angle) if place is not None and place.angle is not None else 0.0
    angles = [start]
    if pattern is not None:
        values, counts = _pattern_values(item, pattern)
        steps_round = _pattern_entry(pattern.kind).steps_round
        extra = sorted(set(values) - ({"step"} if steps_round else set()))
        if extra:
            raise PlaceError(item.id, f"round a ball's pole, a {pattern.kind} takes only a count"
                             + (" and a step" if steps_round else "") + f", not {extra}")  # fmt: skip
        _needs(item, pattern, {**values, **counts}, "count", *(("step",) if steps_round else ()))
        step = _pattern_entry(pattern.kind).round_step(values, counts)
        angles = [start + k * step for k in range(counts["count"])]
    up = ball.up
    meridian, east = TURN_AXES[up[1]]  # its length round the pole (east at its point), its width along its meridian
    axes = FLAT_AXES[up[1]] if entry.flat_outline else (east, meridian)
    named = curved_named(item, axes, up[1])  # what runs along its meridian, or round the pole (its 27th, 29th parts)
    reach = entry.footprint(named, layout.diameters, axes).farthest((0.0, 0.0))
    if reach >= ball.radius - TOL:
        raise PlaceError(item.id, "it is as wide as the ball it is on")
    if latitude - math.degrees(fs.asin(reach / ball.radius)) < ball.lowest - TOL:
        raise PlaceError(item.id, "its foot runs past where the ball's surface ends")
    if ball.inner > 0.0 and not ball.into_hollow(reach, latitude):
        raise PlaceError(item.id, "on a hollowed ball, it would meet its floor, or the wall over it, before its hollow: "
                         "not yet")  # fmt: skip
    frame = ball.frame
    pole = _add(frame.origin, frame.n, ball.radius)
    # A cut of its own outline, its floor flat (a pocket's: revision 28, step 4's twenty-third part): its outline on
    # the plane touching the ball at its point, along its axes there, its floor that plane's, moved with it.
    floored = entry.taken and not entry.goes_on_curved
    plane = FlatFace("plane", pole, up, axes, Outline.disc(ball.radius), Solid(_ball_plane_under(named, ball, layout, axes)))
    made = []
    for n, angle in enumerate(angles):
        index = first + n
        if entry.taken:
            if isinstance(end_of(item), (ThroughNext, ThroughEverything, UpToFace)):
                depth = 0.0  # found where it is (item 2b's third step; up to a face, its fourth), below
            elif _through(item) and ball.inner > 0.0:  # into its hollow all across, as through a tube's wall
                depth = ball.radius - math.sqrt(ball.inner * ball.inner - reach * reach)
            elif _through(item):
                depth = ball.material
                if ball.dome:  # through its centre on its flat face, until out of that face all across (revision 28)
                    c_l, s_l = turn(latitude)
                    depth = ball.radius + reach * c_l / s_l
            else:
                depth = _mm(item, "depth")
            copy = Copy(item.id, index, host, pole, frame.n, axes if floored else None, span=(0.0, depth))
        else:
            copy = _standing(named, ball, host, index, pole, up, axes, layout)
        if abs(latitude - 90.0) > TOL or abs(math.remainder(angle, 360.0)) > TOL:
            down = Motion.about(frame.origin, frame.v, turn(90.0 - latitude))
            copy = _moved_copy(copy, Motion.about(frame.origin, frame.n, turn(angle)).after(down), layout)
        if floored and isinstance(end_of(item), ThroughNext) and not layout.upright:  # its outline, moved with it
            frame_of = copy.frame
            first_way, second_way = unit("+" + axes[0]), unit("+" + axes[1])
            if frame_of is not None:
                first_way, second_way = frame_of.vector(first_way), frame_of.vector(second_way)
            copy = _with_depth(copy, _next_outlined(item, entry.footprint(named, layout.diameters, axes), first_way,
                                                    second_way, copy.point, copy.direction, layout))  # fmt: skip
        elif entry.taken and isinstance(end_of(item), ThroughNext) and not layout.upright:  # upright: where moved to
            copy = _with_depth(copy, _next_round(item, copy.point, copy.direction, layout.diameters[item.id] / 2,
                                                 layout))  # fmt: skip
        elif entry.taken and isinstance(end_of(item), ThroughEverything) and not layout.upright:
            copy = _with_depth(copy, _everything_at(copy.point, copy.direction, layout))
        elif entry.taken and isinstance(end_of(item), UpToFace):  # upright: found where it is moved to
            copy = _with_depth(copy, 1.0 if layout.upright else _up_to_at(item, copy.point, copy.direction, layout))
        elif entry.taken and _through(item) and not isinstance(end_of(item), ThroughNext) and ball.standing \
                and ball.inner <= 0.0:  # fmt: skip
            # Right through a dome or a ball standing on a face, and on through that face's material (revision 28,
            # step 4).
            copy = _with_depth(copy, _through_standing_dome(item, ball, host, copy, reach, layout))
        if floored and copy.span is not None:  # its floor, made at the pole as deep as it goes, moved with it
            mouth = entry.footprint(named, layout.diameters, axes).moved(*plane.frame.plane(pole))  # where it is on it
            entry.after_cut(item, plane, index, pole, mouth, copy.span[1], layout)
            floor = layout.faces.get((item.id, index), {}).get("bottom")
            if isinstance(floor, FlatFace) and floor.axes != FLAT_AXES[up[1]]:
                # Named along the part's axes for its way, as every face facing that way is: its pocket's length round
                # the pole along the second of them there.
                layout.faces[(item.id, index)]["bottom"] = replace(
                    floor, axes=(floor.axes[1], floor.axes[0]), outline=_seen_swapped(floor.outline))
            if copy.frame is not None:
                key = (item.id, index)
                for name, found in list(layout.faces.get(key, {}).items()):
                    layout.faces[key][name] = replace(found, local=copy.frame)
        made.append(copy)
    if entry.taken:  # in a tube's bore, its mouth within it (revision 28, step 4's forty-seventh part)
        _cut_into_bore_wall(item, made, reach, ball.radius - math.sqrt(max(ball.radius * ball.radius - reach * reach, 0.0)),
                            layout)  # fmt: skip
    return made


def curved_named(item: Item, axes: tuple[str, str], axis: str) -> Item:
    """An item on a ball's surface or a cone's side as the judge reads it there: what it runs along (a slot's or a
    rib's ``along``, a tab's ``thickness_along``: slot.md, rib.md, tab.md) named by ``axes``, its copy's own, the first
    round the pole (the cone) and the second along its meridian (up its slope). The host's own axis (``axis``: the
    ball's pole's, the cone's) names the second; either other axis, the first, as round a side (revision 28, step 4's
    twenty-seventh and twenty-ninth parts)."""
    fields = dict(item.fields)
    for name in ("along", "thickness_along"):
        chosen = fields.get(name)
        if isinstance(chosen, Choice):
            named = axes[1] if chosen.value == axis else axes[0]
            if named != chosen.value:
                fields[name] = replace(chosen, value=named)
    return item if fields == item.fields else replace(item, fields=fields)


def _seen_swapped(outline: Outline) -> Outline:
    """An outline seen along its two axes the other way round: each point's coordinates swapped, its sides run the
    other way so it keeps its way round (a pocket's floor on a ball named along the part's axes for its way)."""
    def swap(p: Point) -> Point:
        return (p[1], p[0])

    if outline.shape == "profile":
        sides: list[Segment | Arc] = []
        for side in reversed(outline.sides):
            if isinstance(side, Segment):
                sides.append(Segment(swap(side.b), swap(side.a)))
            else:  # the mirror of an arc from ``start`` round ``sweep``, run the same way round
                sides.append(Arc(swap(side.centre), side.radius, math.pi / 2 - side.start - side.sweep, side.sweep))
        return Outline.profile(sides)
    c = outline.corners
    return replace(outline, centre=swap(outline.centre), half=swap(outline.half), corners=(c[0], c[3], c[2], c[1]))


def _through_standing_dome(item: Item, ball: RoundBall, host: tuple[str, int, str], copy: Copy, radius: float,
                           layout: _Layout) -> float:  # fmt: skip
    """How far a hole right through a dome or a whole ball standing on a flat face goes from its point (revision 28,
    step 4), the judge's way: its radius to its centre, on that face, then on through that face's material as a
    leaning cut right through it goes from there (:func:`_leaning_through`), tilted from the face's normal as the
    hole's axis is; square to it, the material under its circle there, the same all under it. A whole ball's lower
    half is in that material, or out of its far side (sphere.md): no line of the hole is in it further than its axis,
    through the centre, a radius on, so the hole goes the more of the two. A PlaceError where it is moved with what it
    stands on, or stands on a face that isn't flat, or the material under all it crosses isn't the same (not yet)."""
    stands = layout.copies.get(host[0], ())
    dome = stands[host[1]] if host[1] < len(stands) else None
    base_key = dome.host if dome is not None else None
    base = layout.faces.get((base_key[0], base_key[1]), {}).get(base_key[2]) if base_key is not None else None
    if ball.local is not None or not isinstance(base, FlatFace) or base.local is not None:
        raise PlaceError(item.id, "right through a dome or a ball standing on a face that isn't flat, or moved with "
                         "what it stands on: not yet")  # fmt: skip
    frame, n = base.frame, copy.direction
    meets = frame.plane(ball.frame.origin)
    square = n[0] * frame.n[0] + n[1] * frame.n[1] + n[2] * frame.n[2]
    tipped = _add(n, frame.n, -square)
    size = fs.hypot(fs.hypot(tipped[0], tipped[1]), tipped[2])
    thick = base.same_under
    if size <= TOL:  # at its pole: square to the face
        mouth = Outline.disc(radius, meets)
        if thick is None and base.most_under([mouth]) - base.least_under(mouth) > TOL:
            raise PlaceError(item.id, "right through a dome or a ball standing where the material under it isn't the "
                             "same: not yet")  # fmt: skip
        on = thick if thick is not None else base.least_under(mouth)
    else:
        u, v = frame.u, frame.v
        way = ((tipped[0] * u[0] + tipped[1] * u[1] + tipped[2] * u[2]) / size,
               (tipped[0] * v[0] + tipped[1] * v[1] + tipped[2] * v[2]) / size)  # fmt: skip
        lean = _Lean(square, size, way, True)
        on = (thick + radius * lean.s) / lean.c if thick is not None else _leaning_through(item, base, meets, lean, radius)
    return ball.radius + (on if ball.dome else max(on, ball.radius))


def _cone_copies(item: Item, cone: RoundCone, host: tuple[str, int, str], layout: _Layout,
                 first: int) -> list[Copy]:  # fmt: skip
    """On a cone's side (item 3b's third step; place.md, "On a cone's side"): a hole, a boss or a post at its angle round
    the axis and its place along it, as round a side, along the cone's normal there. A hole goes in along it; a boss
    or a post is placed as at the frame axis at or below its angle, standing out along the radius there, then leaned
    with the side's slope about its way round and turned about the axis by the rest."""
    entry = _entry(item.kind)
    if not entry.goes_on_cone:
        raise PlaceError(item.id, f"only holes, pockets, slots, bosses, posts, ribs, tabs, blocks, cylinders, tubes, "
                         f"cones, balls, extrusions and revolutions go on a cone's side, not "
                         f"{_one(item.kind)}")  # fmt: skip
    if entry.rim_on_straight(item):
        raise PlaceError(item.id, "on a cone's side, up its slope, its foot's rim would touch it where its foot has no "
                         "height")  # fmt: skip
    taper = entry.taper_foot(item)
    if taper is not None and taper_meets(*taper, min(cone.start_radius, cone.end_radius)) is None:
        raise PlaceError(item.id, "on a cone's side, its foot, following its taper, would run out past it before "
                         "meeting it all round, or all but along it, where it is narrowest")  # fmt: skip
    bore = entry.bore_taper(item)
    if taper is not None and bore is not None \
            and bore_carried(taper, bore, min(cone.start_radius, cone.end_radius)) is None:  # fmt: skip
        raise PlaceError(item.id, "on a cone's side, its bore, following its slope down into its foot, would run out "
                         "past it before meeting it all round, or close, or run through the foot's wall, where it is "
                         "narrowest")  # fmt: skip
    # A cut of its own outline, its floor flat (a pocket's: revision 28, step 4's twenty-fourth part): placed as what
    # stands there is, cut in as into the plane square to the radius at the frame axis, then leaned and turned.
    floored = entry.taken and not entry.goes_on_curved
    place = _place(item)
    if place is not None and (place.turn is not None or place.concentric or place.latitude is not None):
        raise PlaceError(item.id, "on a cone's side, a position along its axis and an angle round it only")
    axis = cone.axis
    positions = dict(place.axes) if place else {}
    others = sorted(a for a in positions if a != axis)
    if others:
        raise PlaceError(item.id, f"on a cone's side, a position along its axis {axis} only, not {others[0]}")
    pattern = place.pattern if place else None
    if pattern is not None and not _pattern_entry(pattern.kind).round:
        raise PlaceError(item.id, f"round a cone, only a circle or arc of copies, not a {pattern.kind}")
    right_through = entry.taken and _through(item) and not isinstance(end_of(item), ThroughNext)
    start = _angle(place.angle) if place is not None and place.angle is not None else 0.0
    angles = [start]
    if pattern is not None:
        values, counts = _pattern_values(item, pattern)
        steps_round = _pattern_entry(pattern.kind).steps_round
        extra = sorted(set(values) - ({"step"} if steps_round else set()))
        if extra:
            raise PlaceError(item.id, f"round a cone, a {pattern.kind} takes only a count"
                             + (" and a step" if steps_round else "") + f", not {extra}")  # fmt: skip
        _needs(item, pattern, {**values, **counts}, "count", *(("step",) if steps_round else ()))
        step = _pattern_entry(pattern.kind).round_step(values, counts)
        angles = [start + k * step for k in range(counts["count"])]
    lc, ls = cone.lean
    frame = cone.frame
    if entry.taken and not floored:
        reach = far = entry.footprint(item, layout.diameters, (axis, axis)).farthest((0.0, 0.0))
        up, axes = None, None
    else:
        up = direction_of(frame.u)
        assert up is not None
        axes = FLAT_AXES[up[1]] if entry.flat_outline else (next(a for a in "xyz" if a not in (up[1], axis)), axis)
        foot = _footprint(curved_named(item, axes, axis), layout.diameters, axes)
        reach = abs(foot.centre[axes.index(axis)]) + foot.half[axes.index(axis)]  # along the cone from its point
        far = _footprint(curved_named(item, axes, axis), layout.diameters, axes).farthest((0.0, 0.0))
    reach_along = reach * lc  # up and down its slope, so far along its axis
    along = _anchor(item, positions.get(axis), cone.length / 2, (-reach_along, reach_along))
    if abs(along) + reach_along > cone.length / 2 + TOL:
        raise PlaceError(item.id, f"{along:g} mm along the cone from its middle, it runs past the side's end")
    through, into_base = 0.0, False
    if entry.taken and cone.hollow is not None and not cone.into_hollow(along, far):
        raise PlaceError(item.id, "on a hollowed cone, it would meet an end's wall before its hollow: not yet")
    if right_through and cone.hollow is not None:  # into its hollow all across (revision 28, step 4's 25th part)
        through = cone.hollow_through(along, far)
    elif right_through:  # out of the cone all across, by its far side or a free end (revision 28, step 4)
        through, (low, high) = _cone_through(cone, along, far)
        # Or on through the end it stands on, and through what it stands on (its eighteenth part).
        into_base = (cone.joined == "start" and low < TOL) or (cone.joined == "end" and high > cone.length - TOL)
    made = []
    for n, angle in enumerate(angles):
        index = first + n
        depth = 0.0
        if entry.taken:
            here = cone.frame_at(turn(angle), along)
            depth = (1.0 if layout.upright and isinstance(end_of(item), (ThroughNext, ThroughEverything, UpToFace))  # moved
                     else 0.0 if floored and isinstance(end_of(item), ThroughNext)  # found once it is moved, below
                     else _next_round(item, here.origin, here.n, layout.diameters[item.id] / 2, layout)
                     if isinstance(end_of(item), ThroughNext)
                     else _everything_at(here.origin, here.n, layout) if isinstance(end_of(item), ThroughEverything)
                     else _up_to_at(item, here.origin, here.n, layout) if isinstance(end_of(item), UpToFace)
                     else _through_standing_cone(item, cone, host, here.origin, here.n, far, layout) if into_base
                     else through if right_through
                     else _mm(item, "depth"))  # fmt: skip
        if entry.taken and not floored:
            made.append(Copy(item.id, index, host, here.origin, here.n, None, span=(0.0, depth)))
            continue
        below = 90.0 * math.floor(angle / 90.0 + 1e-9)
        c, s = turn(below)
        radial = _add(_scale(frame.u, c), frame.v, s)
        up = direction_of(radial)
        assert up is not None
        axes = FLAT_AXES[up[1]] if entry.flat_outline else (next(a for a in "xyz" if a not in (up[1], axis)), axis)
        upright = cone.frame_at((c, s), along)
        if floored:  # its floor made there, as deep as it goes, and moved with it
            copy = Copy(item.id, index, host, upright.origin, radial, axes, span=(0.0, depth))
            plane = FlatFace("plane", upright.origin, up, axes, Outline.disc(cone.radius_at(along)),
                             Solid(cone.material))  # fmt: skip
            mouth = _footprint(curved_named(item, axes, axis), layout.diameters, axes).moved(
                *plane.frame.plane(upright.origin))
            entry.after_cut(item, plane, index, upright.origin, mouth, depth, layout)
        else:
            copy = _standing(curved_named(item, axes, axis), cone, host, index, upright.origin, up, axes, layout)
        motion: Motion | None = None
        if abs(ls) > TOL:  # leaned with the slope, about its way round, from the radius to the normal
            motion = Motion.about(upright.origin, upright.u, (lc, ls))
        if abs(angle - below) > TOL:
            turned = Motion.about(frame.origin, frame.n, turn(angle - below))
            motion = turned if motion is None else turned.after(motion)
        copy = copy if motion is None else _moved_copy(copy, motion, layout)
        if floored and isinstance(end_of(item), ThroughNext) and not layout.upright:  # its outline, moved with it
            first_way, second_way = unit("+" + axes[0]), unit("+" + axes[1])
            if motion is not None:
                first_way, second_way = motion.vector(first_way), motion.vector(second_way)
            copy = _with_depth(copy, _next_outlined(item, _footprint(curved_named(item, axes, axis), layout.diameters, axes),
                                                    first_way, second_way, copy.point, copy.direction, layout))  # fmt: skip
        made.append(copy)
    if entry.taken and made:  # in a tube's bore, its mouth within it (revision 28, step 4's forty-seventh part)
        _cut_into_bore_wall(item, made, far, _curve_sag(cone, made[0].point, far, reach), layout)
    return made


def _through_standing_cone(item: Item, cone: RoundCone, host: tuple[str, int, str], point: Vec, normal: Vec,
                           radius: float, layout: _Layout) -> float:  # fmt: skip
    """How far a hole right through a cone's side goes on through the end it stands on and what it stands on, from its
    point (revision 28, step 4), the judge's way: along its axis to where that meets the face it stands on, then on
    through that face's material as a leaning cut right through it goes from there (:func:`_leaning_through`; ``(T +
    r sin) / cos`` where the same is under all the face), its tilt from the face's normal its axis's. Every line of it
    goes so: the ellipse its circle crosses that face's plane in, ``r / cos`` along its lean from where its axis does,
    within the end's circle. A PlaceError where some of it would come out of the cone's far side and some go on so,
    or the cone is moved with what it stands on, or stands on a face that isn't flat, or the material under all it
    crosses isn't the same (not yet)."""
    stands = layout.copies.get(host[0], ())
    standing = stands[host[1]] if host[1] < len(stands) else None
    base_key = standing.host if standing is not None else None
    base = layout.faces.get((base_key[0], base_key[1]), {}).get(base_key[2]) if base_key is not None else None
    if cone.local is not None or not isinstance(base, FlatFace) or base.local is not None:
        raise PlaceError(item.id, "right through a cone's side and on through the end it stands on, into a face that "
                         "isn't flat, or moved with what it stands on: not yet")  # fmt: skip
    frame = base.frame
    big_n = frame.n
    square = normal[0] * big_n[0] + normal[1] * big_n[1] + normal[2] * big_n[2]
    t = ((point[0] - base.centre[0]) * big_n[0] + (point[1] - base.centre[1]) * big_n[1]
         + (point[2] - base.centre[2]) * big_n[2]) / square if square > TOL else -1.0  # fmt: skip
    meets = _add(point, normal, -t)
    axis = cone.frame.n
    centre = cone.start if cone.joined == "start" else _add(cone.start, axis, cone.length)
    end_radius = cone.start_radius if cone.joined == "start" else cone.end_radius
    off = _add(meets, centre, -1.0)
    if t <= 0.0 or fs.hypot(fs.hypot(off[0], off[1]), off[2]) + radius / square > end_radius - TOL:
        raise PlaceError(item.id, "right through a cone's side, some of it would come out of its far side and some go "
                         "on through the end it stands on: not yet")  # fmt: skip
    tipped = _add(normal, big_n, -square)
    size = fs.hypot(fs.hypot(tipped[0], tipped[1]), tipped[2])
    thick = base.same_under
    at = frame.plane(meets)
    if size <= TOL:  # along its axis: square to the face
        mouth = Outline.disc(radius, at)
        if thick is None and base.most_under([mouth]) - base.least_under(mouth) > TOL:
            raise PlaceError(item.id, "right through a cone's side and on where the material under it isn't the same: "
                             "not yet")  # fmt: skip
        return t + (thick if thick is not None else base.least_under(mouth))
    u, v = frame.u, frame.v
    way = ((tipped[0] * u[0] + tipped[1] * u[1] + tipped[2] * u[2]) / size,
           (tipped[0] * v[0] + tipped[1] * v[1] + tipped[2] * v[2]) / size)  # fmt: skip
    lean = _Lean(square, size, way, True)
    return t + ((thick + radius * lean.s) / lean.c if thick is not None else _leaning_through(item, base, at, lean, radius))


def _cone_through(cone: RoundCone, along: float, radius: float) -> tuple[float, tuple[float, float]]:
    """How deep a hole of ``radius`` right through a cone's side at ``along`` from its middle goes (revision 28, step 4;
    hole.md, "On a cone's side"), and how far along its axis from its start the hole reaches, least and most.

    In the plane through its point and the axis, the cone is the region ``-x - k z <= r0``, ``x - k z <= r0``, ``0 <= z
    <= L`` (``x`` out along the radius, ``z`` along the axis from its start); the hole's lines there start on its side
    (the plane touching it there runs along its slope) and leave by whichever boundary they meet first, a straight
    function of where across the hole they start. Off that plane they leave sooner (the cone is convex and the same
    either side of it), so the most of those least, at either edge of the hole or where two boundaries change over,
    is how far in it is out all across."""
    k = cone.slope
    lc, ls = cone.lean
    x0, z0 = cone.radius_at(along), cone.length / 2 + along
    way = (-lc, ls)  # in, in that plane
    bounds = [((-1.0, -k), cone.start_radius), ((1.0, -k), cone.start_radius), ((0.0, -1.0), 0.0),
              ((0.0, 1.0), cone.length)]  # fmt: skip

    def leaves(across: float) -> list[float]:
        x, z = x0 + ls * across, z0 + lc * across  # up its slope
        found = []
        for (a, b), c in bounds:
            heading = a * way[0] + b * way[1]
            if heading > 1e-12:
                found.append((c - a * x - b * z) / heading)
        return found

    lo, hi = leaves(-radius), leaves(radius)
    candidates = [-radius, radius]
    for i in range(len(lo)):
        for j in range(i + 1, len(lo)):
            # Each straight across the hole: where the two meet, if within it.
            gap_lo, gap_hi = lo[i] - lo[j], hi[i] - hi[j]
            if gap_lo * gap_hi < 0.0:
                candidates.append(-radius + 2 * radius * gap_lo / (gap_lo - gap_hi))
    depth = max(min(leaves(w)) for w in candidates)
    near, far = z0 - radius * lc, z0 + radius * lc
    return depth, (min(near, near + depth * ls), max(far, far + depth * ls))


def _with_depth(copy: Copy, depth: float) -> Copy:
    """A cut's copy (and its upright one, where it was placed upright and moved) as deep as ``depth``, from where it
    starts (out of a bore, its axis)."""
    begins = copy.span[0] if copy.span is not None else 0.0
    local = copy.local if copy.local is None else replace(copy.local, span=(begins, depth))
    return replace(copy, span=(begins, depth), local=local)


def _round_hole(item: Item, side: RoundSide, host: tuple[str, int, str], index: int, point: Vec,
                direction: Vec, layout: _Layout) -> Copy:  # fmt: skip
    radius = layout.diameters[item.id] / 2
    end = end_of(item)
    begins = (
        0.0 if side.outward else -side.radius
    )  # inside a bore, it starts at the side's axis
    if isinstance(end, UpToFace):  # item 2b's fourth step: from its own point, to that face's plane, from either side
        # Into a tab's round end too (revision 28, step 4). Round the side of what stands on a turned or leaning item's
        # face: found where it is moved to (revision 26, item 7).
        depth = 1.0 if layout.upright else _up_to_at(item, point, direction, layout)
        return Copy(item.id, index, host, point, direction, None, span=(begins, depth))
    if isinstance(end, (ThroughNext, ThroughEverything)):  # item 2b's third step: on the oracle's shape, or its boxes
        if layout.upright:  # round the side of what stands on a turned item's face: found where it is moved to
            depth = (end.reaches or 1.0) if isinstance(end, ThroughNext) else 1.0
        elif isinstance(end, ThroughNext):
            depth = _next_round(item, point, direction, radius, layout)
        else:
            depth = _everything_at(point, direction, layout)
    elif side.half is not None and _through(item):  # right through a tab's round end (revision 28, step 4)
        depth = _tab_through(item, side, direction, radius, (host, point, layout))
    else:
        depth = _side_through(item, side, radius) if _through(item) else _mm(item, "depth")
    return Copy(item.id, index, host, point, direction, None, span=(begins, depth))


def _tab_through(item: Item, side: RoundSide, direction: Vec, radius: float,
                 where: tuple[tuple[str, int, str], Vec, _Layout], across: float | None = None) -> float:  # fmt: skip
    """How far a hole right through a round-ended tab's end goes from its point (revision 28, step 4), the judge's
    way: in the tab's section across its thickness (the half-disc of its end, and the strip as wide behind it down to
    its foot), the lines through its edges, past the end's axis, until each is out of the far flat side, ``x = -+R``;
    the farther. Where either would reach the foot first, on down the tab, through its foot and what it stands on
    (:func:`_tab_down`; ``where``: the tab's copy and face it is on, its point, the layout; ``across``: a keyway's or a
    pocket's half size along the tab's thickness)."""
    frame = side.frame
    middle = side.middle
    (cm, sm), (ca, sa) = turn(middle), turn(middle + 90.0)
    along = _add(_scale(frame.u, cm), frame.v, sm)  # the way the half faces
    across_ = _add(_scale(frame.u, ca), frame.v, sa)
    c = direction[0] * along[0] + direction[1] * along[1] + direction[2] * along[2]
    s = direction[0] * across_[0] + direction[1] * across_[1] + direction[2] * across_[2]
    if abs(s) <= TOL:  # at its tip: straight down the tab
        return _tab_down(item, side, c, s, radius, across, where, direction)
    starts = [(side.radius * s + edge * c, side.radius * c - edge * s) for edge in (-radius, radius)]  # in: (-s, -c)
    depth = max((x0 + math.copysign(side.radius, s)) / s for x0, _ in starts)
    # Each line, out of the far side by then, still above the foot's plane: else it goes on down the tab, through its
    # foot and into what the tab stands on.
    if any(y0 - depth * c <= -side.behind + TOL for _, y0 in starts):
        return _tab_down(item, side, c, s, radius, across, where, direction)
    return depth


def _tab_down(item: Item, side: RoundSide, c: float, s: float, half: float, across: float | None,
              where: tuple[tuple[str, int, str], Vec, _Layout], direction: Vec) -> float:  # fmt: skip
    """How far a cut right through a round-ended tab's end goes on down the tab, through its foot and what it stands
    on (revision 28, step 4's nineteenth part), the judge's way: every line of it reaching the foot's plane within the
    tab (``behind |s| / c`` off its middle where its axis does, ``half / c`` either way along its lean; ``c`` and ``s``
    its way in's cosine and sine off the half's middle), along its axis to there, then on through the face's material
    as a leaning cut right through it goes from where its axis meets it (:func:`_leaning_through`; ``(T + half sin) /
    cos`` where the same is under all the face). A PlaceError where some of it would come out of the tab's side and
    some go on through its foot, or the tab is moved with what it stands on, or stands on a face that isn't flat, or
    the material under all it crosses isn't the same (not yet)."""
    host, point, layout = where
    stands = layout.copies.get(host[0], ())
    tab = stands[host[1]] if host[1] < len(stands) else None
    base_key = tab.host if tab is not None else None
    base = layout.faces.get((base_key[0], base_key[1]), {}).get(base_key[2]) if base_key is not None else None
    if side.local is not None or not isinstance(base, FlatFace) or base.local is not None:
        raise PlaceError(item.id, "right through a tab's round end and on through its foot, into a face that isn't "
                         "flat, or moved with what it stands on: not yet")  # fmt: skip
    if c <= TOL or (side.behind * abs(s) + half) / c > side.radius - TOL:
        raise PlaceError(item.id, "right through a tab's round end, some of it would come out of the tab's side and "
                         "some go on through its foot: not yet")  # fmt: skip
    frame = base.frame
    big_n = frame.n
    square = direction[0] * big_n[0] + direction[1] * big_n[1] + direction[2] * big_n[2]
    t = ((point[0] - base.centre[0]) * big_n[0] + (point[1] - base.centre[1]) * big_n[1]
         + (point[2] - base.centre[2]) * big_n[2]) / square  # fmt: skip
    at = frame.plane(_add(point, direction, -t))
    tipped = _add(direction, big_n, -square)
    size = fs.hypot(fs.hypot(tipped[0], tipped[1]), tipped[2])
    thick = base.same_under
    if size <= TOL:  # straight down the tab: square to the face
        mouth = Outline.disc(half if across is None else fs.hypot(half, across), at)
        if thick is None and base.most_under([mouth]) - base.least_under(mouth) > TOL:
            raise PlaceError(item.id, "right through a tab's round end and on where the material under it isn't the "
                             "same: not yet")  # fmt: skip
        return t + (thick if thick is not None else base.least_under(mouth))
    u, v = frame.u, frame.v
    way = ((tipped[0] * u[0] + tipped[1] * u[1] + tipped[2] * u[2]) / size,
           (tipped[0] * v[0] + tipped[1] * v[1] + tipped[2] * v[2]) / size)  # fmt: skip
    lean = _Lean(square, size, way, True)
    on = (thick + half * lean.s) / lean.c if thick is not None else _leaning_through(item, base, at, lean, half, across)
    return t + on


def round_floored(item: Item, side: RoundSide, host: tuple[str, int, str], index: int, point: Vec, direction: Vec,
                  layout: _Layout, mouth: Outline) -> Copy:  # fmt: skip
    """A flat-floored cut round a side, a keyway or a pocket (slot.md, pocket.md, "Round a side"): its outline
    ``mouth`` in the plane touching the side along the line through its point, its first axis round the side and its
    second along its axis, in square to that plane to its depth from it, or right through (out of a solid rod's far
    side; into a tube's bore, until it is in it all across). Through the next face, through everything or up to a face
    (revision 28, step 4): found where it is, as a hole's round a side is (round the side of what stands on a turned or
    leaning item's face, placed upright, where it is moved to: :func:`_on_hosts`)."""
    end = end_of(item)
    # Out of a bore (an inside keyway: revision 28, step 4), it is cut from the bore's axis, through its air, out past
    # where its outline leaves the bore's surface, as a hole from inside is.
    begins = 0.0 if side.outward else -side.radius
    if isinstance(end, UpToFace) and layout.upright and layout.motion is not None:
        # Up to a face round the side of what stands on a turned or leaning item's face: as deep as from where it is
        # moved to, its floor made with it (revision 28, step 4's forty-eighth part; :func:`_on_hosts` finds it again).
        depth = _up_to_at(item, layout.motion.point(point), layout.motion.vector(direction), layout)
    elif isinstance(end, (ThroughNext, ThroughEverything, UpToFace)) and layout.upright:
        depth = (end.reaches or 1.0) if isinstance(end, ThroughNext) else 1.0
    elif isinstance(end, UpToFace):
        depth = _up_to_at(item, point, direction, layout)
    elif isinstance(end, ThroughNext):
        depth = _next_floored(item, mouth, side.placed_frame.n, point, direction, layout)
    elif isinstance(end, ThroughEverything):
        depth = _everything_at(point, direction, layout)
    elif _through(item) and side.half is not None:  # right through a tab's round end, out of its far side
        depth = _tab_through(item, side, direction, abs(mouth.centre[0]) + mouth.half[0], (host, point, layout),
                             abs(mouth.centre[1]) + mouth.half[1])  # fmt: skip
    else:
        reach = abs(mouth.centre[0]) + mouth.half[0]  # round the side from its point: its own outline's off it too
        depth = _side_through(item, side, reach) if _through(item) else _mm(item, "depth")
    return Copy(item.id, index, host, point, direction, None, span=(begins, depth))


# ----------------------------------------------------------------------
# Bodies and standing features
# ----------------------------------------------------------------------
def _standing(item: Item, face: Face, host: tuple[str, int, str], index: int, point: Vec, up: str,
              axes: tuple[str, str], layout: _Layout) -> Copy:  # fmt: skip
    entry = _entry(item.kind)
    if entry.is_body:
        axis = _choice(item, "axis")
        if entry.axial and axis not in (None, up[1]):
            raise PlaceError(
                item.id,
                f"it stands on a face facing {up}, so it runs along {up[1]}, not {axis}",
            )
    behind, longer = _second_of(item)
    if item.get("second") is None and item.get("start") is None:
        return _body(item, layout, index, host, point, up, axes, face)
    # A second direction (schema 1.14): made as standing that far behind the face, so much longer. Its foot off the
    # face (schema 1.16): so much less behind it.
    place = _place(item)
    if not isinstance(face, FlatFace) or item.get("tilt") is not None or (place is not None and place.turn is not None) \
            or item.id in layout.shells:  # fmt: skip
        raise PlaceError(item.id, "a second direction goes on behind a flat face it stands square to, unturned, unhollowed")
    if behind < -TOL:
        raise PlaceError(item.id, f"its foot is out of its face, and it stops {-behind:g} mm short of it")
    u = unit(up)
    copy = _body(_lengthened(item, longer), layout, index, host, _add(point, u, -behind), up, axes, face)
    key = (item.id, index)
    far = up if up in KINDS[item.kind].faces else "+end"
    top = layout.faces.get(key, {}).get(far)
    if isinstance(top, FlatFace) and isinstance(top.material, Over):  # the host's under it adds past its own only
        layout.faces[key][far] = replace(top, material=replace(top.material, behind=max(behind, 0.0)))
    for name in KINDS[item.kind].faces:
        if name != far and not name.startswith("inner "):
            layout.close(key, name, "it goes on behind the face it stands on: only its far face takes anything, for now")
    return replace(copy, point=point, behind=behind, longer=longer)


def _second_of(item: Item) -> tuple[float, float]:
    """A body's second direction (schema 1.14), and where it starts (schema 1.16), as the judge reads them: how far
    behind its face or its point its far end behind is (less than 0, its foot out of its face, short of it), and how
    much longer than its length it is made there; (0, 0) for neither."""
    second = item.get("second")
    start = item.get("start")
    off = _length(start.offset) if isinstance(start, Start) else 0.0
    if isinstance(second, Value):
        return _length(second) - off, _length(second)
    if isinstance(second, Symmetric):
        return _length_value(item) / 2 - off, 0.0
    return -off, 0.0


def _length_value(item: Item) -> float:
    """A body's length along the way it grows: its height, standing on a face, or its length along its axis."""
    value = item.get("height") if item.get("height") is not None else item.get("length")
    if not isinstance(value, Value):
        raise PlaceError(item.id, "a body with a second direction has a height or a length")
    return _length(value)


def lengthened(item: Item, longer: float) -> Item:
    """A body made ``longer`` than its length behind its foot (schema 1.14), the judge's way: its height or its length
    so much more, a cone's base diameter wider as its side goes on at its slope."""
    if longer <= 0.0:
        return item
    from forge_units import Q

    name = "height" if item.get("height") is not None else "length"
    value = item.get(name)
    assert isinstance(value, Value)
    length = _length(value)
    fields = dict(item.fields)
    fields[name] = Value(Q(length + longer, "mm"), value.provenance)
    base, top = item.get("base_diameter"), item.get("top_diameter")
    if isinstance(base, Value) and isinstance(top, Value):
        wider = _length(base) + (_length(base) - _length(top)) * longer / length
        if wider <= TOL:
            raise PlaceError(item.id, "its side meets its axis behind its foot, short of its second direction")
        fields["base_diameter"] = Value(Q(wider, "mm"), base.provenance)
    return replace(item, fields=fields)


_lengthened = lengthened


def _ball_plane_under(item: Item, ball: RoundBall, layout: _Layout, axes: tuple[str, str]) -> float:
    """The least material along its axis under the plane touching a ball's or a dome's surface at an item's point,
    over all its outline, under a boss's or a post's far face there its own height more (each kind's ``under_far``:
    revision 28, step 1); a pocket's floor there, less its depth: revision 28, step 4's twenty-third part)."""
    r = ball.radius
    if ball.inner > 0.0:  # hollowed: to its hollow, on its axis first (revision 28, step 4)
        return r - ball.inner
    off = _entry(item.kind).footprint(item, layout.diameters, axes).farthest((0.0, 0.0))
    beyond = math.sqrt(max(r * r - off * off, 0.0))  # past the centre, to its far side
    if not (ball.dome or ball.standing):
        return r + beyond
    place = _place(item)
    latitude = _angle(place.latitude) if place is not None and place.latitude is not None else 90.0
    if latitude >= 90.0 - TOL:
        return r
    c, s = turn(latitude)
    return r + min(-off * c / s, beyond)


def _through_curved_far(item: Item, copy: Copy, layout: _Layout) -> float:
    """How far a cut right through the far face of a boss or a post standing on a ball's surface or a cone's side goes
    from its point where it is moved to (revision 28, step 4's twenty-first part), the judge's way: on the item's axis
    (its copy's point and way, where it is moved to), through its own height to where it stands and on through the
    ball or the cone as a hole there goes, as wide as the cut reaches round its point: across a free ball, ``2R``; out
    of a dome's flat face, ``R + r cot(latitude)``; on through what a dome or a ball stands on
    (:func:`_through_standing_dome`); out of a cone (:func:`_cone_through`), or on through the end it stands on
    (:func:`_through_standing_cone`). A PlaceError on another face, a face of what stands on that, or off the item's
    axis (not yet)."""
    assert copy.host is not None
    stood_id, index, _ = copy.host
    stands = layout.copies.get(stood_id, ())
    stood = stands[index] if index < len(stands) else None
    curved = layout.faces.get(stood.host[:2], {}).get(stood.host[2]) if stood is not None and stood.host else None
    if stood is None or stood.host is None or not isinstance(curved, (RoundBall, RoundCone)) or curved.local is not None:
        raise PlaceError(item.id, "right through what stands on what stands on a ball's surface or a cone's side, or on "
                         "a moved one: not yet")  # fmt: skip
    n = stood.direction
    off = _add(copy.point, stood.point, -1.0)
    along = off[0] * n[0] + off[1] * n[1] + off[2] * n[2]
    aside = _add(off, n, -along)
    square = copy.direction[0] * n[0] + copy.direction[1] * n[1] + copy.direction[2] * n[2]
    if square < 1.0 - TOL or fs.hypot(fs.hypot(aside[0], aside[1]), aside[2]) > TOL:
        raise PlaceError(item.id, "right through what stands on a ball's surface or a cone's side, off its axis or "
                         "through a face but its far face: not yet")  # fmt: skip
    radius = layout.diameters[item.id] / 2 if item.id in layout.diameters else _footprint(
        item, layout.diameters, ("", "")).farthest((0.0, 0.0))  # fmt: skip
    if isinstance(curved, RoundCone):
        frame = curved.frame
        mid = frame.level(stood.point) - frame.level(curved.start) - curved.length / 2
        if curved.hollow is not None:  # hollowed: into its hollow all across (revision 28, step 4's 25th part)
            if not curved.into_hollow(mid, radius):
                raise PlaceError(item.id, "right through what stands on a hollowed cone's side, meeting an end's wall "
                                 "of its hollow first: not yet")  # fmt: skip
            return along + curved.hollow_through(mid, radius)
        deep, (low, high) = _cone_through(curved, mid, radius)
        if (curved.joined == "start" and low < TOL) or (curved.joined == "end" and high > curved.length - TOL):
            deep = _through_standing_cone(item, curved, stood.host, stood.point, n, radius, layout)
        return along + deep
    frame = curved.frame
    rel = _add(stood.point, curved.centre, -1.0)
    sine = (rel[0] * frame.n[0] + rel[1] * frame.n[1] + rel[2] * frame.n[2]) / curved.radius
    if curved.inner > 0.0:  # hollowed: into its hollow all across, as through its wall there (step 4's 22nd part)
        if not curved.into_hollow(radius, math.degrees(fs.asin(max(-1.0, min(1.0, sine))))):
            raise PlaceError(item.id, "right through what stands on a hollowed ball's surface, meeting its hollow's "
                             "floor or the wall over it first: not yet")  # fmt: skip
        return along + curved.radius - math.sqrt(curved.inner * curved.inner - radius * radius)
    if curved.standing:
        on = Copy(item.id, copy.index, stood.host, stood.point, n, None, span=(0.0, 0.0))
        return along + _through_standing_dome(item, curved, stood.host, on, radius, layout)
    if curved.dome:
        return along + curved.radius + radius * math.sqrt(max(1.0 - sine * sine, 0.0)) / max(sine, TOL)
    return along + 2 * curved.radius


def _bore_stood_in(host: tuple[str, int, str], layout: _Layout) -> tuple[str, RoundSide] | None:
    """The bore, or a hollow's inside, the body an item is on (``host``) stands in, and whose it is; none where the body
    stands round no inward side."""
    body = next((c for c in layout.copies.get(host[0], ()) if c.index == host[1]), None)
    if body is None or body.host is None:
        return None
    side = layout.faces.get((body.host[0], body.host[1]), {}).get(body.host[2])
    if not isinstance(side, RoundSide) or side.outward:
        return None
    return body.host[0], side


def _into_bore_wall(item: Item, host: tuple[str, int, str], ends: Iterable[tuple[Vec, float]], layout: _Layout) -> None:
    """What stands on, or is cut into, a body standing in a tube's bore keeps within the bore (V2-stage4b-0c.md 3.5,
    revision 28, step 4's forty-seventh part): every one of ``ends`` (points of it where the part has them, each with
    how far it reaches round them) that far and more off the bore's wall, the bore being convex."""
    found = _bore_stood_in(host, layout)
    if found is None:
        return
    tube, side = found
    axis = side.placed_frame
    for point, spread in ends:
        off = (point[0] - axis.origin[0], point[1] - axis.origin[1], point[2] - axis.origin[2])
        along = off[0] * axis.n[0] + off[1] * axis.n[1] + off[2] * axis.n[2]
        square = (off[0] - along * axis.n[0], off[1] - along * axis.n[1], off[2] - along * axis.n[2])
        if math.sqrt(square[0] * square[0] + square[1] * square[1] + square[2] * square[2]) + spread \
                >= side.radius - TOL:  # fmt: skip
            raise PlaceError(item.id, f"it runs into the wall of {tube}'s {side.name}, which {host[0]} stands in")


def _cut_into_bore_wall(item: Item, made: Sequence[Copy], reach: float, sag: float, layout: _Layout) -> None:
    """A cut into a ball's or a cone's surface standing in a tube's bore: its mouth, from ``sag`` in (where its farthest
    reach meets the ball, or a foot there would be carried into the cone) out to its point, ``reach`` round it, kept
    within the bore (:func:`_into_bore_wall`); where the part has it (``layout.motion``, placed upright)."""
    for copy in made:
        assert copy.host is not None
        point, way = copy.point, copy.direction
        if layout.motion is not None:
            point, way = layout.motion.point(point), layout.motion.vector(way)
        _into_bore_wall(item, copy.host, ((_add(point, way, -sag), reach), (point, reach)), layout)


def _stands_into_bore_wall(item: Item, made: Sequence[Copy], layout: _Layout) -> None:
    """What stands on a body standing in a tube's bore keeps within it (:func:`_into_bore_wall`): the corners of its box
    as it stands upright, where the part has them."""
    for copy in made:
        upright = copy.local if copy.local is not None and copy.frame is not None else copy
        if copy.host is None or upright.lo is None or upright.hi is None:
            continue
        corners = [(c[0], c[1], c[2]) for c in itertools.product(*zip(upright.lo, upright.hi, strict=True))]
        if copy.frame is not None and copy.local is not None:
            corners = [copy.frame.point(c) for c in corners]
        _into_bore_wall(item, copy.host, ((c, 0.0) for c in corners), layout)


def _on_a_ball(item_id: str, layout: _Layout) -> bool:
    """Whether an item stands on a ball's or a dome's surface or a cone's side, or on what stands there (revision 28,
    steps 1 and 2)."""
    seen: set[str] = set()
    while item_id not in seen:
        seen.add(item_id)
        copies = layout.copies.get(item_id, ())
        host = copies[0].host if copies else None
        if host is None:
            return False
        if isinstance(layout.faces.get(host[:2], {}).get(host[2]), (RoundBall, RoundCone)):
            return True
        item_id = host[0]
    return False


def _curve_sag(face: RoundBall | RoundCone, point: Vec, across: float, along: float) -> float:
    """How far a standing foot reaching ``across`` from its point is carried back into a ball or a cone: on a ball, to
    the ball's own curve under it; on a cone, twice as far as the side falls away under it, round it at its narrowest
    under the foot (``along`` up and down its slope from its point), where its curve round it, square to its slope,
    has that radius over the cosine of its half angle (place.md, "On a cone's side")."""
    if isinstance(face, RoundBall):
        r = face.radius
        return r - math.sqrt(max(r * r - across * across, 0.0))
    r = cone_curve(face, point, along)
    return 2 * (r - math.sqrt(max(r * r - across * across, 0.0)))


def cone_curve(face: RoundCone, point: Vec, along: float) -> float:
    """The radius of a cone's side's curve round it, square to its slope, at its narrowest under a foot reaching
    ``along`` up and down its slope from ``point``: the cone's radius there over the cosine of its half angle."""
    lc, _ = face.lean
    frame = face.frame
    at = sum((point[k] - frame.origin[k]) * frame.n[k] for k in range(3)) - face.length / 2
    return min(face.radius_at(at - along * lc), face.radius_at(at + along * lc)) / lc


def _host_material(face: Face | None) -> tuple[tuple[Outline, ...], Material] | None:
    """Where a standing item's far face has its host's material under it too, and that material."""
    if face is None:
        return None
    if isinstance(face, (RoundSide, RoundBall, RoundCone)):
        return (), Solid(face.material)
    return (face.outline,), face.material


def _side_under(side: RoundSide, host: tuple[str, int, str] | None, point: Vec, up: str,
                layout: _Layout) -> tuple[tuple[Outline, ...], Material]:  # fmt: skip
    """What is under the far face of an item standing round a side besides its own, the judge's way: the side's, each
    line square to the plane touching it through the item's point read across its section (:class:`Across`), where it is
    over the side at all; in that face's coordinates, along the two axes facing ``up`` names. So a hole right through
    a boss on a pipe goes on until all of its mouth is out in the bore, past where its axis is (frame.md, "The material
    under a face"; V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part)."""
    axes = FLAT_AXES[up[1]]
    second = axes[0] == side.axis
    at = (point[_INDEX[axes[0]]], point[_INDEX[axes[1]]])
    line = at[1 if second else 0]
    if side.half is not None:  # so far round from its middle, turned the way the angle round it grows
        n, v, a = unit(up), unit("+" + axes[1 if second else 0]), unit("+" + side.axis)
        grows = sum((a[(k + 1) % 3] * n[(k + 2) % 3] - a[(k + 2) % 3] * n[(k + 1) % 3]) * v[k] for k in range(3))
        material = Across(line, side.radius, 0.0, True, half=math.copysign(layout.round_at, grows * layout.round_at),
                          behind=side.behind)  # fmt: skip
    elif side.outward:
        hollow = (layout.faces.get((host[0], host[1]), {}).get("inner side")
                  if host is not None and host[0] in layout.shells else None)  # fmt: skip
        k = _INDEX[side.axis]
        span = (hollow.start[k], hollow.start[k] + hollow.length) if isinstance(hollow, RoundSide) else None
        material = Across(line, side.radius, side.other, True, span)
    else:
        material = Across(line, side.other, side.radius, False)
    halves = (side.length, side.radius) if second else (side.radius, side.length)
    return (Outline.rect(*halves, at),), replace(material, second=second)


def _far(own: Solid | Taper | Turned, host: tuple[tuple[Outline, ...], Material] | None,
         within: tuple[Outline, ...] = ()) -> Material:  # fmt: skip
    """The material under a standing item's far face (frame.md)."""
    if host is None:
        return own
    over, material = host
    if not over:  # a round side: under the whole far face
        assert isinstance(material, Solid)
        if isinstance(own, Turned):  # a revolution's: the rod's too where the line runs right down through it
            return _plus(own, material.depth)
        if not isinstance(own, Solid):  # a cone wider at its top: the side's within its base (revision 28, step 4's 41st)
            return Over(own, within, material) if within else own
        return Solid(own.depth + material.depth)
    return Over(own, (*within, *over), material)


def _outlined(item: Item, layout: _Layout, key: tuple[str, int], point: Vec, up: str, axes: tuple[str, str],
              under: tuple[tuple[Outline, ...], Material] | None, faces: dict[str, Face]) -> tuple[Vec, Vec]:  # fmt: skip
    """An extrusion's or a revolution's bounds and flat ends (extrusion.md, revolution.md).

    An extrusion: its outline along ``axes`` from ``point``, pushed ``length``
    along ``up``; its two ends that outline, the length under each (and under
    the far one, its host's where it is over its host's face). A revolution:
    its half outline turned about ``up`` through ``point``, heights along it;
    an end where the outline runs straight across the axis at its greatest
    (least) height alone, a disc or a ring, the material under it the
    outline's own (:class:`Turned`), and under its far end, standing on a
    face, the host's too where it is over the host's face and the line runs
    right through it (:class:`Over`).
    Their sides take nothing yet.
    """
    at = _in_plane(point, axes)
    section = section_of(item)
    ends = _entry(item.kind).ends(
        item, layout, key, point, up, axes, under, faces, section, at
    )
    layout.close(
        key, "side", "its side is its outline swept: nothing is placed on it, for now"
    )
    lo = (
        min(ends[0][0], ends[1][0]),
        min(ends[0][1], ends[1][1]),
        min(ends[0][2], ends[1][2]),
    )
    hi = (
        max(ends[0][0], ends[1][0]),
        max(ends[0][1], ends[1][1]),
        max(ends[0][2], ends[1][2]),
    )
    return lo, hi


def _box(
    point: Vec, up: str, sizes: Mapping[str, float], height: float
) -> tuple[Vec, Vec]:
    lo, hi = list(point), list(point)
    for axis, size in sizes.items():
        k = _INDEX[axis]
        lo[k], hi[k] = point[k] - size / 2, point[k] + size / 2
    k = _INDEX[up[1]]
    end = point[k] + (height if up[0] == "+" else -height)
    lo[k], hi[k] = min(point[k], end), max(point[k], end)
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def _box_faces(lo: Vec, hi: Vec, across: Mapping[str, float]) -> dict[str, FlatFace]:
    faces = {}
    for direction in DIRECTIONS:
        k = _INDEX[direction[1]]
        a1, a2 = FLAT_AXES[direction[1]]
        centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
        centre[k] = hi[k] if direction[0] == "+" else lo[k]
        c = (centre[0], centre[1], centre[2])
        half = (
            (hi[_INDEX[a1]] - lo[_INDEX[a1]]) / 2,
            (hi[_INDEX[a2]] - lo[_INDEX[a2]]) / 2,
        )
        faces[direction] = FlatFace(direction, c, direction, (a1, a2), Outline.rect(*half, _in_plane(c, (a1, a2))),
                                    Solid(across[direction[1]]))  # fmt: skip
    return faces


def _named_as_host(top: FlatFace, host: FlatFace) -> FlatFace:
    """The far face of a body standing on a face named the other way round from faces facing its way (a pocket's floor
    round a side along x, named round it first: pocket.md, "Round a side") named as that face is, as what stands on a
    face shares its axes: its outline, its own material's centre and the outlines it is over seen swapped; its host's
    outline, and the material under it, as the host has them."""

    def swap(p: Point) -> Point:
        return (p[1], p[0])

    material = top.material
    if isinstance(material, Over):
        own = material.own if isinstance(material.own, Solid) else replace(material.own, centre=swap(material.own.centre))
        over = tuple(o if o is host.outline else _seen_swapped(o) for o in material.over)
        material = replace(material, own=own, over=over)
    elif isinstance(material, (Taper, Turned)):
        material = replace(material, centre=swap(material.centre))
    return replace(top, axes=host.axes, outline=_seen_swapped(top.outline), material=material)


def _body(item: Item, layout: _Layout, index: int, host: tuple[str, int, str] | None, point: Vec,
          up: str, axes: tuple[str, str], face: Face | None) -> Copy:  # fmt: skip
    """A body or standing feature: its bounds, its faces and the material under them."""
    kind = item.kind
    entry = _entry(kind)
    key = (item.id, index)
    on_side = isinstance(face, RoundSide)
    on_ball = isinstance(face, (RoundBall, RoundCone))
    under = _side_under(face, host, point, up, layout) if isinstance(face, RoundSide) else _host_material(face)
    faces: dict[str, Face] = {}
    u = unit(up)
    lo, hi = entry.body(item, layout, key, host, point, up, axes, under, faces)
    flat = FLAT_AXES[up[1]]
    top = faces.get(entry.far(up))
    if isinstance(face, FlatFace) and face.axes == (flat[1], flat[0]) and isinstance(top, FlatFace) and top.axes == flat:
        faces[entry.far(up)] = _named_as_host(top, face)
    standing = lo, hi  # from its point out: what a shell hollows (its foot, carried below, is solid)
    foot = 0.0
    if on_side and isinstance(face, RoundSide) and face.outward:
        foot = _foot(face, item, axes)
        k = _INDEX[up[1]]
        low, high = list(lo), list(hi)
        if up[0] == "+":
            low[k] -= foot
        else:
            high[k] += foot
        lo, hi = (low[0], low[1], low[2]), (high[0], high[1], high[2])
    if on_ball and isinstance(face, (RoundBall, RoundCone)):  # its foot follows the curve back past its point
        across = _footprint(item, {}, axes).farthest((0.0, 0.0))
        foot = _curve_sag(face, point, across, _footprint(item, {}, axes).half[1])
        k = _INDEX[up[1]]
        low, high = list(lo), list(hi)
        if up[0] == "+":
            low[k] -= foot
        else:
            high[k] += foot
        lo, hi = (low[0], low[1], low[2]), (high[0], high[1], high[2])
    layout.faces[key] = {**layout.faces.get(key, {}), **faces}
    if host is not None:
        joined = "-end" if entry.joined_by_end else opposite(up)
        if joined in layout.faces[key]:
            layout.close(key, joined, f"it is joined to {host[0]} by this face")
    if on_side:
        # Its far face and its flat sides from its point out (its box's), clear of the side where its foot follows
        # the curve below them, a boss's round side so, and a tube's bore (revision 28, step 4's forty-fifth part);
        # a ball's or a dome's surface and a cone's side as standing on a face (its forty-fourth and forty-fifth parts:
        # nothing right through on through what it stands on), in a tube's bore too, what is on it within the bore
        # (its forty-seventh part: _into_bore_wall). It has no other face.
        far = entry.far(up)
        for name, found in list(layout.faces[key].items()):
            if (isinstance(found, RoundBall) and found.standing) or (isinstance(found, RoundCone) and found.joined):
                continue  # as standing on a face, moved with it
            if name != far and not (isinstance(found, FlatFace) and up[1] in found.axes) \
                    and not (isinstance(found, RoundSide) and found.axis == up[1]):  # fmt: skip
                layout.close(
                    key,
                    name,
                    "it stands round a side: only its far face and its flat sides take anything, for now",
                )
    if on_ball:
        # On a ball's or a dome's surface, placed as at its pole: its far face takes things, the least material along
        # its axis under all of it (V2-stage4b-0c.md 3.5, revision 28, step 1); its sides from its point out, a tube's
        # bore, and a ball's or a dome's surface and a cone's side as standing on a face (its forty-fourth and
        # forty-fifth parts), so on a cone's side too. It has no other face.
        where = "a cone's side" if isinstance(face, RoundCone) else "a ball's surface"
        far = entry.far(up)
        for name in list(layout.faces[key]):
            found = layout.faces[key][name]
            if name == far and isinstance(found, FlatFace):
                # On a cone's side, its own height alone (step 2): what of the cone is under it, a later step's.
                extra = _ball_plane_under(item, face, layout, axes) if isinstance(face, RoundBall) else 0.0
                layout.faces[key][name] = replace(found, material=entry.under_far(item, found, extra))
                continue
            if (isinstance(found, FlatFace) and up[1] in found.axes) \
                    or (isinstance(found, RoundSide) and found.axis == up[1]):  # fmt: skip
                continue  # its sides from its point out, clear of what it stands on where its foot follows the curve
            if (isinstance(found, RoundBall) and found.standing) or (isinstance(found, RoundCone) and found.joined):
                continue  # as standing on a face, moved with it
            layout.close(key, name, f"it stands on {where}: its faces take nothing, for now")
    if item.id in layout.shells:
        if on_side or on_ball:
            # Round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-sixth part):
            # hollowed as it stands on a flat face, its foot carried below its floor; that end isn't there to open.
            shell = layout.shells[item.id]
            opened = shell.get("open")
            joined = "-end" if entry.joined_by_end else opposite(up)
            if isinstance(opened, Faces) and joined in opened.faces:
                raise PlaceError(shell.id, f"{item.id} stands round a side, on a ball or on a cone, its foot carried "
                                 f"into it: it has no {joined} to leave open")  # fmt: skip
            if not entry.hollow_over_foot:
                raise PlaceError(shell.id, f"{item.id} stands round a side, on a ball or on a cone: its hollow would "
                                 "reach below the plane touching what it stands on")  # fmt: skip
        _hollow(item, layout, key, point, up, *standing, axes, isinstance(face, FlatFace) and face.turn != 0.0)
        if on_side or on_ball:
            # Its inside and an open end's rim take things, as on a flat face (revision 28, step 4's forty-sixth
            # part); its floor, over its solid foot, nothing right through it.
            floor = "inner " + ("-end" if entry.joined_by_end else opposite(up))
            if floor in layout.faces[key]:
                layout.floors.add((item.id, index, floor))
    for name in KINDS[kind].faces:
        if (
            name.startswith("inner ")
            and name not in layout.faces[key]
            and name not in layout.closed.get(key, {})
        ):
            layout.close(key, name, f"only a hollowed {kind} has inner faces")
    return Copy(item.id, index, host, point, u, axes, lo, hi, foot=foot)


def _foot(side: RoundSide, item: Item, axes: tuple[str, str]) -> float:
    """How far a feature standing on a rod's outside reaches back past its point, at its edges."""
    around = next(a for a in axes if a != side.axis)  # an extrusion's outline's axes as on a flat face (flat_outline)
    found = _footprint(item, {}, axes)
    k = axes.index(around)
    across = abs(found.centre[k]) + found.half[k]  # how far it reaches round the side from its point
    if across >= side.radius:
        raise PlaceError(item.id, "it is as wide as the round side it stands on")
    return side.radius - math.sqrt(side.radius * side.radius - across * across)


def _round_tab(item: Item, faces: dict[str, Face], key: tuple[str, int], point: Vec, up: str,
               sizes: Mapping[str, float], length: float, layout: _Layout) -> None:  # fmt: skip
    """A round-ended tab's faces (tab.md): its far end is curved, its narrow sides stop where
    the rounding starts, and its broad faces have the half-circle's outline."""
    thin = _choice(item, "thickness_along")
    thin = None if thin is None else in_axes(thin, FLAT_AXES[up[1]])
    assert thin is not None and thin in sizes  # checked where its sizes were read
    wide = next(a for a in sizes if a != thin)
    radius = sizes[wide] / 2
    if length < radius - TOL:
        raise PlaceError(
            item.id, "a round-ended tab sticks out at least half its width"
        )
    straight = length - radius
    # Its round end takes a hole, a boss or a post, as a round side over its half (item 3b's fourth step).
    k = _INDEX[thin]
    centre = _add(point, unit(up), straight)
    start = (*centre[:k], centre[k] - sizes[thin] / 2, *centre[k + 1 :])
    faces[up] = RoundSide(up, thin, (start[0], start[1], start[2]), sizes[thin], radius, True, 0.0, half=up,
                          behind=straight)  # fmt: skip
    for side in ("+" + wide, "-" + wide):
        if straight <= TOL:
            faces.pop(side, None)
            layout.close(key, side, "it is all round end: it has no flat narrow side")
            continue
        lo, hi = _box(point, up, sizes, straight)
        narrow = _box_faces(lo, hi, {**sizes, up[1]: straight})[side]
        faces[side] = narrow
    for side in ("+" + thin, "-" + thin):
        broad = faces[side]
        assert isinstance(broad, FlatFace)
        k = broad.axes.index(up[1])  # the face's axis the tab sticks out along
        sign = 1 if up[0] == "+" else -1
        h = broad.outline.half
        corners = tuple(
            radius if (q1, q2)[k] == sign else 0.0
            for q1, q2 in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        )
        rounded = Outline.rect(
            h[0],
            h[1],
            broad.outline.centre,
            (corners[0], corners[1], corners[2], corners[3]),
        )
        faces[side] = FlatFace(
            side, broad.centre, broad.normal, broad.axes, rounded, broad.material
        )


# ----------------------------------------------------------------------
# Hollows (shell.md)
# ----------------------------------------------------------------------
def _hollow(
    item: Item,
    layout: _Layout,
    key: tuple[str, int],
    base: Vec,
    up: str,
    lo: Vec,
    hi: Vec,
    axes: tuple[str, str] | None = None,
    turned_face: bool = False,
) -> None:
    """Hollow one copy of a body: its walls as the material under its faces, its open faces
    closed, its inside faces, and the hollow. A leaning block's (V2-stage4b-0c.md 3.3, step 5.5) as it stands upright,
    its floor raised by as much as the face it leans on rises under the hollow's far side along its lean (its half
    size along it less its wall there, times its tilt's tan): the floor its thickness where it is thinnest. On a
    turned face (``turned_face``), it is turned with that face, as turned in its own."""
    shell = layout.shells[item.id]
    thickness = _mm(shell, "thickness")
    floor = _mm(shell, "floor") if shell.get("floor") is not None else None
    opened = shell.get("open")
    open_faces = frozenset(opened.faces) if isinstance(opened, Faces) else frozenset()
    kind = item.kind
    entry = _entry(kind)
    allowed = entry.openable(item)
    if not open_faces <= allowed:
        raise PlaceError(shell.id, f"a shell of a {kind} can leave open {sorted(allowed) or 'nothing'}, "
                         f"not {sorted(open_faces - allowed)}")  # fmt: skip
    opening = {name: layout.faces[key].pop(name) for name in sorted(open_faces) if name in layout.faces.get(key, {})}
    lean = _lean(item, axes) if axes is not None else None
    band = 0.0  # along a leaning box's foot, which its sides take nothing in
    if lean is not None and axes is not None:
        if not entry.turnable(item) and not entry.axial:
            raise PlaceError(shell.id, f"Forge hollows a leaning block or cylinder, not yet a leaning {kind}")
        # As it stands upright and unturned, its lean along its own axis (V2-stage4b-0c.md 3.5, revision 27, item 9).
        lean = _unturned_lean(item, lean)
        k = _INDEX[axes[0] if lean.first else axes[1]]
        towards = ("+" if lean.way[0] + lean.way[1] > 0 else "-") + "xyz"[k]
        walls = {} if entry.axial else _walls(DIRECTIONS, shell, open_faces, floor, thickness)
        band = (hi[k] - lo[k]) / 2 * lean.s / lean.c
        # Its wall along its lean: a box's face that way, a cylinder's side (V2-stage4b-0c.md 3.5, revision 26).
        along = thickness if entry.axial else walls.get(towards, 0.0)
        rise = max((hi[k] - lo[k]) / 2 - along, 0.0) * lean.s / lean.c
        j = _INDEX[up[1]]
        low, high = list(lo), list(hi)
        if up[0] == "+":
            low[j] += rise
        else:
            high[j] -= rise
        lo, hi = (low[0], low[1], low[2]), (high[0], high[1], high[2])

    entry.hollow(
        item, layout, key, base, up, lo, hi, shell, thickness, floor, open_faces
    )
    hollow, rounded = layout.hollows[key], _rounded_first(item, up, layout)
    for name, face in opening.items():
        # The rim it leaves of an open face (shell.md, "The rim"): a ring round a cylinder's mouth, a frame round a
        # block's; how far down from it the hollow runs, and whether a wall is under it there.
        clear = _clear_of_foot(face, up, band) if band > 0.0 and isinstance(face, FlatFace) and up[1] in face.axes else face
        if clear is None:
            layout.close(key, name, "it leans so far that its foot reaches all the way up that side")
            continue
        face = clear
        rim = entry.rim(item, face, thickness, thickness if floor is None else floor, hollow, rounded) if isinstance(face, FlatFace) else None
        if rim is None:
            layout.close(key, name, f"{shell.id} leaves it open")
            continue
        k = _INDEX[rim.normal[1]]
        far = ("-" if name[0] == "+" else "+") + name[1:]
        layout.faces[key][name] = replace(rim, run=hollow.hi[k] - hollow.lo[k], floored=far not in open_faces)


def _rounded_first(item: Item, up: str, layout: _Layout) -> dict[frozenset[str], tuple[float, bool]]:
    """The edges of a body that roundings and bevels of its own name, by their two faces: how much, and whether bevelled.
    One between two walls is made before the body is hollowed, and the hollow follows it (:func:`_order`)."""
    found: dict[frozenset[str], tuple[float, bool]] = {}
    for rounding in layout.spec.items:
        edges = rounding.get("edges")
        if not _entry(rounding.kind).rounds_edges or not isinstance(edges, EdgeSet) or edges.of != item.id or edges.which == "joint":
            continue
        bevel = rounding.get("radius") is None
        for pair in body_edges(item.kind, edges.which, up):
            found.setdefault(frozenset(pair), (_mm(rounding, "size" if bevel else "radius"), bevel))
    return found


def _ring_rim(face: FlatFace, inner: float, outer: float, section: Outline, height: float) -> FlatFace:
    """An open end's rim where the wall under it slopes or curves: a ring, and under it the wall's own half ``section``,
    as under a turned outline's end, the end at ``height``; and past that what was under the end."""
    own = Turned(face.outline.centre, section, height, height > 0.0)
    material = replace(face.material, own=own) if isinstance(face.material, Over) else own
    return replace(face, outline=Outline.ring(outer, inner, face.outline.centre), material=material)


def _walls(
    names: Sequence[str],
    shell: Item,
    open_faces: frozenset[str],
    floor: float | None,
    thickness: float,
) -> dict[str, float]:
    """A block's or a cylinder's walls, by the faces ``names`` it may have closed: each the shell's thickness, or its floor's (the wall opposite an open face)."""

    def other_end(name: str) -> str:
        return {"+end": "-end", "-end": "+end"}.get(name) or opposite(name)

    floored = [
        name
        for name in names
        if name not in open_faces and other_end(name) in open_faces
    ]
    if floor is not None and not floored:
        raise PlaceError(
            shell.id, "a floor is the wall opposite an open face, and there is none"
        )
    walls = {
        name: (floor if floor is not None and name in floored else thickness)
        for name in names
        if name not in open_faces
    }
    return walls


# ----------------------------------------------------------------------
# The order the part is made in (frame.md)
# ----------------------------------------------------------------------
def _order(sequence: Sequence[Item], layout: _Layout) -> tuple[Step, ...]:
    """Each item in the order made, as ``sequence`` has them: a hollowed body whole (itself, its own edges' roundings,
    its hollow, its rim's roundings), those roundings nowhere else; one said to come after something isn't of them."""
    from .moved import upright  # moved reads this module

    steps: list[Step] = []
    rounds = [i for i in layout.spec.items if _entry(i.kind).rounds_edges and not i.after]
    of_its_own: set[str] = set()  # made with a hollowed body
    for item in sequence:
        if item.id in of_its_own:
            continue
        steps.append(Step(item.id))
        shell = layout.shells.get(item.id)
        if shell is None:
            continue
        opened = shell.get("open")
        open_faces = set(opened.faces) if isinstance(opened, Faces) else set()
        before: list[Step] = []
        after: list[Step] = []
        for rounding in rounds:
            edges = rounding.get("edges")
            if (
                not isinstance(edges, EdgeSet)
                or edges.of != item.id
                or edges.which == "joint"
            ):
                continue
            own: dict[int, tuple[tuple[str, str], ...]] = {}
            rim: dict[int, tuple[tuple[str, str], ...]] = {}
            for copy in layout.copies[item.id]:
                # Its edges named as it stands upright and unturned, then moved (edges.md, "A turned item's edges"):
                # on a ball or a cone, round a side or on what is moved (a fuzz's hollowed block on a ball near its
                # pole, its vertical edges rounded: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-second part).
                up = direction_of(upright(copy)[0].direction)
                assert up is not None
                named = body_edges(item.kind, edges.which, up)
                if not named:
                    raise PlaceError(
                        rounding.id, f"{item.id} has no {edges.which} edges"
                    )
                mine = tuple(e for e in named if not open_faces & set(e))
                theirs = tuple(e for e in named if open_faces & set(e))
                if mine:
                    own[copy.index] = mine
                if theirs:
                    rim[copy.index] = theirs
            if own:
                before.append(Step(rounding.id, own))
            if rim:
                after.append(Step(rounding.id, rim))
        steps += [*before, Step(shell.id), *after]
        of_its_own |= {step.item for step in (*before, *after)}
    return tuple(steps)


# ----------------------------------------------------------------------
# Comparing with the solver's layout
# ----------------------------------------------------------------------
class SolverCopy(Protocol):
    """What :func:`compare_layouts` reads of one of the solver's copies."""

    @property
    def item(self) -> str: ...
    @property
    def index(self) -> int: ...
    @property
    def origin(self) -> tuple[float, float, float]: ...
    @property
    def normal(self) -> tuple[float, float, float]: ...
    @property
    def host(self) -> tuple[str, int, str] | None: ...
    @property
    def face_axes(self) -> tuple[str, str] | None: ...
    @property
    def lo(self) -> tuple[float, float, float] | None: ...
    @property
    def hi(self) -> tuple[float, float, float] | None: ...


class SolverLayout(Protocol):
    """What :func:`compare_layouts` reads of the solver's layout (it never imports the solver)."""

    @property
    def instances(self) -> Mapping[str, Sequence[SolverCopy]]: ...
    @property
    def order(self) -> Sequence[str]: ...
    @property
    def diameters(self) -> Mapping[str, float]: ...
    @property
    def cavities(
        self,
    ) -> Mapping[
        tuple[str, int], tuple[tuple[float, float, float], tuple[float, float, float]]
    ]: ...
    @property
    def faces(self) -> Mapping[tuple[str, int], Mapping[str, object]]: ...


@dataclass(frozen=True)
class Difference:
    """Where the definitions' placement and the solver's disagree."""

    at: str
    what: str
    placed: str
    solver: str

    def __str__(self) -> str:
        return f"{self.at}: {self.what}: the definitions say {self.placed}, the solver {self.solver}"


#: How far apart two answers may be and still agree (mm, and for unit vectors).
SAME = 1e-6


def _numbers(values: Iterable[object]) -> list[float] | None:
    found = []
    for x in values:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        found.append(float(x))
    return found


def _near(a: Iterable[object], b: Iterable[object]) -> bool:
    """Two lists of numbers, the same within :data:`SAME`."""
    pa, pb = _numbers(a), _numbers(b)
    return (
        pa is not None
        and pb is not None
        and len(pa) == len(pb)
        and all(abs(x - y) <= SAME for x, y in zip(pa, pb, strict=True))
    )


def _show(v: object) -> str:
    if isinstance(v, tuple) and all(isinstance(x, float) for x in v):
        return "(" + ", ".join(f"{x:.9g}" for x in v) + ")"
    return repr(v)


def _from_point(copy: Copy) -> tuple[Vec, Vec] | None:
    """A copy's box from where it stands, as the solver keeps it: without a foot that follows a rod's curve; on a turned
    item's face, its upright copy's so, moved (the box round that box moved)."""
    if copy.local is not None and copy.frame is not None:
        upright = _from_point(copy.local)
        return None if upright is None else copy.frame.box(*upright)
    if copy.lo is None or copy.hi is None:
        return None
    lo, hi = list(copy.lo), list(copy.hi)
    for k in range(3):
        if copy.direction[k] > 0:
            lo[k] += copy.foot
        elif copy.direction[k] < 0:
            hi[k] -= copy.foot
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def compare_layouts(placed: Placed, layout: SolverLayout) -> tuple[Difference, ...]:
    """Every difference between the definitions' placement and the solver's.

    Compared: the items placed, every copy's count, order, host, point,
    direction, axes and box; hole diameters; the make order; hollows; and
    every face that can take something, with its centre, direction, axes,
    shape and size, or its round side's axis, start, length and radius.
    """
    found: list[Difference] = []

    def differ(at: str, what: str, mine: object, theirs: object) -> None:
        found.append(Difference(at, what, _show(mine), _show(theirs)))

    if set(placed.copies) != set(layout.instances):
        differ(
            "layout", "items placed", sorted(placed.copies), sorted(layout.instances)
        )
    for item_id, copies in placed.copies.items():
        theirs = list(layout.instances.get(item_id, ()))
        if len(theirs) != len(copies):
            differ(item_id, "copies", len(copies), len(theirs))
            continue
        for mine, other in zip(copies, theirs, strict=True):
            at = f"{item_id}/{mine.index + 1}"
            if mine.index != other.index:
                differ(at, "number", mine.index, other.index)
            if mine.host != other.host:
                differ(at, "host", mine.host, other.host)
            if not _near(mine.point, other.origin):
                differ(at, "point", mine.point, other.origin)
            if not _near(mine.direction, other.normal):
                differ(at, "direction", mine.direction, other.normal)
            if other.face_axes is not None and mine.axes != other.face_axes:
                differ(at, "axes", mine.axes, other.face_axes)
            box = _from_point(mine)
            if (
                other.lo is not None
                and other.hi is not None
                and not (box and _near(box[0], other.lo) and _near(box[1], other.hi))
            ):
                differ(at, "box", box, (other.lo, other.hi))
            _compare_faces(placed, layout, (item_id, mine.index), at, differ)
    for item_id, diameter in placed.diameters.items():
        if (
            abs(diameter - layout.diameters.get(item_id, math.nan)) > SAME
            or item_id not in layout.diameters
        ):
            differ(item_id, "diameter", diameter, layout.diameters.get(item_id))
    order = [step.item for step in placed.order]
    if order != list(layout.order):
        differ("layout", "the order made", order, list(layout.order))
    for key, hollow in placed.hollows.items():
        cavity = layout.cavities.get(key)
        if not _entry(placed.kinds[key[0]]).cavity_boxed:
            continue  # the solver keeps no box for a ball's hollow
        if cavity is None or not (
            _near(hollow.lo, cavity[0]) and _near(hollow.hi, cavity[1])
        ):
            differ(f"{key[0]}/{key[1] + 1}", "hollow", (hollow.lo, hollow.hi), cavity)
    for key in layout.cavities:
        if key not in placed.hollows:
            differ(f"{key[0]}/{key[1] + 1}", "hollow", None, layout.cavities[key])
    return tuple(found)


_SHAPES = {"rect": "rect", "disc": "disc", "ring": "annulus", "profile": "profile"}


def _profile_gap(face: FlatFace, other: object) -> float:
    """How far apart a face's outline of sides and the solver's are: the most their signed distances differ, at a grid over its box and at its sides' ends.

    On a turned or leaning item's face, placed upright and moved (an
    extrusion's end, standing on its side), the solver's centre is where it
    is moved to, and this face's outline where it is upright: the solver's
    centre is read from this face's moved centre, along its moved axes, and
    put that far from its upright one.
    """
    profile, centre = getattr(other, "profile", None), getattr(other, "centre", None)
    if profile is None or centre is None:
        return math.inf
    (c1, c2), (h1, h2) = face.outline.centre, face.outline.half
    if face.local is None:
        o1, o2 = face.frame.plane(centre)
    else:
        moved = face.placed_frame
        (m1, m2), (s1, s2) = moved.plane(moved.origin), moved.plane(centre)
        u1, u2 = face.frame.plane(face.centre)
        o1, o2 = u1 + s1 - m1, u2 + s2 - m2
    points = [p for q in face.outline.pieces() for p in q.ends()]
    points += [
        (c1 + h1 * (i / 4 - 1) * 1.1, c2 + h2 * (j / 4 - 1) * 1.1)
        for i in range(9)
        for j in range(9)
    ]
    return max(abs(face.outline.signed_distance(p) - float(profile.signed_distance((p[0] - o1, p[1] - o2))))
               for p in points)  # fmt: skip


def _compare_faces(placed: Placed, layout: SolverLayout, key: tuple[str, int], at: str,
                   differ: _Differ) -> None:  # fmt: skip
    mine = placed.faces.get(key, {})
    theirs = layout.faces.get(key, {})
    if set(mine) != set(theirs):
        differ(at, "faces that take something", sorted(mine), sorted(theirs))
    for name in sorted(set(mine) & set(theirs)):
        face, other = mine[name], theirs[name]
        here = f"{at}/{name}"
        checks: tuple[tuple[str, object, object], ...]
        if isinstance(face, FlatFace):
            if not hasattr(other, "half"):
                differ(here, "kind of face", "flat", type(other).__name__)
                continue
            framed, theirs_frame = face.placed_frame, getattr(other, "frame", None)
            checks = (
                ("centre", framed.origin, getattr(other, "centre", None)),
                ("frame", (*framed.u, *framed.v, *framed.n),
                 None if theirs_frame is None else (*theirs_frame.u, *theirs_frame.v, *theirs_frame.n)),
                ("normal", face.normal, getattr(other, "normal", None)),
                ("axes", face.axes, getattr(other, "axes", None)),
                ("shape", _SHAPES[face.outline.shape], getattr(other, "shape", None)),
                ("half", face.outline.half, getattr(other, "half", None)),
                (
                    "inner radius",
                    face.outline.inner,
                    getattr(other, "inner_radius", None),
                ),
                ("corners", face.outline.corners, getattr(other, "corners", None)),
                ("turn", face.turn, getattr(other, "turn", 0.0)),
            )
            if face.outline.shape == "profile" and _profile_gap(face, other) > SAME:
                differ(
                    here,
                    "outline",
                    f"{_profile_gap(face, other):.3g} mm from the solver's",
                    "",
                )
        elif isinstance(face, RoundBall):
            if not hasattr(other, "dome"):
                differ(here, "kind of face", "ball", type(other).__name__)
                continue
            framed, theirs_frame = face.placed_frame, getattr(other, "frame", None)
            checks = (
                ("centre", face.centre, getattr(other, "centre", None)),
                ("up", face.up, getattr(other, "up", None)),
                ("radius", face.radius, getattr(other, "radius", None)),
                ("dome", face.dome, getattr(other, "dome", None)),
                ("standing", face.standing, getattr(other, "standing", None)),
                ("frame", (*framed.origin, *framed.u, *framed.v, *framed.n),
                 None if theirs_frame is None else (*theirs_frame.origin, *theirs_frame.u, *theirs_frame.v,
                                                    *theirs_frame.n)),
            )
        elif isinstance(face, RoundCone):
            if not hasattr(other, "start_radius"):
                differ(here, "kind of face", "cone", type(other).__name__)
                continue
            framed, theirs_frame = face.placed_frame, getattr(other, "frame", None)
            checks = (
                ("axis", face.axis, getattr(other, "axis", None)),
                ("start", face.start, getattr(other, "start", None)),
                ("length", face.length, getattr(other, "length", None)),
                ("start radius", face.start_radius, getattr(other, "start_radius", None)),
                ("end radius", face.end_radius, getattr(other, "end_radius", None)),
                ("joined", face.joined, getattr(other, "joined", None)),
                ("frame", (*framed.origin, *framed.u, *framed.v, *framed.n),
                 None if theirs_frame is None else (*theirs_frame.origin, *theirs_frame.u, *theirs_frame.v,
                                                    *theirs_frame.n)),
            )
        else:
            if not hasattr(other, "radius") or hasattr(other, "dome"):
                differ(here, "kind of face", "round", type(other).__name__)
                continue
            framed, theirs_frame = face.placed_frame, getattr(other, "frame", None)
            checks = (
                ("axis", face.axis, getattr(other, "axis", None)),
                ("start", face.start, getattr(other, "start", None)),
                ("length", face.length, getattr(other, "length", None)),
                ("radius", face.radius, getattr(other, "radius", None)),
                ("outward", face.outward, getattr(other, "outward", None)),
                ("half", face.half, getattr(other, "half", None)),
                ("frame", (*framed.origin, *framed.u, *framed.v, *framed.n),
                 None if theirs_frame is None else (*theirs_frame.origin, *theirs_frame.u, *theirs_frame.v,
                                                    *theirs_frame.n)),
            )
        for what, a, b in checks:
            if (
                isinstance(a, tuple)
                and isinstance(b, tuple)
                and _numbers(a) is not None
            ):
                same = _near(a, b)
            elif isinstance(a, float) and isinstance(b, (int, float)):
                same = abs(a - b) <= SAME
            else:
                same = a == b
            if not same:
                differ(here, what, a, b)


class _Differ(Protocol):
    def __call__(self, at: str, what: str, mine: object, theirs: object) -> None: ...

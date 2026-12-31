"""Outlines of lines and arcs, as the placement solver reasons with them (extrusion.md, revolution.md; docs/V2-stage4.md, 6.6).

An extrusion's or a revolution's ``profile`` is a closed outline: a start,
then each piece a straight line to a point or an arc about a centre to a
point (anticlockwise unless ``clockwise``; an arc back to where it starts is
a whole circle). Here it is a :class:`Shape` of :class:`Line` and
:class:`Arc` pieces, and everything asked of it is answered exactly, from
closed forms, never by sampling:

- **inside**, by the crossing rule: a ray along the first axis, each line
  crossed where it is, each arc split where it turns back along the second
  axis, so every piece is crossed at most once and an end is counted on one
  side only; the **signed distance**, the nearest piece's distance,
  negative inside;
- **its box** (the pieces' ends and the arcs' points furthest along each
  axis) and **its area** (Green's theorem: each line's and each arc's share);
- **where two pieces meet**, exactly (line and line, line and circle, circle
  and circle);
- **within**: whether a convex footprint (a rectangle or a disc, the parts
  every outline Forge places is made of) lies in it, and whether it lies
  in a face (:func:`boundary_within`): its boundary split where it meets
  the face's, and each stretch's ends and middle on the face; a simple
  outline whose boundary lies in a simple region lies in it;
- **the material under a revolution's end** (:func:`turned_depth`): from
  the end down the line at a distance from the axis to where it first
  leaves the outline.

This is the solver's own code: the judge and the generator have theirs
(rule R2).

>>> L = Shape.of((0.0, 0.0), [((30.0, 0.0), None, False), ((30.0, 5.0), None, False),
...     ((5.0, 5.0), None, False), ((5.0, 20.0), None, False), ((0.0, 20.0), None, False),
...     ((0.0, 0.0), None, False)])
>>> L.contains((2.0, 10.0)), L.contains((10.0, 10.0)), L.box(), L.area()
(True, False, ((0.0, 0.0), (30.0, 20.0)), 225.0)
>>> L.holds_rect((15.0, 2.5), (2.0, 2.0)), L.holds_rect((15.0, 2.5), (2.0, 3.0))
(True, False)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs

if TYPE_CHECKING:
    from .draft import Profile

__all__ = [
    "TOL",
    "Arc",
    "Line",
    "Piece",
    "Shape",
    "apart",
    "boundary_within",
    "corner_numbers",
    "corners",
    "inset",
    "inset_limit",
    "meet",
    "pieces_apart",
    "rounded",
    "rounded_at",
    "rounded_limit",
    "runs_on",
    "setbacks",
    "sizes",
    "turned_depth",
    "turned_extremes",
    "turned_rim_setbacks",
    "turned_rims",
    "turned_widest",
]

Point = tuple[float, float]
#: A piece as a profile writes it: where it goes, an arc's centre (None for a line), and whether it turns clockwise.
Segment = tuple[Point, Point | None, bool]

#: A point this close to an outline is on it (mm).
TOL = 1e-9
_TURN = 2 * math.pi


@dataclass(frozen=True)
class Line:
    """A straight piece, from ``a`` to ``b``."""

    a: Point
    b: Point

    def at(self, t: float) -> Point:
        return (
            self.a[0] + t * (self.b[0] - self.a[0]),
            self.a[1] + t * (self.b[1] - self.a[1]),
        )

    def ends(self) -> tuple[Point, Point]:
        return self.a, self.b

    def distance(self, p: Point) -> float:
        (ax, ay), (bx, by) = self.a, self.b
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        t = (
            0.0
            if length2 == 0.0
            else min(max(((p[0] - ax) * dx + (p[1] - ay) * dy) / length2, 0.0), 1.0)
        )
        q = self.at(t)
        return fs.hypot(p[0] - q[0], p[1] - q[1])

    def param(self, p: Point) -> float:
        """How far along the line a point of it is (0 at ``a``, 1 at ``b``)."""
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        length2 = dx * dx + dy * dy
        return (
            0.0
            if length2 == 0.0
            else ((p[0] - self.a[0]) * dx + (p[1] - self.a[1]) * dy) / length2
        )

    def extremes(self) -> list[Point]:
        return [self.a, self.b]

    def area_share(self) -> float:
        """Its share of the outline's signed area: ½ ∮ (x dy - y dx)."""
        return 0.5 * (self.a[0] * self.b[1] - self.b[0] * self.a[1])


@dataclass(frozen=True)
class Arc:
    """A circular piece: from angle ``start`` (radians) turning ``sweep`` (anticlockwise positive; ±2π a whole circle)."""

    centre: Point
    radius: float
    start: float
    sweep: float

    def at(self, t: float) -> Point:
        angle = self.start + t * self.sweep
        return (
            self.centre[0] + self.radius * fs.cos(angle),
            self.centre[1] + self.radius * fs.sin(angle),
        )

    def ends(self) -> tuple[Point, Point]:
        return self.at(0.0), self.at(1.0)

    @property
    def whole(self) -> bool:
        return abs(self.sweep) >= _TURN - 1e-12

    def fraction(self, angle: float) -> float | None:
        """Where on the arc the circle's point at ``angle`` is (0 to 1), or None when it isn't on it."""
        turned = ((angle - self.start) * (1.0 if self.sweep > 0 else -1.0)) % _TURN
        span = abs(self.sweep)
        slack = TOL / self.radius
        if self.whole:
            return turned / span
        if turned <= span + slack:
            return min(turned / span, 1.0)
        if _TURN - turned <= slack:
            return 0.0
        return None

    def distance(self, p: Point) -> float:
        dx, dy = p[0] - self.centre[0], p[1] - self.centre[1]
        far = fs.hypot(dx, dy)
        if far > 0.0 and self.fraction(fs.atan2(dy, dx)) is not None:
            return abs(far - self.radius)
        if far == 0.0:
            return self.radius
        return min(fs.hypot(p[0] - q[0], p[1] - q[1]) for q in self.ends())

    def param(self, p: Point) -> float:
        found = self.fraction(fs.atan2(p[1] - self.centre[1], p[0] - self.centre[0]))
        return 0.0 if found is None else found

    def turning(self, angles: Iterable[float]) -> list[float]:
        """The fractions along the arc, strictly between its ends, of the circle's points at these angles (each turn round)."""
        found = set()
        for angle in angles:
            for k in range(-2, 3):
                t = (angle + k * _TURN - self.start) / self.sweep
                if 1e-12 < t < 1 - 1e-12:
                    found.add(t)
        return sorted(found)

    def extremes(self) -> list[Point]:
        """Its ends, and its points furthest along either axis either way."""
        return [
            *self.ends(),
            *(self.at(t) for t in self.turning(k * math.pi / 2 for k in range(4))),
        ]

    def area_share(self) -> float:
        """Its share of the outline's signed area: ½ ∮ (x dy - y dx), in closed form."""
        cx, cy = self.centre
        r, a0, a1 = self.radius, self.start, self.start + self.sweep
        return 0.5 * (
            r * r * self.sweep
            + cx * r * (fs.sin(a1) - fs.sin(a0))
            - cy * r * (fs.cos(a1) - fs.cos(a0))
        )


Piece = Line | Arc


def _pieces(
    start: Point, segments: Sequence[tuple[Point, Point | None, bool]]
) -> tuple[Piece, ...]:
    found: list[Piece] = []
    here = start
    for to, centre, clockwise in segments:
        if centre is None:
            found.append(Line(here, to))
        else:
            a0 = fs.atan2(here[1] - centre[1], here[0] - centre[0])
            a1 = fs.atan2(to[1] - centre[1], to[0] - centre[0])
            sweep = ((a0 - a1) if clockwise else (a1 - a0)) % _TURN
            if sweep <= 1e-12:
                sweep = _TURN  # an arc back to where it starts is a whole circle
            radius = fs.hypot(here[0] - centre[0], here[1] - centre[1])
            found.append(Arc(centre, radius, a0, -sweep if clockwise else sweep))
        here = to
    return tuple(found)


@dataclass(frozen=True)
class Shape:
    """A closed outline of lines and arcs, in a face's (or a half-plane's) two coordinates."""

    pieces: tuple[Piece, ...]

    @classmethod
    def of(
        cls, start: Point, segments: Sequence[Segment], at: Point = (0.0, 0.0)
    ) -> Shape:
        """An outline from its start and its segments, each ``(to, centre or None, clockwise)``, moved by ``at``."""

        def move(p: Point) -> Point:
            return (p[0] + at[0], p[1] + at[1])

        return cls(_pieces(move(start), [(move(to), None if centre is None else move(centre), bool(clockwise))
                                         for to, centre, clockwise in segments]))  # fmt: skip

    @classmethod
    def disc(cls, centre: Point, radius: float) -> Shape:
        """A disc: one arc, all the way round."""
        return cls((Arc(centre, radius, 0.0, _TURN),))

    @classmethod
    def rect(
        cls,
        centre: Point,
        half: Point,
        corners: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    ) -> Shape:
        """A rectangle along the axes, each corner rounded by its radius (by quadrant: (+, +), (-, +), (-, -), (+, -)), anticlockwise."""
        c1, c2 = centre
        h1, h2 = half
        r1, r2, r3, r4 = corners
        x0, x1, y0, y1 = c1 - h1, c1 + h1, c2 - h2, c2 + h2
        straight = (Line((x1 - r1, y1), (x0 + r2, y1)), Line((x0, y1 - r2), (x0, y0 + r3)),
                    Line((x0 + r3, y0), (x1 - r4, y0)), Line((x1, y0 + r4), (x1, y1 - r1)))  # fmt: skip
        found: list[Piece] = []
        for k, (s1, s2) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            r = corners[k]
            if r > 0:
                found.append(
                    Arc(
                        (c1 + s1 * (h1 - r), c2 + s2 * (h2 - r)),
                        r,
                        k * math.pi / 2,
                        math.pi / 2,
                    )
                )
            side = straight[k]
            if side.a != side.b:
                found.append(side)
        return cls(tuple(found))

    @classmethod
    def hexagon(cls, centre: Point, across_flats: float) -> Shape:
        """A regular hexagon ``across_flats`` between opposite flats about ``centre``, two of its corners on the first
        axis, ``across_flats / √3`` out: anticlockwise from the one on its + side (pocket.md)."""
        c1, c2 = centre
        h = across_flats / 2
        r = across_flats / math.sqrt(3.0)
        points = [(c1 + r, c2), (c1 + r / 2, c2 + h), (c1 - r / 2, c2 + h), (c1 - r, c2), (c1 - r / 2, c2 - h),
                  (c1 + r / 2, c2 - h)]  # fmt: skip
        return cls(tuple(Line(a, b) for a, b in zip(points, [*points[1:], points[0]], strict=True)))

    @classmethod
    def of_profile(cls, profile: Profile, at: Point = (0.0, 0.0)) -> Shape:
        """A spec's ``Profile`` (forge_spec.draft) as an outline, moved by ``at``."""
        return cls.of(
            profile.start, [(s.to, s.centre, s.clockwise) for s in profile.segments], at
        )

    def moved(self, d1: float, d2: float) -> Shape:
        def move(p: Point) -> Point:
            return (p[0] + d1, p[1] + d2)

        return Shape(tuple(Line(move(q.a), move(q.b)) if isinstance(q, Line)
                           else Arc(move(q.centre), q.radius, q.start, q.sweep) for q in self.pieces))  # fmt: skip

    def reversed(self) -> Shape:
        """The same outline run the other way round (a hole in another: shell.md, "The rim")."""
        return Shape(tuple(Line(q.b, q.a) if isinstance(q, Line) else Arc(q.centre, q.radius, q.start + q.sweep, -q.sweep)
                           for q in reversed(self.pieces)))  # fmt: skip

    def loops(self) -> list[Shape]:
        """Each closed run of its pieces, in turn: a rim's outside and its hollow's mouth, the ends of two walls apart."""
        runs: list[list[Piece]] = []
        for q in self.pieces:
            if not runs or fs.dist(runs[-1][0].at(0.0), runs[-1][-1].at(1.0)) <= TOL:
                runs.append([])
            runs[-1].append(q)
        return [Shape(tuple(run)) for run in runs]

    def opened(self) -> tuple[Shape, Shape] | None:
        """Where it has one hole (the rim round a hollow's mouth, a floor a bore runs through): its outside without it,
        and the hole, run anticlockwise too; None for any other."""
        loops = self.loops()
        if len(loops) != 2:
            return None
        outer, hole = sorted(loops, key=lambda shape: -shape.area())
        if not boundary_within(hole.pieces, outer.contains, outer.pieces):
            return None  # two apart: the ends of two walls
        return outer, hole if hole.signed_area() > 0.0 else hole.reversed()

    def pierced(self, hole: Shape) -> Shape:
        """The outline with a hole in it, wholly inside it."""
        return Shape(self.pieces + (hole if hole.signed_area() < 0.0 else hole.reversed()).pieces)

    def turned(self, c: float, s: float) -> Shape:
        """The outline turned about the origin, by the angle whose cosine and sine are ``c`` and ``s`` (1b's ``turn``)."""

        def turn(p: Point) -> Point:
            return (c * p[0] - s * p[1], s * p[0] + c * p[1])

        angle = fs.atan2(s, c)
        return Shape(tuple(Line(turn(q.a), turn(q.b)) if isinstance(q, Line)
                           else Arc(turn(q.centre), q.radius, q.start + angle, q.sweep) for q in self.pieces))  # fmt: skip

    def swept(self, d1: float, d2: float) -> Shape:
        """A convex outline drawn along ``(d1, d2)``: all it covers on its way there from where it is (its sum with that
        straight way). Each piece facing the way is moved along it and each facing back stays, an arc split where it
        runs along the way; where one turns into the other, a line along the way joins them.

        >>> Shape.rect((0.0, 0.0), (1.0, 1.0)).swept(3.0, 0.0).box()
        ((-1.0, -1.0), (4.0, 1.0))
        >>> round(Shape.disc((0.0, 0.0), 1.0).swept(0.0, 2.0).area(), 9) == round(math.pi + 4.0, 9)
        True
        """
        if d1 == 0.0 and d2 == 0.0:
            return self
        shape = self if self.signed_area() >= 0.0 else self.reversed()
        along = fs.atan2(d2, d1) + math.pi / 2  # where an arc runs along the way
        split: list[tuple[Piece, bool]] = []
        for q in shape.pieces:
            if isinstance(q, Line):
                t1, t2 = q.b[0] - q.a[0], q.b[1] - q.a[1]
                split.append((q, t2 * d1 - t1 * d2 > 0.0))  # its outward normal (t2, -t1) along the way
                continue
            cuts = [0.0, *q.turning((along, along + math.pi)), 1.0]
            for a, b in pairwise(cuts):
                middle = q.start + (a + b) / 2 * q.sweep
                outward = 1.0 if q.sweep > 0 else -1.0
                split.append((Arc(q.centre, q.radius, q.start + a * q.sweep, (b - a) * q.sweep),
                              outward * (fs.cos(middle) * d1 + fs.sin(middle) * d2) > 0.0))  # fmt: skip
        moved = [_moved(q, d1, d2) if facing else q for q, facing in split]
        found: list[Piece] = []
        for k, q in enumerate(moved):
            found.append(q)
            end, start = q.ends()[1], moved[(k + 1) % len(moved)].ends()[0]
            if fs.dist(end, start) > TOL:
                found.append(Line(end, start))
        return Shape(tuple(found))

    def swapped(self) -> Shape:
        """The outline with its two coordinates swapped: seen from a face that names the same two axes the other way round."""

        def swap(p: Point) -> Point:
            return (p[1], p[0])

        return Shape(tuple(Line(swap(q.a), swap(q.b)) if isinstance(q, Line)
                           else Arc(swap(q.centre), q.radius, math.pi / 2 - q.start, -q.sweep) for q in self.pieces))  # fmt: skip

    # --- its box and area --------------------------------------------------------------
    def box(self) -> tuple[Point, Point]:
        points = [p for q in self.pieces for p in q.extremes()]
        return (min(p[0] for p in points), min(p[1] for p in points)), (max(p[0] for p in points),
                                                                        max(p[1] for p in points))  # fmt: skip

    def signed_area(self) -> float:
        return sum(q.area_share() for q in self.pieces)

    def area(self) -> float:
        return abs(self.signed_area())

    # --- inside, and how far ----------------------------------------------------------
    def inside(self, p: Point) -> bool:
        """Whether ``p`` is inside, by the crossing rule (a point on the outline may go either way: use :meth:`contains`)."""
        runs = [run for q in self.pieces for run in _monotone(q, 1)]
        level = p[1]
        while any(abs(level - y) < 1e-9 for (_, y0), (_, y1), _ in runs for y in (y0, y1)):
            # Level with an end two pieces share, to within rounding (an arc's, met by a line's): a hair past it, where the
            # line across crosses one of them or neither, not one end's side of it and not the other's.
            level += 1e-8
        return sum((y0 > level) != (y1 > level) and x_at(level) > p[0] for (_, y0), (_, y1), x_at in runs) % 2 == 1

    def distance(self, p: Point) -> float:
        """How far ``p`` is from the outline itself."""
        return min(q.distance(p) for q in self.pieces)

    def signed_distance(self, p: Point) -> float:
        d = self.distance(p)
        return -d if self.inside(p) else d

    def contains(self, p: Point, tol: float = TOL) -> bool:
        """Whether ``p`` is in the closed outline (within ``tol`` of it counts)."""
        return self.distance(p) <= tol or self.inside(p)

    # --- what lies in it --------------------------------------------------------------
    def holds_disc(self, centre: Point, radius: float, tol: float = TOL) -> bool:
        """Whether a disc (a point when ``radius`` is 0) lies in the outline."""
        return self.contains(centre, tol) and (radius <= 0.0 or (self.inside(centre)
                                                                 and self.distance(centre) >= radius - tol))  # fmt: skip

    def holds_rect(self, centre: Point, half: Point, tol: float = TOL) -> bool:
        """Whether a rectangle (along the axes, sharp-cornered) lies in the outline.

        A convex footprint lies in a simple outline when a point of it does
        and no piece of the outline enters it: each piece's ends are not
        inside it, nor the middle of any stretch of the piece between two of
        the points where it meets the rectangle's sides.
        """
        if not self.contains(centre, tol):
            return False
        c1, c2 = centre
        h1, h2 = half

        def deep(p: Point) -> bool:  # inside the rectangle by more than the tolerance
            return abs(p[0] - c1) < h1 - tol and abs(p[1] - c2) < h2 - tol

        corners = [
            (c1 + s1 * h1, c2 + s2 * h2)
            for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
        sides = [Line(corners[k], corners[(k + 1) % 4]) for k in range(4)]
        for q in self.pieces:
            if any(deep(p) for p in q.ends()):
                return False
            cuts = sorted(
                {0.0, 1.0, *(q.param(x) for side in sides for x in meet(q, side))}
            )
            if any(deep(q.at((a + b) / 2)) for a, b in pairwise(cuts) if b - a > 1e-12):
                return False
        return True


# ----------------------------------------------------------------------
# Pieces split where they turn back, and where two meet
# ----------------------------------------------------------------------
def _monotone(
    q: Piece, axis: int
) -> list[tuple[Point, Point, Callable[[float], float]]]:
    """The piece in stretches each monotone along ``axis`` (1: the second coordinate), each with its other coordinate at a given value of that one."""
    other = 1 - axis
    if isinstance(q, Line):
        a, b = q.a, q.b

        def on_line(v: float) -> float:
            if b[axis] == a[axis]:
                return a[other]
            return a[other] + (v - a[axis]) * (b[other] - a[other]) / (
                b[axis] - a[axis]
            )

        return [(a, b, on_line)]
    # An arc turns back along the second axis at its top and bottom (along the first: at its far left and right).
    turns = q.turning((math.pi / 2, 3 * math.pi / 2) if axis == 1 else (0.0, math.pi))
    cuts = [0.0, *turns, 1.0]
    found: list[tuple[Point, Point, Callable[[float], float]]] = []
    for t0, t1 in pairwise(cuts):
        p0, p1 = q.at(t0), q.at(t1)
        middle = q.start + (t0 + t1) / 2 * q.sweep
        side = fs.cos(middle) if axis == 1 else fs.sin(middle)
        sign = 1.0 if side >= 0 else -1.0
        cx, cy = q.centre

        def on_arc(
            v: float, sign: float = sign, c: Point = (cx, cy), r: float = q.radius
        ) -> float:
            d = v - c[axis]
            return c[other] + sign * math.sqrt(max(r * r - d * d, 0.0))

        found.append((p0, p1, on_arc))
    return found


def meet(p: Piece, q: Piece) -> list[Point]:
    """Where two pieces meet (touching included; where they overlap along a line, the overlap's ends)."""
    if isinstance(p, Line) and isinstance(q, Line):
        return _line_line(p, q)
    if isinstance(p, Line) and isinstance(q, Arc):
        return _line_arc(p, q)
    if isinstance(p, Arc) and isinstance(q, Line):
        return _line_arc(q, p)
    assert isinstance(p, Arc) and isinstance(q, Arc)
    return _arc_arc(p, q)


def _line_line(p: Line, q: Line) -> list[Point]:
    (ax, ay), (bx, by) = p.a, p.b
    (cx, cy), (dx, dy) = q.a, q.b
    rx, ry, sx, sy = bx - ax, by - ay, dx - cx, dy - cy
    denom = rx * sy - ry * sx
    scale = max(1.0, *(abs(v) for v in (ax, ay, bx, by, cx, cy, dx, dy)))
    if abs(denom) <= 1e-12 * scale * scale:
        # Parallel: where they lie along one line, the ends of their overlap.
        if (
            q.distance(p.a) > TOL
            and q.distance(p.b) > TOL
            and p.distance(q.a) > TOL
            and p.distance(q.b) > TOL
        ):
            return []
        return [
            x
            for x in (p.a, p.b, q.a, q.b)
            if p.distance(x) <= TOL and q.distance(x) <= TOL
        ]
    t = ((cx - ax) * sy - (cy - ay) * sx) / denom
    u = ((cx - ax) * ry - (cy - ay) * rx) / denom
    slack_t = TOL / max(fs.hypot(rx, ry), 1e-300)
    slack_u = TOL / max(fs.hypot(sx, sy), 1e-300)
    if -slack_t <= t <= 1 + slack_t and -slack_u <= u <= 1 + slack_u:
        return [p.at(min(max(t, 0.0), 1.0))]
    return []


def _line_arc(p: Line, q: Arc) -> list[Point]:
    (ax, ay), (bx, by) = p.a, p.b
    dx, dy = bx - ax, by - ay
    fx, fy = ax - q.centre[0], ay - q.centre[1]
    a = dx * dx + dy * dy
    b = 2 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - q.radius * q.radius
    disc = b * b - 4 * a * c
    if a == 0.0:
        return []
    # A line touching the circle (within the tolerance of its nearest point) meets it once there.
    t_near = -b / (2 * a)
    near = p.at(t_near)
    gap = fs.hypot(near[0] - q.centre[0], near[1] - q.centre[1]) - q.radius
    if disc < 0 and gap > TOL:
        return []
    roots = [t_near] if disc <= 0 or abs(gap) <= TOL * 1e-3 else [(-b - math.sqrt(disc)) / (2 * a),
                                                                    (-b + math.sqrt(disc)) / (2 * a)]  # fmt: skip
    slack = TOL / math.sqrt(a)
    found = []
    for t in roots:
        if -slack <= t <= 1 + slack:
            x = p.at(min(max(t, 0.0), 1.0))
            if q.fraction(fs.atan2(x[1] - q.centre[1], x[0] - q.centre[0])) is not None:
                found.append(x)
    return found


def _arc_arc(p: Arc, q: Arc) -> list[Point]:
    (x0, y0), r0 = p.centre, p.radius
    (x1, y1), r1 = q.centre, q.radius
    d = fs.hypot(x1 - x0, y1 - y0)
    if d <= TOL:
        if abs(r0 - r1) > TOL:
            return []
        # One circle: where the arcs overlap, their ends that lie on both.
        return [
            x
            for x in (*p.ends(), *q.ends())
            if p.distance(x) <= TOL and q.distance(x) <= TOL
        ]
    if d > r0 + r1 + TOL or d < abs(r0 - r1) - TOL:
        return []
    a = (r0 * r0 - r1 * r1 + d * d) / (2 * d)
    h = math.sqrt(max(r0 * r0 - a * a, 0.0))
    mx, my = x0 + a * (x1 - x0) / d, y0 + a * (y1 - y0) / d
    points = [(mx, my)] if h <= TOL else [(mx + h * (y1 - y0) / d, my - h * (x1 - x0) / d),
                                          (mx - h * (y1 - y0) / d, my + h * (x1 - x0) / d)]  # fmt: skip
    return [x for x in points if p.fraction(fs.atan2(x[1] - y0, x[0] - x0)) is not None
            and q.fraction(fs.atan2(x[1] - y1, x[0] - x1)) is not None]  # fmt: skip


def apart(p: Piece, q: Piece) -> float:
    """How far apart two pieces are at their nearest: 0 where they meet.

    The nearest pair of points is at an end of one of them (its distance to
    the other, exactly), or within both: two lines that don't cross are
    nearest at an end; an arc and a line, at the arc's point square to the
    line; two arcs, on the line through their centres.
    """
    if meet(p, q):
        return 0.0
    found = [r.distance(x) for r, s in ((p, q), (q, p)) for x in s.ends()]
    for r, s in ((p, q), (q, p)):
        if not isinstance(r, Arc):
            continue
        if isinstance(s, Line):
            dx, dy = s.b[0] - s.a[0], s.b[1] - s.a[1]
            ways = [fs.atan2(dx, -dy), fs.atan2(-dx, dy)]  # square to the line, either way
        else:
            assert isinstance(s, Arc)
            to = fs.atan2(s.centre[1] - r.centre[1], s.centre[0] - r.centre[0])
            ways = [to, to + math.pi]
        for way in ways:
            t = r.fraction(way)
            if t is not None:
                found.append(s.distance(r.at(t)))
    return min(found)


def _inward(q: Piece, p: Point) -> Point:
    """The way into what is on a piece's left (its outline's inside, anticlockwise), at a point of it."""
    if isinstance(q, Line):
        dx, dy = _direction(q, False)
        return -dy, dx
    far = max(fs.dist(p, q.centre), 1e-300)
    turn = 1.0 if q.sweep > 0 else -1.0
    return turn * (q.centre[0] - p[0]) / far, turn * (q.centre[1] - p[1]) / far


def grazes(p: Piece, q: Piece, tol: float = 1e-6) -> tuple[Point, bool, bool] | None:
    """Where two pieces of outlines (each anticlockwise) touch without crossing, away from their ends: a point there,
    whether their insides are on the same side there, and whether they run along each other (a stretch, not a point);
    None where they don't.

    >>> grazes(Line((0.0, 0.0), (4.0, 0.0)), Line((3.0, 0.0), (1.0, 0.0)))
    ((2.0, 0.0), False, True)
    >>> grazes(Line((0.0, 0.0), (4.0, 0.0)), Arc((2.0, 1.0), 1.0, 0.0, 6.2))
    ((2.0, 0.0), True, False)
    """
    at: Point | None = None
    along = False
    if isinstance(p, Line) and isinstance(q, Line):
        (dx, dy), (ex, ey) = _direction(p, False), _direction(q, False)
        if abs(dx * ey - dy * ex) > 1e-9 or abs((q.a[0] - p.a[0]) * dy - (q.a[1] - p.a[1]) * dx) > tol:
            return None
        ends = sorted((c[0] - p.a[0]) * dx + (c[1] - p.a[1]) * dy for c in (q.a, q.b))
        low, high = max(ends[0], 0.0), min(ends[1], _long(p))
        if high - low <= tol:
            return None
        t = (low + high) / 2
        at, along = (p.a[0] + t * dx, p.a[1] + t * dy), True
    elif isinstance(p, Arc) and isinstance(q, Arc):
        dx, dy = q.centre[0] - p.centre[0], q.centre[1] - p.centre[1]
        far = fs.hypot(dx, dy)
        if far <= tol and abs(p.radius - q.radius) <= tol:
            mids = [c for one, other in ((p, q), (q, p)) for c in (one.at(k / 16) for k in range(1, 16))
                    if (f := other.param(c)) is not None and 1e-9 < f < 1.0 - 1e-9 and other.distance(c) <= 2 * tol]  # fmt: skip
            if not mids:
                return None
            at, along = mids[len(mids) // 2], True
        elif abs(far - p.radius - q.radius) <= tol:
            at = (p.centre[0] + p.radius * dx / far, p.centre[1] + p.radius * dy / far)
        elif far > tol and abs(far - abs(p.radius - q.radius)) <= tol:
            sign = 1.0 if p.radius > q.radius else -1.0
            at = (p.centre[0] + sign * p.radius * dx / far, p.centre[1] + sign * p.radius * dy / far)
    else:
        line, arc = (p, q) if isinstance(p, Line) else (q, p)
        assert isinstance(line, Line) and isinstance(arc, Arc)
        dx, dy = _direction(line, False)
        t = (arc.centre[0] - line.a[0]) * dx + (arc.centre[1] - line.a[1]) * dy
        foot = (line.a[0] + t * dx, line.a[1] + t * dy)
        if abs(fs.dist(foot, arc.centre) - arc.radius) <= tol:
            at = foot
    if at is None:
        return None
    if not along:
        for piece in (p, q):
            ends_ = piece.ends()
            whole = isinstance(piece, Arc) and piece.whole
            if piece.distance(at) > 2 * tol or (not whole and min(fs.dist(at, e) for e in ends_) <= 10 * tol):
                return None
    a, b = _inward(p, at), _inward(q, at)
    return at, a[0] * b[0] + a[1] * b[1] > 0.0, along


def corner_against(before: Piece, after: Piece, q: Piece, tol: float = 1e-6) -> bool | None:
    """Where an outline's corner that turns outward (``before`` then ``after``, anticlockwise) touches another's side
    ``q`` away from its ends with all of the corner on one side of it: whether that is ``q``'s inside; None where it
    doesn't, or crosses it, or runs along it."""
    corner = before.ends()[1]
    t_in, t_out = _direction(before, True), _direction(after, False)
    if t_in[0] * t_out[1] - t_in[1] * t_out[0] <= 1e-9 or q.distance(corner) > tol:
        return None
    if min(fs.dist(corner, e) for e in q.ends()) <= 10 * tol and not (isinstance(q, Arc) and q.whole):
        return None
    n = _inward(q, corner)
    back, on = -(t_in[0] * n[0] + t_in[1] * n[1]), t_out[0] * n[0] + t_out[1] * n[1]
    if min(back, on) > 1e-6:
        return True
    return False if max(back, on) < -1e-6 else None


def farthest(shape: Shape, p: Point) -> float:
    """How far a shape reaches from a point.

    >>> farthest(Shape.disc((3.0, 4.0), 1.0), (0.0, 0.0))
    6.0
    """
    found = 0.0
    for q in shape.pieces:
        found = max(found, *(fs.dist(p, end) for end in q.ends()))
        if isinstance(q, Arc):
            out = fs.dist(p, q.centre)
            away = fs.atan2(q.centre[1] - p[1], q.centre[0] - p[0])
            if out <= TOL or q.whole or q.fraction(away) is not None:
                found = max(found, out + q.radius)
    return found


def pieces_apart(ps: Sequence[Piece], qs: Sequence[Piece]) -> float:
    """How far apart two runs of pieces are at their nearest (two outlines' boundaries): 0 where they meet."""
    return min((apart(p, q) for p in ps for q in qs), default=math.inf)


def boundary_within(
    pieces: Sequence[Piece], holds: Callable[[Point], bool], walls: Sequence[Piece]
) -> bool:
    """Whether every point of ``pieces`` is in a region that ``holds`` says a point is in, whose boundary is ``walls``.

    Each piece is split where it meets a wall; between two such points it
    doesn't cross the boundary, so it is in or out all along: its ends and
    its middle are asked. A simple outline whose boundary lies in a simple
    region lies in it.
    """
    for q in pieces:
        cuts = sorted({0.0, 1.0, *(q.param(x) for w in walls for x in meet(q, w))})
        if not all(holds(q.at(t)) for t in cuts):
            return False
        if not all(
            holds(q.at((a + b) / 2)) for a, b in pairwise(cuts) if b - a > 1e-12
        ):
            return False
    return True


# ----------------------------------------------------------------------
# A revolution's ends, and the material under them
# ----------------------------------------------------------------------
def _turned_end(shape: Shape, top: bool) -> int | None:
    """Which piece is a revolution's end (revolution.md): the one straight piece across the axis at the greatest (least) height, with no other piece reaching that height but where it meets that one's ends."""
    (lo, hi) = shape.box()
    height = hi[1] if top else lo[1]
    flat = [n for n, q in enumerate(shape.pieces) if isinstance(q, Line) and abs(q.a[1] - height) <= TOL
            and abs(q.b[1] - height) <= TOL and abs(q.a[0] - q.b[0]) > TOL]  # fmt: skip
    if len(flat) != 1:
        return None
    end = shape.pieces[flat[0]]
    for q in shape.pieces:
        if q is end:
            continue
        for p in q.extremes():
            if abs(p[1] - height) <= TOL and not any(
                fs.hypot(p[0] - e[0], p[1] - e[1]) <= 1e-6 for e in end.ends()
            ):
                return None
    return flat[0]


def turned_extremes(shape: Shape, top: bool) -> tuple[float, float, float] | None:
    """A revolution's end, from its half outline (distance from the axis, height): (height, inner radius, outer radius), or None.

    The end is the one straight piece across the axis at the outline's
    greatest height (``top``) or least, with no other piece reaching that
    height but where it meets that one's ends.
    """
    found = _turned_end(shape, top)
    if found is None:
        return None
    end = shape.pieces[found]
    assert isinstance(end, Line)
    r0, r1 = sorted((end.a[0], end.b[0]))
    return end.a[1], max(r0, 0.0), r1


def turned_widest(shape: Shape, low: float, high: float) -> float:
    """How far a revolution's half outline (distance from the axis, height) reaches from its axis between two heights:
    each piece's ends where the band between them cuts it, and an arc's point furthest out where that is between them
    (0 where none of it is there).

    >>> cup = Shape.of((0.0, 0.0), [((2.0, 0.0), None, False), ((4.0, 6.0), None, False), ((0.0, 6.0), None, False),
    ...                              ((0.0, 0.0), None, False)])
    >>> turned_widest(cup, 0.0, 3.0), turned_widest(cup, 0.0, 10.0)
    (3.0, 4.0)
    """
    found = 0.0
    for q in shape.pieces:
        for p0, p1, across in _monotone(q, 1):
            lo, hi = max(min(p0[1], p1[1]), low), min(max(p0[1], p1[1]), high)
            if lo > hi + TOL:
                continue
            if p0[1] == p1[1]:  # straight across the axis
                found = max(found, p0[0], p1[0])
                continue
            heights = [lo, hi, *([q.centre[1]] if isinstance(q, Arc) and lo < q.centre[1] < hi else [])]
            found = max(found, *(across(min(max(h, min(lo, hi)), max(lo, hi))) for h in heights))
    return found


def _moved(q: Piece, d1: float, d2: float) -> Piece:
    """A piece moved by ``(d1, d2)``."""
    if isinstance(q, Line):
        return Line((q.a[0] + d1, q.a[1] + d2), (q.b[0] + d1, q.b[1] + d2))
    return Arc((q.centre[0] + d1, q.centre[1] + d2), q.radius, q.start, q.sweep)


def turned_rim_slopes(shape: Shape) -> tuple[tuple[float, float], ...] | None:
    """A revolution's -end's rims off its axis, outermost first, each its radius and how fast its side, leaving it,
    narrows up its axis (``-dr/dh`` there, an arc's along its tangent: 0 where it leaves it square, as a rod's; less
    than 0 where it flares out, as a cone wider at its top), for its foot to follow round a side and on a cone's side
    (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-ninth part); None where it has no flat -end, or a side leaves a
    rim along the -end's plane."""
    found = _turned_end(shape, False)
    if found is None:
        return None
    end = shape.pieces[found]
    slopes: list[tuple[float, float]] = []
    for rim in end.ends():
        if rim[0] <= TOL:
            continue  # on the axis: no rim there
        for n, q in enumerate(shape.pieces):
            if n == found:
                continue
            a, b = q.ends()
            if fs.dist(a, rim) <= TOL:
                way = _direction(q, False)
            elif fs.dist(b, rim) <= TOL:
                back = _direction(q, True)
                way = (-back[0], -back[1])  # leaving the rim
            else:
                continue
            if way[1] <= 1e-9:
                return None
            slopes.append((rim[0], 0.0 if abs(way[0]) <= 1e-9 else -way[0] / way[1]))
    return tuple(sorted(slopes, reverse=True))


def _direction(q: Piece, at_end: bool) -> Point:
    """The way a piece runs at its start or its end, as a unit vector."""
    if isinstance(q, Line):
        dx, dy = q.b[0] - q.a[0], q.b[1] - q.a[1]
        length = fs.hypot(dx, dy)
        return dx / length, dy / length
    angle = q.start + (q.sweep if at_end else 0.0)
    turn = 1.0 if q.sweep > 0 else -1.0
    return -turn * fs.sin(angle), turn * fs.cos(angle)


def runs_on(before: Piece, after: Piece) -> bool:
    """Whether ``after`` leaves where ``before`` ends the way ``before`` arrives: they meet smoothly, with no edge (edges.md: an edge is where two faces meet at an angle).

    An outline never turns straight back (extrusion.md), so the other way
    round never comes up.
    """
    t_in, t_out = _direction(before, True), _direction(after, False)
    return t_in[0] * t_out[0] + t_in[1] * t_out[1] > 1.0 - 1e-9


def sizes(shape: Shape, *, turned: bool = False) -> tuple[list[float], set[int]]:
    """The sizes an outline has, exactly (docs/V2-stage4.md, 6.7), and the counts it has.

    Sizes: across it along each axis; each straight piece's length; the
    distance between two parallel straight pieces; between two of its points
    (its ends: its corners, and where arcs meet lines; and its arcs'
    centres), straight and along each of its axes (a lever's from its pivot
    to its far end's centre, a lug's along the bar and across it); each
    arc's radius and diameter.
    Turned (a revolution's half outline, its first coordinate the distance
    from the axis): its height, and the diameter of the circle each end and
    each arc's centre turns on, and its widest. Counts: how many pieces it
    has, and how many corners.

    >>> hexagon = Shape.of((10.0, 0.0), [((5.0, 8.660254), None, False), ((-5.0, 8.660254), None, False),
    ...     ((-10.0, 0.0), None, False), ((-5.0, -8.660254), None, False), ((5.0, -8.660254), None, False),
    ...     ((10.0, 0.0), None, False)])
    >>> found, counts = sizes(hexagon)
    >>> [any(abs(s - want) < 1e-5 for s in found) for want in (20.0, 17.320508, 10.0)], counts
    ([True, True, True], {6})
    >>> lever = Shape.of((5.0, -3.0), [((40.0, -3.0), None, False), ((40.0, 3.0), (40.0, 0.0), False),
    ...     ((5.0, 3.0), None, False), ((5.0, -3.0), (0.0, 0.0), False)])
    >>> [any(abs(s - want) < 1e-9 for s in sizes(lever)[0]) for want in (40.0, 35.0, 13.0)]  # pivot to far end
    [True, True, False]
    >>> ring, _ = sizes(Shape.disc((20.0, 0.0), 4.0), turned=True)
    >>> sorted({round(s, 6) for s in ring} & {8.0, 40.0, 48.0})
    [8.0, 40.0, 48.0]
    """
    (lo1, lo2), (hi1, hi2) = shape.box()
    found = [hi1 - lo1, hi2 - lo2]
    lines = [q for q in shape.pieces if isinstance(q, Line)]
    arcs = [q for q in shape.pieces if isinstance(q, Arc)]
    ends = [q.ends()[0] for q in shape.pieces]
    found += [fs.dist(q.a, q.b) for q in lines]
    found += [r for q in arcs for r in (q.radius, 2 * q.radius)]
    # An arc split in two (a circle's halves) has one centre: each is said once.
    points = [*ends, *dict.fromkeys(q.centre for q in arcs)]
    for n, p in enumerate(points):
        for q in points[n + 1 :]:
            found += [fs.dist(p, q), abs(p[0] - q[0]), abs(p[1] - q[1])]
    for n, one in enumerate(lines):
        dx, dy = one.b[0] - one.a[0], one.b[1] - one.a[1]
        length = fs.hypot(dx, dy)
        for other in lines[n + 1 :]:
            ex, ey = other.b[0] - other.a[0], other.b[1] - other.a[1]
            # Parallel to within a ten-thousandth of a radian (an outline written to a few figures): the
            # distance from the other's middle to the line through the one.
            if length > 0 and abs(dx * ey - dy * ex) <= 1e-4 * length * fs.hypot(
                ex, ey
            ):
                mx, my = (other.a[0] + other.b[0]) / 2, (other.a[1] + other.b[1]) / 2
                gap = abs((mx - one.a[0]) * dy - (my - one.a[1]) * dx) / length
                if gap > 0:
                    found.append(gap)
    if turned:
        found += [2 * hi1] + [2 * p[0] for p in ends] + [2 * q.centre[0] for q in arcs]
    return found, {len(shape.pieces), len(corners(shape))}


def corners(shape: Shape) -> list[Point]:
    """Where one piece of an outline meets the next at an angle: its corners, each an edge along an extrusion's length.

    >>> stadium = Shape.of((0.0, 0.0), [((10.0, 0.0), None, False), ((10.0, 4.0), (10.0, 2.0), False),
    ...     ((0.0, 4.0), None, False), ((0.0, 0.0), (0.0, 2.0), False)])
    >>> corners(stadium), len(corners(Shape.rect((0.0, 0.0), (2.0, 1.0), (0.5, 0.0, 0.0, 0.0))))
    ([], 3)
    """
    count = len(shape.pieces)
    return [
        q.ends()[1]
        for n, q in enumerate(shape.pieces)
        if not runs_on(q, shape.pieces[(n + 1) % count])
    ]


# ----------------------------------------------------------------------
# An outline's corners rounded, and its edge moved in: what an extrusion's roundings leave of it
# ----------------------------------------------------------------------
def _beside(q: Piece, by: float) -> Piece | None:
    """The line or circle a piece lies on, ``by`` to its left (less than 0: to its right): None where a circle moved in
    so far has closed. Its ends are the piece's own moved so."""
    if isinstance(q, Line):
        dx, dy = _direction(q, False)
        return Line((q.a[0] - by * dy, q.a[1] + by * dx), (q.b[0] - by * dy, q.b[1] + by * dx))
    radius = q.radius - by if q.sweep > 0 else q.radius + by
    return replace(q, radius=radius) if radius > TOL else None


def _crossing(p: Piece, q: Piece, near: Point) -> Point | None:
    """Where the whole lines or circles two pieces lie on cross, nearest a point; None where they don't."""
    found: list[Point] = []
    if isinstance(p, Line) and isinstance(q, Line):
        (px, py), (dx, dy), (ex, ey) = p.a, _direction(p, False), _direction(q, False)
        det = dx * ey - dy * ex
        if abs(det) <= 1e-12:
            return None
        t = ((q.a[0] - px) * ey - (q.a[1] - py) * ex) / det
        found = [(px + t * dx, py + t * dy)]
    elif isinstance(p, Arc) and isinstance(q, Arc):
        dx, dy = q.centre[0] - p.centre[0], q.centre[1] - p.centre[1]
        far = fs.hypot(dx, dy)
        if far <= TOL:
            return None
        along = (far * far + p.radius * p.radius - q.radius * q.radius) / (2 * far)
        high2 = p.radius * p.radius - along * along
        if high2 < -TOL:
            return None
        high = math.sqrt(max(high2, 0.0))
        x, y = p.centre[0] + along * dx / far, p.centre[1] + along * dy / far
        found = [(x - high * dy / far, y + high * dx / far), (x + high * dy / far, y - high * dx / far)]
    else:
        line, arc = (p, q) if isinstance(p, Line) else (q, p)
        assert isinstance(line, Line) and isinstance(arc, Arc)
        dx, dy = _direction(line, False)
        ox, oy = line.a[0] - arc.centre[0], line.a[1] - arc.centre[1]
        half = ox * dx + oy * dy
        disc = half * half - (ox * ox + oy * oy - arc.radius * arc.radius)
        if disc < -TOL:
            return None
        root = math.sqrt(max(disc, 0.0))
        found = [(line.a[0] + t * dx, line.a[1] + t * dy) for t in (-half - root, -half + root)]
    return min(found, key=lambda x: fs.dist(x, near))


def _back(q: Piece, foot: Point, from_end: bool) -> float:
    """How far along a piece's line or circle a point of it is from the piece's end (``from_end``) or its start, going
    along the piece (less than 0: past it), by arc length."""
    if isinstance(q, Line):
        dx, dy = _direction(q, False)
        on = q.b if from_end else q.a
        along = (foot[0] - on[0]) * dx + (foot[1] - on[1]) * dy
        return -along if from_end else along
    angle = fs.atan2(foot[1] - q.centre[1], foot[0] - q.centre[0])
    turn = 1.0 if q.sweep > 0 else -1.0
    at = q.start + (q.sweep if from_end else 0.0)
    gone = ((angle - at) * turn * (-1.0 if from_end else 1.0) + math.pi) % _TURN - math.pi
    return gone * q.radius


def _long(q: Piece) -> float:
    """How long a piece is."""
    return fs.dist(q.a, q.b) if isinstance(q, Line) else abs(q.sweep) * q.radius


def setbacks(before: Piece, after: Piece, size: float, bevel: bool) -> tuple[float, float] | None:
    """How far along each of two pieces, from the corner they meet at, a rounding (``bevel``: a bevel) of the corner
    runs, by arc length (fillet.md, chamfer.md: a round's ball touches both, a bevel's legs lie its size along each);
    None where no ball so big touches both there.

    >>> [round(x, 9) for x in setbacks(Line((0.0, 0.0), (4.0, 0.0)), Line((4.0, 0.0), (4.0, 4.0)), 1.5, False)]
    [1.5, 1.5]
    """
    if bevel:
        return size, size
    corner = before.ends()[1]
    t_in, t_out = _direction(before, True), _direction(after, False)
    side = size if t_in[0] * t_out[1] - t_in[1] * t_out[0] > 0 else -size  # its ball on the narrow side of the corner
    one, other = _beside(before, side), _beside(after, side)
    centre = _crossing(one, other, corner) if one is not None and other is not None else None
    if centre is None:
        return None
    found = []
    for q, from_end in ((before, True), (after, False)):
        if isinstance(q, Line):
            dx, dy = _direction(q, False)
            t = (centre[0] - q.a[0]) * dx + (centre[1] - q.a[1]) * dy
            foot = (q.a[0] + t * dx, q.a[1] + t * dy)
        else:
            far = fs.dist(centre, q.centre)
            if far <= TOL:
                return None
            foot = (q.centre[0] + q.radius * (centre[0] - q.centre[0]) / far,
                    q.centre[1] + q.radius * (centre[1] - q.centre[1]) / far)  # fmt: skip
        found.append(_back(q, foot, from_end))
    return found[0], found[1]


def _shortened(q: Piece, first: float, last: float) -> Piece:
    """A piece without its first ``first`` and its last ``last`` (by arc length)."""
    long = _long(q)
    a, b = first / long, 1.0 - last / long
    if isinstance(q, Line):
        return Line(q.at(a) if first else q.a, q.at(b) if last else q.b)
    return replace(q, start=q.start + a * q.sweep, sweep=(b - a) * q.sweep)


def cut_short(q: Piece, long: float, from_end: bool) -> Piece:
    """The last ``long`` of a piece (``from_end``), or its first, by arc length: what a rounding of a corner there takes."""
    rest = max(_long(q) - long, 0.0)
    return _shortened(q, rest, 0.0) if from_end else _shortened(q, 0.0, rest)


def corner_numbers(shape: Shape, points: Iterable[Point]) -> frozenset[int] | None:
    """Which corners of an outline some points are: each by the place in it of the piece that ends there; None where one
    of them is no corner (a piece's end where the next runs on smoothly, or none at all).

    >>> plate = Shape.rect((0.0, 0.0), (2.0, 1.0))
    >>> sorted(corner_numbers(plate, [(2.0, 1.0), (-2.0, -1.0)])), corner_numbers(plate, [(0.0, 1.0)])
    ([1, 3], None)
    """
    found = set()
    for p in points:
        n = next((n for n, q in enumerate(shape.pieces) if fs.dist(q.ends()[1], p) <= 1e-6
                  and not runs_on(q, shape.pieces[(n + 1) % len(shape.pieces)])), None)  # fmt: skip
        if n is None:
            return None
        found.add(n)
    return frozenset(found)


def rounded(shape: Shape, size: float, bevel: bool) -> Shape | None:
    """An outline with every corner rounded (``bevel``: bevelled), as an extrusion's ``vertical`` edges are; None where
    that doesn't fit: a piece gone, or a round running into another piece.

    >>> bar = rounded(Shape.rect((0.0, 0.0), (5.0, 2.0)), 1.0, False)
    >>> len(bar.pieces), round(bar.area(), 9) == round(40.0 - (4.0 - math.pi), 9)
    (8, True)
    >>> rounded(Shape.rect((0.0, 0.0), (5.0, 2.0)), 2.5, False) is None
    True
    """
    return rounded_at(shape, dict.fromkeys(range(len(shape.pieces)), (size, bevel)))


def rounded_at(shape: Shape, sizes: Mapping[int, tuple[float, bool]], *, meeting: bool = False) -> Shape | None:
    """An outline with some of its corners rounded or bevelled, each by its own size and way (``sizes``, by the place of
    the piece that ends there: :func:`corner_numbers`); None where that doesn't fit. ``meeting``: two may meet half way
    along a straight piece, and nothing of it be left (a round-ended hollow's: its body's corners rounded to half its
    width).

    >>> end = rounded_at(Shape.rect((0.0, 0.0), (5.0, 2.0)), {0: (2.0, False), 1: (1.0, True)})
    >>> len(end.pieces), round(end.area() + (4.0 - math.pi) + 0.5, 9)
    (6, 40.0)
    >>> all_ = dict.fromkeys(range(4), (2.0, False))
    >>> rounded_at(Shape.rect((0.0, 0.0), (5.0, 2.0)), all_), len(rounded_at(Shape.rect((0.0, 0.0), (5.0, 2.0)), all_, meeting=True).pieces)
    (None, 6)
    """
    count = len(shape.pieces)
    at: list[tuple[float, float] | None] = []  # each corner's setbacks, by the piece before it
    for n, q in enumerate(shape.pieces):
        after = shape.pieces[(n + 1) % count]
        if n not in sizes or runs_on(q, after):
            at.append(None)
            continue
        size, bevel = sizes[n]
        found = setbacks(q, after, size, bevel)
        if found is None or min(found) <= 0.0:
            return None
        at.append(found)
    pieces: list[Piece] = []
    rounds: list[tuple[int, Piece]] = []  # each round, and the corner it is at
    gone: set[int] = set()  # the pieces nothing is left of
    for n, q in enumerate(shape.pieces):
        before, after_ = at[n - 1], at[n]
        first, last = before[1] if before is not None else 0.0, after_[0] if after_ is not None else 0.0
        left_of_it = _long(q) - first - last
        if left_of_it <= TOL:
            if not (meeting and isinstance(q, Line) and left_of_it >= -TOL):
                return None
            gone.add(n)
            p = q.at(first / _long(q))
            pieces.append(Line(p, p))
            continue
        pieces.append(_shortened(q, first, last))
    joined: list[Piece] = []
    for n, q in enumerate(pieces):
        if n not in gone:
            joined.append(q)
        if at[n] is None:
            continue
        a, b = q.ends()[1], pieces[(n + 1) % count].ends()[0]
        size, bevel = sizes[n]
        if bevel:
            made: Piece = Line(a, b)
        else:
            t_in, t_out = (_direction(shape.pieces[k] if k in gone else pieces[k], end)
                           for k, end in ((n, True), ((n + 1) % count, False)))  # fmt: skip
            left = 1.0 if t_in[0] * t_out[1] - t_in[1] * t_out[0] > 0 else -1.0
            centre = (a[0] - left * size * t_in[1], a[1] + left * size * t_in[0])
            start = fs.atan2(a[1] - centre[1], a[0] - centre[0])
            sweep = (left * (fs.atan2(b[1] - centre[1], b[0] - centre[0]) - start)) % _TURN
            made = Arc(centre, size, start, left * sweep)
        joined.append(made)
        rounds.append((n, made))
    for n, made in rounds:
        others = [q for k, q in enumerate(pieces) if k not in (n, (n + 1) % count) and k not in gone]
        met = {k for k, piece in (((n - 1) % count, n), ((n + 1) % count, (n + 1) % count)) if piece in gone}
        others += [q for k, q in rounds if k != n and k not in met]
        near = [q for q in others if apart(made, q) <= TOL]
        # Its neighbours along a piece meet it at that piece's ends only where the piece is gone, which is held above.
        if near:
            return None
    return Shape(tuple(joined))


def inset(shape: Shape, by: float) -> Shape | None:
    """An outline moved in by ``by`` all round, its corners where its pieces, moved, cross: what a rounding of an
    extrusion's end's edges leaves of its end; None where that doesn't fit: a piece gone, or moved as near another as
    the other moves too.

    >>> inset(Shape.rect((0.0, 0.0), (5.0, 2.0)), 1.0).box()
    ((-4.0, -1.0), (4.0, 1.0))
    >>> inset(Shape.rect((0.0, 0.0), (5.0, 2.0)), 2.0) is None
    True
    """
    return moved_left(shape, [by if shape.signed_area() > 0 else -by] * len(shape.pieces))


def moved_left(shape: Shape, by: Sequence[float]) -> Shape | None:
    """An outline each piece of which is moved to its left by its own amount (less than 0: to its right), as
    :func:`inset` moves it in all round.

    >>> moved_left(Shape.rect((0.0, 0.0), (5.0, 2.0)), [1.0, 0.0, 0.0, 0.0]).area()
    30.0
    """
    count = len(shape.pieces)
    moved = [_beside(q, side) for q, side in zip(shape.pieces, by, strict=True)]
    points: list[Point] = []  # where each moved piece ends
    for n, q in enumerate(shape.pieces):
        one, other = moved[n], moved[(n + 1) % count]
        if one is None or other is None:
            return None
        if runs_on(q, shape.pieces[(n + 1) % count]):
            points.append(one.ends()[1])
            continue
        found = _crossing(one, other, q.ends()[1])
        if found is None:
            return None
        points.append(found)
    pieces: list[Piece] = []
    for n, q in enumerate(q for q in moved if q is not None):
        a, b = points[n - 1], points[n]
        if isinstance(q, Line):
            dx, dy = _direction(q, False)
            if (b[0] - a[0]) * dx + (b[1] - a[1]) * dy <= TOL:
                return None
            pieces.append(Line(a, b))
            continue
        turn = 1.0 if q.sweep > 0 else -1.0
        start = fs.atan2(a[1] - q.centre[1], a[0] - q.centre[0])
        sweep = (turn * (fs.atan2(b[1] - q.centre[1], b[0] - q.centre[0]) - start)) % _TURN
        change = (sweep - abs(q.sweep) + math.pi) % _TURN - math.pi  # the nearest it comes to as it was
        sweep = abs(q.sweep) + change
        if sweep * q.radius <= TOL:
            return None
        pieces.append(Arc(q.centre, q.radius, start, turn * sweep))
    if any(apart(q, before) < abs(side) - 1e-7 for before, side in zip(shape.pieces, by, strict=True) if side for q in pieces):
        return None
    return Shape(tuple(pieces))


def _most(fits: Callable[[float], bool], most: float) -> float:
    """The most a size may be and fit, up to ``most``, where every smaller one fits too (halved down to 1e-9 of it)."""
    low, high = 0.0, most
    if fits(high):
        return high
    while high - low > 1e-9 * most:
        middle = (low + high) / 2
        if fits(middle):
            low = middle
        else:
            high = middle
    return round(high, 7)


def rounded_limit(shape: Shape, bevel: bool, corners: Collection[int] | None = None,
                  others: Mapping[int, tuple[float, bool]] | None = None) -> float:  # fmt: skip
    """How big a rounding (``bevel``: a bevel) of all an outline's corners (or some: ``corners``) may be: at it, a piece
    between two is gone, or two rounds meet (:func:`rounded`). ``others``: those rounded otherwise already.

    >>> round(rounded_limit(Shape.rect((0.0, 0.0), (5.0, 2.0)), False), 6)
    2.0
    """
    (lo1, lo2), (hi1, hi2) = shape.box()
    mine = range(len(shape.pieces)) if corners is None else corners
    return _most(lambda size: rounded_at(shape, {**(others or {}), **dict.fromkeys(mine, (size, bevel))}) is not None,
                 max(hi1 - lo1, hi2 - lo2))  # fmt: skip


def inset_limit(shape: Shape) -> float:
    """How far in an outline may be moved all round: at it, a piece of it is gone, or two meet (:func:`inset`).

    >>> round(inset_limit(Shape.rect((0.0, 0.0), (5.0, 2.0))), 6)
    2.0
    """
    (lo1, lo2), (hi1, hi2) = shape.box()
    return _most(lambda by: inset(shape, by) is not None, max(hi1 - lo1, hi2 - lo2) / 2)


def turned_rim_setbacks(
    shape: Shape, top: bool, size: float, bevel: bool
) -> list[tuple[float, float, int]] | None:
    """How far a rounding (``bevel``: a bevel) of a revolution's end's rims runs along the end and along the side next
    to each, outermost first, with that side's piece (its place in the outline); None where no ball so big touches both
    at one of them, or it has no flat end. A rim off the axis its side runs on smoothly from is no edge, and left out.

    >>> rod = Shape.of((0.0, 0.0), [((4.0, 0.0), None, False), ((4.0, 9.0), None, False), ((0.0, 9.0), None, False),
    ...                              ((0.0, 0.0), None, False)])
    >>> turned_rim_setbacks(rod, True, 1.5, False)
    [(1.5, 1.5, 1)]
    """
    found = _turned_end(shape, top)
    if found is None:
        return None
    count = len(shape.pieces)
    end = shape.pieces[found]
    out: list[tuple[float, tuple[float, float, int]]] = []
    for n, at_end in (((found - 1) % count, False), ((found + 1) % count, True)):
        rim = end.ends()[1 if at_end else 0]
        before, after = (end, shape.pieces[n]) if at_end else (shape.pieces[n], end)
        if rim[0] <= TOL or runs_on(before, after):
            continue
        back = setbacks(before, after, size, bevel)
        if back is None or min(back) <= 0.0:
            return None
        along, down = back if at_end else (back[1], back[0])
        out.append((rim[0], (along, down, n)))
    return [b for _, b in sorted(out, key=lambda x: -x[0])]


def turned_rims(shape: Shape, top: bool) -> list[float] | None:
    """The radii of a revolution's end's rims, where it meets the side next to it at an angle, off the axis; None when it has no flat end.

    A rim where the side runs on smoothly into the end is no edge.

    >>> knob = Shape.of((0.0, 0.0), [((4.0, 0.0), None, False), ((4.0, 2.0), None, False),
    ...     ((2.0, 4.0), (2.0, 2.0), False), ((0.0, 4.0), None, False), ((0.0, 0.0), None, False)])
    >>> turned_rims(knob, True), turned_rims(knob, False)
    ([], [4.0])
    """
    found = _turned_end(shape, top)
    if found is None:
        return None
    count = len(shape.pieces)
    end = shape.pieces[found]
    assert isinstance(end, Line)
    before, after = shape.pieces[(found - 1) % count], shape.pieces[(found + 1) % count]
    rims = []
    if end.a[0] > TOL and not runs_on(before, end):
        rims.append(end.a[0])
    if end.b[0] > TOL and not runs_on(end, after):
        rims.append(end.b[0])
    return sorted(rims, reverse=True)


def _down_from(shape: Shape, rho: float, height: float, top: bool) -> float:
    """How far the line at ``rho`` from the axis runs inside the outline from ``height`` (down from the top end, up from the bottom)."""
    crossings = []
    for q in shape.pieces:
        for (x0, y0), (x1, y1), y_at in _monotone(q, 0):
            lo, hi = min(x0, x1), max(x0, x1)
            if lo - TOL <= rho <= hi + TOL and hi - lo > 1e-12:
                crossings.append(y_at(min(max(rho, lo), hi)))
            elif hi - lo <= 1e-12 and abs(rho - lo) <= TOL:
                crossings += [y0, y1]
    if top:
        below = [height - y for y in crossings if y < height - 1e-9]
    else:
        below = [y - height for y in crossings if y > height + 1e-9]
    return min(below, default=0.0)


def turned_across(shape: Shape, top: bool, by: float) -> bool:
    """Whether a revolution is whole across its axis ``by`` under one of its ends (a hair further in), out to where the
    hole in the middle of that end is: a cup's floor.

    >>> cup = Shape.of((0.0, 0.0), [(p, None, False) for p in ((5.0, 0.0), (5.0, 9.0), (3.0, 9.0), (3.0, 2.0),
    ...     (0.0, 2.0), (0.0, 0.0))])
    >>> turned_across(cup, True, 6.0), turned_across(cup, True, 7.0)
    (False, True)
    """
    end = turned_extremes(shape, top)
    if end is None:
        return False
    height = end[0] + (-1.0 if top else 1.0) * (by + 1e-7)
    out = sorted(x_at(height) for q in shape.pieces for (_, y0), (_, y1), x_at in _monotone(q, 1)
                 if (y0 > height) != (y1 > height))  # fmt: skip
    return len(out) > 1 and out[0] <= TOL and out[1] >= end[1] - TOL


def turned_depth(
    shape: Shape, top: bool, near: float, far: float, extra: float = 0.0
) -> tuple[float, float]:
    """The least and the most material under a revolution's end over distances ``near`` to ``far`` from the axis.

    The material at a distance is from the end along the line there to
    where it first leaves the outline. Between the pieces' ends and the
    arcs' turning points it changes along one piece, monotonically, so the
    least and the most are at the ends of those stretches: each is taken
    just inside its stretch (a billionth of it in, and more than ``TOL``, within
    which the line would meet the next piece's end: a flange's hub's edge on
    its disc, a stretch 1 mm long, held 4 mm of its 6: V2-stage4b-0c.md 3.5,
    revision 28, step 4's thirty-fifth part), where the line meets no
    corner and runs along no piece. Where the line runs right through (to
    the other end's height), ``extra`` is under it too (what the
    revolution stands on).
    """
    end = turned_extremes(shape, top)
    if end is None:
        return 0.0, 0.0
    height = end[0]
    near = max(near, end[1])  # none is under the hole in the middle of the end
    far = max(near, far)
    (_, lo), (_, hi) = shape.box()
    whole = hi - lo

    def total(rho: float) -> float:
        d = _down_from(shape, rho, height, top)
        return d + (extra if extra and d >= whole - 1e-9 else 0.0)

    critical = {near, far}
    for q in shape.pieces:
        for p in q.extremes():
            critical.add(p[0])
        if isinstance(q, Arc):
            critical.add(q.centre[0])
    at = sorted(rho for rho in critical if near <= rho <= far)
    if len(at) < 2 or at[-1] - at[0] <= 1e-12:
        depths = [total(near)]
    else:
        depths = []
        for a, b in pairwise(at):
            if b - a > 1e-12:
                step = min((b - a) / 2, max(1e-9 * (b - a), 4 * TOL))
                depths += [total(a + step), total(b - step)]
    return min(depths), max(depths)

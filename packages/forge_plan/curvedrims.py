"""The rounded (or bevelled) rim of a sharp-cornered cut's mouth on a ball or on a rod's side, as the sections the
definitions give it, taken from the part in one (V2-stage4.md, 5.14).

Where a wall's plane meets a ball, the round between them is the same all
round the line through the ball's centre square to the wall: turned about
that. Between a rod's side and a wall square to its axis it is the same all
round the axis, and a wall along the axis has the same section all along it.
So the mouth, its rim rounded, is where its walls' mouths, two by two, all
are: at a corner, where one wall's round runs into the next's. OpenCascade's
own fillets of such a rim, whose four rounds meet at four sharp corners, came
out crossing themselves on a ball without a word (a fuzz's slot right through
one, its rim rounded 2.5 mm), or were refused (V2-stage4b-0c.md 3.5, revision
28, step 4's seventy-ninth part).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .rims import Walls, rim_section

__all__ = ["CurvedFlares", "curved_flares"]

#: A section's point: how far from the ball's centre or the rod's axis, how far along the walls' way out; where the piece
#: to it is an arc, that arc's middle too.
Section = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class CurvedFlares:
    """What a rounding takes from round a mouth: its walls' mouths two by two, those to be turned (about the line along
    their way out through the ball's centre, or the rod's axis) and those to be pushed along the rod, and how far from
    the centre or the axis, the cut's way, all of it begins and ends."""

    turned: tuple[tuple[Walls, Section], ...]
    pushed: tuple[tuple[Walls, Section], ...]
    begin: float
    end: float


@dataclass(frozen=True)
class _End:
    """One wall's round: where the wall is (its way out), and where its round meets it and the face, with its middle."""

    far: float
    lower: tuple[float, float]
    foot: tuple[float, float]
    middle: tuple[float, float] | None


def curved_flares(walls: Sequence[Walls], size: float, bevel: bool, radius: float, side: bool,
                  deep: float) -> CurvedFlares | None:  # fmt: skip
    """The mouths of a cut's walls (``walls``: :func:`~forge_plan.rims.mouth_walls`, in the two ways across the cut)
    ``deep`` from its point, their rim rounded (``bevel``: bevelled) ``size``, on a ball ``radius`` round, or
    (``side``) on a rod's side, the first way across round it and the second along it. None where it isn't made so:
    walls at a slant to a rod, a round that doesn't fit, or one reaching under the cut's floor."""
    air = min(size, 0.5)
    turned: list[tuple[Walls, list[_End]]] = []
    pushed: list[tuple[Walls, list[_End]]] = []
    for two in walls:
        along = side and abs(two.normal[0]) > 1.0 - 1e-12  # its walls run along the rod
        if side and not along and abs(two.normal[1]) < 1.0 - 1e-12:
            return None
        fars = [two.half + two.middle] if two.one else [two.half + two.middle, two.half - two.middle]
        ends = [_end(far, size, bevel, radius, side and not along, deep) for far in fars]
        found = [end for end in ends if end is not None]
        if len(found) < len(ends):
            return None
        (pushed if along else turned).append((two, found))
    # Where all of it begins: under the lowest any round reaches, along the cut.
    if side:
        wide = max((end.foot[1] for _, ends in pushed for end in ends), default=0.0)
        low = [end.lower[0] for _, ends in pushed for end in ends]
        low += [_down(end.lower[0], wide) for _, ends in turned for end in ends]
    else:
        low = [_down(end.lower[0], max(abs(r) for r in two.run)) for two, ends in turned for end in ends]
    begin = min(low) - 0.1 * size
    if begin <= max(0.05 * radius, radius - deep):
        return None
    # Those turned go on well out past all the rest, each to a height of its own: their outsides, turned as far out about
    # axes across each other, nearly touch, and OpenCascade kept nothing, or all, of what is in both.
    past = radius + air
    return CurvedFlares(
        tuple((two, _section(ends, two, (0.9 - 0.05 * k) * begin, (1.5 + 0.1 * k) * radius, size))
              for k, (two, ends) in enumerate(turned)),
        tuple((two, _section(ends, two, begin, past, size)) for two, ends in pushed), begin, past)  # fmt: skip


def _end(far: float, size: float, bevel: bool, radius: float, straight: bool, deep: float) -> _End | None:
    """The round between a wall ``far`` out and a ball or a rod seen along its axis (a circle), or a rod's side seen
    square to its axis (``straight``: a line)."""
    if far <= 0.0:
        return None
    found = rim_section(far, (0.0, -1.0), min(deep, radius), size, bevel, None if straight else radius)
    if found is None:
        return None
    foot, lower = found[0], found[1]
    middle = None if len(lower) == 2 else (radius + lower[3], lower[2])
    return _End(far, (radius + lower[1], lower[0]), (radius + foot[1], foot[0]), middle)


def _down(from_centre: float, across: float) -> float:
    """How far along the cut's way a point ``from_centre`` away is, ``across`` to its side."""
    return math.sqrt(max(from_centre * from_centre - across * across, 0.0))


def _section(ends: Sequence[_End], two: Walls, low: float, high: float, size: float) -> Section:
    """Two walls' mouth (one's: straight on its other side), from ``low`` to ``high``: up its first wall from inside the
    cut's air, out round to the face and on straight up past it, and back the other way. (Not out along the ball's own
    radius: two such, turned about lines across each other, are cones with one point, whose lines OpenCascade missed
    half of.)"""

    def points(end: _End) -> list[tuple[float, ...]]:  # from inside to outside
        return [(low, end.far - 0.05 * size), end.lower, end.foot, (high, end.foot[1])]

    first: list[tuple[float, ...]] = points(ends[0])
    if ends[0].middle is not None:
        first[2] = (*first[2], *ends[0].middle)
    if two.one:
        back = two.half - two.middle
        return (*first, (high, -back), (low, -back))
    second: list[tuple[float, ...]] = [(p[0], -p[1]) for p in reversed(points(ends[1]))]
    if ends[1].middle is not None:
        r, h = ends[1].middle
        second[2] = (*second[2], r, -h)
    return (*first, *second)

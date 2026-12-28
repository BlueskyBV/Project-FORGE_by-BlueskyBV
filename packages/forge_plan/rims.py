"""A round cut's rim rounded (bevelled) by its section turned round the cut's axis (docs/V2-stage4.md, 5.14).

What a rounding of the rim of a hole or a round pocket takes from a flat
face, or from a ball's surface (the cut's axis is one of the ball's radii),
is the same all round it: the region between the round and the rim's
corner, seen in the half-plane from the axis, turned about it. OpenCascade
refuses the fillet of a rim nearly as wide as the ball, or gives a solid
that isn't valid, where cutting that ring from the part is a plain cut.

A pocket's rim whose corners are sharp, or a square-ended slot's, is
rounded so along each of its walls, and the rounds along two that meet run
on past the corner until they meet, along the line that halves it: what
they take, with the mouth itself, is where the two sections, each pushed
along the other wall and its round, lie in both (:func:`flared_section`).

The section is the corner's, between the face (a line, or the ball's circle)
and the cut's wall (straight down, or a countersink's cone), rounded as
:func:`forge_spec.outline.setbacks` rounds any corner of an outline, carried
a little out into the air past the face and the wall, so none of the ring's
faces lies along the part's.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from forge_numeric import scalar as fs
from forge_spec.outline import Arc, Line, Piece, Shape, setbacks

__all__ = ["flared_section", "rim_section"]

Point = tuple[float, float]

#: How far the section is carried into the air past the face and the wall at the least (mm).
_AIR = 0.05


def flared_section(half: float, size: float, bevel: bool, one: bool = False) -> list[Sequence[float]]:
    """The section, across it, of a sharp-cornered cut's mouth ``half`` either side of its middle, its rim rounded
    (``bevel``: bevelled) ``size``: from ``size`` down its walls, out along the round to the face, and a little up past
    it (each point how far across, how far up from the face; where the piece to it is an arc, that arc's middle too).
    ``one``: a wall on its + side alone, the section straight on its other."""
    out, s = half + size, size
    c = s * (1.0 - math.sqrt(0.5))
    right: Sequence[float] = (out, 0.0) if bevel else (out, 0.0, half + c, -c)
    if one:
        return [(-half, -s), (half, -s), right, (out, _AIR), (-half, _AIR), (-half, -s)]
    left: Sequence[float] = (-half, -s) if bevel else (-half, -s, -half - c, -c)
    return [(-half, -s), (half, -s), right, (out, _AIR), (-out, _AIR), (-out, 0.0), left]


@dataclass(frozen=True)
class Walls:
    """Two walls across from each other of a sharp-cornered cut's mouth, or one (``one``) with none across from it, in
    its face's two coordinates: the way square to them, ``middle`` far from its point the middle between them (a single
    one's section goes as far back from it as the mouth does), ``half`` either side of that, along ``run`` (from, to)."""

    normal: Point
    middle: float
    half: float
    run: tuple[float, float]
    one: bool = False


def mouth_walls(mouth: Shape, size: float) -> list[Walls] | None:
    """The walls of a convex mouth of lines alone, by twos where two are across from each other, each as long as the
    mouth with its rim rounded ``size`` reaches along it; None for any other mouth."""
    corners = [p.ends()[0] for p in mouth.pieces if isinstance(p, Line)]
    if len(corners) != len(mouth.pieces) or len(corners) < 3:
        return None
    if mouth.signed_area() < 0.0:
        corners.reverse()
    sides: list[tuple[Point, float]] = []  # each wall's way out, and how far out it is
    for a, b in zip(corners, [*corners[1:], corners[0]], strict=True):
        long = fs.hypot(b[0] - a[0], b[1] - a[1])
        n = ((b[1] - a[1]) / long, -(b[0] - a[0]) / long)
        far = max(n[0] * p[0] + n[1] * p[1] for p in corners)
        if far > n[0] * a[0] + n[1] * a[1] + 1e-9:
            return None  # not convex: some of it past this wall
        if not (sides and abs(sides[-1][0][0] - n[0]) + abs(sides[-1][0][1] - n[1]) < 1e-9):  # one wall, cut in two
            sides.append((n, far))
    found: list[Walls] = []
    left = list(sides)
    # How far the rim runs on past a corner: its rounding's edge there is its mouth's, every wall moved out.
    spread = max(_spread(sides[k - 1][0], sides[k][0]) for k in range(len(sides))) * size
    while left:
        n, far = left.pop(0)
        across = next((x for x in left if abs(x[0][0] + n[0]) + abs(x[0][1] + n[1]) < 1e-9), None)
        along = [-n[1] * p[0] + n[0] * p[1] for p in corners]
        run = (min(along) - spread, max(along) + spread)
        if across is not None:
            left.remove(across)
            back = across[1]
        else:
            back = -min(n[0] * p[0] + n[1] * p[1] for p in corners) + spread
        found.append(Walls(n, (far - back) / 2.0, (far + back) / 2.0, run, across is None))
    return found


def _spread(a: Point, b: Point) -> float:
    """How far from a corner between two walls (their ways out) the two lines one mm out from them meet."""
    return 1.0 / max(math.sqrt(max((1.0 + a[0] * b[0] + a[1] * b[1]) / 2.0, 0.0)), 1e-3)


def rim_section(radius: float, wall: Point, long: float, size: float, bevel: bool,
                ball: float | None) -> list[Sequence[float]] | None:  # fmt: skip
    """The section (each point a distance from the cut's axis, a height along its way out from its point on the face,
    and, where the piece to it is an arc, that arc's middle) of what a rounding (``bevel``: a bevel) of ``size`` takes
    from round a cut's mouth ``radius`` wide, its wall going in the way ``wall`` points for ``long`` mm: from a flat
    face, or a ball's surface ``ball`` in radius; None where it doesn't fit there."""
    if ball is None:
        corner = (radius, 0.0)
        face: Piece = Line((radius + 4 * size + 1.0, 0.0), corner)
    else:
        if radius >= ball:
            return None
        rise = math.sqrt(ball * ball - radius * radius) - ball
        corner = (radius, rise)
        at = fs.atan2(rise + ball, radius)
        face = Arc((0.0, -ball), ball, 0.0, at)
    down = (corner[0] + long * wall[0], corner[1] + long * wall[1])
    back = setbacks(face, Line(corner, down), size, bevel)
    if back is None or min(back) <= 0.0 or back[1] >= long or (ball is not None and back[0] >= ball * at):
        return None
    if ball is None:
        foot, up, sag = (radius + back[0], 0.0), (0.0, 1.0), 0.0
    else:
        s, c = fs.sincos(at - back[0] / ball)
        foot, up = (ball * c, ball * s - ball), (c, s)
        sag = ball * (1.0 - fs.cos(back[0] / ball / 2.0))
    lower = (corner[0] + back[1] * wall[0], corner[1] + back[1] * wall[1])
    inward = (wall[1], -wall[0])  # square to the wall, into the cut's air
    air = min(_AIR + 2.0 * sag, lower[0] / 2.0, radius / 2.0)
    if air <= 1.5 * sag:
        return None
    out_c = (corner[0] / ball, (corner[1] + ball) / ball) if ball is not None else up
    past = (corner[0] + air * (inward[0] + out_c[0]), corner[1] + air * (inward[1] + out_c[1]))
    section: list[Sequence[float]] = [foot]
    if bevel:
        section.append(lower)
    else:
        centre = (foot[0] - size * up[0], foot[1] - size * up[1])
        middle = ((foot[0] + lower[0]) / 2.0 - centre[0], (foot[1] + lower[1]) / 2.0 - centre[1])
        far = fs.hypot(*middle)
        section.append((*lower, centre[0] + size * middle[0] / far, centre[1] + size * middle[1] / far))
    section += [(lower[0] + air * inward[0], lower[1] + air * inward[1]), past,
                (foot[0] + air * up[0], foot[1] + air * up[1])]  # fmt: skip
    return section

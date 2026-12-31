"""The shapes and edges the oracle's kinds are made of (the ``oracle`` role's leaf: it imports neither the kinds' modules, but for the registry when asked, nor ``oracle.py``).

Moved from ``oracle.py`` at stage 4b.0b's step 3, unchanged but for each
kind's branch, which is its own module's, and what another kind publishes,
asked of the registry: a standing item's solid, a cut's, a rounding's
chains of edges, and the small geometry they are written with.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from forge_spec.draft import Choice, Counterbore, Countersink, Item
from forge_spec.values import Value
from numpy.typing import NDArray

from forge_checks import rounds
from forge_checks.convex import ConvexError, Pieces, convex_pieces
from forge_checks.csg import Inter, Minus, Node, Union, leaves
from forge_checks.outlines import Arc as OutlineArc
from forge_checks.outlines import Outline
from forge_checks.outlines import Segment as OutlineSegment
from forge_checks.place import (
    FLAT_AXES,
    Copy,
    Face,
    FlatFace,
    Hollow,
    Motion,
    Placed,
    PlaceError,
    RoundBall,
    RoundCone,
    RoundSide,
    direction_of,
    opposite,
    section_of,
    unit,
)
from forge_checks.shapes import (
    Ball,
    Complement,
    Disc,
    Frame,
    Frustum,
    Halfspace,
    Prism,
    Round,
    RoundRect,
    Shape2D,
    Solid,
)

if TYPE_CHECKING:
    from forge_checks.items.oracle.protocol import OracleKind
    from forge_checks.oracle import _Making


class Piece(StrEnum):
    """A side of an outline in a plane (:data:`Piece2`): a straight segment or an arc."""

    SEG = "seg"
    ARC = "arc"


Array = NDArray[np.float64]


Vec = tuple[float, float, float]


Vec3 = tuple[float, float, float]


class OracleError(ValueError):
    """The definitions don't give this spec's shape (for now)."""


# ----------------------------------------------------------------------
# Building the steps
# ----------------------------------------------------------------------
def _mm(value: object) -> float:
    if not isinstance(value, Value):
        raise OracleError(f"not a length: {value!r}")
    return value.made_in("mm")


def _choice(item: Item, name: str) -> str | None:
    value = item.get(name)
    return value.value if isinstance(value, Choice) else None


def _vec(v: Sequence[float] | Array) -> Vec:
    return (float(v[0]), float(v[1]), float(v[2]))


def _frame(
    origin: Sequence[float] | Array,
    first: Sequence[float] | Array,
    second: Sequence[float] | Array,
) -> Frame:
    """A frame from two axes across it; its third is their cross product."""
    u, v = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    w = np.cross(u, v)
    return Frame(_vec(origin), _vec(u), _vec(v), _vec(w))


def _axis(name: str) -> NDArray[np.float64]:
    return np.asarray(unit("+" + name), dtype=float)


def copy_axes(copy: Copy) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The two axes a copy's outline is drawn in: its face's, turned by the copy's ``place.turn`` where it has one."""
    assert copy.axes is not None
    first, second = _axis(copy.axes[0]), _axis(copy.axes[1])
    if copy.turn is None:
        return first, second
    c, s = copy.turn
    return c * first + s * second, -s * first + c * second


def _on_side(section: Node, side: RoundSide) -> Node:
    """A feature standing round a side: its section's prism, on the open side of the side's surface."""
    axis = Frame.along(side.start, unit("+" + side.axis))
    if side.outward:
        return Inter((section, Complement(Round(axis, side.radius))))
    return Inter((section, Round(axis, side.radius)))


def leaning_axes(copy: Copy) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """A leaning copy's own two axes across its direction (its face's, turned with it, then tilted with it about the line
    in the face square to its lean), and the cosine and sine of its tilt."""
    assert copy.lean is not None
    n, u = np.asarray(copy.direction, dtype=float), np.asarray(copy.lean, dtype=float)
    c = float(fv.matmul(u, n))
    s = math.sqrt(max(1.0 - c * c, 0.0))
    w = (u - c * n) / s  # its lean's way, in the face
    found = []
    for e in copy_axes(copy):
        along = float(fv.matmul(e, w))  # +1, -1 (along its lean) or 0 (across it)
        found.append(e if abs(along) < 0.5 else c * e - s * along * n)
    return found[0], found[1], c, s


def leaning_node(copy: Copy, outline: Shape2D, reach: float, height: float, into: bool) -> Node:
    """A leaning item's solid (place.md, "Leaning on the face"): its outline across its direction, from far enough back
    for its whole outline to be past its face's plane to ``height`` along it, kept on the face's open side (standing,
    ``into`` False) or within its material (a cut, ``into`` True, ``height`` its depth into it)."""
    first, second, c, s = leaning_axes(copy)
    frame = _frame(copy.point, first, second)
    u = np.asarray(copy.lean, dtype=float)
    sign = float(fv.matmul(np.asarray(frame.w), u))  # +1 or -1: the frame's third axis is its way, or back
    back = reach * s / c + 1.0  # far enough back that its whole outline is past the face's plane
    lo, hi = (-back, height) if not into else (-height, back)
    t0, t1 = sorted((sign * lo, sign * hi))
    n = np.asarray(copy.direction, dtype=float)
    keep = Halfspace(copy.point, tuple(float(x) for x in (n if into else -n)))  # type: ignore[arg-type]
    return Inter((Prism(frame, outline, t0, t1), keep))


def _standing_prism(
    copy: Copy, outline: Shape2D, height: float, face: Face | None
) -> Node:
    """A standing item's solid: its outline across its direction, from its point out to ``height``."""
    assert copy.axes is not None
    if copy.lean is not None and isinstance(outline, RoundRect):
        return leaning_node(copy, outline, fs.hypot(outline.h1, outline.h2), height, False)
    u = np.asarray(copy.direction, dtype=float)
    first, second = copy_axes(copy)
    frame = _frame(copy.point, first, second)
    sign = float(
        fv.matmul(np.asarray(frame.w), u)
    )  # +1 or -1: the frame's third axis is the way it grows, or back
    if isinstance(face, RoundSide):
        bottom = -face.radius if face.outward else 0.0
        t0, t1 = sorted((sign * bottom, sign * height))
        return _on_side(Prism(frame, outline, t0, t1), face)
    if isinstance(face, RoundBall):  # from the plane through its centre, outside the ball (item 3b's second step)
        t0, t1 = sorted((-sign * face.radius, sign * height))
        return Inter((Prism(frame, outline, t0, t1), Complement(Ball(face.centre, face.radius))))
    if isinstance(face, RoundCone):  # from as deep as its foot goes, outside the cone as it sees it (its third step)
        t0, t1 = sorted((-sign * copy.foot, sign * height))
        return Inter((Prism(frame, outline, t0, t1), Complement(cone_seen_upright(face, copy))))
    t0, t1 = sorted((0.0, sign * height))
    return Prism(frame, outline, t0, t1)


def carried_depth(copy: Copy, face: RoundSide | RoundBall | RoundCone) -> float:
    """How far behind its point what stands round a side, on a ball or on a cone is carried, as
    :func:`_standing_prism` carries a prism: to the plane through a rod's axis or a ball's centre, as deep as its foot
    goes on a cone; in a bore, nothing (the bore's wall is behind it all but the line it touches)."""
    if isinstance(face, RoundSide):
        return face.radius if face.outward else 0.0
    if isinstance(face, RoundBall):
        return face.radius
    return copy.foot


def outside_host(node: Node, copy: Copy, face: RoundSide | RoundBall | RoundCone) -> Node:
    """What of a solid is outside what it stands on round a side, on a ball or on a cone (a whole ball centred on its
    point: V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-third part), as :func:`_standing_prism` keeps a prism's."""
    if isinstance(face, RoundSide):
        return _on_side(node, face)
    if isinstance(face, RoundBall):
        return Inter((node, Complement(Ball(face.centre, face.radius))))
    return Inter((node, Complement(cone_seen_upright(face, copy))))


def convex_pieces_of(item: Item) -> Pieces:
    """An extrusion's outline, or a revolution's half outline, in convex pieces (:mod:`forge_checks.convex`)."""
    try:
        return convex_pieces(section_of(item))
    except (ConvexError, PlaceError) as e:
        raise OracleError(f"{item.id}: {e}") from None


def _together(added: Sequence[Node], taken: Sequence[Node]) -> Node:
    """The pieces an outline holds, less those it doesn't."""
    whole = added[0] if len(added) == 1 else Union(tuple(added))
    if not taken:
        return whole
    return Minus(whole, taken[0] if len(taken) == 1 else Union(tuple(taken)))


def _off_axis(p: tuple[float, float]) -> tuple[float, float]:
    """A point of a half outline: on the axis exactly where it is within a billionth of a millimetre of it."""
    return (0.0 if p[0] < 1e-9 else p[0], p[1])


def _round_bulge(centre: tuple[float, float], r: float, a: tuple[float, float],
                 outward: tuple[float, float]) -> tuple[tuple[float, float], ...]:  # fmt: skip
    """A convex polygon on the arc's side of a chord through ``a``, holding all the disc on that side, none across the axis.

    The square round the disc (a quarter of its radius and a millimetre
    wider), cut by the chord's line and by the axis: the disc meets it in
    the bulge alone, since the bulge is off the axis.
    """
    m = r * 1.25 + 1.0
    (cx, cy), (nx, ny) = centre, outward
    corners = [(cx + m, cy + m), (cx - m, cy + m), (cx - m, cy - m), (cx + m, cy - m)]

    def chord_side(p: tuple[float, float]) -> float:
        return (p[0] - a[0]) * nx + (p[1] - a[1]) * ny

    def off_axis(p: tuple[float, float]) -> float:
        return p[0]

    for keep in (chord_side, off_axis):
        cut: list[tuple[float, float]] = []
        for k, p in enumerate(corners):
            q = corners[(k + 1) % len(corners)]
            fp, fq = keep(p), keep(q)
            if fp >= 0:
                cut.append(p)
            if (fp < 0) != (fq < 0):
                t = fp / (fp - fq)
                cut.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        corners = cut
    found: list[tuple[float, float]] = []
    for p in map(_off_axis, corners):
        if not found or fs.dist(p, found[-1]) > 1e-9:
            found.append(p)
    if len(found) > 1 and fs.dist(found[0], found[-1]) <= 1e-9:
        found.pop()
    return tuple(found)


# --- Edges, as each kind's page names them --------------------------------
def _cyclic(k: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Two frame axes across axis ``k``, turning the right way round it."""
    e = np.eye(3)
    return e[(k + 1) % 3], e[(k + 2) % 3]


def _box_edge(
    lo: Vec, hi: Vec, f1: str, f2: str, inward: tuple[str, ...] = ()
) -> rounds.StraightEdge:
    """The edge of an axis-aligned box between faces ``f1`` and ``f2`` (a face in ``inward`` faces into the box: a hollow's wall)."""
    i1, i2 = "xyz".index(f1[1]), "xyz".index(f2[1])
    k = 3 - i1 - i2
    origin = [0.0, 0.0, 0.0]
    for i, f in ((i1, f1), (i2, f2)):
        origin[i] = hi[i] if f[0] == "+" else lo[i]
    origin[k] = lo[k]
    u, v = _cyclic(k)
    bounds = []
    for f in (f1, f2):
        n = np.asarray(unit(f), dtype=float) * (-1.0 if f in inward else 1.0)
        bounds.append(rounds.Line2((float(fv.matmul(n, u)), float(fv.matmul(n, v)))))
    along = np.eye(3)[k]
    return rounds.StraightEdge(
        _vec(origin), _vec(along), hi[k] - lo[k], _vec(u), _vec(v), bounds[0], bounds[1]
    )


def _prism_of(node: Node) -> Prism:
    found = next((leaf for leaf in leaves(node) if isinstance(leaf, Prism)), None)
    if found is None:
        raise OracleError("a body made of no prism has no straight edges")
    return found


def _whole_face(pairs: Sequence[tuple[str, str]]) -> str | None:
    """The face, if the edges are the four all round it."""
    if len(pairs) != 4:
        return None
    shared = set(pairs[0])
    for pair in pairs[1:]:
        shared &= set(pair)
    if len(shared) != 1:
        return None
    face = shared.pop()
    sides = {f for pair in pairs for f in pair} - {face}
    return face if len(sides) == 4 and all(f[1] != face[1] for f in sides) else None


def _wall(target: Item, making: _Making) -> float:
    from forge_checks.items.oracle import ORACLE

    shell = next(
        i
        for i in making.items.values()
        if ORACLE[i.kind].hollows and i.get("of") == target.id
    )
    return _mm(shell.get("thickness"))


def _inside(made: tuple[str, float], wall: float) -> tuple[str, float] | None:
    """A body's corner, rounded or bevelled, as its hollow has it a wall's thickness in; None where that is sharp."""
    kind, size = made
    less = size - wall if kind == rounds.Corner.FILLET else size - (2 - math.sqrt(2)) * wall
    return (kind, less) if less > 0 else None


def _hollow_loop(
    prism: Prism,
    hollow: Hollow,
    face: str,
    corners: Mapping[frozenset[str], tuple[str, float]],
    wall: float,
) -> rounds.Chain:
    """The inside edge of an open face's rim: round the hollow, where the walls end, its corners following the body's."""
    inner = {pair: left for pair, made in corners.items() if (left := _inside(made, wall)) is not None}
    lo, hi = list(hollow.lo), list(hollow.hi)
    k = "xyz".index(face[1])
    lo[k] = hi[k] = prism.hi[k] if face[0] == "+" else prism.lo[k]
    return _face_loop(lo, hi, face, inner, False)


def _across_at(
    side: OutlineSegment | OutlineArc, p: tuple[float, float]
) -> tuple[float, float]:
    """The line a side runs along at its point ``p``, as a unit vector (either way along it)."""
    if isinstance(side, OutlineSegment):
        return _unit2(side.b[0] - side.a[0], side.b[1] - side.a[1])
    out = _unit2(p[0] - side.centre[0], p[1] - side.centre[1])
    return -out[1], out[0]


def _outline_boundary(outline: Outline, side: OutlineSegment | OutlineArc, corner: tuple[float, float],
                      at: tuple[float, float], *, material: bool, axes: tuple[Array, Array] | None = None) -> rounds.Boundary:  # fmt: skip
    """A side of an outline as a boundary of the section across an edge at ``corner``: a line square to its normal away from the material (or, ``material`` False, towards it), or its circle.

    The section's coordinates are the outline's, less ``at``; or, given
    ``axes`` (the section's two axes, each as its components along the
    outline's two), along those.
    """
    if isinstance(side, OutlineSegment):
        other = side.b if fs.dist(side.a, corner) <= 1e-9 else side.a
        d = _unit2(other[0] - corner[0], other[1] - corner[1])
        normal = (d[1], -d[0])
        middle = ((side.a[0] + side.b[0]) / 2, (side.a[1] + side.b[1]) / 2)
        step = 1e-6 * max(1.0, fs.dist(side.a, side.b))
        if (
            outline.signed_distance(
                (middle[0] + step * normal[0], middle[1] + step * normal[1])
            )
            < 0
        ):
            normal = (-normal[0], -normal[1])  # it pointed into the material
        if not material:
            normal = (-normal[0], -normal[1])
        if axes is not None:
            normal = (
                float(fv.matmul(axes[0], normal)),
                float(fv.matmul(axes[1], normal)),
            )
        return rounds.Line2(normal)
    middle = side.at(side.start + side.sweep / 2)
    towards = _unit2(side.centre[0] - middle[0], side.centre[1] - middle[1])
    step = 1e-6 * max(1.0, side.radius)
    inside = (
        outline.signed_distance(
            (middle[0] + step * towards[0], middle[1] + step * towards[1])
        )
        < 0
    )
    centre = (side.centre[0] - at[0], side.centre[1] - at[1])
    if axes is not None:
        centre = (float(fv.matmul(axes[0], centre)), float(fv.matmul(axes[1], centre)))
    return rounds.Circle2(centre, side.radius, inside == material)


def _circle(
    frame: Frame, rho: float, z: float, b1: rounds.Boundary, b2: rounds.Boundary
) -> rounds.Chain:
    edge = rounds.RoundEdge(frame.origin, frame.w, frame.u, frame.v, rho, z, b1, b2)
    return rounds.Chain((edge,), closed=True, smooth=(True,))


def _unit2(x: float, y: float) -> tuple[float, float]:
    length = fs.hypot(x, y)
    return (x / length, y / length)


#: A side of an outline in a plane: ("seg", (x0, y0, x1, y1)) or ("arc", (cx, cy, r, start, sweep)).
Piece2 = tuple[str, tuple[float, ...]]


def _outline_chain(
    frame: Frame,
    pieces: Sequence[Piece2],
    z: float,
    sign: float,
    region_inside: bool,
    region_above: bool,
) -> rounds.Chain:
    """The edge all round an outline in a frame's (u, v) plane, at height ``z`` along its third axis.

    The face the edge runs along faces ``sign`` times the frame's third
    axis. The corner's region (the material, or the air an inside edge's
    rounding fills) is inside the outline or out of it, and on the side of
    the face it faces or behind it.
    """
    u, v, w = (np.asarray(x, dtype=float) for x in (frame.u, frame.v, frame.w))
    n_face = sign * w
    face_way = -1.0 if region_above else 1.0
    wall_way = 1.0 if region_inside else -1.0
    edges: list[rounds.Edge] = []
    kinds: list[str] = []
    for kind, data in pieces:
        if kind == "seg":
            x0, y0, x1, y1 = data
            length = fs.hypot(x1 - x0, y1 - y0)
            along = ((x1 - x0) * u + (y1 - y0) * v) / length
            out = ((y1 - y0) * u - (x1 - x0) * v) / length
            su = n_face
            sv = np.asarray(np.cross(along, su), dtype=np.float64)
            origin = frame.world(np.array([x0]), np.array([y0]), np.array([z]))[0]
            wall = wall_way * out
            edges.append(rounds.StraightEdge(_vec(origin), _vec(along), length, _vec(su), _vec(sv),
                                             rounds.Line2((face_way, 0.0)),
                                             rounds.Line2((float(fv.matmul(wall, su)), float(fv.matmul(wall, sv))))))  # fmt: skip
        else:
            cx, cy, r, start_, sweep = data
            centre = frame.world(np.array([cx]), np.array([cy]), np.array([z]))[0]
            edges.append(rounds.RoundEdge(_vec(centre), frame.w, frame.u, frame.v, r, 0.0,
                                          rounds.Line2((0.0, face_way * sign)), rounds.Line2((wall_way, 0.0)),
                                          start_, sweep))  # fmt: skip
        kinds.append(kind)
    n = len(edges)
    # An arc meets its neighbours along their own line: no corner there.
    smooth = tuple(
        kinds[i] == Piece.ARC or kinds[(i + 1) % n] == Piece.ARC for i in range(n)
    )
    return rounds.Chain(tuple(edges), closed=True, smooth=smooth)


def _corner_pieces(
    h1: float, h2: float, corners: Sequence[tuple[str, float] | None]
) -> list[Piece2]:
    """A rectangle's sides in turn, anticlockwise: each corner (by quadrant) sharp, rounded, or bevelled."""
    cut = [0.0 if c is None else c[1] for c in corners]
    d0, d1, d2, d3 = cut
    sides = (
        (h1 - d0, h2, -h1 + d1, h2),
        (-h1, h2 - d1, -h1, -h2 + d2),
        (-h1 + d2, -h2, h1 - d3, -h2),
        (h1, -h2 + d3, h1, h2 - d0),
    )
    found: list[Piece2] = []
    for k, (s1, s2) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        c = corners[k]
        if c is not None and c[0] == rounds.Corner.FILLET:
            r = c[1]
            found.append(
                ("arc", (s1 * (h1 - r), s2 * (h2 - r), r, k * math.pi / 2, math.pi / 2))
            )
        elif c is not None:
            before = sides[k - 1]
            found.append(("seg", (before[2], before[3], sides[k][0], sides[k][1])))
        x0, y0, x1, y1 = sides[k]
        if (x0, y0) != (x1, y1):
            found.append(("seg", sides[k]))
    return found


def _face_loop(
    lo: Sequence[float],
    hi: Sequence[float],
    face: str,
    corners: Mapping[frozenset[str], tuple[str, float]],
    region_inside: bool,
) -> rounds.Chain:
    """The edges all round an axis-aligned box's face, its corners as earlier roundings left them."""
    axis = face[1]
    a1, a2 = FLAT_AXES[axis]
    i1, i2, k = "xyz".index(a1), "xyz".index(a2), "xyz".index(axis)
    middle = [(lo[i] + hi[i]) / 2 for i in range(3)]
    middle[k] = hi[k] if face[0] == "+" else lo[k]
    frame = _frame(middle, _axis(a1), _axis(a2))
    sign = float(fv.matmul(np.asarray(frame.w), np.asarray(unit(face))))
    quadrant = [
        frozenset({s1 + a1, s2 + a2})
        for s1, s2 in (("+", "+"), ("-", "+"), ("-", "-"), ("+", "-"))
    ]
    pieces = _corner_pieces(
        (hi[i1] - lo[i1]) / 2, (hi[i2] - lo[i2]) / 2, [corners.get(q) for q in quadrant]
    )
    return _outline_chain(frame, pieces, 0.0, sign, region_inside, False)


def round_band(face: RoundSide | RoundBall | RoundCone, reach: float) -> Node:
    """What lies within ``reach`` of a round side's, a ball's or a cone's surface, where it is on the part (moved with
    its item): round a cone, between the cones ``reach`` out from its side and in from it, past its ends as far."""
    at = face.placed_frame
    if isinstance(face, RoundBall):
        inner = Ball(at.origin, max(face.radius - reach, 1e-9))
        return Inter((Ball(at.origin, face.radius + reach), Complement(inner)))
    if isinstance(face, RoundCone):
        axis = Frame.along(at.origin, at.n)
        grow, k = reach / face.lean[0], face.slope
        r0, r1 = face.start_radius - k * reach, face.end_radius + k * reach
        outer = Frustum(axis, -reach, face.length + reach, r0 + grow, r1 + grow)
        if max(r0, r1) - grow <= 1e-9:
            return outer
        # The cone ``reach`` in from its side: to its own point where it comes to one before its end (a pointed
        # cone's), not to the end as a blunter one.
        low, high, a, b = -reach, face.length + reach, r0 - grow, r1 - grow
        if b < 0.0:
            low, high, a, b = low, low + (high - low) * a / (a - b), a, 0.0
        elif a < 0.0:
            low, high, a, b = high - (high - low) * b / (b - a), high, 0.0, b
        return Inter((outer, Complement(Frustum(axis, low, high, a, b))))
    axis = Frame.along(at.origin, at.n)
    return Inter(
        (
            Round(axis, face.radius + reach),
            Complement(Round(axis, max(face.radius - reach, 1e-9))),
        )
    )


def _rim_band(
    item: Item, copy: Copy, face: Face, placed: Placed, size: float
) -> Node:
    """Round a mouth on a round side, a ball's surface (item 3b's second step), a cone's side (its third) or in a bore:
    no circle; the zone where its rounding must be."""
    if isinstance(face, FlatFace):
        raise OracleError(
            f"{item.id}: a cut starting inside a bore is on its round side"
        )
    reach = 4 * size
    sizes = {n: _mm(item.get(n)) for n in ("width", "length", "diameter", "across_flats") if item.get(n) is not None}
    if item.id in placed.diameters:
        # A hole's widest circle at its mouth, its counterbore's or its countersink's (a fuzz's rim of one counterbored
        # 8.2 mm across a bore of 4.23, on a ball, looked for round the bore: V2-stage4b-0c.md 3.5, revision 28, step
        # 4's seventy-eighth part).
        wider = [_mm(w.diameter) for w in (item.get("counterbore"), item.get("countersink"))
                 if isinstance(w, (Counterbore, Countersink))]  # fmt: skip
        radius = max(placed.diameters[item.id], *wider) / 2 if wider else placed.diameters[item.id] / 2
    elif "across_flats" in sizes:
        radius = sizes["across_flats"] / math.sqrt(3.0)  # to its corners
    elif len(sizes) == 2 and _choice(item, "ends") != "round":  # a box's corners
        radius = fs.hypot(*sizes.values()) / 2
    else:
        radius = max(sizes.values()) / 2
    # The rim's curve on the side (the ball, the cone) falls back from the
    # mouth's point, along the way the cut goes, by at most its sagitta over
    # the mouth (round a cone, at its narrowest under it, twice); and where two rounds meet past a corner of the mouth,
    # each its size square to its wall and run out over the ball, as far again as that falls away there (a pocket nearly
    # as wide as the ball, its corners' rounds meeting 5.7 mm from them, of 1.21: V2-stage4b-0c.md 3.5, revision 28,
    # step 4's eighty-fourth part).
    sag = _sag_under(face, copy, radius)
    if not isinstance(face, RoundCone) and (isinstance(face, RoundBall) or face.outward) and size < face.radius:
        out = min((radius + math.sqrt(2.0) * size) * face.radius / (face.radius - size), face.radius)
        sag = max(sag, _sag_under(face, copy, out) + size - reach)
    radius += reach
    u = np.asarray(copy.direction, dtype=float)
    near = Prism(
        Frame.along(_vec(np.asarray(copy.point) - u * (reach + sag)), u),
        Disc(radius),
        0.0,
        2 * (reach + sag),
    )
    return Inter((near, round_band(face, reach)))


def _sag_under(face: RoundSide | RoundBall | RoundCone, copy: Copy, radius: float) -> float:
    """How far a round side, a ball or a cone falls away under a mouth ``radius`` across from a copy's point, from the
    plane square to its direction there: round a cone, twice its circle's at its narrowest under the mouth."""
    if not isinstance(face, RoundCone):
        return face.radius - math.sqrt(max(face.radius * face.radius - radius * radius, 0.0))
    at = face.placed_frame
    lc, _ = face.lean
    along = sum((copy.point[k] - at.origin[k]) * at.n[k] for k in range(3)) - face.length / 2
    r = min(face.radius_at(along - radius * lc), face.radius_at(along + radius * lc)) / lc
    return 2 * (r - math.sqrt(max(r * r - radius * radius, 0.0)))


def cone_seen_upright(face: RoundCone, copy: Copy) -> Solid:
    """A cone as a copy standing on its side sees it from where it is placed upright, before it is moved (item 3b's
    third step): leaned back, against the copy's lean with the slope, about the copy's way round there. Turned about
    its axis, a cone is itself, so the rest of the copy's motion leaves it as it is."""
    from forge_checks.moved import moved_node

    frame = face.frame
    cone = Frustum(Frame.along(frame.origin, frame.n), 0.0, face.length, face.start_radius, face.end_radius)
    radial = copy.direction
    around = (frame.n[1] * radial[2] - frame.n[2] * radial[1], frame.n[2] * radial[0] - frame.n[0] * radial[2],
              frame.n[0] * radial[1] - frame.n[1] * radial[0])  # fmt: skip
    seen = moved_node(cone, Motion.about(copy.point, around, face.lean).inverse())
    assert isinstance(seen, Solid)  # a solid moved is a solid
    return seen


def standing_box(
    copy: Copy,
    first: float,
    second: float,
    height: float,
    face: Face | None,
) -> Node:
    """A box standing on a face: ``first`` and ``second`` along its copy's axes, ``height`` out of the face."""
    return _standing_prism(copy, RoundRect(first / 2, second / 2), height, face)


def rod_node(
    copy: Copy, face: Face | None, radius: float, height: float
) -> Node:
    """A cylinder's or a boss's solid: ``radius`` round its axis, ``height`` along it."""
    if copy.lean is not None:
        return leaning_node(copy, Disc(radius), radius, height, False)
    u = np.asarray(copy.direction, dtype=float)
    frame = Frame.along(copy.point, u)
    if isinstance(face, (RoundSide, RoundBall, RoundCone)):
        assert copy.axes is not None
        return _standing_prism(copy, Disc(radius), height, face)
    return Prism(frame, Disc(radius), 0.0, height)


def round_side_axes(copy: Copy, side: RoundSide) -> tuple[Array, Array]:
    """The axes of a flat-floored cut's outline round a side (slot.md, pocket.md, "Round a side"): its first round the
    side the way the side's frame's ``u`` goes there (the side's axis across its way out), its second along the axis;
    the plane they span touches the side along the line through its point, its way out their cross product."""
    a = np.asarray(side.placed_frame.n, dtype=float)
    return np.cross(a, np.asarray(copy.direction, dtype=float)), a


def round_side_prism(copy: Copy, side: RoundSide, outline: Shape2D) -> Node:
    """A flat-floored cut round a side, a keyway or a pocket (slot.md, pocket.md, "Round a side"): its outline on the
    plane touching the side along the line through its point, along :func:`round_side_axes`, from that plane in square
    to it to its depth (its frame's third axis out, so from ``-depth`` to ``-start`` along it)."""
    assert copy.span is not None
    start, depth = copy.span
    return Prism(_frame(copy.point, *round_side_axes(copy, side)), outline, -depth, -start)


def flat_cut_node(
    entry: OracleKind, item: Item, copy: Copy, face: Face
) -> Node:
    """What a slot or a pocket takes away: its outline (``entry``'s), from its mouth to its depth; on a ball's
    surface, from the plane touching it at its point (pocket.md, "On a ball's surface"; revision 28, step 4)."""
    assert copy.span is not None
    start, depth = copy.span
    inward = -np.asarray(copy.direction, dtype=float)
    assert isinstance(face, (FlatFace, RoundBall, RoundCone)) and copy.axes is not None
    first, second = copy_axes(copy)
    flat = _frame(copy.point, first, second)
    sign = float(fv.matmul(np.asarray(flat.w), inward))
    t0, t1 = sorted((sign * start, sign * depth))
    return Prism(flat, entry.outline(item, copy.axes), t0, t1)


def round_rim(
    item: Item, copy: Copy, which: str, placed: Placed, size: float
) -> tuple[list[rounds.Chain], bool, list[Node], Node | None] | None:
    """A cut's rim where it is cut round a side, on a ball's surface, or from inside a bore: bounded by a band round it;
    None on a flat face."""
    assert copy.host is not None and copy.span is not None
    face = placed.face(copy.host)
    fill = which == "bottom"
    if isinstance(face, (RoundSide, RoundBall, RoundCone)) or copy.span[0] < 0:
        return [], fill, [_rim_band(item, copy, face, placed, size)], None
    return None


def ball_rim(copy: Copy, face: Face | None, radius: float, wall: rounds.Boundary) -> rounds.Chain | None:
    """The rim of a round cut into a ball's or a dome's surface, along the ball's radius through its point: a circle on
    the ball, ``radius`` round its axis, between the ball's surface and the cut's ``wall`` there. None on any other
    face, leaning, or from inside."""
    if not isinstance(face, RoundBall) or copy.lean is not None or copy.span is None or copy.span[0] < 0:
        return None
    out = np.asarray(copy.direction, dtype=float)
    centre = np.asarray(copy.point, dtype=float) - face.radius * out
    if radius >= face.radius or float(fv.norm(centre - np.asarray(face.placed_frame.origin))) > 1e-6:
        return None
    return _circle(Frame.along(_vec(centre), out), radius, math.sqrt(face.radius * face.radius - radius * radius),
                   rounds.Circle2((0.0, 0.0), face.radius, True), wall)  # fmt: skip


def flat_cut_chains(
    entry: OracleKind, item: Item, copy: Copy, which: str, placed: Placed, size: float
) -> tuple[list[rounds.Chain], bool, list[Node], Node | None]:
    """A slot's or a pocket's rim (its mouth's edge, taking material away) or a pocket's floor's edge (filling the corner): round its outline (``entry``'s).

    Round a side its rim is bounded by a zone (:func:`round_rim`); its floor's edge is round its outline on its flat
    floor, its first axis round the side, its second along its axis (pocket.md, "Round a side"; as
    :func:`round_side_prism` makes it)."""
    assert copy.span is not None
    face = placed.face(copy.host) if copy.host is not None else None
    fill = which == "bottom"
    if copy.frame is not None and copy.local is not None and not isinstance(face, (RoundSide, RoundBall, RoundCone)):
        # On a flat face of what is moved (a pocket on the end of a boss standing round a side at an angle): found as
        # it is cut upright and moved with it (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part: a fuzz's
        # pocket's floor bevelled so, its edges found nowhere on the part).
        from forge_checks.moved import moved_chain

        chains, filled, zones, made = flat_cut_chains(entry, item, copy.local, which, placed, size)
        return [moved_chain(chain, copy.frame) for chain in chains], filled, zones, made
    n_f = np.asarray(copy.direction, dtype=float)
    axes = copy.axes or ("", "")
    if fill and isinstance(face, RoundSide) and copy.axes is None:
        flat = _frame(copy.point, *round_side_axes(copy, face))
        # Its first axis round the side (named by the axis a slot running round it runs along), its second its axis.
        runs = _choice(item, "along")
        axes = (runs if runs is not None and runs != face.axis else "", face.axis)
    elif fill and isinstance(face, (RoundBall, RoundCone)) and copy.frame is not None and copy.local is not None:
        # A pocket's floor's edge on a ball's surface or a cone's side: round its outline on its flat floor, as on a
        # face, found as at the ball's pole (the cone's frame axis) and moved with it (revision 28, step 4's
        # twenty-third and twenty-fourth parts); its rim is bounded by a zone.
        from forge_checks.moved import moved_chain

        chains, filled, zones, made = flat_cut_chains(entry, item, copy.local, which, placed, size)
        return [moved_chain(chain, copy.frame) for chain in chains], filled, zones, made
    else:
        found = None if fill and isinstance(face, (RoundBall, RoundCone)) else round_rim(item, copy, which, placed,
                                                                                         size)  # fmt: skip
        if found is not None:
            return found
        assert copy.axes is not None
        flat = _frame(copy.point, *copy_axes(copy))
    sign = float(fv.matmul(np.asarray(flat.w), n_f))
    depth = copy.span[1]
    z = -depth * sign if fill else 0.0
    return (
        [
            _outline_chain(
                flat, entry.outline(item, axes).pieces(), z, sign, fill, fill
            )
        ],
        fill,
        [],
        None,
    )


def box_chains(
    target: Item,
    copy: Copy,
    pairs: Sequence[tuple[str, str]],
    making: _Making,
    whole: Node,
    hollow: Hollow | None,
) -> tuple[list[rounds.Chain], list[tuple[rounds.Chain, frozenset[str]]]]:
    """A box-like body's edges a rounding names: all round one face, its corners as earlier roundings left them, or each edge alone (with a rim's inside edge where an open face meets the hollow's wall); and each single edge with its two faces.

    A turned one's, or one's on a turned item's face, are found as with it
    upright and unturned (:func:`forge_checks.oracle._edge_chains`), then
    moved onto the part with it (edges.md, "A turned item's edges").
    """
    if copy.lean is not None:
        raise OracleError(f"{target.id} leans on its face: its edges aren't rounded, for now")
    assert copy.turn is None and copy.frame is None, "found as it stands upright and unturned (_edge_chains)"
    key = (target.id, copy.index)
    chains: list[rounds.Chain] = []
    single: list[tuple[rounds.Chain, frozenset[str]]] = []
    prism = _prism_of(whole)
    face = _whole_face(pairs)
    corners = {} if face is None else making.corners_at(key, face)
    if face is not None:
        # All round one face: its corners as earlier roundings of the body's own edges left them.
        chains.append(_face_loop(prism.lo, prism.hi, face, corners, True))
        if hollow is not None and face in hollow.open:
            chains.append(
                _hollow_loop(prism, hollow, face, corners, _wall(target, making))
            )
    else:
        made = making.corners.get(key, {})
        round_corners, alone = _run_together(prism.lo, prism.hi, pairs, made)
        for edges, faces in round_corners:
            chains.append(edges)
            single += [(rounds.Chain((edge,)), pair) for edge, pair in zip(edges.edges, faces, strict=True) if pair is not None]
        for f1, f2 in alone:
            chain = rounds.Chain((_box_edge(prism.lo, prism.hi, f1, f2),))
            chains.append(chain)
            single.append((chain, frozenset({f1, f2})))
        # Of each open face, its rim's inside edges but those that follow the hollow's own round corners, found here.
        rims: dict[str, list[tuple[str, str]]] = {}
        for opened in sorted(hollow.open) if hollow is not None and made else ():
            assert hollow is not None
            wall = _wall(target, making)
            inner = {(pair, end): left for (pair, end), how in made.items()
                     if end == opened and (left := _inside(how, wall)) is not None}  # fmt: skip
            lo, hi = _rim_box(prism, hollow, opened)
            along, rims[opened] = _run_together(
                lo, hi, [pair for pair in pairs if opened in pair and not {*pair} <= hollow.open], inner, True)
            chains += [edges for edges, _ in along]
        for f1, f2 in pairs:
            if (
                hollow is not None
                and hollow.open & {f1, f2}
                and not {f1, f2} <= hollow.open
            ):
                # A rim's inside edge, where the open face meets the hollow's wall.
                side = f2 if f1 in hollow.open else f1
                opened = f1 if side == f2 else f2
                if opened in rims and (f1, f2) not in rims[opened]:
                    continue
                lo, hi = _rim_box(prism, hollow, opened)
                chains.append(rounds.Chain((_box_edge(lo, hi, opened, side, (side,)),)))
    return chains, single


def _rim_box(prism: Prism, hollow: Hollow, opened: str) -> tuple[Vec, Vec]:
    """The box of a hollow, as deep as the open face its rim is on: flat in it."""
    lo, hi = list(hollow.lo), list(hollow.hi)
    i = "xyz".index(opened[1])
    lo[i] = hi[i] = prism.hi[i] if opened[0] == "+" else prism.lo[i]
    return _vec(lo), _vec(hi)


def _run_together(
    lo: Vec,
    hi: Vec,
    pairs: Sequence[tuple[str, str]],
    made: Mapping[tuple[frozenset[str], str], tuple[str, float]],
    inward: bool = False,
) -> tuple[list[tuple[rounds.Chain, list[frozenset[str] | None]]], list[tuple[str, str]]]:
    """Of a box's edges named, not all of those round a face: those that run on into each other round a corner an earlier
    rounding or bevel made (edges.md), as chains, each edge up to where that corner begins, then the corner's own, then
    the next (each chain with its edges' two faces, None for a corner's own); and the others, alone.

    ``made``: how the box's edges were rounded, by their two faces and the face at the end they are rounded up to. An
    edge ends at a face; on each of its own two, the corner there, between the other and the face it ends at, may be
    rounded. Where both are, neither runs on: the two roundings met there. ``inward``: a hollow's, whose walls face into it
    (the inside of an open face's rim)."""
    named = {frozenset(pair): pair for pair in pairs}

    def next_of(edge: frozenset[str], end: str) -> tuple[str, frozenset[str], tuple[str, float]] | None:
        """Past ``edge``'s end at the face ``end``: the face the corner there is seen on, the edge beyond it, and how the corner was made."""
        there = [(on, frozenset({on, end}), made[(frozenset({wall, end}), on)]) for on in edge for wall in edge - {on}
                 if (frozenset({wall, end}), on) in made]  # fmt: skip
        return there[0] if len(there) == 1 and there[0][1] in named else None

    def ends(edge: frozenset[str]) -> tuple[str, str]:
        axis = next(iter({*"xyz"} - {face[1] for face in edge}))
        return "-" + axis, "+" + axis

    # Each chain from an edge nothing named runs into, or round again to where it began.
    chains: list[tuple[rounds.Chain, list[frozenset[str] | None]]] = []
    left = [frozenset(pair) for pair in pairs]
    free = [e for e in left if sum(next_of(e, end) is not None for end in ends(e)) == 1]
    ringed = [e for e in left if sum(next_of(e, end) is not None for end in ends(e)) == 2]
    done: set[frozenset[str]] = set()
    for start in [*free, *ringed]:
        if start in done:
            continue
        begin = next(end for end in ends(start) if next_of(start, end) is None) if start in free else ends(start)[0]
        done.add(start)
        walked: list[tuple[frozenset[str], str]] = [(start, begin)]  # each edge, and the face at the end it starts from
        corners: list[tuple[str, frozenset[str], str, tuple[str, float]]] = []
        while True:
            edge, here = walked[-1]
            far = opposite(here)
            beyond = next_of(edge, far)
            if beyond is None:
                break
            on, after, how = beyond
            (wall,) = edge - {on}
            corners.append((on, frozenset({wall, far}), wall, how))
            if after in done:
                break  # round again
            done.add(after)
            walked.append((after, wall))
        chains.append(_corner_chain(lo, hi, walked, corners, inward))
    return chains, [named[e] for e in left if e not in done]


def _corner_chain(
    lo: Vec,
    hi: Vec,
    walked: Sequence[tuple[frozenset[str], str]],
    corners: Sequence[tuple[str, frozenset[str], str, tuple[str, float]]],
    inward: bool,
) -> tuple[rounds.Chain, list[frozenset[str] | None]]:
    """A box's edges in turn (each its two faces and the face at the end it is walked from), and between them, on the face
    each says, the corners' own: a round's quarter circle, or a bevel's edge (:func:`_run_together`)."""
    closed = len(corners) == len(walked)
    out_way = -1.0 if inward else 1.0

    def at(face: str) -> float:
        return hi["xyz".index(face[1])] if face[0] == "+" else lo["xyz".index(face[1])]

    def straight(a: Array, b: Array, f1: Array, f2: Array) -> rounds.StraightEdge:
        long = float(fv.norm(b - a))
        along = (b - a) / long
        u = f1
        v = np.asarray(np.cross(along, u), dtype=np.float64)
        return rounds.StraightEdge(_vec(a), _vec(along), long, _vec(u), _vec(v), rounds.Line2((1.0, 0.0)),
                                   rounds.Line2((float(fv.matmul(f2, u)), float(fv.matmul(f2, v)))))  # fmt: skip

    def way(face: str) -> Array:
        return np.asarray(unit(face), dtype=np.float64)

    edges: list[rounds.Edge] = []
    faces: list[frozenset[str] | None] = []
    smooth: list[bool] = []
    n = len(walked)
    for i, (edge, here) in enumerate(walked):
        before = corners[i - 1][3][1] if i > 0 or closed else 0.0
        after = corners[i][3][1] if i < len(corners) else 0.0
        k = "xyz".index(here[1])
        a, b = np.zeros(3), np.zeros(3)
        for face in edge:
            a["xyz".index(face[1])] = b["xyz".index(face[1])] = at(face)
        on = corners[i][0] if i < len(corners) else corners[i - 1][0]
        (wall,) = edge - {on}
        a[k], b[k] = at(here), at(opposite(here))
        a, b = a - before * way(here), b + after * way(here)
        if float(fv.norm(b - a)) > 1e-9 and float(fv.matmul(b - a, way(here))) < 0.0:
            edges.append(straight(a, b, way(on), out_way * way(wall)))
            faces.append(edge)
            smooth.append(i < len(corners) and corners[i][3][0] == rounds.Corner.FILLET)
        if i >= len(corners):
            continue
        face, corner, first, (kind, size) = corners[i]
        (second,) = corner - {first}
        point = np.zeros(3)
        for f in (face, first, second):
            point["xyz".index(f[1])] = at(f)
        d1, d2, up = way(first), way(second), way(face)
        if kind == rounds.Corner.FILLET:
            w = np.asarray(np.cross(d1, d2), dtype=np.float64)
            edges.append(rounds.RoundEdge(_vec(point - size * (d1 + d2)), _vec(w), _vec(d1), _vec(d2), size, 0.0,
                                          rounds.Line2((0.0, float(fv.matmul(up, w)))), rounds.Line2((out_way, 0.0)),
                                          0.0, math.pi / 2))  # fmt: skip
        else:
            out = out_way * (d1 + d2) / math.sqrt(2.0)
            edges.append(straight(point - size * d2, point - size * d1, up, out))
        faces.append(None)
        smooth.append(kind == rounds.Corner.FILLET)
    if n and not closed:
        smooth = smooth[: len(edges) - 1]
    return rounds.Chain(tuple(edges), closed=closed, smooth=tuple(smooth)), faces


def _rim_chains(
    target: Item,
    copy: Copy,
    pairs: tuple[tuple[str, str], ...],
    hollow: Hollow | None,
    placed: Placed,
    r0: float,
    r1: float,
    length: float,
) -> list[rounds.Chain]:
    """A round body's rims: each end's edge with its side or its bore, a circle round the axis; ``r0`` its radius at its base, ``r1`` at its far end, ``length`` along its axis."""
    from forge_checks.items.oracle import ORACLE

    u = np.asarray(copy.direction, dtype=float)
    frame = Frame.along(copy.point, u)
    slope = _unit2(length, -(r1 - r0))
    found = []
    for end, side in pairs:
        z, radius, sign = (length, r1, 1.0) if end == "+end" else (0.0, r0, -1.0)
        if side == "bore":
            radius = _mm(target.get("inner_diameter")) / 2
            wall: rounds.Boundary = rounds.Line2((-1.0, 0.0))
        else:
            wall = rounds.Line2(slope)
        found.append(_circle(frame, radius, z, rounds.Line2((0.0, sign)), wall))
        if hollow is not None and end in hollow.open and side == "side":
            # The rim's inside edge, on the hollow's wall.
            inner = ORACLE[target.kind].hollow(target, copy, placed)
            assert isinstance(inner, Prism) and isinstance(inner.shape, Disc)
            found.append(
                _circle(
                    frame,
                    inner.shape.r,
                    z,
                    rounds.Line2((0.0, sign)),
                    rounds.Line2((-1.0, 0.0)),
                )
            )
    return found


def round_footprint(copy: Copy, radius: float, side: rounds.Boundary) -> rounds.Chain:
    """The corner round a round item's foot (``radius`` round its axis, its side ``side``), in the air above the face and outside the item."""
    g = np.asarray(copy.direction, dtype=float)
    frame = Frame.along(copy.point, g)
    return _circle(frame, radius, 0.0, rounds.Line2((0.0, -1.0)), side)


def box_footprint(
    copy: Copy, corners: Mapping[frozenset[str], tuple[str, float]]
) -> rounds.Chain:
    """The corner round a box-like item's foot, in the air above the face and outside the item."""
    assert copy.lo is not None and copy.hi is not None
    up = direction_of(copy.direction)
    assert up is not None
    # Its foot: round the face of its box it stands with, its corners as its own roundings left them;
    # the air beside it, on the host's side of that face.
    return _face_loop(copy.lo, copy.hi, opposite(up), corners, False)

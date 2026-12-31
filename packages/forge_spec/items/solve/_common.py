"""What the placement solver's kinds share (the ``solve`` role's leaf: it imports neither the kinds' modules, but for the registry when asked, nor ``placement.py``).

Moved from ``placement.py`` at stage 4b.0b's step 3, unchanged: reading an
item's values, routing a problem by what it rests on, directions in the
frame, a box's and a round body's bounds and faces; and the parts of
placing a profiled body and hollowing a body several kinds share.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs

from forge_spec.draft import (
    Choice,
    Counterbore,
    Countersink,
    Item,
    Place,
    Profile,
    Start,
    UpTo,
)
from forge_spec.edge_names import by_faces, faces_of
from forge_spec.ends import ThroughAll, ThroughEverything, end_of
from forge_spec.frames import Frame, cos_sin
from forge_spec.geometry import (
    EPS,
    BallFace,
    ConeFace,
    FlatFace,
    SideFace,
    Source,
    Taper,
    Vec,
)
from forge_spec.outline import Shape
from forge_spec.schema import DIRECTIONS, FACE_AXES
from forge_spec.values import Count, Value
from forge_spec.values import Source as ValueSource

if TYPE_CHECKING:
    from forge_spec.placement import Instance, Layout

_INDEX = {"x": 0, "y": 1, "z": 2}


Face = FlatFace | SideFace | BallFace | ConeFace


def _dir(direction: str) -> Vec:
    sign = 1.0 if direction[0] == "+" else -1.0
    v = [0.0, 0.0, 0.0]
    v[_INDEX[direction[1]]] = sign
    return (v[0], v[1], v[2])


def _add(a: Vec, b: Vec, scale: float = 1.0) -> Vec:
    return (a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale)


def _opposite(direction: str) -> str:
    return ("-" if direction[0] == "+" else "+") + direction[1]


def in_box(copy: Instance, p: Vec) -> bool:
    """Whether a point lies strictly inside the box round a copy (a box's own, upright and unturned)."""
    lo, hi = copy.lo, copy.hi
    return lo is not None and hi is not None and all(lo[k] + EPS < p[k] < hi[k] - EPS for k in range(3))


def in_rod(copy: Instance, p: Vec, length: float, outer: float, inner: float = 0.0, top: float | None = None) -> bool:
    """Whether a point lies strictly inside a copy of a round body along its way up from its base's centre: ``outer``
    its radius there, tapering to ``top`` at its far end (a cone's), as long as ``length``; a ring's wall outside
    ``inner`` (a tube's); a solid one's along its axis too (V2-stage4b-0c.md 3.5, revision 28, step 4's
    fifty-seventh part: a post on a dome's flat face within a rod standing round it, its middle on the rod's axis)."""
    o, n = copy.origin, copy.normal
    d = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
    t = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
    if not EPS < t < length - EPS:
        return False
    radial = fs.hypot(d[0] - t * n[0], d[1] - t * n[1], d[2] - t * n[2])
    if top is not None:
        outer += (top - outer) * t / length
    return (inner <= 0.0 or inner + EPS < radial) and radial < outer - EPS


def box_edges(which: str, up: str, bottom: bool) -> list[tuple[str, str]]:
    """A box's edges ``which`` (a block's, a post's, a rib's, a tab's), each as the two faces it lies between (edges.md):
    its vertical edges between its sides, its top edges between the face it rises to and each side; ``bottom``, its
    bottom edges too, and all twelve (a block's: what stands on a face has none there, but its joint). Those named one
    by one, as they are named (schema 1.17)."""
    if by_faces(which):
        return list(faces_of(which))
    down = _opposite(up)
    sides = [d for d in DIRECTIONS if d[1] != up[1]]
    vertical = [(a, b) for n, a in enumerate(sides) for b in sides[n + 1 :] if a[1] != b[1]]
    sets = {"vertical": vertical, "top": [(up, s) for s in sides]}
    if bottom:
        sets["bottom"] = [(down, s) for s in sides]
        sets["all"] = sets["vertical"] + sets["top"] + sets["bottom"]
    return sets.get(which, [])


def _direction_of(vector: Vec) -> str | None:
    for direction in DIRECTIONS:
        if all(abs(a - b) < 1e-9 for a, b in zip(vector, _dir(direction), strict=True)):
            return direction
    return None


def mm(value: Value) -> float:
    """A size as it is made, in mm: the middle of its tolerance (:attr:`~forge_spec.values.Value.made`)."""
    return value.made_in("mm")


def degrees(value: Value) -> float:
    """An angle as it is made, in degrees: the middle of its tolerance."""
    return value.made_in("deg")


def _assumed(value: object) -> bool:
    provenance = getattr(value, "provenance", None)
    return getattr(provenance, "source", None) is ValueSource.ASSUMED


#: Said of a problem sent back to the writer because a value it assumed causes it.
_RESTS_ON_AN_ASSUMPTION = " (it rests on an assumed value: choose one that fits)"


def route(kind: str, values: Iterable[object]) -> str:
    """Where a problem goes, given the values it rests on.

    A question or a CAN'T that rests on an assumed value goes back to the
    spec writer as a fault: it chose the value, so it chooses again.
    """
    if kind in ("cant", "question") and any(_assumed(v) for v in values):
        return "fault"
    return kind


# ----------------------------------------------------------------------
# Reading items
# ----------------------------------------------------------------------
def _length_of(item: Item, name: str) -> float | None:
    value = item.get(name)
    return mm(value) if isinstance(value, Value) else None


def _size(item: Item, name: str) -> float:
    return _length_of(item, name) or 0.0


def _choice_of(item: Item, name: str) -> str | None:
    value = item.get(name)
    return value.value if isinstance(value, Choice) else None


def runs_along(item: Item, name: str, axes: tuple[str, str]) -> str | None:
    """What an item runs along (a slot's or a rib's ``along``, a tab's ``thickness_along``) on a face whose axes are
    ``axes``, by the part's names: a face's own ``u`` or ``v``, kept so where copies of the face it is on name it
    otherwise each (the ends of pegs round a rod's side: placement._runs_kept), is the face's first or second."""
    value = _choice_of(item, name)
    return axes[0] if value == "u" else axes[1] if value == "v" else value


def _count_of(item: Item) -> int | None:
    value = item.get("count")
    return value.n if isinstance(value, Count) else None


def _place_of(item: Item) -> Place | None:
    place = item.get("place")
    return place if isinstance(place, Place) else None


def _is_through(item: Item) -> bool:
    """Whether a cut goes through: the material under its face, or everything behind its mouth (item 2b's first step)."""
    return isinstance(end_of(item), (ThroughAll, ThroughEverything))


def _flatten(value: object) -> list[object]:
    if isinstance(value, Counterbore):
        return [value.diameter, value.depth]
    if isinstance(value, Countersink):
        return [value.diameter, value.angle]
    if isinstance(value, UpTo):  # up to a face (item 2b's first step): where it says so, and its offset
        return [value, *([value.offset] if value.offset is not None else [])]
    if isinstance(value, Start):  # where it starts, off its face (schema 1.16): its offset
        return [value.offset]
    return [value]


def _item_values(item: Item, *names: str) -> list[object]:
    found: list[object] = []
    for name in names:
        found += _flatten(item.get(name))
    return found


def _profile_shape(item: Item) -> Shape | None:
    """An extrusion's outline, or a revolution's half outline, as the solver reasons with it."""
    profile = item.get("profile")
    return Shape.of_profile(profile) if isinstance(profile, Profile) else None


# ----------------------------------------------------------------------
# Faces of placed items
# ----------------------------------------------------------------------
def _box_faces(
    lo: Vec, hi: Vec, item_id: str, fields: Mapping[str, str]
) -> dict[str, Face]:
    """A box's six faces; ``fields`` names the item's field for its size along each axis."""
    faces: dict[str, Face] = {}
    for direction, (a1, a2) in FACE_AXES.items():
        k = _INDEX[direction[1]]
        centre = [(lo[i] + hi[i]) / 2 for i in range(3)]
        centre[k] = hi[k] if direction[0] == "+" else lo[k]
        half = (
            (hi[_INDEX[a1]] - lo[_INDEX[a1]]) / 2,
            (hi[_INDEX[a2]] - lo[_INDEX[a2]]) / 2,
        )

        def along(axis: str) -> tuple[Source, ...]:
            return ((item_id, fields[axis]),) if axis in fields else ()

        faces[direction] = FlatFace(
            direction, (centre[0], centre[1], centre[2]), direction, (a1, a2), "rect", half, 0.0,
            hi[k] - lo[k], axis_sources=(along(a1), along(a2)), depth_sources=along(direction[1]),
        )  # fmt: skip
    return faces


def _round_faces(item: Item, base: Vec, up: str, length: float, outer_r: float,
                 top_r: float | None = None, inner_r: float = 0.0) -> dict[str, Face]:  # fmt: skip
    """A round body's ends and side: a cylinder, tube, boss or cone."""
    axis = up[1]
    top = _add(base, _dir(up), length)
    down = _opposite(up)
    a1, a2 = FACE_AXES[up]
    shape = "annulus" if inner_r > 0 else "disc"
    top_radius = outer_r if top_r is None else top_r
    diameters = tuple(
        (item.id, n)
        for n in (
            "diameter",
            "outer_diameter",
            "inner_diameter",
            "base_diameter",
            "top_diameter",
        )
        if item.get(n) is not None
    )
    lengths = tuple(
        (item.id, n) for n in ("length", "height") if item.get(n) is not None
    )
    cone = top_r is not None and abs(top_radius - outer_r) > EPS
    both = (diameters, diameters)
    faces: dict[str, Face] = {}
    if top_radius > EPS:
        model = (
            Taper(outer_r, top_radius, length)
            if cone and top_radius > outer_r
            else None
        )
        faces["+end"] = FlatFace("+end", top, up, (a1, a2), shape, (top_radius, top_radius), inner_r, length, well=length,
                                 depth_model=model, axis_sources=both, depth_sources=lengths + (diameters if cone else ()))  # fmt: skip
    model = (
        Taper(top_radius, outer_r, length) if cone and outer_r > top_radius else None
    )
    faces["-end"] = FlatFace("-end", base, down, (a1, a2), shape, (outer_r, outer_r), inner_r, length, well=length,
                             depth_model=model, axis_sources=both, depth_sources=lengths + (diameters if cone else ()))  # fmt: skip
    start = base if up[0] == "+" else top
    if not cone:
        wall = (outer_r - inner_r) if inner_r > 0 else 2 * outer_r
        faces["side"] = SideFace("side", axis, start, length, outer_r, True, wall,
                                 radius_sources=diameters, length_sources=lengths, depth_sources=diameters)  # fmt: skip
    if inner_r > 0:
        faces["bore"] = SideFace("bore", axis, start, length, inner_r, False, outer_r - inner_r,
                                 radius_sources=diameters, length_sources=lengths, depth_sources=diameters)  # fmt: skip
    return faces


def _bounds_round(base: Vec, up: str, length: float, radius: float) -> tuple[Vec, Vec]:
    top = _add(base, _dir(up), length)
    lo, hi = [0.0] * 3, [0.0] * 3
    k = _INDEX[up[1]]
    for i in range(3):
        if i == k:
            lo[i], hi[i] = min(base[i], top[i]), max(base[i], top[i])
        else:
            lo[i], hi[i] = base[i] - radius, base[i] + radius
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def _bounds_box(
    base: Vec, up: str, along: Mapping[str, float], height: float
) -> tuple[Vec, Vec]:
    """Bounds of a box whose base centre is ``base``, growing ``height`` along ``up``."""
    lo, hi = list(base), list(base)
    for axis, size in along.items():
        k = _INDEX[axis]
        lo[k], hi[k] = base[k] - size / 2, base[k] + size / 2
    k = _INDEX[up[1]]
    end = base[k] + height * (1 if up[0] == "+" else -1)
    lo[k], hi[k] = min(base[k], end), max(base[k], end)
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


def _with(face: Face, **changes: object) -> Face:
    return replace(face, **changes)  # type: ignore[arg-type]


def _oriented(
    axes: tuple[str, str], along: str | None, long: float, short: float
) -> tuple[float, float]:
    """A long and a short half size in a face's two axes: the long along ``along`` (a face's own ``u``, its first:
    :func:`runs_along`)."""
    return (long, short) if along in (axes[0], "u") else (short, long)


#: How a profiled body's flat ends are made: given its outline, a point at (u, v, height), the faces to fill, its
#: sources, the way down, and its outline's box; the two corners of its bounds.
Ends = Callable[
    [
        Shape,
        Callable[[float, float, float], Vec],
        dict[str, "Face"],
        tuple[tuple[str, str], ...],
        str,
        tuple[float, float],
        tuple[float, float],
    ],
    tuple[Vec, Vec],
]


@dataclass(frozen=True)
class Hollowing:
    """A shell's hollowing of one body, as the solver reads the shell: what each hollowable kind's own hollow is made from."""

    shell: Item
    shell_at: str
    thickness: float
    floor: float
    thickness_value: object
    floor_value: object
    open_faces: frozenset[str]
    walls: tuple[tuple[str, str], ...]

    def wall(self, name: str, opposite: str) -> float:
        """A wall's thickness: none where the face is open; the floor's opposite an opening."""
        if name in self.open_faces:
            return 0.0
        return self.floor if opposite in self.open_faces else self.thickness


def uneven_roundings(item: Item, layout: Layout, walls: Mapping[str, float],
                     pairs: Callable[[str], list[tuple[str, str]]]) -> None:  # fmt: skip
    """A rounding or a chamfer of a hollowed body's edge between two walls of different thickness (a floor thicker or
    thinner than the walls it meets): the hollow there is what the walls' distances leave (shell.md), which Forge
    doesn't make yet. Said before anything is built, not found when the hollow is (each kind's ``pairs``: the faces an
    edge set's edges lie between; ``walls``: each closed face's wall, none where open)."""
    from forge_spec.draft import EdgeSet
    from forge_spec.problems import pointer

    for n, other in enumerate(layout.items.values()):
        edges = other.get("edges")
        if not isinstance(edges, EdgeSet) or edges.of != item.id:
            continue
        for a, b in pairs(edges.which):
            wa, wb = walls.get(a, 0.0), walls.get(b, 0.0)
            if wa > 0.0 and wb > 0.0 and abs(wa - wb) > EPS:
                layout.issue("unable", pointer("items", n, "edges"),
                             f"Forge doesn't yet round or bevel an edge where walls of different thickness meet: "
                             f"{item.id}'s {a}-{b} edge, between {wa:g} and {wb:g} mm walls (the hollow there is what "
                             "their distances leave)")  # fmt: skip
                break
    _rim_runs_on(item, layout, walls, pairs)


def _rim_runs_on(item: Item, layout: Layout, walls: Mapping[str, float],
                 pairs: Callable[[str], list[tuple[str, str]]]) -> None:  # fmt: skip
    """A rounding or a chamfer of a hollowed body's edge bordering an open face (made after the hollow, round the rim:
    frame.md, "The order"), where an edge it meets there, not bordering it, is rounded before the hollow and the rim's
    edge running on from that one isn't rounded: the rim's outline runs on smoothly round the end of the one rounded
    before and up that edge, and the round of the rim with it, which the spec doesn't ask (a fuzz's block, its bottom
    edges rounded, hollowed open at a side: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third part). Asked: round
    that edge too, or leave one of these. Where another rounding rounds that one, the first made would round it too:
    Forge doesn't make one rounding along another's yet. A chamfer made before ends in a corner the round stops at."""
    from forge_spec.draft import EdgeSet
    from forge_spec.problems import pointer

    rounds: dict[frozenset[str], tuple[int, Item]] = {}
    for n, other in enumerate(layout.items.values()):
        edges = other.get("edges")
        if isinstance(edges, EdgeSet) and edges.of == item.id and edges.which != "joint":
            for a, b in pairs(edges.which):
                rounds.setdefault(frozenset((a, b)), (n, other))
    every = {frozenset(p) for p in pairs("all")}
    faces = {f for edge in every for f in edge}
    opened = {f for f in faces if walls.get(f, 0.0) <= 0.0}
    for edge, (n, rounding) in rounds.items():
        if len(edge & opened) != 1:
            continue
        (side,) = edge & opened
        (a,) = edge - opened
        for c in sorted(faces - edge - opened):
            before, beyond = rounds.get(frozenset((a, c))), rounds.get(frozenset((side, c)))
            if (frozenset((a, c)) not in every or frozenset((side, c)) not in every or before is None
                    or before[1].get("radius") is None or (beyond is not None and beyond[1] is rounding)):  # fmt: skip
                continue
            if beyond is not None:
                layout.issue("unable", pointer("items", n, "edges"),
                             f"Forge doesn't yet round, after a hollow, a rim's edges that run on smoothly into each "
                             f"other by two roundings: {rounding.id} rounds {item.id}'s {a}-{side} edge, which borders "
                             f"its open {side} side, and {beyond[1].id} its {side}-{c} edge, the rim running on round "
                             f"the end of {before[1].id}'s round of its {a}-{c} edge between them (the first made "
                             "would round both)")  # fmt: skip
                return
            shell = layout.shells.get(item.id)
            layout.problem("question", pointer("items", n, "edges"),
                           f"{rounding.id} rounds {item.id}'s {a}-{side} edge, which borders its open {side} side, and "
                           f"{'' if before[1] is rounding else before[1].id + ' '}its {a}-{c} edge, which ends there: "
                           "made after the hollow, round the rim, "
                           f"its round would run on smoothly round the other's end and up the rim's {side}-{c} edge, "
                           "which isn't rounded. Round that edge too, or leave one of these?",
                           [*_item_values(rounding, "radius", "size"), *_item_values(before[1], "radius"),
                            *(_item_values(shell, "open") if shell is not None else [])])  # fmt: skip
            return
    # Two of an open side's own edges, meeting at a corner of it, by two roundings: the first made, a fillet, takes the
    # wall away at the rim's inside corner, and the other's inside edge runs on smoothly round where it did, a corner
    # turned in (a fuzz's block hollowed open at a side, its upright edges rounded, its bottom ones bevelled).
    for side in sorted(opened):
        mine = sorted((rounds[e][0], next(iter(e - {side})), rounds[e][1]) for e in rounds if e & opened == {side})
        for (_, a, first), (m, c, other) in ((x, y) for k, x in enumerate(mine) for y in mine[k + 1:]):
            if first is not other and a[1] != c[1] and first.get("radius") is not None:
                layout.issue("unable", pointer("items", m, "edges"),
                             f"Forge doesn't yet round, after a hollow, two edges of one open side by two roundings, the "
                             f"first a fillet: {first.id} rounds {item.id}'s {side}-{a} edge, round its open {side} side, "
                             f"and {other.id} its {side}-{c} edge, whose inside edge runs on smoothly round the first's")  # fmt: skip
                return


def profiled(item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
             ends: Ends) -> tuple[Vec, Vec]:  # fmt: skip
    """An extrusion's or a revolution's bounds and flat ends (extrusion.md, revolution.md; docs/V2-stage4.md, 6.6).

    An extrusion's ends are its outline, in ``axes`` from ``base``, its -end
    at ``base`` and its +end ``length`` along ``up``; each is centred on its
    box's middle, and has the length under it. A revolution turns its half
    outline about ``up`` through ``base``, heights along it: an end where the
    outline runs straight across the axis at its greatest (least) height, a
    disc or a ring, the material under it worked out from the outline
    (:class:`~forge_spec.geometry.Turned`). Their sides take nothing yet.
    """
    shape = _profile_shape(item)
    layout.faces[key] = {}
    if shape is None:
        return base, base
    frame = Frame.of_names(base, axes[0], axes[1], up)
    down = _opposite(up)
    sources = ((item.id, "profile"),)

    def point(u: float, v: float, h: float) -> Vec:
        return frame.at(u, v, h)

    (l1, l2), (h1, h2) = shape.box()
    faces: dict[str, Face] = {}
    corners = ends(shape, point, faces, sources, down, (l1, l2), (h1, h2))
    layout.faces[key] = faces
    layout.close(key, "side", "unable",
                 f"{item.id}'s side is its outline swept; Forge places on its flat ends only, for now")  # fmt: skip
    lo = (
        min(corners[0][0], corners[1][0]),
        min(corners[0][1], corners[1][1]),
        min(corners[0][2], corners[1][2]),
    )
    hi = (
        max(corners[0][0], corners[1][0]),
        max(corners[0][1], corners[1][1]),
        max(corners[0][2], corners[1][2]),
    )
    return lo, hi


def _turn(degrees: float) -> tuple[float, float]:
    """The cosine and sine of an angle in degrees, exact where they are 0 or 1 (:func:`forge_spec.frames.cos_sin`)."""
    return cos_sin(degrees)


#: How much deeper than where a cone's foot, following its taper, first meets a side all round it is carried, and goes
#: on in at the least before it would come out again (half the way between the two), so it crosses the side
#: (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-seventh part).
TAPER_ROOM = 0.05


def taper_meets(base: float, top: float, length: float, radius: float) -> float | None:
    """How far below its point a cone's foot, following its taper (``base`` and ``top`` its radii, ``length`` its
    length), first meets all round a round side or a cone's side ``radius`` from its axis (V2-stage4b-0c.md 3.5,
    revision 28, step 4's thirty-seventh part): where it runs round the side, the side falls away ``radius - sqrt(
    radius^2 - r^2)`` at ``r`` off its axis and the foot reaches ``base + k d`` off its own ``d`` down (``k`` its
    taper), so the smaller root of ``(1 + k^2) d^2 - 2 (radius - base k) d + base^2 = 0``, the larger where a
    widening one would come out of it again; None where there is none (a steep one on a thin rod outgrows it first),
    or the two are less than twice :data:`TAPER_ROOM` apart (it all but runs along the side there)."""
    k = (base - top) / length
    near = radius - base * k
    disc = near * near - (1.0 + k * k) * base * base
    if near <= 0.0 or disc < 0.0 or math.sqrt(disc) < TAPER_ROOM * (1.0 + k * k):
        return None
    return (near - math.sqrt(disc)) / (1.0 + k * k)


def bore_meets(taper: tuple[float, float, float], bore: tuple[float, float, float], radius: float) -> bool:
    """Whether a foot following its taper (``taper``) with a ring's bore following its own (``bore``: a revolution's,
    V2-stage4b-0c.md 3.5, revision 28, step 4's fortieth part) meets a round side or a cone's side ``radius`` from its
    axis all round, each of them (:func:`taper_meets`), and stays a ring as deep as it is carried, :data:`TAPER_ROOM`
    past the deeper of the two: its bore no narrower than that, nor its wall, there."""
    outer, inner = taper_meets(*taper, radius), taper_meets(*bore, radius)
    if outer is None or inner is None:
        return False
    deep = max(outer, inner) + TAPER_ROOM
    reach = taper[0] + (taper[0] - taper[1]) / taper[2] * deep
    bored = bore[0] + (bore[0] - bore[1]) / bore[2] * deep
    return TAPER_ROOM <= bored <= reach - TAPER_ROOM

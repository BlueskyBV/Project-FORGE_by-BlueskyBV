"""Where the judge places a block: its entry in the ``place`` registry (its branches moved from ``place.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from forge_numeric import scalar as fs
from forge_spec.draft import Item

from forge_checks.items.place.protocol import Edges, PlaceKind
from forge_checks.outlines import QUADRANTS, TOL, Arc, Outline, Piece, Segment
from forge_checks.place import (
    _INDEX,
    DIRECTIONS,
    FLAT_AXES,
    Face,
    FlatFace,
    Hollow,
    Material,
    PlaceError,
    Solid,
    Vec,
    _add,
    _box_body,
    _box_edges,
    _in_plane,
    _Layout,
    _mm,
    _walls,
    opposite,
)


def _walls_ends(outline: Outline, axes: tuple[str, str], mouth: Outline, open_faces: frozenset[str],
                followed: Mapping[int, tuple[float, bool]]) -> list[list[Piece]]:  # fmt: skip
    """The ends of a box's walls that are left round a hollow's ``mouth`` that runs out at an open side or more, seen
    from over them: a loop for each run of walls that meet; ``followed``: the mouth's corners, by quadrant, that aren't
    sharp, each with its size and whether it is a bevel."""
    (c1, c2), (h1, h2), (m1, m2), (g1, g2) = outline.centre, outline.half, mouth.centre, mouth.half
    # Round the box anticlockwise: each side's name, and where it and the mouth's own side beside it end.
    around = (("+" + axes[0], (c1 + h1, c2 + h2), (m1 + g1, m2 + g2)), ("+" + axes[1], (c1 - h1, c2 + h2), (m1 - g1, m2 + g2)),
              ("-" + axes[0], (c1 - h1, c2 - h2), (m1 - g1, m2 - g2)), ("-" + axes[1], (c1 + h1, c2 - h2), (m1 + g1, m2 - g2)))  # fmt: skip
    loops = []
    for n in range(4):
        if around[n][0] in open_faces or around[n - 1][0] not in open_faces:
            continue
        run = [n]  # the walls from here round to the next open side
        while around[(run[-1] + 1) % 4][0] not in open_faces:
            run.append((run[-1] + 1) % 4)
        out = [around[n - 1][1], *(around[k][1] for k in run)]
        back = [around[k][2] for k in reversed(run)] + [around[n - 1][2]]
        corners = {len(out) + 1 + k: followed[q] for k, q in enumerate(reversed(run[:-1])) if q in followed}
        loops.append(_cornered([*out, *back], corners))
    return loops


def _cornered(points: Sequence[tuple[float, float]], corners: Mapping[int, tuple[float, bool]]) -> list[Piece]:
    """The sides of a square-cornered outline through ``points``, some of its corners (by place) round or bevelled."""
    count = len(points)
    ends: list[tuple[tuple[float, float], tuple[float, float], Piece | None]] = []
    for n, (x, y) in enumerate(points):
        size, bevel = corners.get(n, (0.0, False))
        if size <= 0.0:
            ends.append(((x, y), (x, y), None))
            continue
        (px, py), (qx, qy) = points[n - 1], points[(n + 1) % count]
        a = (x - math.copysign(size, x - px) if px != x else x, y - math.copysign(size, y - py) if py != y else y)
        b = (x + math.copysign(size, qx - x) if qx != x else x, y + math.copysign(size, qy - y) if qy != y else y)
        if bevel:
            ends.append((a, b, Segment(a, b)))
            continue
        middle = (a[0] + b[0] - x, a[1] + b[1] - y)
        # A quarter anticlockwise about it, from whichever end that starts at.
        first = a if (a[0] - middle[0]) * (b[1] - middle[1]) - (a[1] - middle[1]) * (b[0] - middle[0]) > 0.0 else b
        ends.append((a, b, Arc(middle, size, fs.atan2(first[1] - middle[1], first[0] - middle[0]), math.pi / 2)))
    found: list[Piece] = []
    for n, (_, b, round_) in enumerate(ends):
        if round_ is not None:
            found.append(round_)
        after = ends[(n + 1) % count][0]
        if fs.dist(b, after) > TOL:
            found.append(Segment(b, after))
    return found


class Block(PlaceKind):
    key = "block"

    @property
    def goes_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface or a cone's side, as a standing feature there does
        (revision 28, step 4's thirtieth part)."""
        return True

    @property
    def goes_on_ball(self) -> bool:
        return True

    leans = True

    def turnable(self, item: Item) -> bool:
        return True

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        return Outline.rect(_mm(item, "length") / 2, _mm(item, "width") / 2)

    def body(self, item: Item, layout: _Layout, key: tuple[str, int], host: tuple[str, int, str] | None,
             point: Vec, up: str, axes: tuple[str, str], under: tuple[tuple[Outline, ...], Material] | None,
             faces: dict[str, Face]) -> tuple[Vec, Vec]:  # fmt: skip
        a1, a2 = axes
        sizes = {a1: _mm(item, "length"), a2: _mm(item, "width")}
        height = _mm(item, "height")
        return _box_body(item, point, up, sizes, height, under, faces)

    def edges(self, which: str, up: str) -> Edges:
        return _box_edges(which, up, True)

    def openable(self, item: Item) -> set[str]:
        return set(DIRECTIONS)

    def rim(self, item: Item, face: FlatFace, thickness: float, floor: float, hollow: Hollow,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """An open face's rim: a frame round the hollow's mouth, as far in from its edges as its walls are thick there,
        the mouth's corners as the hollow has them; the walls under it. Where walls round it are open too, the ends of
        those that are left, joined where two meet; a lone wall's, a rectangle about its own middle."""
        outline = face.outline
        if outline.shape != "rect" or face.local is not None:
            return None
        a1, a2 = face.axes
        (x0, y0), (x1, y1) = _in_plane(hollow.lo, (a1, a2)), _in_plane(hollow.hi, (a1, a2))
        # Out to the face's own edge where a wall is gone (at the foot of a leaning body too, over its raised floor).
        (c1, c2), (h1, h2) = outline.centre, outline.half
        x0, x1 = (c1 - h1 if "-" + a1 in hollow.open else x0), (c1 + h1 if "+" + a1 in hollow.open else x1)
        y0, y1 = (c2 - h2 if "-" + a2 in hollow.open else y0), (c2 + h2 if "+" + a2 in hollow.open else y1)
        mouth = Outline.rect((x1 - x0) / 2, (y1 - y0) / 2, ((x0 + x1) / 2, (y0 + y1) / 2))
        followed: dict[int, tuple[float, bool]] = {}
        for q, (s1, s2) in enumerate(QUADRANTS):
            pair = frozenset((("+" if s1 > 0 else "-") + a1, ("+" if s2 > 0 else "-") + a2))
            size, bevel = rounded.get(pair, (0.0, False))
            left = size - (2 - math.sqrt(2)) * thickness if bevel else size - thickness  # what the walls leave of it
            if left > TOL and not pair & hollow.open:
                followed[q] = (left, bevel)
        gone = {d for d in hollow.open if d[1] in face.axes}
        if not gone:
            (m1, m2), (g1, g2) = mouth.centre, mouth.half
            corners = [(m1 + s1 * g1, m2 + s2 * g2) for s1, s2 in QUADRANTS]
            return replace(face, outline=outline.round_opening(Outline.profile(_cornered(corners, followed))))
        loops = _walls_ends(outline, face.axes, mouth, hollow.open, followed)
        if not loops:
            return None
        ends = Outline.profile([side for loop in loops for side in loop])
        if len(gone) < 3:
            return replace(face, outline=ends)
        frame, (m1, m2) = face.frame, ends.centre  # a lone wall's end
        centre = _add(_add(face.centre, frame.u, m1 - outline.centre[0]), frame.v, m2 - outline.centre[1])
        return replace(face, centre=centre, outline=Outline.rect(*ends.half, ends.centre))

    def hollow(self, item: Item, layout: _Layout, key: tuple[str, int], base: Vec, up: str, lo: Vec, hi: Vec,
               shell: Item, thickness: float, floor: float | None, open_faces: frozenset[str]) -> None:  # fmt: skip
        faces = layout.faces[key]
        walls = _walls(DIRECTIONS, shell, open_faces, floor, thickness)
        h_lo = [lo[i] + walls.get("-" + "xyz"[i], 0.0) for i in range(3)]
        h_hi = [hi[i] - walls.get("+" + "xyz"[i], 0.0) for i in range(3)]
        if any(h_hi[i] - h_lo[i] <= TOL for i in range(3)):
            raise PlaceError(shell.id, f"its walls leave no hollow inside {item.id}")
        for d in DIRECTIONS:
            face = faces.get(d)
            if isinstance(face, FlatFace) and d in walls:
                faces[d] = FlatFace(
                    d,
                    face.centre,
                    face.normal,
                    face.axes,
                    face.outline,
                    Solid(walls[d]),
                )
            if d in open_faces:
                layout.close(
                    key,
                    f"inner {d}",
                    f"{shell.id} leaves its {d} open: it has no wall there",
                )
                continue
            k = _INDEX[d[1]]
            plane = FLAT_AXES[d[1]]
            centre = [(h_lo[i] + h_hi[i]) / 2 for i in range(3)]
            centre[k] = h_hi[k] if d[0] == "+" else h_lo[k]
            c = (centre[0], centre[1], centre[2])
            half = ((h_hi[_INDEX[plane[0]]] - h_lo[_INDEX[plane[0]]]) / 2,
                    (h_hi[_INDEX[plane[1]]] - h_lo[_INDEX[plane[1]]]) / 2)  # fmt: skip
            faces[f"inner {d}"] = FlatFace(f"inner {d}", c, opposite(d), plane, Outline.rect(*half, _in_plane(c, plane)),
                                           Solid(walls[d]))  # fmt: skip
        layout.hollows[key] = Hollow(item.id, key[1], shell.id, walls, open_faces,
                                     (h_lo[0], h_lo[1], h_lo[2]), (h_hi[0], h_hi[1], h_hi[2]))  # fmt: skip
        return


ENTRY = Block()

"""How the solver places a block: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from forge_spec.draft import (
    Item,
)
from forge_spec.geometry import (
    EPS,
    FlatFace,
    Vec,
    rect,
)
from forge_spec.items.solve._common import (
    _INDEX,
    _add,
    _bounds_box,
    _box_faces,
    _item_values,
    _opposite,
    _size,
    _with,
    box_edges,
    in_box,
    uneven_roundings,
)
from forge_spec.items.solve.protocol import SolveKind
from forge_spec.outline import Line, Shape, rounded_at
from forge_spec.problems import pointer
from forge_spec.schema import DIRECTIONS, FACE_AXES

if TYPE_CHECKING:
    from collections.abc import Mapping

    from forge_spec.geometry import FlatFace, Part
    from forge_spec.items.solve._common import Hollowing
    from forge_spec.outline import Piece
    from forge_spec.placement import Instance, Layout


def _alone(face: FlatFace, end: Shape) -> FlatFace:
    """A lone wall's end, of a face: a rectangle about its own middle."""
    (l1, l2), (h1, h2) = end.box()
    m1, m2 = (l1 + h1) / 2, (l2 + h2) / 2
    centre = _add(_add(face.centre, face.frame.u, m1), face.frame.v, m2)
    over = None if face.over is None else replace(face.over, at=face.over.host.frame.on(centre))
    return replace(face, centre=centre, half=((h1 - l1) / 2, (h2 - l2) / 2), over=over)


class Block(SolveKind):
    key = "block"
    prism = True

    @property
    def on_round_side(self) -> bool:
        """It stands round a round side as a post there does (V2-stage4b-0c.md 3.5,
        revision 28, step 4's thirtieth part): a body standing at its own angle round the side."""
        return True

    @property
    def on_ball(self) -> bool:
        """It stands on a ball's surface or a cone's side as a post there does (its
        thirtieth part)."""
        return True

    shell_fields = True

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        if k is None or axes is None:
            return ("length", "width")
        return ("length",) if k == 0 else ("width",)

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        return (rect(_size(item, "length") / 2, _size(item, "width") / 2),)

    def turnable(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[float, float, float] | None:
        return _size(item, "length") / 2, _size(item, "width") / 2, 0.0

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        a1, a2 = axes
        sizes = {a1: _size(item, "length"), a2: _size(item, "width")}
        lo, hi = _bounds_box(base, up, sizes, _size(item, "height"))
        fields = {a1: "length", a2: "width", up[1]: "height"}
        layout.faces[key] = _box_faces(lo, hi, item.id, fields)
        return lo, hi, up, fields

    def open_faces_allowed(self, item: Item) -> set[str]:
        return set(DIRECTIONS)

    def floor_fault(
        self,
        item: Item,
        outer: set[str],
        open_faces: set[str],
        floored: list[str],
        shell: Item,
    ) -> str | None:
        if not floored:
            return (f"a floor is the wall opposite an opening, and {shell.id} has "
                    + ("no opening" if not open_faces else f"none with a wall opposite ({sorted(open_faces)})")
                    + ": leave the floor out")  # fmt: skip
        return None

    def rim(self, item: Item, face: FlatFace, h: Hollowing, cavity: tuple[Vec, Vec] | None,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """An open face's rim: a frame round the hollow's mouth, its walls' ends, the walls under it all the way down; the
        mouth's corners round (or bevelled) where the hollow follows an upright edge of the body's rounded before. Where
        a wall beside it is open too, the mouth runs out there: what is left of the frame, in one piece or two; a lone
        wall's end, a face of its own, about its own middle."""
        if face.shape != "rect" or face.local is not None or cavity is None:
            return None
        h1, h2 = face.half
        a1, a2 = face.axes
        (x0, y0), (x1, y1) = ((end[_INDEX[a1]] - face.centre[_INDEX[a1]], end[_INDEX[a2]] - face.centre[_INDEX[a2]]) for end in cavity)
        # The four sides in turn, anticlockwise from the first axis's far one, and which of their walls stand. (An open one
        # is the face's own edge: at a leaning body's foot, its walls run on down to the face it leans on.)
        sides = ("+" + a1, "+" + a2, "-" + a1, "-" + a2)
        stands = [side not in h.open_faces for side in sides]
        x1, y1, x0, y0 = (at if there else edge for at, there, edge in zip((x1, y1, x0, y0), stands, (h1, h2, -h1, -h2), strict=True))
        outer_at = ((h1, -h2), (h1, h2), (-h1, h2), (-h1, -h2))  # each side's first corner, and the mouth's
        mouth_at = ((x1, y0), (x1, y1), (x0, y1), (x0, y0))
        followed: dict[int, tuple[float, bool]] = {}  # the mouth's own corners that the hollow has round, each a side's last
        for k in range(4):
            size, bevel = rounded.get(frozenset((sides[k], sides[(k + 1) % 4])), (0.0, False))
            size -= (2.0 - math.sqrt(2.0)) * h.thickness if bevel else h.thickness
            if stands[k] and stands[(k + 1) % 4] and size > EPS:
                followed[(k + 1) % 4] = (size, bevel)
        if all(stands):
            mouth = Shape(tuple(Line(a, b) for a, b in zip(mouth_at, mouth_at[1:] + mouth_at[:1], strict=True)))
            mouth = rounded_at(mouth, {(n - 1) % 4: how for n, how in followed.items()}, meeting=True) or mouth
            return replace(face, shape="profile", profile=Shape(Shape.rect((0.0, 0.0), face.half).pieces + mouth.reversed().pieces))
        pieces: list[Piece] = []
        for k in range(4):
            if stands[k] and not stands[k - 1]:  # a run of walls starts: along them outside, and back along the mouth
                run = next(n for n in range(1, 4) if not stands[(k + n) % 4])
                corners = [outer_at[(k + n) % 4] for n in range(run + 1)] + [mouth_at[(k + n) % 4] for n in range(run, -1, -1)]
                loop = Shape(tuple(Line(a, b) for a, b in zip(corners, corners[1:] + corners[:1], strict=True)))
                loop = rounded_at(loop, {2 * run - n: followed[(k + n) % 4] for n in range(1, run) if (k + n) % 4 in followed},
                                  meeting=True) or loop  # fmt: skip
                if sum(stands) == 1:
                    return _alone(face, loop)
                pieces += loop.pieces
        return replace(face, shape="profile", profile=Shape(tuple(pieces))) if pieces else None

    def hollow(self, item: Item, key: tuple[str, int], lo: Vec, hi: Vec, up: str, layout: Layout,
               fields: dict[str, str], h: Hollowing) -> None:  # fmt: skip
        shell_at, t = h.shell_at, h.thickness
        thickness_value, floor_value = h.thickness_value, h.floor_value
        open_faces, walls, wall = h.open_faces, h.walls, h.wall
        faces = layout.faces[key]
        th = {d: wall(d, _opposite(d)) for d in DIRECTIONS}
        cavity_lo = [lo[i] + th["-" + "xyz"[i]] for i in range(3)]
        cavity_hi = [hi[i] - th["+" + "xyz"[i]] for i in range(3)]
        shut = [a for i, a in enumerate("xyz") if cavity_hi[i] - cavity_lo[i] <= EPS]
        if shut:
            layout.problem("cant", shell_at + pointer("thickness"),
                           f"{t:g} mm walls leave no hollow inside {item.id} along {', '.join(shut)}",
                           [thickness_value, floor_value, *_item_values(item, *(fields.get(a, "height") for a in shut))])  # fmt: skip
            return
        layout.cavities[key] = ((cavity_lo[0], cavity_lo[1], cavity_lo[2]),
                                (cavity_hi[0], cavity_hi[1], cavity_hi[2]))  # fmt: skip
        uneven_roundings(item, layout, th, lambda which: self.edges(which, up))
        for d in DIRECTIONS:
            face = faces.get(d)
            if isinstance(face, FlatFace):
                faces[d] = _with(face, depth_below=th[d], depth_sources=walls)
            inner = f"inner {d}"
            if d in open_faces:
                layout.close(
                    key,
                    inner,
                    "fault",
                    f"{item.id}'s {d} side is open: it has no wall there",
                )
                continue
            k = _INDEX[d[1]]
            a1, a2 = FACE_AXES[d]
            centre = [(cavity_lo[i] + cavity_hi[i]) / 2 for i in range(3)]
            centre[k] = cavity_hi[k] if d[0] == "+" else cavity_lo[k]
            half = ((cavity_hi[_INDEX[a1]] - cavity_lo[_INDEX[a1]]) / 2,
                    (cavity_hi[_INDEX[a2]] - cavity_lo[_INDEX[a2]]) / 2)  # fmt: skip
            room = (
                math.inf if _opposite(d) in open_faces else cavity_hi[k] - cavity_lo[k]
            )
            own = (item.id, fields.get(a1, "")), (item.id, fields.get(a2, ""))
            faces[inner] = FlatFace(inner, (centre[0], centre[1], centre[2]), _opposite(d), (a1, a2), "rect", half,
                                    0.0, th[d], axis_sources=((own[0], *walls), (own[1], *walls)),
                                    depth_sources=walls, room=room,
                                    room_sources=((item.id, fields.get(d[1], "")), *walls),
                                    walls=cavity_hi[k] - cavity_lo[k])  # fmt: skip
        return

    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        return box_edges(which, up, True)


    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        return in_box(copy, p)


ENTRY = Block()

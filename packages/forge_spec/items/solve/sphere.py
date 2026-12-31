"""How the solver places a sphere: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs

from forge_spec.draft import (
    Item,
)
from forge_spec.geometry import (
    EPS,
    BallFace,
    Dome,
    FlatFace,
    Turned,
    Vec,
    disc,
)
from forge_spec.items.solve._common import (
    _add,
    _bounds_round,
    _choice_of,
    _dir,
    _item_values,
    _size,
    _with,
    uneven_roundings,
)
from forge_spec.items.solve.protocol import SolveKind
from forge_spec.outline import Arc, Line, Shape, turned_depth
from forge_spec.problems import pointer
from forge_spec.schema import FACE_AXES

if TYPE_CHECKING:
    from collections.abc import Mapping

    from forge_spec.geometry import FlatFace, Part
    from forge_spec.items.solve._common import Hollowing
    from forge_spec.placement import Instance, Layout


class Sphere(SolveKind):
    key = "sphere"

    round = True

    @property
    def on_round_side(self) -> bool:
        """A ball or a dome stands round a round side, on a ball's surface and on a cone's side (V2-stage4b-0c.md 3.5,
        revision 28, step 4's thirty-third part): a ball centred on its point; a dome on a ball as a boss there does,
        round a side and on a cone's side its foot following its curve, the ball it is half of (its thirty-eighth
        part: its flat face's rim had touched them along their axis). Its surface takes things there as standing on a
        face, above its equator (its forty-fourth part: placement._stood_surface)."""
        return True

    @property
    def on_ball(self) -> bool:
        return True

    #: Hollowed, its hollow reaches below the plane touching what it stands on (a whole ball's centred on its point, a
    #: dome's from its flat face): it waits there (revision 28, step 4's thirty-sixth part).
    hollow_over_foot = False

    def height(self, item: Item) -> tuple[float, str] | None:
        found = super().height(item)
        if found is not None:
            return found
        d = _size(item, "diameter")
        return (d / 2 if _choice_of(item, "portion") == "upper_half" else d), "diameter"

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        return ("diameter",)

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        return (disc(max(_size(item, "diameter"), _size(item, "base_diameter")) / 2),)

    def rises_square(self, item: Item) -> bool:
        """A ball's surface leaves its widest circle curving in."""
        return False

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        d = _size(item, "diameter")
        half = _choice_of(item, "portion") == "upper_half"
        diameter = ((item.id, "diameter"),)
        if half:
            centre = base
            lo, hi = _bounds_round(base, up, d / 2, d / 2)
            flat = FlatFace("-end", base, joined, FACE_AXES[up], "disc", (d / 2, d / 2), 0.0, d / 2,
                            depth_model=Dome(d / 2), axis_sources=(diameter, diameter),
                            depth_sources=diameter)  # fmt: skip
            layout.faces[key] = {"-end": flat}
        else:
            # A whole ball standing on a face is centred on it, not touching it at a point.
            centre = base if host is not None else _add(base, _dir(up), d / 2)
            lo = (centre[0] - d / 2, centre[1] - d / 2, centre[2] - d / 2)
            hi = (centre[0] + d / 2, centre[1] + d / 2, centre[2] + d / 2)
            layout.faces[key] = {}
            layout.close(
                key, "-end", "fault", f"{item.id} is a whole ball; it has no flat face"
            )
        # Its curved surface takes a hole, a boss or a post, at a latitude and round its pole (item 3b's second step).
        layout.faces[key]["surface"] = BallFace("surface", centre, up, d / 2, dome=half,
                                                standing=host is not None, radius_sources=diameter)  # fmt: skip
        return lo, hi, "", {}

    def open_faces_allowed(self, item: Item) -> set[str]:
        return {"-end"} if _choice_of(item, "portion") == "upper_half" else set()

    def floor_fault(
        self,
        item: Item,
        outer: set[str],
        open_faces: set[str],
        floored: list[str],
        shell: Item,
    ) -> str | None:
        if not outer or "-end" in open_faces:
            # A dome's floor is its flat face's wall; a whole ball, or a dome
            # open underneath, has none (docs/definitions/shell.md).
            return (f"{item.id} is " + ("a whole ball" if not outer else "open underneath")
                    + ": its hollow has no floor; leave the floor out")  # fmt: skip
        return None

    def rim(self, item: Item, face: FlatFace, h: Hollowing, cavity: tuple[Vec, Vec] | None,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """An open dome's rim: a ring round the hollow's mouth, as wide as the wall is thick; under it the wall, between
        the ball and its hollow's."""
        radius = _size(item, "diameter") / 2
        inner = radius - h.thickness
        if inner <= EPS:
            return None  # (no hollow, which is said)
        quarter = math.pi / 2
        wall = Shape((Line((inner, 0.0), (radius, 0.0)), Arc((0.0, 0.0), radius, 0.0, quarter),
                      Line((0.0, radius), (0.0, inner)), Arc((0.0, 0.0), inner, quarter, -quarter)))  # fmt: skip
        return replace(face, shape="annulus", inner_radius=inner, depth_model=Turned(wall, False),
                       depth_below=turned_depth(wall, False, inner, radius)[1])  # fmt: skip

    def hollow(self, item: Item, key: tuple[str, int], lo: Vec, hi: Vec, up: str, layout: Layout,
               fields: dict[str, str], h: Hollowing) -> None:  # fmt: skip
        shell_at, t, f = h.shell_at, h.thickness, h.floor
        thickness_value, floor_value = h.thickness_value, h.floor_value
        open_faces, walls = h.open_faces, h.walls
        faces = layout.faces[key]
        radius = _size(item, "diameter") / 2
        dome = _choice_of(item, "portion") == "upper_half"
        room_left = radius - t - (0.0 if not dome or "-end" in open_faces else f)
        if room_left <= EPS:
            layout.problem("cant", shell_at + pointer("thickness"), f"{t:g} mm walls leave no hollow inside {item.id}",
                           [thickness_value, floor_value, *_item_values(item, "diameter")])  # fmt: skip
            return
        surface = faces.get("surface")
        if isinstance(surface, BallFace):  # its surface takes things to its hollow (revision 28, step 4)
            floor = f if dome and "-end" not in open_faces else 0.0
            faces["surface"] = replace(surface, inner=radius - t, floor=floor, wall_sources=walls)
        flat = faces.get("-end")
        if isinstance(flat, FlatFace) and "-end" not in open_faces:
            # Its floor: no more than its thickness, nor than the dome over it near its rim (frame.md).
            faces["-end"] = _with(flat, depth_below=f, depth_model=Dome(radius, f), depth_sources=walls)
            inside = math.sqrt(max((radius - t) * (radius - t) - f * f, 0.0))  # the hollow's section over its floor
            layout.insides[(key[0], key[1], "-end")] = replace(
                flat, centre=_add(flat.centre, _dir(up), f), half=(inside, inside), depth_model=None)
            uneven_roundings(item, layout, {"-end": f, "surface": t}, lambda which: self.edges(which, up))

    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        if which == "bottom":
            return [("-end", "surface")]
        return []


    def sinks(self, item: Item) -> bool:
        """A whole ball standing on a face is half sunk into it."""
        return _choice_of(item, "portion") != "upper_half"

    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        """A whole ball's inside, about the middle of the box round it; a dome's, on its way up from its flat face."""
        r = _size(item, "diameter") / 2
        o, n = copy.origin, copy.normal
        if self.sinks(item):
            lo, hi = copy.lo, copy.hi
            if lo is None or hi is None:
                return False
            o = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2)
        d = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
        if not self.sinks(item) and d[0] * n[0] + d[1] * n[1] + d[2] * n[2] <= EPS:
            return False
        return fs.hypot(d[0], d[1], d[2]) < r - EPS


ENTRY = Sphere()

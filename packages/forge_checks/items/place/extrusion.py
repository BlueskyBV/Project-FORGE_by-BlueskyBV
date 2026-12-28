"""Where the judge places a extrusion: its entry in the ``place`` registry (its branches moved from ``place.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar

from forge_spec.draft import Item

from forge_checks.items.place.protocol import Edges, PlaceKind
from forge_checks.outlines import Outline
from forge_checks.place import (
    FLAT_AXES,
    Face,
    FlatFace,
    Material,
    Solid,
    Vec,
    _add,
    _far,
    _Layout,
    _mm,
    _on_axis,
    _outlined,
    _seen_swapped,
    opposite,
    section_of,
    unit,
)


class Extrusion(PlaceKind):
    key = "extrusion"

    axial = True
    joined_by_end = True
    flat_outline = True

    @property
    def goes_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface or a cone's side, as a block there does (revision 28, step
        4's thirty-fourth part), its far end its +end."""
        return True

    @property
    def goes_on_ball(self) -> bool:
        return True

    def far(self, up: str) -> str:
        return "+end"

    rise = "length"
    rims: ClassVar[Mapping[str, Edges]] = {
        "top": (("+end", "side"),),
        "bottom": (("-end", "side"),),
        "vertical": (("side", "side"),),
        "all": (("side", "side"), ("+end", "side"), ("-end", "side")),
    }

    def turnable(self, item: Item) -> bool:
        """Its outline turns about its point, as an outline of lines does (V2-stage4b-0c.md 3.5, revision 26, item 7)."""
        return True

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        return section_of(item)

    def body(self, item: Item, layout: _Layout, key: tuple[str, int], host: tuple[str, int, str] | None,
             point: Vec, up: str, axes: tuple[str, str], under: tuple[tuple[Outline, ...], Material] | None,
             faces: dict[str, Face]) -> tuple[Vec, Vec]:  # fmt: skip
        return _outlined(item, layout, key, point, up, axes, under, faces)

    def ends(self, item: Item, layout: _Layout, key: tuple[str, int], point: Vec, up: str, axes: tuple[str, str],
             under: tuple[tuple[Outline, ...], Material] | None, faces: dict[str, Face], section: Outline,
             at: tuple[float, float]) -> tuple[Vec, Vec]:  # fmt: skip
        a1, a2 = axes
        plane = FLAT_AXES[up[1]]
        u = unit(up)
        (c1, c2), (h1, h2) = section.centre, section.half
        length = _mm(item, "length")
        outline = section.moved(*at)
        if tuple(axes) == tuple(plane)[::-1]:  # along a floor's axes, named the other way round than its own ends' are
            outline = _seen_swapped(outline)
        middle = _on_axis(
            _on_axis(point, a1, at[0] + c1), a2, at[1] + c2
        )  # a face's centre: its box's
        faces["+end"] = FlatFace(
            "+end",
            _add(middle, u, length),
            up,
            plane,
            outline,
            _far(Solid(length), under),
        )
        faces["-end"] = FlatFace("-end", middle, opposite(up), plane, outline, Solid(length))  # fmt: skip
        ends = (_add(_on_axis(_on_axis(point, a1, at[0] + c1 - h1), a2, at[1] + c2 - h2), u, 0.0),
                _add(_on_axis(_on_axis(point, a1, at[0] + c1 + h1), a2, at[1] + c2 + h2), u, length))  # fmt: skip
        return ends


ENTRY = Extrusion()

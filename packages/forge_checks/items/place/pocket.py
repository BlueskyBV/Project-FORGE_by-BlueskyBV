"""Where the judge places a pocket: its entry in the ``place`` registry (its branches moved from ``place.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math
from collections.abc import Mapping

from forge_spec.draft import Item

from forge_checks.items.place.protocol import PlaceKind
from forge_checks.outlines import TOL, Outline, Segment
from forge_checks.place import (
    Copy,
    FlatFace,
    PlaceError,
    RoundSide,
    Vec,
    _choice,
    _Layout,
    _mm,
    _mm_or,
    _pocket_floor,
    round_floor,
    round_floored,
    section_of,
)


class Pocket(PlaceKind):
    key = "pocket"

    @property
    def goes_round_side(self) -> bool:
        """Round a side, its outline on the plane touching it (pocket.md, "Round a side")."""
        return True

    @property
    def goes_on_ball(self) -> bool:
        """On a ball's surface, its outline on the plane touching it at its point (pocket.md, "On a ball's
        surface")."""
        return True

    def round_frame(self, item: Item, direction: Vec, axis: str, layout: _Layout
                    ) -> tuple[str | None, tuple[str, str] | None, float]:  # fmt: skip
        mouth = self.round_mouth(item, layout, axis)
        return None, None, abs(mouth.centre[1]) + mouth.half[1]  # its reach along the axis, its own outline's off it too

    def round_copy(self, item: Item, side: RoundSide, host: tuple[str, int, str], index: int, point: Vec,
                   direction: Vec, up: str | None, axes: tuple[str, str] | None, layout: _Layout) -> Copy:  # fmt: skip
        mouth = self.round_mouth(item, layout, side.axis)
        copy = round_floored(item, side, host, index, point, direction, layout, mouth)
        round_floor(item, side, host, copy, mouth, layout)  # its floor (revision 28, step 4)
        return copy

    def round_mouth(self, item: Item, layout: _Layout, axis: str) -> Outline:
        """Its length round the side, its width along its axis; a round one's diameter; a hexagon's two corners round
        it; one of its own outline's first axis round it, its second along its axis (pocket.md, "Round a side")."""
        return self.footprint(item, layout.diameters, ("", ""))

    def turnable(self, item: Item) -> bool:
        return _choice(item, "shape") != "circle"  # a round one turns into itself

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        if _choice(item, "shape") == "circle":
            return Outline.disc(_mm(item, "diameter") / 2)
        if _choice(item, "shape") == "hexagon":
            # Two corners on the face's first axis, across_flats / sqrt(3) out; anticlockwise (pocket.md).
            h = _mm(item, "across_flats") / 2
            r = 2 * h / math.sqrt(3.0)
            corners = [(r, 0.0), (r / 2, h), (-r / 2, h), (-r, 0.0), (-r / 2, -h), (r / 2, -h)]
            return Outline.profile([Segment(a, b) for a, b in zip(corners, [*corners[1:], corners[0]], strict=True)])
        if _choice(item, "shape") == "profile":  # its outline as written, about its point (0, 0) (pocket.md)
            return section_of(item)
        h1, h2 = _mm(item, "length") / 2, _mm(item, "width") / 2
        r = _mm_or(item, "corner_radius", 0.0) or 0.0
        if r > min(h1, h2) + TOL:
            raise PlaceError(
                item.id,
                f"a {r:g} mm corner radius doesn't fit a {2 * h1:g} x {2 * h2:g} mm pocket",
            )
        return Outline.rect(h1, h2, corners=(r, r, r, r))

    def after_cut(self, item: Item, face: FlatFace, index: int, point: Vec, mouth: Outline, depth: float,
                  layout: _Layout) -> None:  # fmt: skip
        _pocket_floor(item, face, index, point, mouth, depth, layout)


ENTRY = Pocket()

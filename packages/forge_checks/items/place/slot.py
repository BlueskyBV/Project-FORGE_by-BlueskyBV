"""Where the judge places a slot: its entry in the ``place`` registry (its branches moved from ``place.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from collections.abc import Mapping

from forge_spec.draft import Item

from forge_checks.items.place.protocol import PlaceKind
from forge_checks.outlines import Outline
from forge_checks.place import (
    Copy,
    PlaceError,
    RoundSide,
    Vec,
    _choice,
    _Layout,
    _mm,
    _sized,
    in_axes,
    round_floored,
)


class Slot(PlaceKind):
    key = "slot"

    def turnable(self, item: Item) -> bool:
        return True

    @property
    def goes_round_side(self) -> bool:
        """A keyway (slot.md, "Round a side")."""
        return True

    @property
    def goes_on_ball(self) -> bool:
        """On a ball's surface, or a cone's side, as a pocket there is (slot.md, "On a ball's surface"; revision 28,
        step 4's twenty-seventh part)."""
        return True

    def round_frame(self, item: Item, direction: Vec, axis: str, layout: _Layout
                    ) -> tuple[str | None, tuple[str, str] | None, float]:  # fmt: skip
        return None, None, self.round_mouth(item, layout, axis).half[1]

    def round_copy(self, item: Item, side: RoundSide, host: tuple[str, int, str], index: int, point: Vec,
                   direction: Vec, up: str | None, axes: tuple[str, str] | None, layout: _Layout) -> Copy:  # fmt: skip
        return round_floored(item, side, host, index, point, direction, layout,
                             self.round_mouth(item, layout, side.axis))  # fmt: skip

    def round_mouth(self, item: Item, layout: _Layout, axis: str) -> Outline:
        """Round a side (slot.md, "Round a side"): a keyway's width round the side, its length along its axis; one
        running round it (along an axis square to the side's), its length round it, its width along its axis."""
        width, length = _mm(item, "width"), _mm(item, "length")
        r = width / 2 if _choice(item, "ends") == "round" else 0.0
        if _choice(item, "along") == axis:
            return Outline.rect(width / 2, length / 2, corners=(r, r, r, r))
        return Outline.rect(length / 2, width / 2, corners=(r, r, r, r))

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        a1, _ = axes
        along = _choice(item, "along")
        along = None if along is None else in_axes(along, axes)
        length, width = _mm(item, "length"), _mm(item, "width")
        if along not in axes:
            raise PlaceError(
                item.id,
                f"it runs along {along}, which isn't one of the face's axes {axes}",
            )
        if _choice(item, "ends") == "round":
            return Outline.stadium(length, width, along_first=along == a1)
        return _sized(item, axes, along, length, width)


ENTRY = Slot()

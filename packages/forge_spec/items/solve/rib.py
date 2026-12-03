"""How the solver places a rib: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forge_spec.draft import (
    Item,
)
from forge_spec.geometry import (
    Vec,
    rect,
)
from forge_spec.items.solve._common import (
    _bounds_box,
    _box_faces,
    _choice_of,
    _oriented,
    _size,
    box_edges,
    in_box,
    runs_along,
)
from forge_spec.items.solve.protocol import SolveKind

if TYPE_CHECKING:
    from forge_spec.geometry import Part
    from forge_spec.placement import Instance, Layout


class Rib(SolveKind):
    key = "rib"
    prism = True

    @property
    def on_ball(self) -> bool:
        """On a ball's surface, or a cone's side, as a post there (rib.md, tab.md; V2-stage4b-0c.md 3.5, revision 28,
        step 4's twenty-ninth part): what it runs along the ball's pole's axis (the cone's), along its meridian (up its
        slope); along either other, round it."""
        return True

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        if k is None or axes is None:
            return ("length", "thickness")
        along = runs_along(item, "along", axes) == axes[k]
        return ("length",) if along else ("thickness",)

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        return (rect(*_oriented(axes, _choice_of(item, "along"), _size(item, "length") / 2,
                                _size(item, "thickness") / 2)),)  # fmt: skip

    def turnable(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[float, float, float] | None:
        h1, h2 = _oriented(
            axes,
            _choice_of(item, "along"),
            _size(item, "length") / 2,
            _size(item, "thickness") / 2,
        )
        return h1, h2, 0.0

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        a1, a2 = axes
        along = runs_along(item, "along", axes) or a1
        other = a2 if along == a1 else a1
        sizes = {along: _size(item, "length"), other: _size(item, "thickness")}
        lo, hi = _bounds_box(base, up, sizes, _size(item, "height"))
        fields = {along: "length", other: "thickness", up[1]: "height"}
        layout.faces[key] = _box_faces(lo, hi, item.id, fields)
        return lo, hi, up, fields


    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        """A box's but its bottom: it stands on it (its joint is rounded there)."""
        return box_edges(which, up, False)


    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        return in_box(copy, p)


ENTRY = Rib()

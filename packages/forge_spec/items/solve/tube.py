"""How the solver places a tube: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forge_spec.draft import (
    Item,
)
from forge_spec.geometry import (
    Vec,
    disc,
)
from forge_spec.items.solve._common import (
    _bounds_round,
    _length_of,
    _round_faces,
    _size,
    in_rod,
)
from forge_spec.items.solve.protocol import SolveKind

if TYPE_CHECKING:
    from forge_spec.geometry import Part
    from forge_spec.placement import Instance, Layout


class Tube(SolveKind):
    key = "tube"

    @property
    def on_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface and on a cone's side as a boss there does (V2-stage4b-0c.md
        3.5, revision 28, step 4's thirty-second part): a body standing at its own angle round the side."""
        return True

    @property
    def on_ball(self) -> bool:
        return True

    def far_face(self, up: str) -> str:
        """Its far end, where it stands round a side, on a ball or on a cone."""
        return "+end"

    rises_by = ("length",)
    round = True
    axial = True
    bored = True

    def outline_fields(
        self, item: Item, axes: tuple[str, str] | None = None, k: int | None = None
    ) -> tuple[str, ...]:
        return ("outer_diameter",)

    def outline(
        self, item: Item, layout: Layout, axes: tuple[str, str]
    ) -> tuple[Part, ...]:
        return (disc(_size(item, "outer_diameter") / 2),)

    def bore_reach(self, item: Item) -> float:
        return _size(item, "inner_diameter") / 2

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        length = _length_of(item, "length") or _size(item, "height")
        outer = (_length_of(item, "diameter") or _length_of(item, "outer_diameter")
                 or _size(item, "base_diameter")) / 2  # fmt: skip
        top = _length_of(item, "top_diameter")
        inner = _size(item, "inner_diameter") / 2
        # A cone wider at its top than its base is as wide as its top.
        lo, hi = _bounds_round(base, up, length, max(outer, (top or 0.0) / 2))
        layout.faces[key] = _round_faces(item, base, up, length, outer,
                                         None if top is None else top / 2, inner)  # fmt: skip
        return lo, hi, "+end", {}


    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        """Its ends' rims round its side and round its bore (tube.md): ``top`` both at its far end, ``bottom`` both at
        its near one, ``both`` all four, ``outer`` round its side at either end, ``bore`` round its bore."""
        rims = {"top": [("+end", "side"), ("+end", "bore")], "bottom": [("-end", "side"), ("-end", "bore")],
                "outer": [("+end", "side"), ("-end", "side")], "bore": [("+end", "bore"), ("-end", "bore")]}
        rims["both"] = rims["top"] + rims["bottom"]
        return rims.get(which, [])


    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        return in_rod(copy, p, _size(item, "length"), _size(item, "outer_diameter") / 2,
                      _size(item, "inner_diameter") / 2)


ENTRY = Tube()

"""How the solver places an extrusion: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

from forge_spec.draft import (
    Item,
)
from forge_spec.edge_names import by_corners, corners_of
from forge_spec.geometry import (
    EPS,
    FlatFace,
    Vec,
)
from forge_spec.items.solve._common import Ends, Face, _profile_shape, _size, profiled
from forge_spec.items.solve.protocol import SolveKind
from forge_spec.outline import Shape
from forge_spec.schema import FACE_AXES

if TYPE_CHECKING:
    from forge_spec.geometry import FlatFace
    from forge_spec.placement import Instance, Layout


class Extrusion(SolveKind):
    key = "extrusion"

    profiled = True
    axial = True
    flat_outline = True
    #: Its length (none: its start and its second direction moved nothing the solver has, its +end's own place among them:
    #: a fuzz's cone on the end of one sunk 3 mm into its face stood 3 mm off it: V2-stage4b-0c.md 3.5, revision 28, step
    #: 4's seventy-eighth part).
    rises_by = ("length",)

    @property
    def on_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface and on a cone's side as a block there does (V2-stage4b-0c.md
        3.5, revision 28, step 4's thirty-fourth part): its outline on the plane touching what it stands on at its
        point, carried into it and following its curve, its far end its +end."""
        return True

    @property
    def on_ball(self) -> bool:
        return True

    def far_face(self, up: str) -> str:
        return "+end"

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        lo, hi = profiled(
            item, base, up, axes, key, layout, self._ends(item, up, key, layout)
        )
        if tuple(axes) == FACE_AXES[up][::-1]:
            # On a floor named the other way round (a pocket's, round a side along x): its ends, drawn along that floor's
            # axes, seen along their own.
            from forge_spec.placement import _seen_swapped

            for name in ("+end", "-end"):
                face = layout.faces[key].get(name)
                if isinstance(face, FlatFace):
                    layout.faces[key][name] = _seen_swapped(replace(face, axes=axes))
        return lo, hi, "+end", {}

    def _ends(self, item: Item, up: str, key: tuple[str, int], layout: Layout) -> Ends:
        def ends(shape: Shape, point: Callable[[float, float, float], Vec], faces: dict[str, Face],
                 sources: tuple[tuple[str, str], ...], down: str, lows: tuple[float, float],
                 highs: tuple[float, float]) -> tuple[Vec, Vec]:  # fmt: skip
            (l1, l2), (h1, h2) = lows, highs
            length = _size(item, "length")
            c1, c2 = (l1 + h1) / 2, (l2 + h2) / 2
            outline = shape.moved(-c1, -c2)
            half = ((h1 - l1) / 2, (h2 - l2) / 2)
            lengths = ((item.id, "length"),)
            for name, height, normal in (("+end", length, up), ("-end", 0.0, down)):
                faces[name] = FlatFace(name, point(c1, c2, height), normal, FACE_AXES[normal], "profile", half, 0.0,
                                       length, axis_sources=(sources, sources), depth_sources=lengths,
                                       profile=outline, drawn_about=(c1, c2))  # fmt: skip
            return (point(l1, l2, 0.0), point(h1, h2, length))

        return ends

    def reaches(
        self, item: Item
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        shape = _profile_shape(item)
        if shape is None:
            return None
        (l1, l2), (h1, h2) = shape.box()
        return (l1, h1), (l2, h2)

    def footing(self, item: Item) -> Shape | None:
        return _profile_shape(item)

    def turned_shape(self, item: Item, layout: Layout, axes: tuple[str, str]) -> Shape | None:
        return _profile_shape(item)

    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        """Along its length, between one stretch of its side and the next, at each of its outline's corners; round each
        end, between it and its side."""
        if by_corners(which):
            return [("side", "side")] * len(corners_of(which))
        rims = {"vertical": [("side", "side")], "top": [("+end", "side")], "bottom": [("-end", "side")]}
        rims["all"] = rims["vertical"] + rims["top"] + rims["bottom"]
        return rims.get(which, [])

    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        """Between its ends, within its outline as its +end has it (turned with it too), seen along its axis: its +end as
        it stands upright, which a copy moved with what it stands on is asked of."""
        plus = layout.faces.get((item.id, copy.index), {}).get("+end")
        if not isinstance(plus, FlatFace) or plus.profile is None:
            return False
        o, n = copy.origin, copy.normal
        t = sum((p[k] - o[k]) * n[k] for k in range(3))
        at = plus.upright().frame.on(p)
        return EPS < t < _size(item, "length") - EPS and plus.profile.inside(at) and plus.profile.distance(at) > EPS


ENTRY = Extrusion()

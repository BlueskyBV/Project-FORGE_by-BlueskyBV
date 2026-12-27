"""How the solver places a revolution: its entry in the ``solve`` registry (its branches moved from ``placement.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from forge_numeric import scalar as fs

from forge_spec.draft import (
    Item,
    On,
)
from forge_spec.geometry import (
    EPS,
    FlatFace,
    Turned,
    Vec,
    disc,
)
from forge_spec.items.solve._common import Ends, Face, _profile_shape, profiled
from forge_spec.items.solve.protocol import SolveKind
from forge_spec.outline import (
    Shape,
    turned_depth,
    turned_extremes,
    turned_rim_slopes,
    turned_widest,
)
from forge_spec.problems import pointer
from forge_spec.schema import FACE_AXES

if TYPE_CHECKING:
    from forge_spec.geometry import FlatFace, Part
    from forge_spec.placement import Instance, Layout


class Revolution(SolveKind):
    key = "revolution"

    profiled = True
    axial = True
    spun = True

    @property
    def on_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface and on a cone's side as a cylinder there does
        (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fifth part): its axis out along the radius, its -end's
        disc or ring carried into what it stands on, a rod or a tube as wide, following its curve; round a side and on
        a cone's side, where its side leaves its -end's rim other than square, its foot following it (taper_foot: its
        thirty-ninth part), its ring's bore so too (bore_taper: its fortieth); but where a side leaves a rim along the
        -end's plane (rim_on_straight)."""
        return True

    @property
    def on_ball(self) -> bool:
        return True

    def rim_on_straight(self, item: Item) -> bool:
        """Where a side leaves its -end's rim along the -end's plane, that rim lies on the plane touching what it stands
        on at its point, and its foot can't follow it down (its outer rim's foot follows a sloping side there:
        taper_foot, its bore's a sloping bore: bore_taper)."""
        shape = _profile_shape(item)
        return shape is not None and turned_rim_slopes(shape) is None

    def _sloped(self, item: Item) -> tuple[tuple[float, float], ...] | None:
        """Its -end's rims and their sides' slopes there, where any slopes (V2-stage4b-0c.md 3.5, revision 28, step
        4's thirty-ninth and fortieth parts), outermost first; None where all leave them square."""
        shape = _profile_shape(item)
        slopes = turned_rim_slopes(shape) if shape is not None else None
        return slopes if slopes and any(k != 0.0 for _, k in slopes) else None

    def taper_foot(self, item: Item) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, where its side leaves its -end's outer rim, or its bore its inner rim,
        other than square to it, its foot follows them there as a cone's follows its taper (V2-stage4b-0c.md 3.5,
        revision 28, step 4's thirty-ninth part): its outer rim's, the cone along its side's tangent there (0 where
        square), as wide as its -end, narrowing ``k`` up its axis for each mm (an arc's along its tangent)."""
        slopes = self._sloped(item)
        if slopes is None:
            return None
        outer, k = slopes[0]
        return outer, outer - k, 1.0

    def bore_taper(self, item: Item) -> tuple[float, float, float] | None:
        """Where its foot follows its sides (:meth:`taper_foot`), its ring's bore's, the cone along its tangent at its
        -end's inner rim (0 where square: its fortieth part); None for none."""
        slopes = self._sloped(item)
        if slopes is None or len(slopes) < 2:
            return None
        inner, k = slopes[-1]
        return inner, inner - k, 1.0

    def far_face(self, up: str) -> str:
        """Its far end, where it stands round a side, on a ball or on a cone."""
        return "+end"

    def foot_outline(self, item: Item) -> tuple[Part, ...]:
        """Its -end's disc (its ring's too: the ring's bore shows what it stands on, which it doesn't cover)."""
        end = turned_extremes(shape, False) if (shape := _profile_shape(item)) is not None else None
        return () if end is None else (disc(end[2]),)

    def under_far(self, item: Item, extra: float) -> float:
        """The least under its +end of its outline's own, ``extra`` more where the line there runs right down through
        it (:func:`~forge_spec.outline.turned_depth`)."""
        shape = _profile_shape(item)
        top = None if shape is None else turned_extremes(shape, True)
        if shape is None or top is None:
            return 0.0
        return turned_depth(shape, True, top[1], top[2], extra)[0]

    def stand(self, item: Item, base: Vec, up: str, axes: tuple[str, str], key: tuple[str, int], layout: Layout,
              host: str | None, joined: str) -> tuple[Vec, Vec, str, dict[str, str]]:  # fmt: skip
        lo, hi = profiled(
            item, base, up, axes, key, layout, self._ends(item, up, key, layout)
        )
        return lo, hi, "+end", {}

    def _ends(self, item: Item, up: str, key: tuple[str, int], layout: Layout) -> Ends:
        def ends(shape: Shape, point: Callable[[float, float, float], Vec], faces: dict[str, Face],
                 sources: tuple[tuple[str, str], ...], down: str, lows: tuple[float, float],
                 highs: tuple[float, float]) -> tuple[Vec, Vec]:  # fmt: skip
            (_, l2), (h1, h2) = lows, highs
            for name, top in (("+end", True), ("-end", False)):
                end = turned_extremes(shape, top)
                if end is None:
                    layout.close(key, name, "fault", f"{item.id}'s outline doesn't run straight across its axis at its "
                                 f"{'greatest' if top else 'least'} height: it has no flat {name}")  # fmt: skip
                    continue
                height, inner, outer = end
                normal = up if top else down
                ring = inner > EPS
                faces[name] = FlatFace(name, point(0.0, 0.0, height), normal, FACE_AXES[normal],
                                       "annulus" if ring else "disc", (outer, outer), inner if ring else 0.0,
                                       turned_depth(shape, top, inner, outer)[1], depth_model=Turned(shape, top),
                                       axis_sources=(sources, sources), depth_sources=sources)  # fmt: skip
            return (point(-h1, -h1, l2), point(h1, h1, h2))

        return ends

    def reaches(
        self, item: Item
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        shape = _profile_shape(item)
        if shape is None:
            return None
        _, (h1, _) = shape.box()
        return (-h1, h1), (-h1, h1)

    def footing(self, item: Item) -> Shape | None:
        shape = _profile_shape(item)
        if shape is None:
            return None
        end = turned_extremes(shape, False)
        if end is None or abs(end[0]) > EPS:
            return None
        return Shape.disc((0.0, 0.0), end[2])

    widens_by = ("profile",)

    def rises_square(self, item: Item) -> bool:
        """Its side leaving its -end's outer rim square to it (:meth:`_sloped`)."""
        shape = _profile_shape(item)
        slopes = turned_rim_slopes(shape) if shape is not None else None
        return not slopes or slopes[0][1] == 0.0

    def widest(self, item: Item, layout: Layout, axes: tuple[str, str], height: float) -> tuple[Part, ...] | None:
        """Its outline reaching further from its axis within ``height`` of its -end than the -end does (a cup's
        flaring side: :func:`~forge_spec.outline.turned_widest`)."""
        shape = _profile_shape(item)
        end = turned_extremes(shape, False) if shape is not None else None
        if shape is None or end is None:
            return None
        r = turned_widest(shape, end[0], end[0] + height)
        return (disc(r),) if r > end[2] + EPS else None

    def check_shape(self, item: Item, at: str, layout: Layout) -> None:
        shape = _profile_shape(item)
        if shape is not None:
            (lo, _hi) = shape.box()
            if lo[0] < -EPS:
                layout.issue("fault", at + pointer("profile"),
                             f"a revolution's outline is a half outline: its first coordinate, the distance from the axis, is "
                             f"never below 0, but it reaches {-lo[0]:g} mm across the axis")  # fmt: skip
            elif isinstance(item.get("on"), On):
                if lo[1] < -EPS:
                    layout.issue("fault", at + pointer("profile"), f"standing on a face, {item.id}'s outline reaches "
                                 f"{-lo[1]:g} mm below it: nothing reaches behind the face it stands on")  # fmt: skip
                elif self.footing(item) is None:
                    layout.issue("fault", at + pointer("profile"), f"standing on a face, {item.id} must meet it: its "
                                 "outline runs straight across the axis at height 0")  # fmt: skip

    def edges(self, which: str, up: str) -> list[tuple[str, str]]:
        """Its flat ends' rims (revolution.md): round its side, and round a ring's bore (its side too, no face of its
        own)."""
        rims = {"top": [("+end", "side"), ("+end", "bore")], "bottom": [("-end", "side"), ("-end", "bore")]}
        return rims.get(which, [])

    def holds_point(self, item: Item, copy: Instance, p: Vec, layout: Layout) -> bool:
        """Its distance from its axis and its height along it inside its half outline (revolution.md)."""
        shape = _profile_shape(item)
        if shape is None:
            return False
        o, n = copy.origin, copy.normal
        d = (p[0] - o[0], p[1] - o[1], p[2] - o[2])
        t = d[0] * n[0] + d[1] * n[1] + d[2] * n[2]
        at = (fs.hypot(d[0] - t * n[0], d[1] - t * n[1], d[2] - t * n[2]), t)
        return shape.inside(at) and shape.distance(at) > EPS


ENTRY = Revolution()

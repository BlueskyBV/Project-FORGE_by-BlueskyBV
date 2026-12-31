"""Where the judge places a revolution: its entry in the ``place`` registry (its branches moved from ``place.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import ClassVar

from forge_spec.draft import Item

from forge_checks.items.place.protocol import Edges, PlaceKind
from forge_checks.outlines import TOL, Outline
from forge_checks.place import (
    FLAT_AXES,
    Face,
    FlatFace,
    Material,
    PlaceError,
    Turned,
    Vec,
    _add,
    _base,
    _far,
    _in_plane,
    _Layout,
    _on_axis,
    _outlined,
    _turned_end,
    opposite,
    section_of,
    turned_rim_slopes,
    unit,
)


class Revolution(PlaceKind):
    key = "revolution"

    @property
    def goes_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface and on a cone's side as a cylinder there does (revision
        28, step 4's thirty-fifth part), its -end's disc or ring carried into what it stands on; round a side and on a
        cone's side, where its side leaves its -end's rim other than square, its foot following it (taper_foot: its
        thirty-ninth part), its ring's bore so too (bore_taper: its fortieth); but where a side leaves a rim along the
        -end's plane (rim_on_straight)."""
        return True

    @property
    def goes_on_ball(self) -> bool:
        return True

    def rim_on_straight(self, item: Item) -> bool:
        """Where a side leaves its -end's rim along the -end's plane (a sloping side's foot follows it there:
        taper_foot, bore_taper)."""
        return turned_rim_slopes(section_of(item)) is None

    def taper_foot(self, item: Item) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, where its side leaves its -end's outer rim, or its bore its inner rim,
        other than square, its foot follows them there as a cone's its taper (revision 28, step 4's thirty-ninth and
        fortieth parts): its outer rim's, the cone along its side's tangent there (square: a rod), as wide as its
        -end, its radius 1 mm up it and 1."""
        slopes = _sloped(item)
        if slopes is None:
            return None
        outer, k = slopes[0]
        return outer, outer - k, 1.0

    def bore_taper(self, item: Item) -> tuple[float, float, float] | None:
        """Where its foot follows its sides (:meth:`taper_foot`), its ring's bore's at its -end's inner rim (its
        fortieth part); None for none."""
        slopes = _sloped(item)
        if slopes is None or len(slopes) < 2:
            return None
        inner, k = slopes[-1]
        return inner, inner - k, 1.0

    def end_height(self, item: Item, top: bool) -> float | None:
        """Its outline's greatest or least height, where it runs straight across the axis there."""
        end = _turned_end(section_of(item), top)
        return math.inf if end is None else end[0]

    def far(self, up: str) -> str:
        """Its far end, where it stands round a side, on a ball or on a cone."""
        return "+end"

    def under_far(self, item: Item, far: FlatFace, extra: float) -> Material:
        """Its outline's own under its +end (:class:`Turned`), ``extra`` more where the line there runs right down
        through it."""
        section = section_of(item)
        top = _turned_end(section, True)
        assert top is not None
        return Turned(far.outline.centre, section, top[0], True, extra, extra)

    axial = True
    joined_by_end = True
    rims: ClassVar[Mapping[str, Edges]] = {
        "top": (("+end", "side"),),
        "bottom": (("-end", "side"),),
    }

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        return _base(item)

    def extent(
        self, item: Item, foot: Outline
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Its widest, round its axis."""
        widest = section_of(item)
        r = widest.centre[0] + widest.half[0]
        return (-r, r), (-r, r)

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
        r = c1 + h1
        if section.centre[0] - h1 < -TOL:
            raise PlaceError(
                item.id,
                "a revolution's outline is a half outline: it reaches across its axis",
            )
        # Its ends' axes are the plane's square to its axis, in their own order, which needn't be ``axes``' (on a
        # ball, east and then its meridian; round a side, round it and then along it): its axis there in their order
        # (a hole into its +end on a ball off the frame's axis, the judge had it off its middle: a fuzz's).
        centred = _in_plane(point, plane)
        for name, top in (("+end", True), ("-end", False)):
            end = _turned_end(section, top)
            if end is None:
                layout.close(key, name, f"its outline doesn't run straight across its axis at its "
                             f"{'greatest' if top else 'least'} height: it has no flat {name}")  # fmt: skip
                continue
            height, inner, outer = end
            centre = _add(point, u, height)
            outline = (
                Outline.ring(outer, inner, centred)
                if inner > TOL
                else Outline.disc(outer, centred)
            )
            own = Turned(centred, section, height, top)
            faces[name] = FlatFace(name, centre, up if top else opposite(up), plane, outline,
                                   _far(own, under) if top else own)  # fmt: skip
        ends = (_add(_on_axis(_on_axis(point, a1, at[0] - r), a2, at[1] - r), u, c2 - h2),
                _add(_on_axis(_on_axis(point, a1, at[0] + r), a2, at[1] + r), u, c2 + h2))  # fmt: skip
        return ends


ENTRY = Revolution()


def _sloped(item: Item) -> tuple[tuple[float, float], ...] | None:
    """A revolution's -end's rims and their sides' slopes there, outermost first, where any slopes (revision 28, step
    4's thirty-ninth and fortieth parts); None where all leave them square."""
    slopes = turned_rim_slopes(section_of(item))
    return slopes if slopes and any(k != 0.0 for _, k in slopes) else None

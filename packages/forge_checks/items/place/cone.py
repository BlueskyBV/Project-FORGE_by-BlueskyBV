"""Where the judge places a cone: its entry in the ``place`` registry (its branches moved from ``place.py`` at stage 4b.0b's step 3)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import ClassVar

from forge_numeric import scalar as fs
from forge_spec.draft import Item

from forge_checks.items.place.protocol import Edges, PlaceKind
from forge_checks.outlines import TOL, Outline, Segment
from forge_checks.place import (
    _INDEX,
    Face,
    FlatFace,
    Hollow,
    Material,
    Over,
    PlaceError,
    RoundCone,
    Solid,
    Taper,
    Vec,
    _add,
    _Layout,
    _mm,
    _ring_rim,
    _rod_body,
    _walls,
    unit,
)


class Cone(PlaceKind):
    key = "cone"

    @property
    def goes_round_side(self) -> bool:
        """It stands round a round side, on a ball's surface or a cone's side, as a boss there does (revision 28, step
        4's thirty-second part); round a side and on a cone's side its foot follows its taper, where that meets them
        all round (taper_foot; its thirty-seventh part)."""
        return True

    @property
    def goes_on_ball(self) -> bool:
        return True

    def under_far(self, item: Item, far: FlatFace, extra: float) -> Material:
        """Its own height under its far end standing on a ball or on a cone, and ``extra`` more of what it stands on;
        wider at its top than its base, its own falling away past its base, what it stands on's within its base alone,
        as on a flat face (revision 28, step 4's forty-first part: its far end there took nothing)."""
        length = _mm(item, "length")
        base, top = _mm(item, "base_diameter") / 2, _mm(item, "top_diameter", zero=True) / 2
        if top <= base + TOL:
            return Solid(length + extra)
        own = Taper(far.outline.centre, base, top, length)
        return Over(own, (Outline.disc(base, far.outline.centre),), Solid(extra)) if extra > 0.0 else own

    def taper_foot(self, item: Item) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, its foot follows its taper, one cone with it (as wide as its base, its rim
        touched them along their axis, where its foot had no height)."""
        return _mm(item, "base_diameter") / 2, _mm(item, "top_diameter", zero=True) / 2, _mm(item, "length")

    rise = "length"

    def far(self, up: str) -> str:
        """Its far end, where it stands round a side, on a ball or on a cone."""
        return "+end"

    axial = True
    joined_by_end = True
    both_ends = True
    rims: ClassVar[Mapping[str, Edges]] = {
        "top": (("+end", "side"),),
        "bottom": (("-end", "side"),),
    }

    def footprint(
        self, item: Item, diameters: Mapping[str, float], axes: tuple[str, str]
    ) -> Outline:
        return Outline.disc(_mm(item, "base_diameter") / 2)

    def body(self, item: Item, layout: _Layout, key: tuple[str, int], host: tuple[str, int, str] | None,
             point: Vec, up: str, axes: tuple[str, str], under: tuple[tuple[Outline, ...], Material] | None,
             faces: dict[str, Face]) -> tuple[Vec, Vec]:  # fmt: skip
        length = _mm(item, "length")
        base, top_r = (
            _mm(item, "base_diameter") / 2,
            _mm(item, "top_diameter", zero=True) / 2,
        )
        inner = 0.0
        found = _rod_body(item, layout, key, point, up, axes, under, faces, length, base, top_r, inner, tapered=True)
        # Its tapered side takes a hole, a boss or a post, round it and along it (item 3b's third step).
        forward = up[0] == "+"
        start = point if forward else _add(point, unit(up), length)
        faces["side"] = RoundCone("side", up[1], start, length, base if forward else top_r, top_r if forward else base,
                                  None if host is None else ("start" if forward else "end"))  # fmt: skip
        return found

    def openable(self, item: Item) -> set[str]:
        return {"-end"} if _mm(item, "top_diameter", zero=True) <= TOL else {"+end", "-end"}

    def rim(self, item: Item, face: FlatFace, thickness: float, floor: float, hollow: Hollow,
            rounded: Mapping[frozenset[str], tuple[float, bool]]) -> FlatFace | None:  # fmt: skip
        """An open end's rim: a ring round the hollow's mouth, the sloping wall under it as under a turned outline's
        end."""
        r0, r1, length = _mm(item, "base_diameter") / 2, _mm(item, "top_diameter", zero=True) / 2, _mm(item, "length")
        across = thickness * fs.hypot(length, r1 - r0) / length  # the side wall's, square to the axis
        at = 0.0 if face.name == "-end" else length
        outer = r0 if face.name == "-end" else r1
        if outer - across <= TOL:
            return None
        far = length if face.name == "-end" else 0.0  # the other end, and how far from it the hollow stops short
        point = r1 <= TOL
        shut = (0.0 if ("+end" if face.name == "-end" else "-end") in hollow.open else floor)
        stop = far + (shut if far == 0.0 else -shut)
        r_far = r1 if far else r0
        sides: list[tuple[float, float]] = [(outer - across, at), (outer, at), (r_far, far)]
        if point:  # it comes to one, and its hollow with it
            sides.append((0.0, length * (1.0 - across / r0)))
        else:
            r_stop = r0 + (r1 - r0) * stop / length - across
            if r_stop <= TOL or (stop - at) * (far - at) <= 0.0:
                return None
            sides += [(0.0, far), (0.0, stop)] if shut > 0.0 else []
            sides.append((r_stop, stop))
        kept = [p for k, p in enumerate(sides) if fs.dist(p, sides[k - 1]) > TOL]
        if at:  # anticlockwise, whichever end it is seen from
            kept.reverse()
        section = Outline.profile([Segment(kept[k - 1], p) for k, p in enumerate(kept)])
        return _ring_rim(face, outer - across, outer, section, at)

    def hollow(self, item: Item, layout: _Layout, key: tuple[str, int], base: Vec, up: str, lo: Vec, hi: Vec,
               shell: Item, thickness: float, floor: float | None, open_faces: frozenset[str]) -> None:  # fmt: skip
        """A hollowed cone (shell.md, "cone"): the hollow a cone ``thickness`` in from the side square to it, its ends'
        walls in from its ends; where the cone comes to a point, so does the hollow. Its ends keep their walls under
        them; its side takes things to the hollow (revision 28, step 4), and an open end its rim (:meth:`rim`); the inside
        takes nothing yet."""
        faces = layout.faces[key]
        r0, r1, length = _mm(item, "base_diameter") / 2, _mm(item, "top_diameter", zero=True) / 2, _mm(item, "length")
        walls = _walls(("+end", "-end") if r1 > TOL else ("-end",), shell, open_faces, floor, thickness)
        plus, minus = walls.get("+end", 0.0), walls.get("-end", 0.0)
        slant = fs.hypot(length, r1 - r0) / length

        def inside(s: float) -> float:  # the hollow's radius s along the axis from the -end
            return r0 + (r1 - r0) * s / length - thickness * slant

        top = length - plus if r1 > TOL else length * (1.0 - thickness * slant / r0)
        if top - minus <= TOL or inside(minus) <= TOL or (r1 > TOL and inside(top) <= TOL):
            raise PlaceError(shell.id, f"its walls leave no hollow inside {item.id}")
        for name, wall in (("+end", plus), ("-end", minus)):
            face = faces.get(name)
            if isinstance(face, FlatFace):
                faces[name] = FlatFace(name, face.centre, face.normal, face.axes, face.outline, Solid(wall))
        side = faces.get("side")
        if isinstance(side, RoundCone):  # its side takes things to its hollow (revision 28, step 4's 25th part)
            span = (minus, top) if up[0] == "+" else (length - top, length - minus)  # from the side's own start
            faces["side"] = replace(side, wall=thickness, hollow=span)
        k = _INDEX[up[1]]
        u = unit(up)
        widest = max(inside(minus), inside(top), 0.0)
        near, far = _add(base, u, minus), _add(base, u, top)
        h_lo, h_hi = list(lo), list(hi)
        for i in range(3):
            if i != k:
                middle = (lo[i] + hi[i]) / 2
                h_lo[i], h_hi[i] = middle - widest, middle + widest
        h_lo[k], h_hi[k] = min(near[k], far[k]), max(near[k], far[k])
        layout.hollows[key] = Hollow(item.id, key[1], shell.id, {**walls, "side": thickness}, open_faces,
                                     (h_lo[0], h_lo[1], h_lo[2]), (h_hi[0], h_hi[1], h_hi[2]))  # fmt: skip


ENTRY = Cone()

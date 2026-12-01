"""How the generator draws for a revolution: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
revolution's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from typing import Any

from forge_numeric import scalar as fs

from forge_eval.generator import (
    Array,
    DoesNotFitError,
    Feature,
    _first_revolution,
    _Flat,
    _Foot,
    _Part,
    _profile_box,
    _Round,
    _standing_profile,
    _standing_round,
    _turned_ends,
    outline_of,
)
from forge_eval.items.draw.protocol import DrawKind
from forge_eval.truth import Copy, Outline2, Turned


class Revolution(DrawKind):
    key = "revolution"
    hosts_standing = True
    spun = True
    #: Round a side, on a ball's surface or on a cone's side, a boss just drawn there now and then (revision 28, step 4's
    #: thirty-fifth part: generator._as_revolution), its foot its -end carried into what it stands on, a rod or a tube as
    #: wide (round a side and on a cone's side, a spire's following its slope: its thirty-ninth part); its +end takes
    #: things, over the least of its own under it (its forty-second part).
    on_curved = True
    round_foot = True
    side_is_round = False

    def foot_radius(self, f: Feature) -> float:
        assert f.outline is not None
        return _turned_ends(f.outline[0], dict(f.outline[1]))["-end"][2]

    def _slopes(self, f: Feature) -> tuple[float, float] | None:
        """How fast its side, leaving its -end's outer rim, and its bore, leaving its inner rim, narrow up its axis,
        where either slopes (revision 28, step 4's thirty-ninth and fortieth parts); None where both leave them
        square."""
        assert f.outline is not None
        shape = outline_of(f.outline[0], dict(f.outline[1]))
        _, inner, outer, _, _ = _turned_ends(f.outline[0], dict(f.outline[1]))["-end"]
        found = (_rim_slope(shape, outer), _rim_slope(shape, inner) if inner > 0.0 else 0.0)
        return found if found != (0.0, 0.0) else None

    def taper_foot(self, f: Feature) -> tuple[float, float, float] | None:
        """Round a side or on a cone's side, where its side leaves its -end's outer rim, or its bore its inner rim,
        sloping (a spire's), its foot follows them as a cone's its taper (revision 28, step 4's thirty-ninth and
        fortieth parts): its outer rim's, its -end's radius, the tangent cone's 1 mm up and 1 (square: a rod)."""
        slopes = self._slopes(f)
        if slopes is None:
            return None
        outer = self.foot_radius(f)
        return outer, outer - slopes[0], 1.0

    def bore_taper(self, f: Feature) -> tuple[float, float, float] | None:
        """Where its foot follows its sides (:meth:`taper_foot`), its ring's bore's at its inner rim (its fortieth
        part); None for none."""
        assert f.outline is not None
        slopes = self._slopes(f)
        inner = _turned_ends(f.outline[0], dict(f.outline[1]))["-end"][1]
        return None if slopes is None or inner <= 0.0 else (inner, inner - slopes[1], 1.0)

    def side_truth(self, f: Feature, rod: Any) -> Any:
        """Round a side or on a cone's side: as on a ball (:meth:`standing_truth`), its foot following its side from
        its -end's outer rim, and its bore from its inner rim, where either slopes (a flaring one's to short of its
        apex: its thirty-ninth and fortieth parts)."""
        slopes = self._slopes(f)
        if slopes is None:
            return self.standing_truth(f, rod)
        k, bored = slopes
        deep = -rod.low if k >= 0.0 else min(-rod.low, 0.99 * self.foot_radius(f) / -k)
        return self.standing_truth(f, rod, (k * deep, bored * deep, -deep))

    def standing_truth(self, f: Feature, rod: Any, foot: tuple[float, float, float] | None = None) -> Any:
        """Its half outline, its -end's piece carried down to the rod's foot (a rod or a tube as wide as its -end),
        turned about the rod's axis (``foot``: its outer rim's spread there, its inner rim's and how deep, following
        its side and its bore: :meth:`side_truth`)."""
        assert f.outline is not None
        shape = outline_of(f.outline[0], dict(f.outline[1]))
        _, inner, outer, _, _ = _turned_ends(f.outline[0], dict(f.outline[1]))["-end"]
        spread, bored, low = foot if foot is not None else (0.0, 0.0, rod.low)
        rims = {(round(inner, 9), 0.0), (round(outer, 9), 0.0)}
        here, sides = shape.start, list(shape.sides)

        def out(x: float) -> float:
            return x + spread if abs(x - outer) <= 1e-9 else x + bored if abs(x - inner) <= 1e-9 and x > 0.0 else x

        for n, (to, centre, clockwise) in enumerate(sides):
            if centre is None and {(round(here[0], 9), round(here[1], 9)), (round(to[0], 9), round(to[1], 9))} == rims:
                down = [((out(here[0]), low), None, False), ((out(to[0]), low), None, False), (to, None, clockwise)]
                carried = Outline2(shape.start, (*sides[:n], *down, *sides[n + 1:]))
                for rim, moved in ((outer, spread), (inner, bored)):
                    if moved != 0.0:  # a straight side or bore one line on down (two, the exact model's union of a
                        # socket with a cone held it 0.006 mm loosely, its volume 0.6 mm3 off: a fuzz's)
                        carried = _straightened(carried, (rim, 0.0))
                return Turned(rod.centre, rod.normal, carried, math.pi / 4)
            here = to
        raise AssertionError(f"{f.id}: its outline has no -end across its axis at height 0")

    def far_end(self, f: Feature) -> tuple[str, float, float] | None:
        """Its +end standing round a side, on a ball or on a cone, a disc or a ring (revision 28, step 4's forty-second
        part: it took nothing the generator drew there)."""
        assert f.outline is not None
        _, inner, outer, _, _ = _turned_ends(f.outline[0], dict(f.outline[1]))["+end"]
        return ("ring", outer, inner) if inner > 0.0 else ("disc", outer, 0.0)

    def far_material(self, f: Feature) -> float:
        """The least of its outline's own under its +end (its other material, line by line, the solver's and the
        judge's own to read)."""
        assert f.outline is not None
        return _turned_ends(f.outline[0], dict(f.outline[1]))["+end"][3]

    def far_through(self, f: Feature) -> bool:
        assert f.outline is not None
        return _turned_ends(f.outline[0], dict(f.outline[1]))["+end"][4]

    def on_round(self, f: Feature, side: _Round, index: int, part: _Part, strict: bool) -> list[Copy]:
        """Standing round a rod's side as a cylinder there does (revision 28, step 4's thirty-fifth part)."""
        return _standing_round(f, side, index, part, strict)

    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        r = _profile_box(f)[1][
            0
        ]  # its widest circle about its axis, the overhang too (place.md: its reach)
        return (r, r), r

    def first(self, f: Feature, part: _Part) -> None:
        _first_revolution(f, part)
        return

    def rise(self, f: Feature) -> float:
        return _profile_box(f)[1][1]

    def faces_of(self, f: Feature) -> tuple[str, ...]:
        return (
            ("+end", "-end") if f.on is None else ("+end",)
        )  # standing, its -end is joined to its face

    def stand_flat(self, f: Feature, copy_index: int, p: Array, n: Array, e1: Array, e2: Array, face: _Flat,
                   part: _Part, strict: bool, feet: list[_Foot], k: int, beyond: frozenset[tuple[int, float]],
                   flush: frozenset[tuple[int, float]]) -> None:  # fmt: skip
        _standing_profile(f, copy_index, p, n, face, part, face.material_under(feet[k]))


ENTRY = Revolution()


def _rim_slope(shape: Outline2, rim: float) -> float:
    """How fast a revolution's side, leaving its -end's rim ``rim`` from its axis, narrows up its axis (``-dr/dh``, an
    arc's along its tangent there; 0 where it leaves it square): the generator's own (revision 28, step 4's
    thirty-ninth part)."""
    at = (rim, 0.0)
    for start, to, centre, _, _, _ in shape.pieces():
        if abs(start[1]) <= 1e-9 and abs(to[1]) <= 1e-9:
            continue  # the -end itself
        if fs.dist(start, at) <= 1e-9:
            other = to
        elif fs.dist(to, at) <= 1e-9:
            other = start
        else:
            continue
        if centre is None:
            along = (other[0] - rim, other[1])
        else:
            along = (centre[1], rim - centre[0])  # square to the radius there, up its axis (below)
            if along[1] < 0.0:
                along = (-along[0], -along[1])
        size = fs.hypot(along[0], along[1])
        if abs(along[0]) <= 1e-9 * size:
            return 0.0
        if along[1] <= 1e-9 * size:
            raise DoesNotFitError("a revolution's side leaves its -end's rim along it")
        return -along[0] / along[1]
    return 0.0


def _straightened(outline: Outline2, corner: tuple[float, float]) -> Outline2:
    """``outline`` without its corner at ``corner`` where the lines either side of it run on straight through it (a
    straight side carried on down its slope: one face, not two), the generator's own (revision 28, step 4's fortieth
    part)."""
    sides = list(outline.sides)
    points = [outline.start, *(to for to, _, _ in sides)]
    for n, (at, centre, _) in enumerate(sides):
        if fs.dist(at, corner) > 1e-9:
            continue
        after = (n + 1) % len(sides)
        before, beyond = points[n], sides[after][0]
        if centre is not None or sides[after][1] is not None:
            return outline
        cross = (at[0] - before[0]) * (beyond[1] - at[1]) - (at[1] - before[1]) * (beyond[0] - at[0])
        if abs(cross) > 1e-9 * fs.dist(at, before) * fs.dist(beyond, at):
            return outline
        if after == 0:  # the corner is where it starts: it starts at the next one instead
            return Outline2(sides[0][0], (*sides[1:n], (sides[0][0], None, False)))
        return Outline2(outline.start, (*sides[:n], *sides[n + 1:]))
    return outline

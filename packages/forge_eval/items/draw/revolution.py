"""How the generator draws for a revolution: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
revolution's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from typing import Any

from forge_eval.generator import (
    Array,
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
    #: wide; its far end takes nothing the generator draws there, for now.
    on_curved = True
    round_foot = True
    side_is_round = False

    def foot_radius(self, f: Feature) -> float:
        assert f.outline is not None
        return _turned_ends(f.outline[0], dict(f.outline[1]))["-end"][2]

    def standing_truth(self, f: Feature, rod: Any) -> Any:
        """Its half outline, its -end's piece carried down to the rod's foot (a rod or a tube as wide as its -end),
        turned about the rod's axis."""
        assert f.outline is not None
        shape = outline_of(f.outline[0], dict(f.outline[1]))
        _, inner, outer, _, _ = _turned_ends(f.outline[0], dict(f.outline[1]))["-end"]
        rims = {(round(inner, 9), 0.0), (round(outer, 9), 0.0)}
        here, sides = shape.start, list(shape.sides)
        for n, (to, centre, clockwise) in enumerate(sides):
            if centre is None and {(round(here[0], 9), round(here[1], 9)), (round(to[0], 9), round(to[1], 9))} == rims:
                down = [((here[0], rod.low), None, False), ((to[0], rod.low), None, False), (to, None, clockwise)]
                return Turned(rod.centre, rod.normal, Outline2(shape.start, (*sides[:n], *down, *sides[n + 1:])),
                              math.pi / 4)
            here = to
        raise AssertionError(f"{f.id}: its outline has no -end across its axis at height 0")

    def far_end(self, f: Feature) -> tuple[str, float, float] | None:
        return None  # its far end takes nothing the generator draws there, for now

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

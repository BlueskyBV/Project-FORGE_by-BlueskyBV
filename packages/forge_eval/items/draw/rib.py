"""How the generator draws for a rib: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
rib's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import random

from forge_eval.generator import (
    Feature,
    Plan,
    _drop_covered,
    _Flat,
    _Part,
    _q,
    _round_box,
)
from forge_eval.items.draw.protocol import DrawKind
from forge_eval.truth import Copy


class Rib(DrawKind):
    key = "rib"
    turnable = True
    #: On a ball's surface or a cone's side, a post just drawn there now and then (revision 28, step 4's 29th part).
    on_curved = True
    new_weight = 2
    new_rank = 0
    stand_height = "height"

    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        s = f.sizes
        run, across = s["length"] / 2, s["thickness"] / 2
        return ((run, across) if f.choices["along"] == axes[0] else (across, run)), 0.0

    def faces_of(self, f: Feature) -> tuple[str, ...]:
        return ("+x", "-x", "+y", "-y", "+z", "-z")

    def draw_new(
        self, rng: random.Random, face: _Flat, top: float, choices: dict[str, str]
    ) -> dict[str, float]:
        choices["along"] = rng.choice(face.axes)
        thickness = _q(rng.uniform(1.0, max(1.1, top / 2)))
        sizes = {"length": _q(rng.uniform(2 * thickness, max(2 * thickness + 0.1, top * 2))), "thickness": thickness,
                 "height": _q(rng.uniform(2, 12))}  # fmt: skip
        return sizes

    def edges_listed(self, target: Feature) -> bool:
        return True

    def rounded(self, f: Feature, target: Feature, copy: Copy, which: str, size: float, part: _Part,
                host: _Flat | None, strict: bool, plan: Plan) -> None:  # fmt: skip
        """Its edges named one by one: the generator rounds none of its sets, for now."""
        assert host is not None
        half, _ = self.footprint(target, host.axes)
        _round_box(f, target, copy, which, size, part, host, strict, plan, (half, target.sizes["height"]))

    def after_rounding(self, f: Feature, target: Feature, part: _Part, made: int, strict: bool) -> None:
        _drop_covered(f, target, part, made, strict)


ENTRY = Rib()

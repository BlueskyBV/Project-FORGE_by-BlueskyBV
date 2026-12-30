"""How the generator draws for a cone: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
cone's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import numpy as np

from forge_eval.generator import (
    TURN_AXES,
    Array,
    DoesNotFitError,
    Feature,
    Plan,
    _Cone,
    _FaceFrame,
    _Flat,
    _Foot,
    _hollow_cone,
    _Part,
    _q,
    _Round,
    _standing_cone,
    _standing_round,
    _t,
    _v,
)
from forge_eval.items.draw.protocol import DrawKind
from forge_eval.truth import Copy, Frustum, Outline2, Step, Turned, unit_of


class Cone(DrawKind):
    key = "cone"
    new_weight = 1
    new_rank = 1
    may_be_zero = frozenset({"top_diameter"})
    openable = ("+end", "-end")
    shelled = 0.5  # a cup, a funnel: half the time
    first_hosts_standing = True
    #: Round a side, on a ball's surface or on a cone's side, a boss just drawn there now and then (revision 28, step
    #: 4's thirty-second and thirty-seventh parts: generator._body_now_and_then), its foot round, no wider at its top;
    #: round a side and on a cone's side its foot following its taper, where it meets them all round.
    on_curved = True
    round_foot = True
    round_far_end = True
    side_is_round = False

    def on_round(self, f: Feature, side: _Round, index: int, part: _Part, strict: bool) -> list[Copy]:
        """Standing round a rod's side as a cylinder there does, its foot following its taper (revision 28, step 4's
        thirty-seventh part)."""
        return _standing_round(f, side, index, part, strict)

    def far_flare(self, f: Feature) -> tuple[float, float]:
        """Wider at its top than its base, standing round a side, on a ball or on a cone, its top's material past its
        base's radius its own alone (revision 28, step 4's forty-first part)."""
        s = f.sizes
        return (s["base_diameter"] / 2, s["length"]) if s["top_diameter"] > s["base_diameter"] else (0.0, 0.0)

    def taper_foot(self, f: Feature) -> tuple[float, float, float] | None:
        s = f.sizes
        return s["base_diameter"] / 2, s["top_diameter"] / 2, s["length"]

    def side_truth(self, f: Feature, rod: Any) -> Any:
        """Itself, its foot following its taper down to the rod's foot (a flared one's, narrowing, to short of where it
        would come to a point), one cone."""
        rb, rt, long = self.taper_foot(f) or (0.0, 0.0, 1.0)
        deep = -rod.low if rt <= rb else min(-rod.low, 0.99 * rb * long / (rt - rb))
        corners: tuple[tuple[float, float], ...] = ((0.0, -deep), (rb + (rb - rt) * deep / long, -deep), (rt, rod.high),
                                                    (0.0, rod.high))  # fmt: skip
        if rt <= 0.0:  # come to a point
            corners = corners[:2] + corners[3:]
        return Turned(rod.centre, rod.normal, Outline2(corners[0], tuple((c, None, False) for c in (*corners[1:], corners[0]))))

    def foot_radius(self, f: Feature) -> float:
        return f.sizes["base_diameter"] / 2

    def standing_truth(self, f: Feature, rod: Any) -> Any:
        """Its foot, the rod as wide as its base, carried up to its point; from there itself."""
        s = f.sizes
        rb, rt = s["base_diameter"] / 2, s["top_diameter"] / 2
        corners: tuple[tuple[float, float], ...] = ((0.0, rod.low), (rb, rod.low), (rb, 0.0), (rt, rod.high),
                                                    (0.0, rod.high))  # fmt: skip
        if rt <= 0.0:  # come to a point
            corners = corners[:3] + corners[4:]
        return Turned(rod.centre, rod.normal, Outline2(corners[0], tuple((c, None, False) for c in (*corners[1:], corners[0]))))

    def far_end(self, f: Feature) -> tuple[str, float, float] | None:
        top = f.sizes["top_diameter"] / 2
        return ("disc", top, 0.0) if top > 0.0 else None

    def stood_side(self, f: Feature, key: tuple[str, int, str], p: Array, up: str, moved: Callable[[Array], Array],
                   square: bool, part: _Part) -> None:  # fmt: skip
        """Its tapered side takes things standing round a side, on a ball or on a cone (revision 28, step 4's
        forty-fifth part), as standing on a face: named along its frame axis ``up`` as it stands upright, from its end
        with the lesser coordinate along it, then moved; nothing right through it on through its foot (it stands on no
        level face)."""
        s = f.sizes
        rb, rt, length = s["base_diameter"] / 2, s["top_diameter"] / 2, s["length"]
        forward = up[0] == "+"
        out = moved(_v(unit_of(up)))
        start = p.copy() if forward else p + length * out
        oriented = None
        if not square:
            upright = _FaceFrame.of_names(p, *TURN_AXES[up[1]], up[1])
            oriented = (_t(moved(upright.u)), _t(moved(upright.v)), _t(moved(upright.n)))
        part.cones[key] = _Cone(key, up[1], start, length, rb if forward else rt, rt if forward else rb, standing=True,
                                joined="start" if forward else "end", oriented=oriented)  # fmt: skip

    def first(self, f: Feature, part: _Part) -> None:
        """The first body (cone.md): its -end at the origin, rising along +z; its ends discs (none at a point), the
        material under each its length out to its smaller end's radius, the cone's own falling from there to nothing
        at its larger end's rim, a cut right through one coming out on the other; its side takes things."""
        s = f.sizes
        rb, rt, length = s["base_diameter"] / 2, s["top_diameter"] / 2, s["length"]
        part.copies[f.id] = [Copy(f.id, 0, None, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), ("x", "y"))]
        part.steps.append(Step(f.id, 0, True, Frustum((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (rb, rt), length)))
        top, bottom = (f.id, 0, "+end"), (f.id, 0, "-end")
        if rt > 0:
            part.flats[top] = _Flat(top, _v((0, 0, length)), _v((0, 0, 1)), ("x", "y"), "disc", (rt, rt), length,
                                    bottom, flare=(rb, length) if rt > rb else (0.0, 0.0))  # fmt: skip
        part.flats[bottom] = _Flat(bottom, np.zeros(3), _v((0, 0, -1)), ("x", "y"), "disc", (rb, rb), length,
                                   top if rt > 0 else None, flare=(rt, length) if rb > rt else (0.0, 0.0))  # fmt: skip
        part.cones[(f.id, 0, "side")] = _Cone((f.id, 0, "side"), "z", np.zeros(3), length, rb, rt)

    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        s = f.sizes
        r = s["base_diameter"] / 2  # its base (place.md: a post's base)
        return (r, r), r

    def foot_of(self, f: Feature, face: _Flat, at: tuple[float, float]) -> _Foot:
        # Its base, or its top where that is wider: what it takes up over the face, kept clear of the rest.
        r = max(f.sizes["base_diameter"], f.sizes["top_diameter"]) / 2
        return _Foot(at, (r, r), r)

    def rise(self, f: Feature) -> float:
        s = f.sizes
        return s["length"]

    def faces_of(self, f: Feature) -> tuple[str, ...]:
        top = ("+end",) if f.sizes["top_diameter"] > 0 else ()
        return top if f.on is not None else (*top, "-end", "side")

    def stand_flat(self, f: Feature, copy_index: int, p: Array, n: Array, e1: Array, e2: Array, face: _Flat,
                   part: _Part, strict: bool, feet: list[_Foot], k: int, beyond: frozenset[tuple[int, float]],
                   flush: frozenset[tuple[int, float]]) -> None:  # fmt: skip
        _standing_cone(f, copy_index, p, n, face, part, face.material_under(feet[k]))

    def limits(self, f: Feature) -> None:
        if not f.sizes["top_diameter"] >= 0:
            raise DoesNotFitError(f"{f.id}: a cone's top is 0 across or more")

    def draw_new(
        self, rng: random.Random, face: _Flat, top: float, choices: dict[str, str]
    ) -> dict[str, float]:
        base = _q(rng.uniform(1.5, max(1.6, top)))
        roll = rng.random()
        tip = (
            0.0
            if roll < 0.25
            else _q(rng.uniform(0.5, 2 * base - 0.5))
            if roll < 0.85
            else _q(2 * base + rng.uniform(0.5, 4))
        )
        sizes = {
            "base_diameter": _q(2 * base),
            "top_diameter": tip,
            "length": _q(rng.uniform(2, 15)),
        }
        return sizes

    def shell_opening(
        self, rng: random.Random, body: Feature
    ) -> tuple[float, tuple[str, ...], float]:
        s = body.sizes
        if s["top_diameter"] <= 0:  # come to a point: a hat, or sealed
            return s["base_diameter"] / 4, rng.choice(((), ("-end",), ("-end",))), s["length"]
        least = min(s["base_diameter"], s["top_diameter"]) / 2
        opened = rng.choice(((), ("+end",), ("+end",), ("-end",), ("+end", "-end")))
        return least, opened, s["length"]

    def floor_opposite(self, body: Feature, opened: tuple[str, ...]) -> bool:
        return body.sizes["top_diameter"] > 0 and self.floored(opened)  # come to a point, no wall is opposite its end

    def hollow(self, f: Feature, body: Feature, plan: Plan, part: _Part, t: float, floor: float, opened: set[str],
               wall: Callable[[str], float]) -> None:  # fmt: skip
        _hollow_cone(f, body, part, t, wall, opened)


ENTRY = Cone()

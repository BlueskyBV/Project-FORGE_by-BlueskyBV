"""How the generator draws for an extrusion: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
extrusion's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

from typing import Any

from forge_numeric import vector as fv

from forge_eval.generator import (
    REACH,
    Array,
    Feature,
    _exit_over,
    _first_extrusion,
    _Flat,
    _flat_axes,
    _Foot,
    _footprint,
    _moved,
    _named,
    _Part,
    _point,
    _profile_box,
    _Round,
    _standing_profile,
    _standing_round,
    _t,
    _turned_frame,
    _widest,
    outline_of,
)
from forge_eval.items.draw.protocol import DrawKind
from forge_eval.truth import Copy, Pushed, Step


class Extrusion(DrawKind):
    key = "extrusion"
    hosts_standing = True
    turnable = True
    turns_all_round = True
    turns_its_outline = True
    #: Round a side, on a ball's surface or a cone's side, a post just drawn there now and then (revision 28, step 4's
    #: thirty-fourth part: generator._as_extrusion), its outline as on a flat face facing its way out; its far end
    #: takes things, its outline there over its own length (its forty-third part: generator._profile_far).
    on_curved = True
    flat_outline = True

    def halves_along(self, f: Feature, up: str, names: tuple[str, str]) -> tuple[float, float]:
        (l1, l2), (h1, h2) = _profile_box(f)
        a1, a2 = _flat_axes(up)
        found = {a1: max(-l1, h1), a2: max(-l2, h2)}
        return found[names[0]], found[names[1]]

    def on_round(self, f: Feature, side: _Round, index: int, part: _Part, strict: bool) -> list[Copy]:
        """Standing round a rod's side as a block there does (revision 28, step 4's thirty-fourth part)."""
        return _standing_round(f, side, index, part, strict)

    def curved_truth(self, f: Feature, solid: Any, first: Array, second: Array) -> Any:
        """Its outline along ``first`` and ``second`` from its point, pushed from as deep as the box round it is carried
        out to its length."""
        assert f.outline is not None
        shape = outline_of(f.outline[0], dict(f.outline[1]))
        return Pushed(solid.centre, _t(first), _t(second), solid.normal, shape, solid.low, solid.high)

    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        (l1, l2), (h1, h2) = _profile_box(
            f
        )  # the box round its outline (about the box's middle: _Flat.foot)
        return ((h1 - l1) / 2, (h2 - l2) / 2), 0.0

    def extent(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        (l1, l2), (h1, h2) = _profile_box(f)
        return (l1, h1), (l2, h2)

    def foot_of(self, f: Feature, face: _Flat, at: tuple[float, float]) -> _Foot:
        half, _ = _footprint(f, face.axes)
        # The box round its outline, which runs along the face's axes from its point (extrusion.md).
        (l1, l2), (h1, h2) = _profile_box(f)
        return _Foot((at[0] + (l1 + h1) / 2, at[1] + (l2 + h2) / 2), half, 0.0)

    def first(self, f: Feature, part: _Part) -> None:
        _first_extrusion(f, part)
        return

    def rise(self, f: Feature) -> float:
        s = f.sizes
        return s["length"]

    def standing_profile(
        self,
        f: Feature,
        index: int,
        base: Array,
        n: Array,
        face: _Flat,
        part: _Part,
        under: float,
    ) -> None:
        assert f.outline is not None
        name, values = f.outline[0], dict(f.outline[1])
        shape = outline_of(name, values)
        up = _named(n)
        length = f.sizes["length"]
        if f.turn is None:
            e1, e2 = face.frame.u, face.frame.v
            part.steps.append(Step(f.id, index, True, Pushed(_t(base), _t(e1), _t(e2), _t(n), shape, 0.0, length),
                                   (REACH, 0.0)))  # fmt: skip
            point = face.frame.plane(base)
            moved = _moved(shape, point[0], point[1])
            (l1, l2), (h1, h2) = moved.box()
            middle = _point(face, ((l1 + h1) / 2, (l2 + h2) / 2)) + length * n
        else:
            # Turned in its face's plane (V2-stage4b-0c.md 3.5, revision 26, item 7): its outline along its own turned
            # axes from its point; its far end that outline in those axes, turned with it.
            e1, e2 = _turned_frame(f, face.frame.u, face.frame.v)
            part.steps.append(Step(f.id, index, True, Pushed(_t(base), _t(e1), _t(e2), _t(n), shape, 0.0, length),
                                   (REACH, 0.0)))  # fmt: skip
            point = (float(fv.matmul(base, e1)), float(fv.matmul(base, e2)))
            moved = _moved(shape, point[0], point[1])
            (l1, l2), (h1, h2) = shape.box()
            middle = base + ((l1 + h1) / 2) * e1 + ((l2 + h2) / 2) * e2 + length * n
            (l1, l2), (h1, h2) = moved.box()
        if face.oriented is not None:
            return  # on a turned item's side, the generator keeps none of its faces, as of a box or a rod there
        far = (f.id, index, "+end")
        part.flats[far] = _Flat(far, middle, n.copy(), _flat_axes(up), "profile", ((h1 - l1) / 2, (h2 - l2) / 2),
                                length + under, _exit_over(face, under), outline=moved, widest=_widest(moved),
                                turn=face.turn + (f.turn or 0.0))  # fmt: skip
        return

    def faces_of(self, f: Feature) -> tuple[str, ...]:
        return (
            ("+end", "-end") if f.on is None else ("+end",)
        )  # standing, its -end is joined to its face

    def stand_flat(self, f: Feature, copy_index: int, p: Array, n: Array, e1: Array, e2: Array, face: _Flat,
                   part: _Part, strict: bool, feet: list[_Foot], k: int, beyond: frozenset[tuple[int, float]],
                   flush: frozenset[tuple[int, float]]) -> None:  # fmt: skip
        _standing_profile(f, copy_index, p, n, face, part, face.material_under(feet[k]))


ENTRY = Extrusion()

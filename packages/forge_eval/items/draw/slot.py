"""How the generator draws for a slot: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
slot's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
import random

import numpy as np
from forge_numeric import scalar as fs

from forge_eval.generator import (
    GAP,
    REACH,
    DoesNotFitError,
    Feature,
    Position,
    _along,
    _everything_round,
    _Flat,
    _holes_apart,
    _out_of_tab_foot,
    _Part,
    _q,
    _Round,
    _RoundFloor,
    _t,
)
from forge_eval.items.draw.protocol import DrawKind
from forge_eval.truth import Copy, Outline2, Prism, Pushed, Step, bounds


class Slot(DrawKind):
    key = "slot"
    flat_round = True
    turnable = True
    flat_weight = 1
    flat_rank = 2
    cut_out = True
    cuts_turned_faces = True
    #: On a ball's surface or a cone's side, as a pocket there (slot.md; revision 28, step 4's twenty-seventh part).
    outlined_on_curved = True

    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        s = f.sizes
        long, short = s["length"] / 2, s["width"] / 2
        corner = short if f.choices["ends"] == "round" else 0.0
        return (
            (long, short) if f.choices["along"] == axes[0] else (short, long)
        ), corner

    def limits(self, f: Feature) -> None:
        s = f.sizes
        if s["length"] < s["width"]:
            raise DoesNotFitError(f"{f.id}: a slot is no shorter than it is wide")

    def draw_on_flat(self, rng: random.Random, face: _Flat, top: float, sizes: dict[str, float],
                     choices: dict[str, str]) -> tuple[str, float, float] | None:  # fmt: skip
        sizes["width"] = _q(rng.uniform(2, max(2.2, top / 1.5)))
        choices["along"] = rng.choice(face.axes)
        choices["ends"] = rng.choice(["round", "square"])
        as_long = choices["ends"] == "round" and rng.random() < 0.2  # a circle
        sizes["length"] = (
            sizes["width"] if as_long else _q(sizes["width"] + rng.uniform(2, top * 2))
        )
        return None


    def on_round(self, f: Feature, side: _Round, index: int, part: _Part, strict: bool) -> list[Copy]:
        """A slot round a rod's side (slot.md, "Round a side"): a keyway, along its axis, its width round it; or one
        running round it, along an axis square to the side's, its length round it (:func:`round_floored`)."""
        length, width = f.sizes["length"] / 2, f.sizes["width"] / 2
        corner = width if f.choices["ends"] == "round" else 0.0
        if f.choices.get("along") == side.axis:
            return round_floored(f, side, index, part, strict, length, width, corner)
        return round_floored(f, side, index, part, strict, width, length, corner)

    def on_bore(self, f: Feature, key: tuple[str, int, str], side: _Round, index: int, part: _Part,
                strict: bool) -> list[Copy]:  # fmt: skip
        """A keyway out of a bore, along its axis (an inside keyway: :func:`bore_floored`)."""
        if f.choices.get("along") != side.axis:
            raise DoesNotFitError(f"{f.id}: a keyway runs along a bore")
        long, wide = f.sizes["length"] / 2, f.sizes["width"] / 2
        return bore_floored(f, key, side, index, part, strict, long, wide,
                            wide if f.choices["ends"] == "round" else 0.0)  # fmt: skip


def round_floored(f: Feature, side: _Round, index: int, part: _Part, strict: bool, long: float, wide: float,
                  corner: float, outline: Outline2 | None = None, floored: bool = False) -> list[Copy]:  # fmt: skip
    """A flat-floored cut round a rod's side, a keyway or a pocket (slot.md, pocket.md, "Round a side"): its outline
    on the plane touching the side along the line through its point, ``long`` half along the side's axis and ``wide``
    half round it, its corners rounded to ``corner``; square to that plane, at an angle round it (a circle of them,
    blind), along it from its ends; blind, or right through (a tube's wall until it is in the bore all across; a solid
    rod's, across it), or, from a solid rod's side, through everything (revision 28, step 4: as far as all made before
    it reaches behind its mouth, and on past it). ``outline``: one of its own (a hexagonal pocket's, a pocket of a drawn
    outline: revision 28, step 4) the box round which is that, its first axis round the side the way the side's frame's
    ``u`` goes there (the axis across its way out), its second along the axis, pushed so; blind or right through.
    ``floored``: a pocket's, whose floor, blind, takes a hole (``_Part.floors``: revision 28, step 4)."""
    everything = f.end is not None and f.end.face is None and not f.end.next
    if outline is not None and everything:
        raise DoesNotFitError(f"{f.id}: round a side, a {f.kind} of an outline of its own is blind or right through")
    if f.pattern is not None and (f.pattern.kind != "circle" or f.depth is None):
        raise DoesNotFitError(f"{f.id}: round a side, a {f.kind} goes round it in a circle, blind")
    if side.leans or (f.end is not None and not everything):
        raise DoesNotFitError(f"{f.id}: a {f.kind} goes into a rod's side or a tab's round end, blind, right through or "
                              "through everything")  # fmt: skip
    if side.half is not None and (f.pattern is not None or everything):
        raise DoesNotFitError(f"{f.id}: into a tab's round end, one {f.kind}, blind or right through")
    if everything and side.bore > 0:
        raise DoesNotFitError(f"{f.id}: through everything round a rod's whole side, here")
    if set(f.place) - {side.axis}:
        raise DoesNotFitError(f"{f.id}: round a side, placed along its axis")
    w = side.frame.n
    zero, quarter = side.frame.u, side.frame.v
    start = f.angle if f.angle is not None else (side.half if side.half is not None else 0.0)
    n = f.pattern.counts["count"] if f.pattern is not None else 1
    angles = [start + k * 360.0 / n for k in range(n)]
    along = _along(f.place.get(side.axis, Position("none")), side, long)
    if f.depth is not None:
        deep: float | None = f.depth
    elif side.half is not None:  # right through a tab's round end, out of its far flat side (revision 28, step 4)
        deep = side.through_end(f, angles[0], wide)
    elif side.bore > 0:
        if wide >= side.bore - GAP:
            raise DoesNotFitError(f"{f.id} is as wide as the bore it goes into")
        deep = side.radius - math.sqrt(side.bore * side.bore - wide * wide)
    else:
        deep = None
    reach = fs.hypot(long, wide)
    alls = None
    if everything:  # its mouth asked round its rim and within it, along the side's axis and round it
        rim = _rim(long, wide, corner)
        within = [(long * a, wide * b) for a in (-0.6, -0.3, 0.0, 0.3, 0.6) for b in (-0.6, -0.3, 0.0, 0.3, 0.6)]
        ways = []
        for a in angles:
            radial = fs.cos(math.radians(a)) * zero + fs.sin(math.radians(a)) * quarter
            ways.append((side.frame_at(radial, along).origin, radial, w,
                         np.asarray(np.cross(radial, w), dtype=np.float64)))
        alls = _everything_round(f, ways, reach, part, strict, [*rim, *within])
    if strict:
        if along - long < GAP + side.margin[0] or along + long > side.length - GAP - side.margin[1]:
            raise DoesNotFitError(f"{f.id} runs past the side's end, or onto a rounding of its rim")
        if f.depth is None and side.bore > 0 and (along - long < side.bored[0] + GAP
                                                 or along + long > side.bored[1] - GAP):  # fmt: skip
            raise DoesNotFitError(f"{f.id} would come out onto an end's wall inside")
        if f.depth is not None and (f.depth > 0.8 * side.radius
                                    or (side.bore > 0 and f.depth > side.radius - side.bore - GAP)):  # fmt: skip
            raise DoesNotFitError(f"{f.id} is deeper than the rod or its wall, here")
        if wide > side.radius / 2:
            raise DoesNotFitError(f"{f.id} is too wide for the rod, here")
        if f.depth is not None and f.depth < side.radius - math.sqrt(side.radius * side.radius - wide * wide) + GAP:
            # Its walls round the side would be in the air, past where the side falls away under its edges.
            raise DoesNotFitError(f"{f.id} is no deeper than the side falls away under its edges")
        if side.half is not None:  # into a tab's round end: all of it on its half, in the tab under its edges
            side.on_half(f, angles, wide)
            if f.depth is not None and f.depth > min(side.end_exits(wide, angles[0])) - GAP:
                raise DoesNotFitError(f"{f.id} is deeper than the tab under it")
            if f.depth is None:  # out of its side into air: clear of all else made but the tab and what it stands on
                radial = fs.cos(math.radians(angles[0])) * zero + fs.sin(math.radians(angles[0])) * quarter
                p0 = side.frame_at(radial, along).origin
                if side.down_the_tab(angles[0], wide):  # on down the tab and through what it stands on (revision 28)
                    _out_of_tab_foot(f, side, p0, radial, fs.hypot(long, wide), float(deep or 0.0), part)
                tool = Prism(_t(p0), _t(w), _t(np.cross(radial, w)), _t(radial), (long, wide), corner,
                             -(float(deep or 0.0) + REACH), 0.0)  # fmt: skip
                lo, hi = bounds(tool)
                host = side.key[0]
                beside = {host, *(c.host[0] for c in part.copies.get(host, []) if c.host is not None)}
                for earlier in (*part.steps, *part.late):
                    its_lo, its_hi = bounds(earlier.solid)
                    if earlier.item not in beside and np.all(lo <= its_hi) and np.all(its_lo <= hi):
                        raise DoesNotFitError(f"{f.id} right through {host}'s round end cuts into {earlier.item}")
        mine = [(along, a, reach, deep) for a in angles]
        for k, here in enumerate(mine):
            for other in side.taken + mine[:k]:
                if not _holes_apart(here, other, side.radius):
                    raise DoesNotFitError(f"{f.id} meets something else round the side")
    made = []
    for k, a in enumerate(angles):
        radial = fs.cos(math.radians(a)) * zero + fs.sin(math.radians(a)) * quarter
        p = side.frame_at(radial, along).origin
        copy_index = index + k
        made.append(Copy(f.id, copy_index, side.key, _t(p), _t(radial), None))
        depth = alls[k] if alls is not None else 2 * side.radius if deep is None else deep
        across = np.asarray(np.cross(radial, w), dtype=np.float64)
        solid: Prism | Pushed = (
            Prism(_t(p), _t(w), _t(across), _t(radial), (long, wide), corner, -depth, 0.0) if outline is None
            else Pushed(_t(p), _t(np.cross(w, radial)), _t(w), _t(radial), outline, -depth, 0.0))  # fmt: skip
        part.steps.append(Step(f.id, copy_index, False, solid, (REACH if f.depth is None else 0.0, REACH)))
        if floored and f.depth is not None and outline is None and side.half is None and (side.bore <= 0.0 or (
                abs(wide - side.bore) > GAP and side.bored[0] + GAP <= along - long
                and along + long <= side.bored[1] - GAP)):  # fmt: skip
            # Its floor, which takes a hole (revision 28, step 4): on a solid rod, or over a tube's bore or a hollowed
            # cylinder's hollow all along it, all across or some past it round the side (its twenty-eighth part), its
            # edge clear of the bore's by the gap.
            key = (f.id, copy_index, "bottom")
            part.floors[key] = _RoundFloor(key, side, p, radial, f.depth, (wide, long), corner, a, along)
    side.taken += [(along, a, reach, deep) for a in angles]
    return made


def bore_floored(f: Feature, key: tuple[str, int, str], side: _Round, index: int, part: _Part, strict: bool,
                 long: float, wide: float, corner: float) -> list[Copy]:  # fmt: skip
    """A keyway or a pocket out of a tube's bore (slot.md, pocket.md, "Round a side"; revision 28, step 4): its outline
    on the plane touching the bore along the line through its point, ``long`` half along its axis and ``wide`` half
    round it, its corners rounded to ``corner``; out square to that plane from the bore's air, at an angle round it (a
    circle of them, blind), along it from its ends; blind (no deeper than the least of the wall under it, at its
    outline's edges round it) or out through the wall. Kept, in the wall, as a hole from inside is
    (:func:`~forge_eval.generator._on_bore`)."""
    if f.end is not None or side.half is not None or side.leans:
        raise DoesNotFitError(f"{f.id}: out of a bore, a {f.kind} is blind or out through the wall")
    if f.pattern is not None and (f.pattern.kind != "circle" or f.depth is None):
        raise DoesNotFitError(f"{f.id}: out of a bore, a {f.kind} goes round it in a circle, blind")
    if set(f.place) - {side.axis} or f.turn is not None:
        raise DoesNotFitError(f"{f.id}: out of a bore, placed along its axis and at an angle round it")
    bore, outer = side.bore, side.radius
    if bore <= 0.0:
        raise DoesNotFitError(f"{f.id}: {key[0]} has no bore")
    wall = outer - bore
    least = math.sqrt(max(outer * outer - wide * wide, 0.0)) - bore
    through = f.depth is None
    start = f.angle if f.angle is not None else 0.0
    n = f.pattern.counts["count"] if f.pattern is not None else 1
    angles = [start + k * 360.0 / n for k in range(n)]
    along = _along(f.place.get(side.axis, Position("none")), side, long)
    reach = fs.hypot(long, wide)
    if strict:
        if along - long < GAP + side.margin[0] or along + long > side.length - GAP - side.margin[1]:
            raise DoesNotFitError(f"{f.id} runs past the bore's end, or onto a rounding of its rim")
        if along - long < side.bored[0] + GAP or along + long > side.bored[1] - GAP:
            raise DoesNotFitError(f"{f.id} would run onto an end's wall inside")
        if wide > bore / 2:
            raise DoesNotFitError(f"{f.id} is too wide for the bore, here")
        if f.depth is not None and f.depth > least - GAP:
            raise DoesNotFitError(f"{f.id} is deeper than the tube's wall under it")
        mine = [(along, a, reach, wall) for a in angles]
        for k, here in enumerate(mine):
            for other in side.taken + mine[:k]:
                if not _holes_apart(here, other, outer):
                    raise DoesNotFitError(f"{f.id} meets another hole, or what stands, round the side")
        if through and any(lo < along + long + GAP and hi > along - long - GAP for lo, hi in side.standing):
            raise DoesNotFitError(f"{f.id} would come out under what stands round the side")
    w = side.frame.n
    zero, quarter = side.frame.u, side.frame.v
    host = key[0]
    beside = {host, *(c.host[0] for c in part.copies.get(host, []) if c.host is not None)}
    sag = bore - math.sqrt(max(bore * bore - wide * wide, 0.0))
    made = []
    for k, a in enumerate(angles):
        radial = fs.cos(math.radians(a)) * zero + fs.sin(math.radians(a)) * quarter
        p = side.start + along * w + bore * radial
        out = -radial
        across = np.asarray(np.cross(out, w), dtype=np.float64)
        depth = wall if through else float(f.depth or 0.0)
        # From just past where the bore's curve leaves its outline, in the bore's air, out to its depth; carried on into
        # the air past it where it comes out.
        solid = Prism(_t(p), _t(w), _t(across), _t(out), (long, wide), corner, -depth, sag + REACH)
        if strict:
            lo, hi = bounds(solid)
            for earlier in (*part.steps, *part.late):
                its_lo, its_hi = bounds(earlier.solid)
                if earlier.item not in beside and np.all(lo <= its_hi + GAP) and np.all(its_lo <= hi + GAP):
                    raise DoesNotFitError(f"{f.id} cuts into {earlier.item}")
        copy_index = index + k
        part.steps.append(Step(f.id, copy_index, False, solid, (REACH if through else 0.0, 0.0)))
        air = bounds(Prism(_t(p), _t(w), _t(across), _t(out), (long, wide), corner, 0.0, bore))
        part.kept.append((f"{f.id} inside {host}'s bore", np.asarray(air[0]) - GAP / 2, np.asarray(air[1]) + GAP / 2,
                          f.id))  # fmt: skip
        made.append(Copy(f.id, copy_index, key, _t(p), _t(out), None))
    side.taken += [(along, a, reach, wall) for a in angles]
    return made


def _rim(h1: float, h2: float, r: float, n: int = 8) -> list[tuple[float, float]]:
    """Points round a rectangle's rim, ``h1`` and ``h2`` its half sizes, its corners rounded to ``r`` (a round-ended
    slot's ``r`` its half width): ``n`` along each straight side, ``n`` round each corner."""
    found: list[tuple[float, float]] = []
    for k in range(n + 1):
        t = 2.0 * k / n - 1.0
        found += [((h1 - r) * t, h2), ((h1 - r) * t, -h2), (h1, (h2 - r) * t), (-h1, (h2 - r) * t)]
        c, s = fs.cos(0.5 * math.pi * k / n), fs.sin(0.5 * math.pi * k / n)
        found += [(q1 * (h1 - r + r * c), q2 * (h2 - r + r * s)) for q1 in (-1.0, 1.0) for q2 in (-1.0, 1.0)]
    return found


ENTRY = Slot()

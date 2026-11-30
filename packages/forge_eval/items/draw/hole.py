"""How the generator draws for a hole: its entry in the ``draw`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
hole's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
import random

import numpy as np
from forge_numeric import scalar as fs

from forge_eval.generator import (
    GAP,
    REACH,
    Array,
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
    _t,
)
from forge_eval.items.draw.protocol import DrawKind
from forge_eval.truth import Copy, Prism, Step, bounds


class Hole(DrawKind):
    key = "hole"
    on_curved = True
    starts_out = True
    curved_weight = 5
    curved_rank = 1

    def curved_sizes(self, rng: random.Random, radius: float) -> tuple[dict[str, float], float | None, float]:
        sizes = {"diameter": _q(rng.uniform(1.0, max(1.1, radius / 3)))}
        return sizes, _q(rng.uniform(0.5, max(0.6, radius * 0.6))), sizes["diameter"] / 2
    leans = True
    round_rim = True
    flat_weight = 4
    flat_rank = 0
    cut_out = True
    cuts_turned_faces = True
    misfits = True

    def footprint(
        self, f: Feature, axes: tuple[str, str]
    ) -> tuple[tuple[float, float], float]:
        s = f.sizes
        r = s["diameter"] / 2
        if f.recess is not None:
            r = max(r, f.recess[1] / 2)
        return (r, r), r

    def on_round(
        self, f: Feature, side: _Round, index: int, part: _Part, strict: bool
    ) -> list[Copy]:
        row = f.pattern is not None and f.pattern.kind == "row"
        if f.pattern is not None and (f.pattern.kind not in ("circle", "row") or side.half is not None):
            raise DoesNotFitError(
                f"{f.id}: round a side, copies go round it (a circle) or along it (a row); on a tab's round end, one"
            )
        if row and (f.pattern is None or f.pattern.axis != side.axis):
            raise DoesNotFitError(f"{f.id}: round a side, a row runs along its axis")
        if set(f.place) - {side.axis} or f.recess is not None:
            raise DoesNotFitError(
                f"{f.id}: round a side, a plain hole placed along its axis, here"
            )
        # Through everything (item 2b's third step): from its point along its radius, through what is behind it too.
        everything = f.end is not None and f.end.face is None and not f.end.next
        up_to = f.end is not None and f.end.face is not None and f.depth is not None  # as deep as drawn (2b's fourth)
        if f.end is not None and not (everything or (up_to and side.half is None and not side.leans)):
            raise DoesNotFitError(f"{f.id}: round a side, a hole is blind, right through it, through everything or up "
                                  "to a face")  # fmt: skip
        r = f.sizes["diameter"] / 2
        w = side.frame.n
        zero, quarter = side.frame.u, side.frame.v
        start = f.angle if f.angle is not None else (side.half or 0.0)
        n = f.pattern.counts["count"] if f.pattern is not None else 1
        angles = [start + k * 360.0 / n for k in range(n)] if not row else [start]
        pos = f.place.get(side.axis, Position("none"))
        along = _along(pos, side, r)
        # A row along the side (place.md, "On a round side"): from an end, its nearest copy where the position puts
        # it, the rest on away from that end; else about its centre. From its minus end.
        steps = [0.0]
        if row and f.pattern is not None:
            pitch, count = f.pattern.values["pitch"], f.pattern.counts["count"]
            steps = [(k - (count - 1) / 2) * pitch for k in range(count)]
            if pos.mode == "side":
                along -= max(steps) if pos.side[0] == "+" else min(steps)
        if everything and (side.half is not None or side.bore > 0 or row):
            raise DoesNotFitError(f"{f.id}: through everything round a rod's whole side, here")
        radials = [fs.cos(math.radians(a)) * zero + fs.sin(math.radians(a)) * quarter for a in angles]
        spots = [(a, u, along + st) for a, u in zip(angles, radials, strict=True) for st in steps]
        alls = (_everything_round(f, [(side.frame_at(u, along).origin, u, w, np.asarray(np.cross(u, w), dtype=np.float64))
                                      for u in radials], r, part, strict) if everything else None)  # fmt: skip
        if strict:
            side.on_half(f, angles, r)
        # Through a tube's wall: until it is in the bore all across its mouth (hole.md); a solid rod's, across it.
        if f.depth is not None:
            deep: float | None = f.depth
        elif side.half is not None and not everything:  # right through a tab's round end (revision 28, step 4)
            deep = side.through_end(f, angles[0], r)
            if strict:  # out of its side into air: clear of all else made but the tab and what it stands on
                radial = radials[0]
                p0 = side.frame_at(radial, along).origin
                if side.down_the_tab(angles[0], r):  # on down the tab and through what it stands on (revision 28)
                    _out_of_tab_foot(f, side, p0, radial, r, deep, part)
                tool = Prism(_t(p0), _t(w), _t(np.cross(radial, w)), _t(radial), (r, r), r, -(deep + REACH), 0.0)
                lo, hi = bounds(tool)
                host = side.key[0]
                beside = {host, *(c.host[0] for c in part.copies.get(host, []) if c.host is not None)}
                for earlier in (*part.steps, *part.late):
                    its_lo, its_hi = bounds(earlier.solid)
                    if earlier.item not in beside and np.all(lo <= its_hi) and np.all(its_lo <= hi):
                        raise DoesNotFitError(f"{f.id} right through {host}'s round end cuts into {earlier.item}")
        elif side.bore > 0:
            if r >= side.bore:
                raise DoesNotFitError(f"{f.id} is as wide as the bore it goes into")
            deep = side.radius - math.sqrt(side.bore * side.bore - r * r)
        else:
            deep = None
        low, high = min(sp[2] for sp in spots), max(sp[2] for sp in spots)
        if strict:
            if (
                low - r < GAP + side.margin[0]
                or high + r > side.length - GAP - side.margin[1]
            ):
                raise DoesNotFitError(
                    f"{f.id} runs past the side's end, or onto a rounding of its rim"
                )
            if (
                f.depth is None
                and side.bore > 0
                and (low - r < side.bored[0] + GAP or high + r > side.bored[1] - GAP)
            ):
                # Through the wall only where the bore is all across its mouth: by a hollowed cylinder's end, it
                # would come out half into the hollow and half into the end's wall (generated part 566).
                raise DoesNotFitError(
                    f"{f.id} would come out onto an end's wall inside"
                )
            if f.depth is not None and f.depth > side.radius:
                raise DoesNotFitError(f"{f.id} is deeper than the rod's radius, here")
            if (
                f.depth is not None
                and side.bore > 0
                and f.depth > side.radius - side.bore - GAP
            ):
                raise DoesNotFitError(f"{f.id} is deeper than the tube's wall")
            if r > side.radius / 2 or (side.bore > 0 and r > side.bore - GAP):
                raise DoesNotFitError(f"{f.id} is too wide for the rod, here")
            mine = [(at, a, r, deep) for a, _, at in spots]
            for k, hole in enumerate(mine):
                for other in side.taken + mine[:k]:
                    if not _holes_apart(hole, other, side.radius):
                        raise DoesNotFitError(
                            f"{f.id} meets another hole round the side"
                        )
        made = []
        for k, (_, radial, at) in enumerate(spots):
            p = side.frame_at(radial, at).origin
            copy_index = index + k
            made.append(Copy(f.id, copy_index, side.key, _t(p), _t(radial), None))
            depth = alls[k] if alls is not None else 2 * side.radius if deep is None else deep
            e1 = w
            e2 = np.asarray(np.cross(radial, w), dtype=np.float64)
            part.steps.append(Step(f.id, copy_index, False, Prism(_t(p), _t(e1), _t(e2), _t(radial), (r, r), r, -depth, 0.0),
                                   (REACH if f.depth is None else 0.0, REACH)))  # fmt: skip
        side.taken += [(at, a, r, deep) for a, _, at in spots]
        return made

    def cut_solid(
        self,
        f: Feature,
        p: Array,
        e1: Array,
        e2: Array,
        n: Array,
        depth: float,
        face: _Flat,
    ) -> tuple[Prism, float]:
        radius = f.sizes["diameter"] / 2
        return Prism(
            _t(p), _t(e1), _t(e2), _t(n), (radius, radius), radius, -depth, 0.0
        ), radius

    def roundable(self, first: bool) -> tuple[str, ...]:
        return () if first else ("top",)

    def turned(self, angle: float) -> list[float]:
        """A hole turned a little round its side."""
        return [angle + d for d in (6.0, -6.0, 12.0, -12.0, 20.0, -20.0)]

    def draw_on_flat(self, rng: random.Random, face: _Flat, top: float, sizes: dict[str, float],
                     choices: dict[str, str]) -> tuple[str, float, float] | None:  # fmt: skip
        recess = None
        sizes["diameter"] = _q(rng.uniform(1.5, top))
        if rng.random() < 0.2:
            recess = (
                "counterbore",
                _q(sizes["diameter"] + rng.uniform(1.5, 5)),
                _q(rng.uniform(0.5, 2.0)),
            )
        elif rng.random() < 0.15:
            recess = ("countersink", _q(sizes["diameter"] + rng.uniform(1.0, 4)), 90.0)
        return recess

    def most_rounding(self, target: Feature, which: str) -> tuple[str, float]:
        s = target.sizes
        most = min(s["diameter"], 4.0)
        return which, most

    def round_mouth(self, target: Feature) -> bool:
        return True


ENTRY = Hole()

"""The broad fuzz: drafts drawn wildly over every kind, face, place and option, each asked about or built and judged.

Stage 4's exit harness (``tests/v2_exit4.py``) draws parts the generator
means to be right and holds what is built to the generator's own shape.
This draws what a person or a writer might ask for, right or not: any item
on any face of any other, over its edge, through it, inside it, beside it,
leaning, turned, sunk, patterned, rounded, hollowed; sizes to two places or
as the round fractions people write (flush, tangent, as wide as what it is
on). Nothing knows beforehand whether such a draft can be made, so what is
held is Forge's promise itself (docs/V2-plan.md, 1.1): every draft either

- is **said**: a fault, a question, a CAN'T or an UNABLE, before it is
  built (its judge's CAN'T among them; and, once a build is refused, a part's
  that comes apart, :mod:`forge_occ.apart`, and a rounding's that has no room,
  :mod:`forge_occ.room`, and a cut's that has nothing left to take,
  :mod:`forge_occ.spent`); or
- is **passed**: built, and held by nothing of its spec's own judge
  (:class:`forge_checks.judge.Judge`).

Anything else is a fault of Forge's: **refused** (nothing said, and every
way to make it refused), **held** (built, and not what its spec says, or
not shown to be), **error** (something raised). Every :data:`EVERY` th
draft passed also has its three files written, each read back and judged,
and its second kernel agreed with, as the exit harness does. And of every
one not turned, each rule a rounding could name its edges by is asked of
the part and of the judge's own shape (``v2_rules``): the two come to the
same edges, or it is held.

An item the spec checks have something to say of is mostly drawn again, so
that a draft goes on to be built: a seed is one draft on any machine, but
another where the checks change, so a fault's record keeps its draft.
Seeds from 100,000 on draw more of one thing than the rest (:data:`MIXES`):
roundings upon roundings of one item's edges, long drafts, cuts across cuts, and
ordinary parts, their sizes and places round numbers that fall together. From
500,000 on they are not drawn: every plain combination, one after another
(``v2_grid``); from 600,000 on, things that lean, rounded where they meet
their faces; from 700,000 on, edges named one by one; from 800,000 on, by a
rule, of all that was made before; from 900,000 on, on the rims of open hollows
and tubes, and on the floors of what is cut round their mouths; from 1,000,000 on,
things made after a rounding, a bevel or a thread; from 1,100,000 on, cuts and
rules of the part as it stood once something was made.
Each seed's record is a line
of ``records.jsonl`` in the output folder, run by the exit harness's own
workers (a worker that dies or hangs is a fault of its seed, and the run
goes on), and ``report.md`` sums them.

Run it: ``python tests/v2_fuzz.py --from 0 --to 1000 --workers 2``. One
seed's draft is printed by ``--show SEED`` (a kept one by ``--draft FILE``
beside it), and ``--shrink SEED`` takes away
what its fault doesn't need (items, options, then sizes to rounder ones)
and prints the least draft that still ends the same way (``--least SECONDS``
does so for each fault of a run, in its record). ``--kept FILE`` runs the
drafts a file of records keeps: the faults found, once closed, are kept in
``tests/v2_fuzz_kept.jsonl``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import random
import re
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

#: This tree's own tests and packages, ahead of any installed (as tests/v2_exit4.py).
_TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(_TESTS), str(_TESTS.parent / "packages")]

import v2_exit4 as exit4  # noqa: E402
import v2_grid  # noqa: E402

#: Of the drafts built and passed, one in this many also has its files and its second kernel judged.
EVERY = 2
#: The seed of every part's fresh probes.
PROBE_SEED = 2026
#: How often a size or a place is one of the round fractions people write, not two places drawn.
_ROUND = 0.35
#: How many times an item is drawn before the draft goes on without it.
_TRIES = 12
_WHAT = ("standing", "cut", "rounding", "shell", "letters", "thread", "beside")


@dataclass(frozen=True)
class Mix:
    """What a draft is mostly made of: how much of each of :data:`_WHAT`, how many items follow the first, how often
    a rounding is of the item last rounded, whether its sizes are ``plain`` (:class:`_Plain`), and how much leans."""

    weights: tuple[float, ...] = (6, 7, 4, 1.6, 1.0, 1.0, 0.8)
    lengths: tuple[int, ...] = (1, 2, 2, 3, 3, 4, 5, 6, 8)
    again: float = 0.0
    plain: bool = False
    #: How often an item that can leans (a cut, eight tenths as often), and how often then a rounding is where one meets
    #: its face.
    leans: float = 0.1
    feet: float = 0.0
    #: How often a box's rounding names its edges one by one (schema 1.17).
    listed: float = 0.0
    #: How often the last thing made is a rounding of what a rule comes to (schema 1.18); then so often again, another.
    ruled: float = 0.0
    #: How often an item is drawn on the rim round a hollow's mouth or a tube's bore, or on the floor of a pocket round
    #: one, where there is one; the first body is then one with one, or has a shell open on a face.
    rims: float = 0.0
    #: How often what is drawn is said to be made after something drawn before it (schema 1.19), a rounding mostly.
    after: float = 0.0
    #: How often a cut through what is there, or a rule, is of the part as it stood once something was made (schema 1.19).
    stood: float = 0.0


#: The mix a seed draws from, by its hundred thousands; those past the last draw from the last (from 500,000 on, drawn
#: by the table's own: ``v2_grid``).
MIXES = (
    Mix(),
    Mix((3, 3, 12, 2, 0.2, 0.4, 0.2), (2, 3, 4, 4, 5, 6, 7), 0.6),
    Mix(lengths=(9, 10, 11, 12, 14)),
    Mix((3, 12, 3, 2, 0.5, 0.8, 0.5), (3, 4, 5, 6, 7)),
    Mix((5, 6, 6, 2.5, 0.4, 0.8, 0.2), (2, 3, 4, 5, 6, 7), 0.3, plain=True),
    Mix(),
    Mix((9, 6, 12, 0.5, 0.3, 0.5, 0.3), (3, 4, 5, 6, 7, 8), leans=0.9, feet=0.9),
    Mix((6, 5, 14, 2, 0.2, 0.4, 0.3), (3, 4, 5, 6, 7), 0.5, listed=0.8),
    Mix((6, 7, 2, 1.2, 0.3, 0.3, 0.3), (1, 2, 2, 3, 3, 4, 5), ruled=0.95),
    Mix((6, 10, 3, 0.5, 0.4, 0.2, 0.2), (1, 1, 2, 2, 3, 4), rims=0.85),
    Mix((5, 9, 9, 0.7, 0.4, 0.8, 0.4), (2, 3, 3, 4, 5, 6), again=0.2, listed=0.15, ruled=0.1, after=0.7),
    Mix((8, 8, 5, 1.2, 0.3, 0.3, 0.3), (2, 3, 3, 4, 5, 6), again=0.1, listed=0.1, ruled=0.5, after=0.15, stood=0.8),
)
#: A box's twelve edges, each by the two faces it lies between.
_LISTED = tuple(s + a + t + b for a, b in ("xy", "xz", "yz") for s in "+-" for t in "+-")

_NOUNS = {
    "block": "block", "cylinder": "rod", "tube": "tube", "cone": "cone", "extrusion": "extrusion",
    "revolution": "revolution", "hole": "hole", "slot": "slot", "pocket": "pocket", "boss": "boss", "post": "post",
    "tab": "tab", "rib": "rib", "fillet": "rounded", "chamfer": "bevelled", "shell": "hollowed", "text": "letters",
    "thread": "threaded",
}  # fmt: skip


def _noun(item: dict[str, Any]) -> str:
    """The word a brief names an item by."""
    if item["kind"] == "sphere":
        return "ball" if item["portion"]["choose"] == "whole" else "dome"
    return _NOUNS[item["kind"]]


#: Between the reasons of a record's one line.
_AND = " | "

SO = {"assumed": "so"}


def _mm(value: float) -> dict[str, Any]:
    return {"value": round(value, 3), "unit": "mm", "from": SO}


def _deg(value: float) -> dict[str, Any]:
    return {"value": round(value, 2), "unit": "deg", "from": SO}


def _choose(value: str) -> dict[str, Any]:
    return {"choose": value, "from": SO}


def _count(n: int) -> dict[str, Any]:
    return {"count": n, "from": SO}


# ----------------------------------------------------------------------
# What is drawn on
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _Face:
    """A face things can be drawn on: its item and name, what it is like, its half sizes, and the material under it."""

    item: str
    name: str
    like: str  # "flat", "round" (a side or a bore), "ball", "cone"
    a: float  # flat: half along u; round, cone: half along the axis; ball: its radius
    b: float  # flat: half along v; round, cone: its radius
    deep: float
    disc: bool = False
    bore: bool = False
    hole: float = 0.0  # a ring's: the radius of the hole in its middle
    #: A rim round a hollow's mouth, or a floor round one: its outer half sizes along u and v, and the mouth's.
    rim: tuple[float, float, float, float] | None = None

    @property
    def least(self) -> float:
        """The size what is on it is drawn against."""
        if self.rim is not None:
            oa, ob, ia, ib = self.rim
            return max(min(oa - ia, ob - ib), 0.2) * 1.3
        if self.hole:
            return max(1.42 * self.a - self.hole, 0.2) * 1.3
        if self.like == "flat":
            return 2.0 * min(self.a, self.b)
        if self.like == "ball":
            return 1.4 * self.a
        return min(2.0 * self.a, 1.4 * self.b)


@dataclass
class _Drawn:
    """An item drawn: its draft, and the faces it gives."""

    item: dict[str, Any]
    faces: list[_Face] = field(default_factory=list)
    edges: tuple[str, ...] = ()
    size: float = 1.0
    round_: float | None = None  # its diameter, where a thread may go on it
    hollow: tuple[float, float, float] | None = None  # the box or rod a shell may hollow


class _Plain(random.Random):
    """Numbers as people write them: of a range, one of the few round ones in it, so that sizes and places fall together
    as a person's do (a boss as wide as its block, a bore through a slot's middle, two walls flush), which numbers drawn
    evenly never do."""

    _STEPS = (100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01)

    def uniform(self, a: float, b: float) -> float:
        lo, hi = min(a, b), max(a, b)
        for step in self._STEPS:
            first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
            if last - first >= 2:
                return round(self.randint(first, last) * step, 3)
        return super().uniform(a, b)


class _Draw:
    """One draft, drawn."""

    def __init__(self, seed: int) -> None:
        self.mix = MIXES[min(seed // 100_000, len(MIXES) - 1)]
        self.r = (_Plain if self.mix.plain else random.Random)(f"v2_fuzz {seed}")
        self.made: list[_Drawn] = []
        self.n = 0

    # -- numbers -------------------------------------------------------
    def chance(self, p: float) -> bool:
        return self.r.random() < p

    def size(self, lo: float, hi: float) -> float:
        """A size between two, to two places, or, now and then, a round one."""
        x = self.r.uniform(lo, hi)
        if self.chance(_ROUND):
            step = 5.0 if x > 20 else 1.0 if x > 4 else 0.5
            rounded = round(x / step) * step
            if lo <= rounded <= hi and rounded > 0:
                return rounded
        return max(round(x, 2), 0.05)

    def part_of(self, whole: float, lo: float, hi: float) -> float:
        """A size as a part of another: drawn, or, now and then, one of the simple fractions people write."""
        if self.chance(_ROUND):
            fits = [f for f in (0.1, 0.125, 0.2, 0.25, 1 / 3, 0.4, 0.5, 0.6, 2 / 3, 0.75, 0.8, 1.0, 1.25) if lo <= f <= hi]
            if fits:
                return max(round(whole * self.r.choice(fits), 3), 0.05)
        return self.size(whole * lo, whole * hi)

    def angle(self) -> float:
        if self.chance(0.4):
            return float(self.r.choice((0, 30, 45, 60, 90, 120, 135, 180, 225, 270, 315)))
        return round(self.r.uniform(0, 360), 1)

    def id(self, kind: str) -> str:
        self.n += 1
        return f"{kind[:3]}{self.n}"

    # -- outlines ------------------------------------------------------
    def outline(self, w: float, h: float) -> dict[str, Any]:
        """A closed outline within a box ``w`` by ``h`` about (0, 0)."""
        x, y = round(w / 2, 2), round(h / 2, 2)
        shape = self.r.choice(("l", "t", "triangle", "d", "u", "trapezium", "hexagon", "plus"))
        if shape == "l":
            s, t = round(w * self.r.uniform(0.25, 0.6), 2), round(h * self.r.uniform(0.25, 0.6), 2)
            points = [(-x, -y), (x, -y), (x, -y + t), (-x + s, -y + t), (-x + s, y), (-x, y)]
        elif shape == "t":
            s, t = round(w * self.r.uniform(0.15, 0.35), 2), round(h * self.r.uniform(0.25, 0.6), 2)
            points = [(-s, -y), (s, -y), (s, y - t), (x, y - t), (x, y), (-x, y), (-x, y - t), (-s, y - t)]
        elif shape == "triangle":
            points = [(-x, -y), (x, -y), (round(self.r.uniform(-x, x), 2), y)]
        elif shape == "u":
            s, t = round(w * self.r.uniform(0.12, 0.3), 2), round(h * self.r.uniform(0.2, 0.6), 2)
            points = [(-x, -y), (x, -y), (x, y), (x - s, y), (x - s, -y + t), (-x + s, -y + t), (-x + s, y), (-x, y)]
        elif shape == "trapezium":
            s = round(x * self.r.uniform(0.3, 0.9), 2)
            points = [(-x, -y), (x, -y), (s, y), (-s, y)]
        elif shape == "hexagon":
            s = round(x / 2, 2)
            points = [(-s, -y), (s, -y), (x, 0.0), (s, y), (-s, y), (-x, 0.0)]
        elif shape == "plus":
            s, t = round(x * self.r.uniform(0.3, 0.6), 2), round(y * self.r.uniform(0.3, 0.6), 2)
            points = [(-s, -y), (s, -y), (s, -t), (x, -t), (x, t), (s, t), (s, y), (-s, y), (-s, t), (-x, t), (-x, -t), (-s, -t)]
        else:  # a D: a box with one end round
            r = y
            x = max(x, round(r + 0.5, 2))
            return {"start": [-x, -y], "segments": [
                {"line_to": [round(x - r, 3), -y]},
                {"arc_to": [round(x - r, 3), y], "centre": [round(x - r, 3), 0.0]},
                {"line_to": [-x, y]}, {"line_to": [-x, -y]}], "from": SO}  # fmt: skip
        return {"start": list(points[0]), "segments": [{"line_to": list(p)} for p in (*points[1:], points[0])], "from": SO}

    def half_outline(self, r: float, length: float) -> tuple[dict[str, Any], float, float]:
        """A half outline turned about its axis, its flat ends across it; and its two ends' radii."""
        shape = self.r.choice(("steps", "taper", "barrel", "groove", "ring"))
        h1 = round(length * self.r.uniform(0.25, 0.7), 2)
        r2 = round(r * self.r.uniform(0.35, 0.9), 2)
        if shape == "steps":
            points = [(0.0, 0.0), (r, 0.0), (r, h1), (r2, h1), (r2, length), (0.0, length)]
            top = r2
        elif shape == "taper":
            points = [(0.0, 0.0), (r, 0.0), (r, h1), (r2, length), (0.0, length)]
            top = r2
        elif shape == "groove":
            h2 = round(h1 + (length - h1) * self.r.uniform(0.2, 0.8), 2)
            points = [(0.0, 0.0), (r, 0.0), (r, h1), (r2, h1), (r2, h2), (r, h2), (r, length), (0.0, length)]
            top = r
        elif shape == "ring":
            r3 = round(r2 * self.r.uniform(0.3, 0.8), 2)
            points = [(r3, 0.0), (r, 0.0), (r, h1), (r2, length), (r3, length)]
            top = r2
        else:  # a barrel: an arc from one end to the other, its centre on the axis' far side
            half = length / 2
            c = round(-self.r.uniform(0.0, 2.0) * r, 2)
            out = round(((r - c) ** 2 + half * half) ** 0.5 + c, 4)
            del out
            return ({"start": [0.0, 0.0], "segments": [
                {"line_to": [r, 0.0]}, {"arc_to": [r, length], "centre": [c, half]},
                {"line_to": [0.0, length]}, {"line_to": [0.0, 0.0]}], "from": SO}, r, r)  # fmt: skip
        return ({"start": list(points[0]),
                 "segments": [{"line_to": list(p)} for p in (*points[1:], points[0])], "from": SO}, r, top)  # fmt: skip

    # -- bodies --------------------------------------------------------
    def body(self, scale: float, first: bool = False, wide: float | None = None) -> _Drawn:
        """A body, its sizes drawn against ``scale`` (its foot within ``wide``)."""
        kind = self.r.choices(("block", "cylinder", "tube", "sphere", "dome", "cone", "extrusion", "revolution"),
                              (5, 5, 3, 2, 2, 2, 2, 2))[0]  # fmt: skip
        name = self.id("sph" if kind in ("sphere", "dome") else kind)
        across = wide if wide is not None else scale
        long = self.part_of(scale, 0.15, 1.6)
        d: _Drawn
        if kind == "block":
            w, h = self.part_of(across, 0.3, 1.0), self.part_of(across, 0.3, 1.0)
            item = {"id": name, "kind": "block", "length": _mm(w), "width": _mm(h), "height": _mm(long)}
            d = _Drawn(item, _box_faces(name, w, h, long), ("vertical", "top", "bottom", "all"), min(w, h, long))
            d.hollow = (w, h, long)
        elif kind == "cylinder":
            w = self.part_of(across, 0.2, 1.0)
            item = {"id": name, "kind": "cylinder", "diameter": _mm(w), "length": _mm(long)}
            d = _Drawn(item, _rod_faces(name, w, long), ("top", "bottom", "both"), min(w, long), w)
            d.hollow = (w, w, long)
        elif kind == "tube":
            w = self.part_of(across, 0.3, 1.0)
            bore = round(w * self.r.uniform(0.25, 0.85), 2)
            item = {"id": name, "kind": "tube", "outer_diameter": _mm(w), "inner_diameter": _mm(bore), "length": _mm(long)}
            rim = (w / 2, w / 2, bore / 2, bore / 2) if self.mix.rims else None
            faces = [replace(f, hole=bore / 2, rim=rim) if f.like == "flat" else f for f in _rod_faces(name, w, long, (w - bore) / 2)]
            faces.append(_Face(name, "bore", "round", long / 2, bore / 2, (w - bore) / 2, bore=True))
            d = _Drawn(item, faces, ("top", "bottom", "both", "outer", "bore"), min((w - bore) / 2, long), w)
        elif kind == "sphere":
            w = self.part_of(across, 0.3, 1.0)
            item = {"id": name, "kind": "sphere", "diameter": _mm(w), "portion": _choose("whole")}
            d = _Drawn(item, [_Face(name, "surface", "ball", w / 2, w / 2, w)], (), w)
        elif kind == "dome":
            w = self.part_of(across, 0.3, 1.0)
            item = {"id": name, "kind": "sphere", "diameter": _mm(w), "portion": _choose("upper_half")}
            d = _Drawn(item, [_Face(name, "surface", "ball", w / 2, w / 2, w / 2),
                              _Face(name, "-end", "flat", w / 2.83, w / 2.83, w / 2, disc=True)], ("bottom",), w / 2)  # fmt: skip
            if self.mix.rims:
                d.hollow = (w, w, w / 2)
        elif kind == "cone":
            w = self.part_of(across, 0.3, 1.0)
            top = 0.0 if self.chance(0.15) else self.part_of(w, 0.2, 1.5)
            if top == round(w, 3):
                top = round(w * 0.7, 2)
            item = {"id": name, "kind": "cone", "base_diameter": _mm(w), "top_diameter": _mm(top), "length": _mm(long)}
            faces = [_Face(name, "side", "cone", long / 2, (w + top) / 4, (w + top) / 2),
                     _Face(name, "-end", "flat", w / 2.83, w / 2.83, long, disc=True)]  # fmt: skip
            if top:
                faces.append(_Face(name, "+end", "flat", top / 2.83, top / 2.83, long, disc=True))
            d = _Drawn(item, faces, ("top", "bottom", "both"), min(w, top or w, long))
            d.hollow = (w, w, long)
        elif kind == "extrusion":
            w, h = self.part_of(across, 0.4, 1.0), self.part_of(across, 0.4, 1.0)
            item = {"id": name, "kind": "extrusion", "profile": self.outline(w, h), "length": _mm(long)}
            faces = [_Face(name, e, "flat", w / 2, h / 2, long) for e in ("+end", "-end")]
            d = _Drawn(item, faces, ("vertical", "top", "bottom", "all"), min(w, h, long) * 0.4)
        else:
            r = round(self.part_of(across, 0.3, 1.0) / 2, 2)
            profile, foot, top = self.half_outline(r, long)
            item = {"id": name, "kind": "revolution", "profile": profile}
            faces = [_Face(name, "+end", "flat", top / 1.42, top / 1.42, long, disc=True),
                     _Face(name, "-end", "flat", foot / 1.42, foot / 1.42, long, disc=True),
                     _Face(name, "side", "round", long / 2, r, r)]  # fmt: skip
            d = _Drawn(item, faces, ("top", "bottom"), min(r, long) * 0.5)
        if first and kind not in ("block", "sphere", "dome") and self.chance(0.4):
            d.item["axis"] = _choose(self.r.choice("xyz"))
        return d

    # -- where ---------------------------------------------------------
    def face(self) -> _Face:
        """A face of what is drawn already, the later items' likelier."""
        given = [d for d in self.made if d.faces]
        rims = [f for d in given for f in d.faces if f.rim is not None]
        if rims and self.mix.rims and self.chance(self.mix.rims):
            return self.r.choice(rims[-2:] if self.chance(0.6) else rims)
        weights = [1.0 + 0.6 * k for k in range(len(given))]
        d = self.r.choices(given, weights)[0]
        flat = [f for f in d.faces if f.like == "flat"]
        if flat and self.chance(0.5):
            return self.r.choice(flat)
        return self.r.choice(d.faces)

    def place(self, face: _Face, reach: tuple[float, float], *, turns: bool) -> dict[str, Any]:
        """Where on a face: anywhere on it, its middle, its edge, or a little over it."""
        if face.like == "ball":
            lat = float(self.r.choice((0, 30, 45, 90))) if self.chance(0.4) else round(self.r.uniform(-60, 90), 1)
            return {"latitude": _deg(lat), "angle": _deg(self.angle())}
        if face.like in ("round", "cone"):
            place: dict[str, Any] = {"angle": _deg(self.angle())}
            way = self.along_axis(face)
            if way is not None and self.chance(0.7):
                place[way] = self.position(way, face.a, reach[1])
            return place
        if face.rim is not None and self.chance(0.85):
            return self.on_rim(face.rim, face.disc, reach, turns)
        if face.hole and self.chance(0.75):  # in the ring's own middle, some way round it
            at, way = (1.42 * face.a + face.hole) / 2, self.r.uniform(0, math.tau)
            return {"u": {"offset": _mm(at * math.cos(way))}, "v": {"offset": _mm(at * math.sin(way))}}
        out: dict[str, Any] = {}
        for axis, half, mine in (("u", face.a, reach[0]), ("v", face.b, reach[1])):
            if self.chance(0.75):
                out[axis] = self.position(axis, half, mine)
        if turns and self.chance(0.2):
            out["turn"] = _deg(self.r.choice((15, 30, 45, 60, 90)) if self.chance(0.5) else round(self.r.uniform(1, 179), 1))
        return out

    def on_rim(self, rim: tuple[float, float, float, float], ring: bool, reach: tuple[float, float], turns: bool) -> dict[str, Any]:
        """On the wall round a mouth: in its middle, or flush with it, or a little off."""
        oa, ob, ia, ib = rim
        between = self.r.choice((0.5, 0.5, 0.5, round(self.r.random(), 2)))
        if ring:
            at, way = ia + between * (oa - ia), math.radians(self.angle())
            u, v = at * math.cos(way), at * math.sin(way)
        else:
            sign = self.r.choice((1, -1))
            u, v = sign * (ia + between * (oa - ia)), self.r.uniform(-1, 1) * max(ob - reach[1], 0.0) * self.r.choice((1, 0.5, 0))
            if self.chance(0.5):
                u, v = self.r.uniform(-1, 1) * max(oa - reach[0], 0.0) * self.r.choice((1, 0.5, 0)), sign * (ib + between * (ob - ib))
        out: dict[str, Any] = {"u": {"offset": _mm(round(u, 3))}, "v": {"offset": _mm(round(v, 3))}}
        if turns and self.chance(0.1):
            out["turn"] = _deg(self.r.choice((15, 30, 45, 90)))
        return out

    def round_mouth(self, face: _Face, item: dict[str, Any]) -> tuple[float, float] | None:
        """A pocket's sizes that cover a mouth and lie within the rim round it, and where: its reach along u and v."""
        assert face.rim is not None
        oa, ob, ia, ib = face.rim
        shape = self.r.choice(("circle", "circle", "circle", "rectangle", "hexagon") if face.disc else
                              ("rectangle", "rectangle", "rectangle", "circle", "hexagon"))  # fmt: skip
        part = self.r.choice((0.5, 0.5, 0.25, 0.75, 0.9, 1.0, round(self.r.random(), 2)))
        if shape == "rectangle":
            most = (oa / math.sqrt(2), ob / math.sqrt(2)) if face.disc else (oa, ob)
            sizes = [round(2 * (i + part * (o - i)), 2) for i, o in zip((ia, ib), most, strict=True)]
            if min(o - i for i, o in zip((ia, ib), most, strict=True)) <= 0.05:
                return None
            item.update(length=_mm(sizes[0]), width=_mm(sizes[1]))
            if self.chance(0.2):
                item["corner_radius"] = _mm(round(0.4 * (sizes[0] / 2 - ia), 3))
        else:
            least = ia if face.disc else math.hypot(ia, ib)
            most_ = min(oa, ob) * (1.0 if shape == "circle" else math.sqrt(3) / 2)
            if most_ - least <= 0.05:
                return None
            sizes = [round(2 * (least + part * (most_ - least)), 2)] * 2
            item["diameter" if shape == "circle" else "across_flats"] = _mm(sizes[0])
        item["shape"] = _choose(shape)
        return sizes[0] / 2, sizes[1] / 2

    def along_axis(self, face: _Face) -> str | None:
        """The part's axis a side runs along, where its item stands upright on the part's axes (else none: left out)."""
        d = next(d for d in self.made if d.item["id"] == face.item)
        return d.item["axis"]["choose"] if "axis" in d.item else self.axis_of(d.item)

    def axis_of(self, item: dict[str, Any]) -> str | None:
        if "on" not in item:
            return item["axis"]["choose"] if "axis" in item else "z"
        host = next(d for d in self.made if d.item["id"] == item["on"]["item"])
        face = item["on"]["face"]
        if face[-1] in "xyz":
            return str(face[-1])
        if face.endswith("end"):
            return self.axis_of(host.item)
        return None

    def position(self, axis: str, half: float, reach: float) -> dict[str, Any]:
        """One position along a face's axis."""
        roll = self.r.random()
        if roll < 0.2:
            return {"centred": SO}
        if roll < 0.75:
            room = max(half - reach, half * 0.1)
            if self.chance(0.12):
                off = self.r.choice((half - reach, half, half + reach, half - 0.5 * reach))  # flush, at its edge, over it
            else:
                off = self.r.uniform(-room, room)
            off = round(off * self.r.choice((1, -1)), 2)
            return {"offset": _mm(off)}
        side = self.r.choice("+-") + axis
        return {"side": side, "distance": _mm(self.part_of(half, 0.1, 1.2)), "to": self.r.choice(("centre", "edge"))}

    def pattern(self, face: _Face, reach: float) -> dict[str, Any] | None:
        """Copies of an item: one of the patterns a face takes."""
        if face.like == "ball":
            return {"circle": {"count": _count(self.r.randint(2, 6))}}
        if face.like in ("round", "cone"):
            if self.chance(0.3) and (way := self.along_axis(face)) is not None:
                n = self.r.randint(2, 4)
                return {"row": {"axis": _choose(way), "count": _count(n), "pitch": _mm(self.part_of(2 * face.a / n, 0.4, 1.0))}}
            if self.chance(0.3):
                return {"arc": {"count": _count(self.r.randint(2, 4)), "step": _deg(self.r.choice((30, 45, 60, 90, 100)))}}
            return {"circle": {"count": _count(self.r.randint(2, 6))}}
        kinds = ["circle", "row", "grid", "rectangle", "arc", "ends"] + ([] if face.disc else ["corners"])
        kind = self.r.choice(kinds)
        if face.hole and kind in ("circle", "arc"):  # round the ring
            across = _mm(1.42 * face.a + face.hole)
            n = _count(self.r.randint(2, 6))
            return ({"circle": {"diameter": across, "count": n}} if kind == "circle"
                    else {"arc": {"diameter": across, "count": n, "step": _deg(self.r.choice((30, 45, 60)))}})  # fmt: skip
        if kind == "circle":
            return {"circle": {"diameter": _mm(self.part_of(2 * min(face.a, face.b), 0.3, 0.9)), "count": _count(self.r.randint(2, 6)),
                               "start": _deg(self.angle())}}  # fmt: skip
        if kind == "arc":
            return {"arc": {"diameter": _mm(self.part_of(2 * min(face.a, face.b), 0.3, 0.9)), "count": _count(self.r.randint(2, 4)),
                            "step": _deg(self.r.choice((30, 45, 60, 90))), "start": _deg(self.angle())}}  # fmt: skip
        if kind == "row":
            n, way = self.r.randint(2, 4), self.r.choice("uv")
            half = face.a if way == "u" else face.b
            return {"row": {"axis": _choose(way), "count": _count(n), "pitch": _mm(self.part_of(2 * half / n, 0.4, 1.1))}}
        if kind == "grid":
            m, n = self.r.randint(2, 3), self.r.randint(2, 3)
            return {"grid": {"count_u": _count(m), "count_v": _count(n), "pitch_u": _mm(self.part_of(2 * face.a / m, 0.4, 1.0)),
                             "pitch_v": _mm(self.part_of(2 * face.b / n, 0.4, 1.0))}}  # fmt: skip
        if kind == "rectangle":
            return {"rectangle": {"u": _mm(self.part_of(2 * face.a, 0.3, 0.9)), "v": _mm(self.part_of(2 * face.b, 0.3, 0.9))}}
        if kind == "ends":
            way = self.r.choice("uv")
            return {"ends": {"axis": _choose(way), "inset": _mm(self.part_of(face.a if way == "u" else face.b, 0.15, 0.7))}}
        inset = self.part_of(min(face.a, face.b), 0.15, 0.7)
        return {"corners": {"inset_u": _mm(max(inset, reach) if self.chance(0.7) else inset), "inset_v": _mm(inset)}}

    # -- what is on it -------------------------------------------------
    def standing(self) -> _Drawn:
        """Something standing on a face."""
        face = self.face()
        least = face.least
        kind = self.r.choices(("body", "boss", "post", "tab", "rib"), (5, 3, 3, 2, 2))[0]
        if face.bore:
            least *= 0.7
        if kind == "body":
            wide = least * (self.r.uniform(1.0, 1.4) if self.chance(0.12) else self.r.uniform(0.2, 0.95))
            d = self.body(max(least, 2.0) * self.r.uniform(0.4, 1.2), wide=wide)
            shape = d.item["kind"]
            reach = wide / 2
            d.item["place"] = self.place(face, (reach, reach), turns=shape in ("block", "extrusion"))
            away = {"block": "", "sphere": "-end"}.get(shape, "-end")
            d.faces = [f for f in d.faces if f.name != away]
            if shape == "block":
                size = [float(d.item[k]["value"]) for k in ("length", "width", "height")]
                d.faces = self.box_on(d.item["id"], face, *size)
            d.edges = tuple(e for e in d.edges if e not in ("bottom", "both") or self.chance(0.1))
            may_lean = shape in ("block", "cylinder")
            may_go_on = shape != "sphere"
            d.edges = (*d.edges, "joint") if shape not in ("extrusion", "revolution") else d.edges
        elif kind == "boss":
            w, h = self.part_of(least, 0.15, 0.9), self.part_of(least, 0.1, 1.0)
            name = self.id("bos")
            d = _Drawn({"id": name, "kind": "boss", "diameter": _mm(w), "height": _mm(h)},
                       [_Face(name, "+end", "flat", w / 2.83, w / 2.83, h + face.deep, disc=True), _Face(name, "side", "round", h / 2, w / 2, w)],
                       ("top", "joint"), min(w, h), w)  # fmt: skip
            d.item["place"] = self.place(face, (w / 2, w / 2), turns=False)
            may_lean = may_go_on = True
        elif kind == "post":
            w, l_, h = self.part_of(least, 0.15, 0.9), self.part_of(least, 0.15, 0.9), self.part_of(least, 0.1, 1.0)
            name = self.id("pos")
            d = _Drawn({"id": name, "kind": "post", "length": _mm(w), "width": _mm(l_), "height": _mm(h)},
                       [], ("vertical", "top", "joint"), min(w, l_, h))  # fmt: skip
            d.faces = self.box_on(name, face, w, l_, h)
            d.item["place"] = self.place(face, (w / 2, l_ / 2), turns=True)
            may_lean = may_go_on = True
        elif kind == "tab":
            t, w, l_ = self.part_of(least, 0.1, 0.4), self.part_of(least, 0.2, 1.0), self.part_of(least, 0.2, 1.2)
            name, along = self.id("tab"), self.way(face)
            d = _Drawn({"id": name, "kind": "tab", "length": _mm(l_), "width": _mm(w), "thickness": _mm(t),
                        "thickness_along": _choose(along), "end": _choose(self.r.choice(("square", "round")))},
                       [], ("vertical", "top", "joint"), min(t, w, l_))  # fmt: skip
            first = along in ("u", "x") or along == self.first_axis(face)
            d.faces = self.box_on(name, face, t if first else w, w if first else t, l_)
            d.item["place"] = self.place(face, (t / 2, w / 2) if first else (w / 2, t / 2), turns=True)
            may_lean = may_go_on = False
        else:
            t, l_, h = self.part_of(least, 0.08, 0.3), self.part_of(least, 0.3, 1.1), self.part_of(least, 0.1, 0.7)
            name, along = self.id("rib"), self.way(face)
            d = _Drawn({"id": name, "kind": "rib", "length": _mm(l_), "thickness": _mm(t), "height": _mm(h),
                        "along": _choose(along)}, [], ("vertical", "top", "joint"), min(t, h))  # fmt: skip
            first = along in ("u", "x") or along == self.first_axis(face)
            d.faces = self.box_on(name, face, l_ if first else t, t if first else l_, h)
            d.item["place"] = self.place(face, (l_ / 2, t / 2) if first else (t / 2, l_ / 2), turns=True)
            may_lean = may_go_on = False
        d.item["on"] = {"item": face.item, "face": face.name}
        self.more(d.item, face, may_lean, may_go_on, d.size)
        if kind != "body" and self.chance(0.25):
            self.patterned(d.item, face, d.size / 2)
        return d

    def more(self, item: dict[str, Any], face: _Face, lean: bool, go_on: bool, size: float) -> None:
        """Now and then: leaning, going on behind its foot, or started off its face."""
        if face.like != "flat":
            return
        if lean and self.chance(self.mix.leans):
            item["tilt"] = _deg(self.r.choice((5, 10, 15, 30, 45, 60)) if self.chance(0.5) else round(self.r.uniform(1, 75), 1))
            item["tilt_towards"] = _choose(self.r.choice("+-") + self.r.choice("uv"))
        elif go_on and self.chance(0.1):
            item["second"] = {"symmetric": True, "from": SO} if self.chance(0.3) else _mm(self.part_of(face.deep, 0.1, 1.3))
        elif go_on and self.chance(0.08):
            item["start"] = {"offset": _mm(-self.part_of(face.deep, 0.05, 0.6))}

    def patterned(self, item: dict[str, Any], face: _Face, reach: float) -> None:
        found = self.pattern(face, reach)
        if found is None:
            return
        place = item.setdefault("place", {})
        kind = next(iter(found))
        if face.like == "flat" and (kind in ("corners", "circle", "arc") or self.chance(0.8)):
            for axis in "uv":
                place.pop(axis, None)
        place["pattern"] = found

    def way(self, face: _Face) -> str:
        """An axis of a face, as a rib, a tab or a slot names the way it runs: the face's own, or the part's round a side."""
        if face.like == "flat":
            return self.r.choice("uv")
        return self.r.choice("xyz")

    def first_axis(self, face: _Face) -> str:
        return {"z": "x", "x": "y", "y": "x"}.get(self.axis_of_face(face) or "", "x")

    def axis_of_face(self, face: _Face) -> str | None:
        if face.name[-1] in "xyz":
            return face.name[-1]
        return self.along_axis(face)

    def box_on(self, name: str, face: _Face, w: float, h: float, tall: float) -> list[_Face]:
        """The faces of a box standing on a face, named as they lie where its axes are the part's."""
        axis = self.axis_of_face(face) if face.like == "flat" else None
        if axis is None:
            return []
        sign = "-" if face.name[0] == "-" else "+"
        u, v = {"z": ("x", "y"), "x": ("y", "z"), "y": ("x", "z")}[axis]
        far = _Face(name, sign + axis, "flat", w / 2, h / 2, tall + face.deep)
        out = [far]
        for s in "+-":
            out.append(_Face(name, s + u, "flat", *_side(axis, u, h, tall), w))
            out.append(_Face(name, s + v, "flat", *_side(axis, v, w, tall), h))
        return out

    def cut(self) -> _Drawn:
        """A hole, a slot or a pocket into a face."""
        face = self.face()
        least = face.least
        kind = self.r.choices(("hole", "slot", "pocket"), (5, 2, 3))[0]
        name = self.id(kind)
        if face.rim is not None and self.chance(0.45):
            item = {"id": name, "kind": "pocket", "on": {"item": face.item, "face": face.name}}
            half = self.round_mouth(face, item)
            if half is not None:
                deep = self.part_of(face.deep, 0.05, self.r.choice((0.15, 0.3, 1.0)))
                item["depth"] = _mm(deep)
                if self.chance(0.25):
                    item["place"] = {"u": {"offset": _mm(round(self.r.uniform(-1, 1) * (half[0] - face.rim[2]), 3))}}
                if self.chance(0.1) and "diameter" not in item:
                    item.setdefault("place", {})["turn"] = _deg(self.r.choice((15, 30, 45, 90)))
                floor = _Face(name, "bottom", "flat", half[0], half[1], max(face.deep - deep, 0.2), "diameter" in item,
                              rim=(*half, *face.rim[2:]))  # fmt: skip
                return _Drawn(item, [floor], ("top", "bottom"), min(half[0] - face.rim[2], deep))
        item: dict[str, Any] = {"id": name, "kind": kind, "on": {"item": face.item, "face": face.name}}
        d = _Drawn(item)
        if kind == "hole":
            w = self.part_of(least, 0.08, 0.8)
            item["diameter"] = _mm(w)
            if self.chance(0.12):
                item["counterbore"] = {"diameter": _mm(self.part_of(w, 1.05, 2.2)), "depth": _mm(self.part_of(face.deep, 0.05, 0.6))}
            elif self.chance(0.12):
                item["countersink"] = {"diameter": _mm(self.part_of(w, 1.05, 2.2)), "angle": _deg(self.r.choice((60, 82, 90, 100, 120)))}
            reach = (w / 2, w / 2)
            d.edges, d.size = ("top",), w
        elif kind == "slot":
            w = self.part_of(least, 0.08, 0.5)
            l_ = self.part_of(least, 0.2, 1.1)
            l_ = max(l_, round(w * 1.1, 2))
            along = self.way(face)
            item.update(width=_mm(w), length=_mm(l_), along=_choose(along), ends=_choose(self.r.choice(("round", "square"))))
            first = along in ("u", "x") or along == self.first_axis(face)
            reach = (l_ / 2, w / 2) if first else (w / 2, l_ / 2)
            d.edges, d.size = ("top",), w
        else:
            shape = self.r.choices(("rectangle", "circle", "hexagon", "profile"), (4, 4, 2, 2))[0]
            item["shape"] = _choose(shape)
            w, h = self.part_of(least, 0.15, 0.95), self.part_of(least, 0.15, 0.95)
            if shape == "rectangle":
                item.update(length=_mm(w), width=_mm(h))
                if self.chance(0.4):
                    item["corner_radius"] = _mm(self.part_of(min(w, h), 0.05, 0.5))
            elif shape == "circle":
                item["diameter"] = _mm(w)
                h = w
            elif shape == "hexagon":
                item["across_flats"] = _mm(w)
                h = w
            else:
                item["profile"] = self.outline(w, h)
            reach = (w / 2, h / 2)
            d.edges, d.size = ("top", "bottom"), min(w, h)
        item["depth"], deep = self.depth(face)
        if kind == "pocket" and deep is not None:
            flat = 0.7 if shape == "circle" else 1.0
            d.faces = [_Face(name, "bottom", "flat", reach[0] * flat, reach[1] * flat, max(face.deep - deep, 0.2), disc=shape == "circle")]
        item["place"] = self.place(face, reach, turns=kind == "slot" or (kind == "pocket" and shape != "circle"))
        if face.like == "flat":
            if kind == "hole" and self.chance(0.8 * self.mix.leans):
                item["tilt"] = _deg(self.r.choice((10, 15, 30, 45, 60)))
                item["tilt_towards"] = _choose(self.r.choice("+-") + self.r.choice("uv"))
            elif self.chance(0.08):
                item["second"] = self.r.choice(({"symmetric": True, "from": SO}, {"through_all": True, "from": SO},
                                                _mm(self.part_of(least, 0.1, 1.0))))  # fmt: skip
            elif self.chance(0.05):
                item["start"] = {"offset": _mm(self.part_of(least, 0.05, 0.5))}
        if self.chance(0.25):
            self.patterned(item, face, reach[0])
            d.faces = []
        return d

    def depth(self, face: _Face) -> tuple[dict[str, Any], float | None]:
        """How deep a cut goes, and, where it is a size, that."""
        roll = self.r.random()
        if self.mix.stood and self.chance(self.mix.stood * 0.6):
            made = [d.item["id"] for d in self.made]
            how = self.r.choice(("through_next", "through_next", "through_all"))
            return {how: True, "as_of": self.r.choice(made[made.index(face.item) :]), "from": SO}, None
        if roll < 0.5:
            deep = face.deep if self.chance(0.06) else self.part_of(face.deep, 0.1, 0.9)
            return _mm(deep), deep
        if roll < 0.68:
            return {"through": True, "from": SO}, None
        if roll < 0.85:
            return {"through_all": True, "from": SO}, None
        if roll < 0.94:
            return {"through_next": True, "from": SO}, None
        flat = [f for d in self.made for f in d.faces if f.like == "flat" and f.item != face.item]
        if not flat:
            return {"through": True, "from": SO}, None
        to = self.r.choice(flat)
        found: dict[str, Any] = {"up_to": {"item": to.item, "face": to.name}, "from": SO}
        if self.chance(0.4):
            found["offset"] = _mm(self.size(0.2, 2.0))
        return found, None

    def rounding(self) -> _Drawn | None:
        """A rounding or a bevel of some item's edges."""
        given = [d for d in self.made if d.edges]
        if not given:
            return None
        d = self.r.choice(given)
        if self.mix.again and self.chance(self.mix.again):  # the item last rounded, again
            last = next((m.item["edges"]["of"] for m in reversed(self.made) if m.item["kind"] in ("fillet", "chamfer")), None)
            d = next((g for g in given if g.item["id"] == last), d)
        which = self.r.choice(d.edges)
        kind, most = self.r.choice(("fillet", "chamfer")), 0.5
        if self.mix.feet and self.chance(self.mix.feet):  # where one that leans meets its face
            had = {(m.item["edges"]["of"], str(m.item["edges"]["which"])) for m in self.made if "edges" in m.item}
            leaning = [(g, w) for g in given for w in g.edges if "tilt" in g.item and (g.item["id"], w) not in had
                       and w == ("top" if g.item["kind"] == "hole" else "joint")]  # fmt: skip
            if leaning:
                d, which = self.r.choice(leaning)
                kind = "fillet" if d.item["kind"] in ("hole", "boss", "cylinder") or self.chance(0.7) else kind
                most = 0.2
        named: Any = which
        if (self.mix.listed and self.chance(self.mix.listed) and d.item["kind"] in ("block", "post", "rib", "tab")
                and d.item.get("end", {}).get("choose") != "round"):  # fmt: skip
            which, named = "", self.r.sample(_LISTED, self.r.choice((1, 1, 2, 2, 3, 4)))
        elif self.mix.listed and d.item["kind"] == "extrusion" and self.chance(self.mix.listed):
            points = [segment.get("line_to") or segment["arc_to"] for segment in d.item["profile"]["segments"]]
            which, named = "", self.r.sample(points, min(len(points), self.r.choice((1, 1, 2, 2, 3))))
        size = self.part_of(d.size, 0.02, most)
        edges: dict[str, Any] = {"of": d.item["id"], "which": named}
        if which == "joint":
            edges["where_meets"] = d.item["on"]["item"]
        item = {"id": self.id(kind), "kind": kind, "radius" if kind == "fillet" else "size": _mm(size), "edges": edges}
        return _Drawn(item)

    def said_after(self, item: dict[str, Any]) -> None:
        """What it is made after: a rounding drawn before it, or two, or now and then any other item."""
        last = [d.item["id"] for d in self.made if d.item["kind"] in ("fillet", "chamfer", "thread")]
        others = [d.item["id"] for d in self.made if d.item["kind"] not in ("fillet", "chamfer", "thread", "shell")]
        given = last if last and self.chance(0.9) else others
        if given:
            item["after"] = self.r.sample(given, min(len(given), self.r.choice((1, 1, 1, 2))))

    def ruled(self) -> _Drawn:
        """A rounding or a bevel of the edges a rule comes to, of all that is made so far."""
        solid = [d for d in self.made if d.item["kind"] not in ("fillet", "chamfer", "text", "thread")]
        bodies = [d for d in solid if "of" not in d.item]
        d = self.r.choice(bodies)
        rule: dict[str, Any] = {"every": self.r.choice(("outside", "outside", "outside", "inside", "any"))}
        narrowed = self.r.choice(("", "", "of", "of", "between", "round", "round", "along"))
        if narrowed == "of":
            some = self.r.sample([one.item["id"] for one in bodies], min(len(bodies), self.r.choice((1, 1, 2))))
            rule["of"] = some if len(some) > 1 else some[0]
        elif narrowed == "between" and "on" in d.item:
            rule["between"] = [d.item["id"], d.item["on"]["item"]]
        elif narrowed == "round" and d.faces:
            face = self.r.choice(d.faces)
            rule["round"] = {"item": face.item, "face": face.name}
            if face.like == "flat" and self.chance(0.4):
                rule["loop"] = self.r.choice(("outer", "inner"))
        if narrowed == "along" or self.chance(0.1):
            rule["along"] = self.r.choice("xyz")
        others = [one.item["id"] for one in solid if one is not d]
        if others and self.chance(0.15):
            rule["but_not"] = self.r.choice(others)
        if self.mix.stood and self.chance(self.mix.stood):
            made = [one.item["id"] for one in self.made]
            named = [name for value in rule.values() for name in ([value["item"]] if isinstance(value, dict) else
                     [value] if isinstance(value, str) else value) if name in made]  # fmt: skip
            rule["as_of"] = self.r.choice(made[max((made.index(name) for name in named), default=0) :])
        kind = self.r.choice(("fillet", "chamfer"))
        size = self.part_of(min(one.size for one in bodies), 0.01, self.r.choice((0.05, 0.1, 0.3)))
        return _Drawn({"id": self.id(kind), "kind": kind, "radius" if kind == "fillet" else "size": _mm(size), "edges": rule})

    def shell(self) -> _Drawn | None:
        """A body hollowed."""
        given = [d for d in self.made if d.hollow is not None]
        if not given:
            return None
        d = self.r.choice(given)
        assert d.hollow is not None
        w, h, tall = d.hollow
        wall = self.part_of(min(w, h, tall), 0.04, 0.3)
        name = d.item["id"]
        box = d.item["kind"] == "block"
        outside = [f.name for f in d.faces if f.like == "flat" and not f.name.startswith("inner")]
        opened = self.r.sample(outside, k=min(self.r.choice((1, 1, 1, 2) if self.mix.rims else (0, 1, 1, 1, 2)), len(outside)))
        item: dict[str, Any] = {"id": self.id("she"), "kind": "shell", "of": name, "thickness": _mm(wall),
                                "open": {"faces": sorted(opened), "from": SO}}  # fmt: skip
        if self.chance(0.25):
            item["floor"] = _mm(self.part_of(min(w, h, tall), 0.05, 0.4))
        inner = []
        for f in d.faces:
            if f.name in opened or f.name.startswith("inner"):
                continue
            if f.like == "flat":
                inner.append(_Face(name, f"inner {f.name}", "flat", max(f.a - wall, 0.2), max(f.b - wall, 0.2), wall, disc=f.disc))
            elif not box and f.name == "side" and d.item["kind"] == "cylinder":
                inner.append(_Face(name, "inner side", "round", max(f.a - wall, 0.2), max(f.b - wall, 0.2), wall, bore=True))
        thin = wall
        if d.item["kind"] == "cone":  # (its side wall square to its slope)
            thin = wall * math.hypot(tall, d.item["base_diameter"]["value"] / 2 - d.item["top_diameter"]["value"] / 2) / tall
        rims = [replace(f, rim=(o := (f.a * 1.415, f.b * 1.415) if f.disc else (f.a, f.b)) and (*o, o[0] - thin, o[1] - thin))
                for f in d.faces if f.name in opened and min(f.a, f.b) * (1.415 if f.disc else 1.0) - thin > 0.05]  # fmt: skip
        d.faces = [_Face(f.item, f.name, f.like, f.a, f.b, wall, f.disc, f.bore) for f in d.faces if f.name not in opened] + inner
        d.faces += rims
        d.hollow = None
        return _Drawn(item)

    def rimmed(self, scale: float) -> None:
        """A tube, or a body with a shell open on a face; now and then on another body, turned or leaning on it."""
        for _ in range(20):
            under = self.body(scale, first=True) if self.chance(0.35) else None
            self.made = [] if under is None else [under]
            flat = [f for f in under.faces if f.like == "flat"] if under is not None else []
            d = self.body(scale, first=not flat)
            if flat:
                face = self.r.choice(flat)
                d.item["on"] = {"item": face.item, "face": face.name}
                if d.item["kind"] == "block":
                    d.faces = self.box_on(d.item["id"], face, *(float(d.item[k]["value"]) for k in ("length", "width", "height")))
                    if self.chance(0.4):
                        d.item["place"] = {"turn": _deg(self.r.choice((15, 30, 45, 90)))}
                if d.item["kind"] in ("block", "cylinder") and self.chance(0.3):
                    d.item.update(tilt=_deg(self.r.choice((5, 10, 20, 30))), tilt_towards=_choose(self.r.choice("+-") + self.r.choice("uv")))
            self.made.append(d)
            if d.item["kind"] == "tube":
                break
            shell = self.shell() if d.hollow is not None else None
            if shell is not None and any(f.rim is not None for f in d.faces):
                self.made.append(shell)
                break

    def letters(self) -> _Drawn:
        face = self.face()
        high = self.part_of(face.least, 0.1, 0.6)
        name = self.id("tex")
        item: dict[str, Any] = {
            "id": name, "kind": "text", "text": {"text": self.r.choice(("A", "OK", "R2", "B8", "X-1", "M", "80", "QA")), "from": SO},
            "height": _mm(high), "depth": _mm(self.part_of(min(face.deep, high), 0.05, 0.5)),
            "mode": _choose(self.r.choice(("engrave", "emboss"))), "on": {"item": face.item, "face": face.name},
        }  # fmt: skip
        item["place"] = self.place(face, (high / 2, high / 2), turns=True)
        return _Drawn(item)

    def thread(self) -> _Drawn | None:
        """A thread on a rod, a boss or a hole, its size made the thread's."""
        given = [d for d in self.made if d.item["kind"] in ("cylinder", "boss") and not d.item.get("threaded_")]
        if not given:
            return None
        d = self.r.choice(given)
        key = "diameter"
        sizes = {"M3": 0.5, "M4": 0.7, "M5": 0.8, "M6": 1.0, "M8": 1.25, "M10": 1.5, "M12": 1.75, "M16": 2.0, "M20": 2.5}
        now = float(d.item[key]["value"])
        size = min(sizes, key=lambda s: abs(int(s[1:]) - now))
        d.item[key] = _mm(int(size[1:]))
        d.item["threaded_"] = True
        item: dict[str, Any] = {"id": self.id("thr"), "kind": "thread", "of": d.item["id"],
                                "designation": {"text": size, "from": SO}, "hand": _choose(self.r.choice(("right", "right", "left")))}  # fmt: skip
        if self.chance(0.6):
            item["length"] = _mm(self.size(1.5 * sizes[size], 8 * sizes[size]))
        return _Drawn(item)

    def beside(self, scale: float) -> _Drawn:
        """A body at its own place, among the others."""
        d = self.body(scale)
        d.item["at"] = {axis: _mm(self.r.choice((0.0, round(self.r.uniform(-0.6, 0.6) * scale, 2)))) for axis in "xyz"}
        if self.chance(0.5):
            d.item["orientation"] = self.orientation()
        return d

    def orientation(self) -> dict[str, Any]:
        turns = [{"about": _choose(self.r.choice("xyz")), "angle": _deg(self.r.choice((30, 45, 90, -90, 180)) if self.chance(0.6)
                  else round(self.r.uniform(-180, 180), 1))} for _ in range(self.r.choice((1, 1, 2)))]  # fmt: skip
        return {"turns": turns}

    def items(self) -> list[dict[str, Any]]:
        return [{k: v for k, v in d.item.items() if k != "threaded_"} for d in self.made]

    def draft(self) -> list[dict[str, Any]]:
        """The whole draft's items: each drawn again while the spec checks have something to say of it, now and then
        kept so (the last, then: what is drawn after it would be drawn for nothing)."""
        scale = self.r.choice((8.0, 20.0, 40.0, 40.0, 80.0))
        for _ in range(8):
            self.made = [self.body(scale, first=True)]
            while self.mix.listed and self.made[0].item["kind"] not in ("block", "extrusion") and self.chance(self.mix.listed):
                self.made = [self.body(scale, first=True)]
            if self.mix.rims:
                self.rimmed(scale)
            if self.chance(0.08):
                self.made[0].item["orientation"] = self.orientation()
            if _clean(self.items()):
                break
        for _ in range(self.r.choice(self.mix.lengths)):
            before = self.made
            for _ in range(_TRIES):
                self.made = copy.deepcopy(before)
                what = self.r.choices(_WHAT, self.mix.weights)[0]
                found = self.beside(scale) if what == "beside" else getattr(self, what)()
                if found is None:
                    continue
                if self.mix.after and found.item["kind"] != "shell" and self.chance(self.mix.after):
                    self.said_after(found.item)
                self.made.append(found)
                if _clean(self.items()):
                    break
                if self.chance(0.02):
                    return self.items()
            else:
                self.made = before
        while self.mix.ruled and self.chance(self.mix.ruled if "every" not in self.made[-1].item.get("edges", {}) else 0.15):
            for _ in range(6):  # (one that comes to some edge, mostly)
                ruled = self.ruled()
                if _comes_to_some([*self.items(), ruled.item]):
                    break
            self.made.append(ruled)
        return self.items()


def _clean(items: Sequence[dict[str, Any]]) -> bool:
    """Whether the spec checks say nothing of a draft (what they raise is found again, and recorded, by the run)."""
    from forge_spec.checks import check_draft

    try:
        return not check_draft(*draft_of(items), strict=False).problems
    except Exception:
        return True


def _comes_to_some(items: Sequence[dict[str, Any]]) -> bool:
    """Whether the last item's rule comes to an edge, or that isn't told."""
    from forge_occ.resolve import resolve_draft

    try:
        return resolve_draft(draft_of(items)[1]).draft["items"][-1]["edges"].get("found") != []
    except Exception:
        return True


def _box_faces(name: str, w: float, h: float, tall: float) -> list[_Face]:
    return [
        *(_Face(name, f"{s}z", "flat", w / 2, h / 2, tall) for s in "+-"),
        *(_Face(name, f"{s}x", "flat", h / 2, tall / 2, w) for s in "+-"),
        *(_Face(name, f"{s}y", "flat", w / 2, tall / 2, h) for s in "+-"),
    ]


def _rod_faces(name: str, d: float, long: float, wall: float | None = None) -> list[_Face]:
    return [
        *(_Face(name, f"{s}end", "flat", d / 2.83, d / 2.83, long, disc=True) for s in "+-"),
        _Face(name, "side", "round", long / 2, d / 2, d if wall is None else wall),
    ]


def _side(axis: str, normal: str, wide: float, tall: float) -> tuple[float, float]:
    """The half sizes, along its own two axes, of the side facing ``normal`` of a box standing along ``axis``."""
    first = {"z": "x", "x": "y", "y": "x"}[normal]
    return (tall / 2, wide / 2) if first == axis else (wide / 2, tall / 2)


def draw(seed: int) -> list[dict[str, Any]]:
    """The seed's items, with no words cited."""
    if seed // 100_000 == v2_grid.FIRST // 100_000:
        return v2_grid.of_seed(seed)
    return _Draw(seed).draft()


# ----------------------------------------------------------------------
# A draft of them, and how it ends
# ----------------------------------------------------------------------
def draft_of(items: Sequence[dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """A numbered brief naming each item, in its order, and the draft citing it."""
    from forge_spec.words import number_words
    from v2_drafts import cite, draft

    nouns = [_noun(item) for item in items]
    brief = number_words("A part: " + ", ".join(nouns) + ".")
    seen: Counter[str] = Counter()
    given = []
    for noun, item in zip(nouns, items, strict=True):
        seen[noun] += 1
        given.append({"id": item["id"], "kind": item["kind"], "words": cite(brief, noun, seen[noun]),
                      **{k: v for k, v in copy.deepcopy(item).items() if k not in ("id", "kind")}})  # fmt: skip
    return brief, draft("part", given)


def ends(items: Sequence[dict[str, Any]], *, files: bool = False, judged: bool = True) -> dict[str, Any]:
    """How a draft of these items ends: its outcome, and what is said or wrong (see the module). Not ``judged``: only
    whether it is said or refused is asked, and one built has no outcome."""
    from forge_checks.judge import Judge
    from forge_checks.oracle import CannotMakeError, UntoldRuleError
    from forge_checks.view import ViewProxy
    from forge_cli.again import judged_again
    from forge_cli.spec import with_asked, with_unresolved
    from forge_occ.apart import comes_apart, meets_nothing, parted
    from forge_occ.pinched import meets_itself
    from forge_occ.planned import build_plan
    from forge_occ.resolve import resolve_draft
    from forge_occ.room import no_room
    from forge_occ.spent import nothing_to_cut
    from forge_occ.view import BrepView
    from forge_plan import plan
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock

    out: dict[str, Any] = {"seconds": {}}
    brief, given = draft_of(items)
    clock = time.perf_counter()

    def timed(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        out["seconds"][name] = round(now - clock, 2)
        clock = now

    report = check_draft(brief, given, strict=False)
    found = resolve_draft(given)
    if report.spec is not None and (found.draft != given or found.asked or found.notes):
        report = with_unresolved(with_asked(check_draft(brief, found.draft, strict=False), found.asked), found.notes)
    timed("check")
    if report.problems:
        out["outcome"] = "said"
        out["said"] = sorted({p.kind for p in report.problems})
        out["why"] = [f"{p.kind}: {p.message}" for p in report.problems][:4]
        return out
    confirmed = lock(report, brief, by="draft", strict=False)
    planned = plan(confirmed)
    if not judged:
        built = build_plan(planned)
        if built.gap is None:
            return out
    try:
        judge = Judge.of(confirmed.spec)
    except UntoldRuleError as why:  # as forge spec ends it: UNABLE
        out["outcome"], out["said"], out["why"] = "said", ["unable"], [f"unable: {why}"]
        return out
    except CannotMakeError as why:  # as forge build ends it: CAN'T
        out["outcome"], out["said"], out["why"] = "said", ["cant"], [f"cant: {why}"]
        return out
    timed("judge")
    built = build_plan(planned, apart=lambda b: meets_nothing(planned, b) or comes_apart(planned, b, judge))
    timed("build")
    out["made_by"] = dict(built.made_by)
    if built.gap is not None or built.result is None:
        apart = built.apart or meets_nothing(planned, built) or comes_apart(planned, built, judge)
        timed("apart")
        if apart is not None:
            out["outcome"], out["said"], out["why"] = "said", ["apart"], [apart.message()]
            return out
        why = no_room(planned, built, judge) or nothing_to_cut(planned, built)
        timed("room")
        if why is not None:
            out["outcome"], out["said"], out["why"] = "said", ["room"], [why.message()]
            return out
        out["outcome"] = "refused"
        out["why"] = [f"{built.gap.item}: {built.gap.reason}" if built.gap else "no part",
                      *(f"{r.item}: {r.construction}: {str(r.error.get('message', ''))[:200]}"
                        for r in built.refusals[:6])]  # fmt: skip
        return out
    judgement = judge.view(ViewProxy(BrepView(built.result.shape)), "B-rep", PROBE_SEED)
    timed("judge B-rep")
    pinched = None if judgement.passed else meets_itself(planned, built, judge)
    if pinched is not None:
        out["outcome"], out["said"], out["why"] = "said", ["pinched"], [pinched.message()]
        return out
    # OpenCascade misread a step, or STEP doesn't hold it (asked of those whose files are): built other ways, as forge
    # build does.
    built, judgement, tried = judged_again(planned, built, judge, judgement, PROBE_SEED, carried=files)
    if tried:
        out["again"], out["made_by"] = tried, dict(built.made_by)
        pinched = None if judgement.passed else meets_itself(planned, built, judge, tried=True)
        if pinched is not None:
            out["outcome"], out["said"], out["why"] = "said", ["pinched"], [pinched.message()]
            return out
    timed("again")
    pieces = None if judgement.passed else parted(planned, built, judge)
    if pieces is not None:
        out["outcome"], out["said"], out["why"] = "said", ["apart"], [pieces.message()]
        return out
    cramped = None if judgement.passed else no_room(planned, built, judge)
    if cramped is not None:
        out["outcome"], out["said"], out["why"] = "said", ["room"], [cramped.message()]
        return out
    held = exit4._held(judgement)
    if held and built.unproven is not None:  # as forge build ends it: UNABLE
        out["outcome"], out["why"] = "refused", [f"{built.unproven.item}: {built.unproven.reason}", *held[:6]]
        return out
    if held:
        out["outcome"], out["why"] = "held", held[:6]
        return out
    out["outcome"] = "passed"
    if not planned.turns:  # every rule a rounding could name its edges by, asked of the part and of the judge's shape
        import v2_rules
        from forge_checks.euler import NotToldError
        from forge_spec.placement import solve

        with contextlib.suppress(NotToldError):
            asked = v2_rules.compared({i.id: i for i in confirmed.spec.items}, judge.placed, judge.part.steps, built.result.shape,
                                      built.result.names, planned, planned.written(built.choice).chain, solve(confirmed.spec).faces)  # fmt: skip
            out["rules"] = asked.some
            if asked.differ:
                out["outcome"], out["why"] = "held", [f"rules: {one}" for one in asked.differ[:6]]
                return out
        timed("rules")
    if files:
        record: dict[str, Any] = {}
        exit4._views(None, planned, built, judge, record, judgement)
        timed("files")
        out["views"] = record["views"]
        if not record["views"]["passed"]:
            out["outcome"] = "held"
            out["why"] = exit4.failures({"outcome": "passed", "views": record["views"]})
    return out


#: Drafts run instead of the seeds' own, by seed (``--kept``).
_KEPT: dict[int, list[dict[str, Any]]] = {}
#: The longest a fault's least draft is looked for, in the seed's own record (s); 0: it isn't.
_LEAST = [0.0]


def kept(path: Path) -> dict[int, list[dict[str, Any]]]:
    """The drafts a file of records holds, a line each, by seed: a fault's least draft where it has one."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line) if line.strip() else {}
        given = record.get("least") or record.get("draft")
        if given:
            found[int(record["seed"])] = given
    return found


def run_seed(seed: int) -> dict[str, Any]:
    """One seed's record: its own draft's, or the one kept for it."""
    record: dict[str, Any] = {"seed": seed, "seconds": {}}
    started = time.perf_counter()
    items: list[dict[str, Any]] = []
    try:
        items = _KEPT[seed] if _KEPT else draw(seed)
        record["items"] = [_line(i) for i in items]
        record["draft"] = items
        record.update(ends(items, files=seed % EVERY == 0))
        if record["outcome"] in ("passed", "said"):
            del record["draft"]
    except Exception as error:  # every fault is a record, and the run goes on
        record["outcome"] = "error"
        kind = "MemoryError" if isinstance(error, MemoryError) else type(error).__name__
        record["why"] = [f"{kind}: {error}"[:500]]
        if isinstance(error, MemoryError):
            traceback.clear_frames(error.__traceback__)
        try:
            record["trace"] = traceback.format_exc()[-1800:]
        except MemoryError:
            record["trace"] = "(no room left to write the trace)"
    if "why" in record:
        record["why"] = _AND.join(record["why"])
    if _LEAST[0] and items and fault_of(record) is not None and "MemoryError" not in record.get("why", ""):
        record["least"] = shrink(items, files=seed % EVERY == 0, say=lambda _: None, limit=_LEAST[0])
        record["least items"] = [_line(i) for i in record["least"]]
    record["seconds"]["all"] = round(time.perf_counter() - started, 2)
    return record


def _line(item: dict[str, Any]) -> str:
    """An item in a few words: its kind, what it is on or of, and its options."""
    kind = item["kind"] if item["kind"] != "sphere" else _noun(item)
    text = kind
    if "on" in item:
        text += f"@{item['on']['item']}.{item['on']['face']}"
    if "every" in item.get("edges", {}):
        text += " " + ", ".join(f"{k} {v if isinstance(v, str) else json.dumps(v)}" for k, v in item["edges"].items() if k != "found")
    elif "edges" in item:
        text += f" {item['edges']['of']}.{item['edges']['which']}"
    if "of" in item:
        text += f" {item['of']}"
    extra = [k for k in ("tilt", "second", "start", "at", "orientation", "counterbore", "countersink") if k in item]
    place = item.get("place") or {}
    extra += [next(iter(place["pattern"]))] if "pattern" in place else []
    extra += ["turn"] if "turn" in place else []
    depth = item.get("depth")
    if isinstance(depth, dict) and "value" not in depth:
        extra.append(next(iter(depth)) + (f" as of {depth['as_of']}" if "as_of" in depth else ""))
    if "after" in item:
        extra.append(f"after {item['after']}")
    return text + (f" ({', '.join(extra)})" if extra else "")


# ----------------------------------------------------------------------
# A fault's least draft
# ----------------------------------------------------------------------
def fault_of(record: dict[str, Any]) -> str | None:
    """What a record's fault is, with its numbers and names left out, or None where it has none."""
    if record.get("outcome") in ("passed", "said", None):
        return None
    why = record.get("why") or "?"
    why = why.split(_AND)[0] if isinstance(why, str) else why[0]
    if record["outcome"] == "refused":  # what refused, not what was asked for last
        why = "refused"
    why = re.sub(r"\b[a-z]{3}\d+\b", "ID", why)
    why = re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "N", why)
    return f"{record['outcome']}: {why[:120]}"


def shrink(items: list[dict[str, Any]], *, files: bool = False, say: Callable[[str], None] = print,
           limit: float = 1800.0) -> list[dict[str, Any]]:  # fmt: skip
    """The least draft found that ends in the same way: items taken away, then options, then sizes made rounder."""
    started = time.perf_counter()

    judged = True

    def ending(candidate: list[dict[str, Any]]) -> str | None:
        try:
            return fault_of(ends(candidate, files=files, judged=judged))
        except Exception as error:
            return fault_of({"outcome": "error", "why": [f"{type(error).__name__}: {error}"]})

    wanted = ending(items)
    if wanted is None:
        say("it has no fault")
        return items
    say(f"its fault: {wanted}")
    kind = wanted.split(":")[0]
    judged = kind != "refused"
    again = True
    while again and time.perf_counter() - started < limit:
        again = False
        for what, candidate in _smaller(items):
            if time.perf_counter() - started > limit:
                break
            found = ending(candidate)
            if found is not None and found.split(":")[0] == kind and (kind != "error" or found == wanted):
                say(f"- {what}")
                items, again = candidate, True
                break
    return items


def _smaller(items: list[dict[str, Any]]) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Drafts simpler than one by one step, the biggest steps first."""
    for k in reversed(range(1, len(items))):
        gone, left = {items[k]["id"]}, []
        for item in items:
            edges = item.get("edges", {})
            needs = {item.get("on", {}).get("item"), item.get("of"), edges.get("where_meets"), edges.get("round", {}).get("item"),
                     edges.get("as_of")}  # fmt: skip
            for key in ("of", "between", "but_not"):
                needs |= {edges[key]} if isinstance(edges.get(key), str) else set(edges.get(key, ()))
            depth = item.get("depth")
            if isinstance(depth, dict) and "up_to" in depth:
                needs.add(depth["up_to"]["item"])
            if isinstance(depth, dict):
                needs.add(depth.get("as_of"))
            if item["id"] in gone or needs & gone:
                gone.add(item["id"])
            else:
                after = [name for name in item.get("after", ()) if name not in gone]
                left.append({**{k: v for k, v in item.items() if k != "after"}, **({"after": after} if after else {})})
        yield f"without {', '.join(sorted(gone))}", copy.deepcopy(left)
    for k, item in enumerate(items):
        for key in ("second", "start", "counterbore", "countersink", "orientation", "corner_radius", "floor", "axis", "after"):
            if key in item:
                spare = copy.deepcopy(items)
                del spare[k][key]
                yield f"{item['id']} without {key}", spare
        if "tilt" in item:
            spare = copy.deepcopy(items)
            del spare[k]["tilt"], spare[k]["tilt_towards"]
            yield f"{item['id']} upright", spare
        for key in [k for k in ("of", "between", "round", "loop", "along", "but_not", "as_of") if "every" in item.get("edges", {}) and k in item["edges"]]:
            spare = copy.deepcopy(items)
            del spare[k]["edges"][key]
            yield f"{item['id']} without edges.{key}", spare
        if "as_of" in (item.get("depth") or {}):
            spare = copy.deepcopy(items)
            del spare[k]["depth"]["as_of"]
            yield f"{item['id']} through all there is", spare
        for key in list(item.get("place") or {}):
            spare = copy.deepcopy(items)
            del spare[k]["place"][key]
            yield f"{item['id']} without place.{key}", spare
    for k, item in enumerate(items):
        for path, value in _sizes(item):
            for places in (0, 1):
                rounder = round(value, places)
                if rounder == value or not rounder:
                    continue
                spare = copy.deepcopy(items)
                there: Any = spare[k]
                for step in path:
                    there = there[step]
                there["value"] = float(rounder)
                yield f"{item['id']}.{'.'.join(map(str, path))} {value:g} -> {rounder:g}", spare
                break


def _sizes(thing: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], float]]:
    if isinstance(thing, dict):
        if "value" in thing:
            yield path, float(thing["value"])
            return
        for key, inner in thing.items():
            if key != "from":
                yield from _sizes(inner, (*path, key))


# ----------------------------------------------------------------------
# A run
# ----------------------------------------------------------------------
def report(records: list[dict[str, Any]], seconds: float) -> str:
    """The run's report, as Markdown."""
    n = len(records)
    outcomes = Counter(r.get("outcome", "?") for r in records)
    bad = [r for r in records if r.get("outcome") not in ("passed", "said")]
    said: Counter[str] = Counter()
    for r in records:
        if r.get("outcome") == "said":
            said["+".join(r["said"])] += 1
    faults: dict[str, list[int]] = {}
    for r in bad:
        faults.setdefault(fault_of(r) or "?", []).append(r["seed"])
    built = outcomes["passed"] + len(bad)
    times = sorted(r["seconds"].get("all", 0.0) for r in records)
    lines = [
        "# The broad fuzz", "",
        f"{n} drafts, {sum(times) / 3600:.1f} hours of one worker's time, {seconds / 3600:.1f} of this run.", "",
        f"- passed: {outcomes['passed']}", f"- said: {outcomes['said']} ({', '.join(f'{k} {v}' for k, v in said.most_common())})",
        f"- faults: {len(bad)} of the {built} not said (rate at most {exit4._bound(len(bad), built)}, 95%)",
        *(f"  - {k}: {v}" for k, v in sorted(outcomes.items()) if k not in ("passed", "said")), "",
    ]  # fmt: skip
    if bad:
        lines += ["## Faults", ""]
        for what, seeds in sorted(faults.items(), key=lambda f: -len(f[1])):
            lines.append(f"- {what} ({len(seeds)}): {', '.join(map(str, seeds[:30]))}")
        lines += ["", "## Each", ""]
        for r in bad:
            lines.append(f"- seed {r['seed']}: {r.get('outcome')}: {r.get('why', '')[:500]}")
            lines.append(f"  - {'; '.join(r.get('items', []))}")
            if "least items" in r:
                lines.append(f"  - at the least: {'; '.join(r['least items'])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The broad fuzz: wild drafts, each said or built and judged.")
    parser.add_argument("--from", dest="first", type=int, default=0)
    parser.add_argument("--to", dest="last", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("runs/fuzz"))
    parser.add_argument("--memory", type=int, default=None, help="the most memory (MB) each worker may take for its data")
    parser.add_argument("--show", type=int, help="print one seed's draft, and how it ends")
    parser.add_argument("--shrink", type=int, help="print the least draft that ends as one seed's does")
    parser.add_argument("--sum", type=Path, help="print one report of every records.jsonl under a folder")
    parser.add_argument("--draft", type=Path, help="a draft's items (JSON), shown or shrunk instead of a seed's")
    parser.add_argument("--kept", type=Path, help="run the drafts a file of records keeps (JSON lines), not the seeds' own")
    parser.add_argument("--least", type=float, default=0.0, help="look for each fault's least draft, at most so long (s)")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.kept is not None:
        _KEPT.update(kept(args.kept))
    _LEAST[0] = args.least
    if args.sum is not None:
        found = [json.loads(x) for path in sorted(args.sum.rglob("records.jsonl"))
                 for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]  # fmt: skip
        found.sort(key=lambda r: r["seed"])
        print(report(found, sum(r["seconds"].get("all", 0.0) for r in found)))
        return 0
    seed = args.show if args.show is not None else args.shrink
    if seed is not None:
        items = draw(seed) if args.draft is None else json.loads(args.draft.read_text(encoding="utf-8"))
        files = seed % EVERY == 0
        if args.shrink is not None:
            print(json.dumps(shrink(items, files=files)))
        else:
            print(json.dumps(items))
            print(json.dumps(ends(items, files=files), indent=1))
        return 0
    if args.worker is not None:
        if args.memory is not None:
            import resource

            limit = args.memory * 2**20
            resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
        exit4.run_seed = run_seed  # the exit harness's worker, at this draft's seeds
        exit4.work([int(seed) for seed in args.worker.split(",")])
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "records.jsonl"
    done = {json.loads(x)["seed"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()} if path.exists() else set()
    command = [sys.executable, str(Path(__file__).resolve()), "--least", str(args.least)]
    if args.kept is not None:
        command += ["--kept", str(args.kept.resolve())]
    if args.memory is not None:
        command += ["--memory", str(args.memory)]
    started = time.time()
    with path.open("a", encoding="utf-8") as out:
        seeds = sorted(_KEPT) if _KEPT else range(args.first, args.last)
        exit4.run([s for s in seeds if s not in done], args.workers, out, [*command, "--worker"])
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    records = sorted((r for r in records if _KEPT or args.first <= r["seed"] < args.last), key=lambda r: r["seed"])
    (args.out / "report.md").write_text(report(records, time.time() - started), encoding="utf-8")
    print(f"wrote {args.out / 'report.md'}")
    return 0 if all(r.get("outcome") in ("passed", "said") for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())

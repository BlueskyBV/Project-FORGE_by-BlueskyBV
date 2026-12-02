"""V2: what stands on a pocket's floor, or a hollow's inside, within its walls as high as they rise (V2-stage4b-0c.md
3.5, revision 28, step 4's fifty-third part; frame.md; placement._walls, SolveKind.widest, _leaning_within,
_against_a_wall).

A broad fuzz of the solver and the judge found a cone wider at its top than
its base, as wide at its base as the pocket it stood in, accepted and built
running into the pocket's walls above its floor, and a ball as wide as the
round pocket it stood in touching its wall along a circle, built with the
wall's foot where the spec has none. What stands on a walled face lies within
its walls as high as they rise (a pocket's depth; across a hollow), as wide as
it is there, and leaning, its section by the face drawn along its lean as far;
touching a wall from within along a line, it is asked about, as inside a
hollow (a round body as wide as a round floor, leaving the wall at its foot,
all round it). A rod as wide as a round pocket rises along its wall, flush:
built, the pocket's wall nowhere on the part's surface (the judge's ``_parted``:
a surface with the part on both sides isn't the part's), its diameter held by
face accounting.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a pocket, a cone, a post, a boss, a rod, a ball, a cup, hollowed."
MIDDLE = {"centred": {"assumed": "middle"}}
SO = {"assumed": "so"}


def _at(u: float | None = None) -> dict[str, Any]:
    return {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE, "v": MIDDLE}


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 40.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip


def _rect(b: Any, long: float, wide: float, deep: float) -> dict[str, Any]:
    return {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "rectangle", "from": SO},
            "length": assumed("long", long), "width": assumed("wide", wide), "depth": assumed("deep", deep),
            "on": {"item": "b", "face": "+z"}, "place": _at()}  # fmt: skip


def _round(b: Any, d: float, deep: float) -> dict[str, Any]:
    return {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "circle", "from": SO},
            "diameter": assumed("across", d), "depth": assumed("deep", deep), "on": {"item": "b", "face": "+z"},
            "place": _at()}  # fmt: skip


def _on_floor(found: dict[str, Any], u: float | None = None) -> dict[str, Any]:
    return {**found, "on": {"item": "p", "face": "bottom"}, "place": _at(u)}


def _cone(b: Any, base: float, top: float, long: float) -> dict[str, Any]:
    return _on_floor({"id": "c", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("base", base),
                      "top_diameter": assumed("top", top), "length": assumed("long", long)})  # fmt: skip


def _cup(b: Any, foot: float, rim: float, high: float) -> dict[str, Any]:
    """A revolution flaring from ``foot`` from its axis at its -end to ``rim`` at its +end."""
    profile = {"start": [0, 0], "segments": [{"line_to": [foot, 0]}, {"line_to": [rim, high]}, {"line_to": [0, high]},
                                             {"line_to": [0, 0]}], "unit": "mm", "from": {"assumed": "drawn"}}  # fmt: skip
    return _on_floor({"id": "v", "kind": "revolution", "words": cite(b, "cup"), "profile": profile})


def _leaning(b: Any, kind: str, tilt: float) -> dict[str, Any]:
    sizes = ({"length": assumed("long", 2.0), "width": assumed("wide", 2.0), "height": assumed("high", 8.0)}
             if kind == "post" else {"diameter": assumed("across", 2.0), "height": assumed("high", 6.0)})  # fmt: skip
    return _on_floor({"id": "q", "kind": kind, "words": cite(b, kind), **sizes, "tilt": assumed("leaning", tilt, "deg"),
                      "tilt_towards": {"choose": "+v", "from": SO}})  # fmt: skip


def _ball(b: Any, d: float, whole: bool = True) -> dict[str, Any]:
    return _on_floor({"id": "a", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", d),
                      "portion": {"choose": "whole" if whole else "upper_half", "from": SO}})  # fmt: skip


def _rod(b: Any, d: float, long: float, u: float | None = None) -> dict[str, Any]:
    return _on_floor({"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", d),
                      "length": assumed("long", long)}, u)  # fmt: skip


def _in_a_hollow(b: Any, top: float) -> list[dict[str, Any]]:
    """The block hollowed 1 mm, open at its top; a cone 4 across at its base, 6 long, on the inside of its floor."""
    shell = {"id": "s", "kind": "shell", "words": cite(b, "hollowed"), "of": "b", "thickness": assumed("wall", 1.0),
             "open": {"faces": ["+z"], "from": SO}}  # fmt: skip
    cone = {**_cone(b, 4.0, top, 6.0), "on": {"item": "b", "face": "inner -z"}}
    return [_block(b), shell, cone]


def _in_a_bore(b: Any, d: float) -> list[dict[str, Any]]:
    """A tube 21.15 across outside and 14.8 inside, in its bore at 320.9 degrees round it a rod ``d`` across and 4.23
    long, hollowed 0.6 (a fuzz's, 12.69 across: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part)."""
    tube = {"id": "t", "kind": "tube", "words": cite(b, "block"), "outer_diameter": assumed("across", 21.15),
            "inner_diameter": assumed("across", 14.8), "length": assumed("long", 24.67)}  # fmt: skip
    rod = {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", d),
           "length": assumed("long", 4.23), "on": {"item": "t", "face": "bore"},
           "place": {"angle": assumed("round", 320.9, "deg")}}  # fmt: skip
    shell = {"id": "s", "kind": "shell", "words": cite(b, "hollowed"), "of": "r", "thickness": assumed("wall", 0.6),
             "open": {"faces": [], "from": SO}}  # fmt: skip
    return [tube, rod, shell]


#: Each part, and what is asked about it (a piece of the question), or None where nothing is.
CASES: dict[str, tuple[Any, str | None]] = {
    "a cone as wide as its pocket at its base, wider at its top": (
        lambda b: [_block(b), _rect(b, 8.3, 4.15, 4.15), _cone(b, 4.15, 5.19, 7.27)],
        "c copy 1 runs past the edge of face bottom as high as the wall rises (4.15 mm), into the wall round it"),
    "a cone wider than its pocket where its walls end": (
        lambda b: [_block(b), _rect(b, 8.0, 4.0, 4.0), _cone(b, 3.0, 6.0, 8.0)], "as high as the wall rises (4 mm)"),
    "a cone within it there, wider above": (lambda b: [_block(b), _rect(b, 8.0, 4.0, 1.0), _cone(b, 3.0, 6.0, 20.0)],
                                            None),
    "a cup flaring into the wall": (lambda b: [_block(b), _rect(b, 8.0, 4.0, 3.0), _cup(b, 1.5, 3.0, 6.0)],
                                    "v copy 1 runs past the edge of face bottom as high as the wall rises (3 mm)"),
    "a cup flaring past the walls' top": (lambda b: [_block(b), _rect(b, 8.0, 4.0, 1.0), _cup(b, 1.5, 3.0, 6.0)], None),
    "a cone widening inside a hollow": (lambda b: _in_a_hollow(b, 40.0),
                                        "c copy 1 runs past the edge of face inner -z as high as the wall rises (9 mm)"),
    "a cone within it": (lambda b: _in_a_hollow(b, 10.0), None),
    "a post leaning into the wall": (lambda b: [_block(b), _rect(b, 8.0, 4.0, 4.0), _leaning(b, "post", 30.0)],
                                     "q copy 1, leaning 30°, runs into the wall round face bottom"),
    "a boss leaning into it": (lambda b: [_block(b), _rect(b, 6.0, 6.0, 4.0), _leaning(b, "boss", 40.0)],
                               "q copy 1, leaning 40°, runs into the wall round face bottom"),
    "a post leaning short of it": (lambda b: [_block(b), _rect(b, 8.0, 6.0, 2.0), _leaning(b, "post", 10.0)], None),
    "a ball as wide as its round pocket": (
        lambda b: [_block(b), _round(b, 4.19, 4.19), _ball(b, 4.19)],
        "a copy 1 touches the wall at the edge of face bottom along a line all round it"),
    "a dome as wide": (lambda b: [_block(b), _round(b, 4.19, 4.19), _ball(b, 4.19, whole=False)], "all round it"),
    "a ball narrower": (lambda b: [_block(b), _round(b, 5.0, 4.19), _ball(b, 4.19)], None),
    "a rod touching a rectangular pocket's wall": (
        lambda b: [_block(b), _rect(b, 8.0, 6.0, 3.0), _rod(b, 4.0, 5.0, 2.0)],
        "r copy 1 touches the wall at the edge of face bottom along a line, where the part would meet itself"),
    "a rod as wide as its round pocket": (lambda b: [_block(b), _round(b, 7.8, 5.85), _rod(b, 7.8, 7.8)], None),
    "a rod in a tube's bore, hollowed, its hollow running into the bore's wall": (
        lambda b: _in_a_bore(b, 12.69), "r stands in a bore, hollowed: the bore's wall rises 2.74 mm"),
    "a narrower one": (lambda b: _in_a_bore(b, 4.0), None),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Asked(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


class Swept(unittest.TestCase):
    def test_an_outline_drawn_along_a_way(self) -> None:
        import math

        from forge_spec.outline import Shape

        rounded = Shape.rect((0.0, 0.0), (1.0, 2.0), (0.5, 0.5, 0.5, 0.5)).turned(math.cos(0.3), math.sin(0.3))
        swept = rounded.swept(2.0, 1.0)
        # Its area grows by how far it goes times how wide it is across the way.
        n = (-math.sin(0.4636476090008061 - 0.3), math.cos(0.4636476090008061 - 0.3))
        across = 2 * (0.5 * abs(n[0]) + 1.5 * abs(n[1]) + 0.5)
        self.assertAlmostEqual(swept.area(), rounded.area() + math.hypot(2.0, 1.0) * across, places=9)
        self.assertAlmostEqual(Shape.disc((0.0, 0.0), 1.0).swept(-1.0, -1.0).area(), math.pi + 2 * math.sqrt(2.0),
                               places=9)  # fmt: skip


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name in ("a cone within it there, wider above", "a cup flaring past the walls' top", "a cone within it",
                     "a post leaning short of it", "a ball narrower", "a rod as wide as its round pocket",
                     "a narrower one"):  # fmt: skip
            with self.subTest(name):
                spec = lock(_report(CASES[name][0]), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_a_pocket_filled_all_round_is_held_by_face_accounting(self) -> None:
        from forge_checks.judge import Judge
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        spec = lock(_report(CASES["a rod as wide as its round pocket"][0]), number_words(_TEXT), by="draft",
                    strict=False)  # fmt: skip
        unchecked = {(u.item, u.field): u for u in Judge.of(spec.spec).suite.unchecked}
        self.assertEqual(unchecked[("p", "diameter")].held_by, "face accounting")


if __name__ == "__main__":
    unittest.main()

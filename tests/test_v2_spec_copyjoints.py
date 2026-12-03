"""V2: copies standing near each other, their joint rounded, and a copy lost among its others (V2-stage4b-0c.md 3.5,
revision 28, step 4's fifty-eighth part; forge_spec.items.checks._common._copies_near, _bands_meet;
placement._check_hidden).

A broad fuzz of the solver and the judge found four posts round a ball's
pole, their inner corners 0.34 mm apart, their joint bevelled 0.5 mm:
OpenCascade made no bevel (nor at 0.15 mm; it did at 0.1 mm). Each copy's
joint rounding runs out round its foot by its size, a bevel's mitred at a
box's corners, its two faces meeting out there its size's diagonal away;
where two copies' bands meet they run into each other, as a cut's copies'
rims rounded within twice its size do: asked, further apart or smaller. Two
posts on a plate turned to point corner to corner 0.6 mm apart, bevelled
0.25 mm, were built otherwise than the definitions say; side by side 0.45
mm apart, bevelled 0.5 mm, refused.

And a grid of nine cones on a block's side, 1.6 and 2 mm apart: the middle
one lay all within the eight round it, its side nowhere on the part, its
size unmeasurable: what stands on a face all within the others standing
there is lost in them: asked. And a round-ended slot round a rod's side
within a square-ended one 4.5 degrees round from it, as wide and twice as
deep: OpenCascade's cut removed nothing; asked, as on a flat face
(placement._check_side_within). And a slot 1.13 wide, its rim bevelled
0.6 mm: its end walls lay all but all within the zones the judge bounds
round the bevel's corners, and were found nowhere; a plane of the spec too
little of which is on its surface, the rest within such zones, isn't
measured (forge_checks.compiler.CompileContext.seen).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A ball, a plate or a rod with posts or cones on it or slots in it, their joint rounded or bevelled."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _ball(b: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 13.92),
            "portion": {"choose": "whole", "from": SO}}  # fmt: skip


def _plate(b: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 20.0),
            "width": assumed("wide", 20.0), "height": assumed("high", 5.0)}  # fmt: skip


def _posts(b: Any, face: str, place: dict[str, Any]) -> dict[str, Any]:
    return {"id": "p", "kind": "post", "words": cite(b, "posts"), "length": assumed("long", 2.09),
            "width": assumed("wide", 2.09), "height": assumed("high", 0.7), "on": {"item": "h", "face": face},
            "place": place}  # fmt: skip


def _round_the_pole(b: Any, latitude: float) -> dict[str, Any]:
    """Four posts round the ball's pole at ``latitude`` (a fuzz's: 70.5, their inner corners 0.34 mm apart)."""
    return _posts(b, "surface", {"latitude": assumed("so", latitude, "deg"), "angle": assumed("so", 62.9, "deg"),
                                 "pattern": {"circle": {"count": {"count": 4, "from": {"assumed": "evenly"}}}}})  # fmt: skip


def _row(b: Any, pitch: float, turn: float | None = None) -> dict[str, Any]:
    place: dict[str, Any] = {"u": MIDDLE, "v": MIDDLE, "pattern": {"row": {
        "axis": {"choose": "u", "from": SO}, "count": {"count": 2, "from": SO}, "pitch": assumed("pitch", pitch)}}}
    if turn is not None:
        place["turn"] = assumed("so", turn, "deg")
    return _posts(b, "+z", place)


def _joint(b: Any, size: float, bevel: bool = True) -> dict[str, Any]:
    return {"id": "j", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
            ("size" if bevel else "radius"): assumed("so", size),
            "edges": {"of": "p", "which": "joint", "where_meets": "h"}}  # fmt: skip


def _cones(b: Any, pitch_u: float, pitch_v: float) -> list[dict[str, Any]]:
    """A block, and a grid of nine cones 15.22 across their base on its -y face (a fuzz's: 1.6 and 2 mm apart)."""
    block = {"id": "h", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 28.53),
             "width": assumed("wide", 19.02), "height": assumed("high", 33.28)}  # fmt: skip
    grid = {"count_u": {"count": 3, "from": {"assumed": "evenly"}}, "pitch_u": assumed("pitch", pitch_u),
            "count_v": {"count": 3, "from": {"assumed": "evenly"}}, "pitch_v": assumed("pitch", pitch_v)}  # fmt: skip
    cones = {"id": "c", "kind": "cone", "words": cite(b, "cones"), "base_diameter": assumed("base", 15.22),
             "top_diameter": assumed("top", 3.8), "length": assumed("long", 9.51), "on": {"item": "h", "face": "-y"},
             "place": {"u": MIDDLE, "v": MIDDLE, "pattern": {"grid": grid}}}  # fmt: skip
    return [block, cones]


_NEAR = "stand so near each other that the bevels of their joint, j's"

#: Each part, and what is asked about it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "four posts round a ball's pole, bevelled 0.5 mm (a fuzz's)": (
        lambda b: [_ball(b), _round_the_pole(b, 70.5), _joint(b, 0.5)], _NEAR),
    "bevelled 0.15 mm": (lambda b: [_ball(b), _round_the_pole(b, 70.5), _joint(b, 0.15)], _NEAR),
    "bevelled 0.1 mm": (lambda b: [_ball(b), _round_the_pole(b, 70.5), _joint(b, 0.1)], None),
    "further from the pole": (lambda b: [_ball(b), _round_the_pole(b, 65.0), _joint(b, 0.3)], None),
    "two posts 0.45 mm apart on a plate, bevelled 0.5 mm": (
        lambda b: [_plate(b), _row(b, 2.54), _joint(b, 0.5)], _NEAR),
    "1.2 mm apart": (lambda b: [_plate(b), _row(b, 3.29), _joint(b, 0.5)], None),
    "turned corner to corner 0.6 mm apart, bevelled 0.25 mm": (
        lambda b: [_plate(b), _row(b, 2.09 * 2**0.5 + 0.6, 45.0), _joint(b, 0.25)], _NEAR),
    "0.8 mm apart": (lambda b: [_plate(b), _row(b, 2.09 * 2**0.5 + 0.8, 45.0), _joint(b, 0.25)], None),
    "nine cones in a grid, the middle one all within the others (a fuzz's)": (
        lambda b: _cones(b, 1.6, 2.0), "c copy 5 stands on h copy 1's -y face all within its other copies"),
    "further apart": (lambda b: _cones(b, 4.0, 4.0), None),
    "a slot round a rod's side within another (a fuzz's)": (
        lambda b: _slots(b, 1.51), "i2 copy 1 lies wholly within i1 copy 1, round the same side and no deeper"),
    "deeper than it": (lambda b: _slots(b, 4.0), None),
    "beside it, half within": (lambda b: _slots(b, 1.51, 236.0), None),
    "a slot 1.13 wide on a pocket's floor, its rim bevelled 0.6 mm (a fuzz's)": (lambda b: _bevelled_slot(b), None),
}


def _bevelled_slot(b: Any) -> list[dict[str, Any]]:
    """A block, a pocket 6.8 square and 4.54 deep in its -z face, on its floor a square-ended slot 2.27 long, 1.13
    wide and deep, its rim bevelled 0.6 mm: its end walls all but all within the judge's zones round their corners."""
    block = {"id": "h", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 56.7),
             "width": assumed("wide", 28.35), "height": assumed("high", 17.01)}  # fmt: skip
    pocket = {"id": "k", "kind": "pocket", "words": cite(b, "slots"), "shape": {"choose": "rectangle", "from": SO},
              "length": assumed("long", 6.8), "width": assumed("wide", 6.8), "depth": assumed("deep", 4.54),
              "on": {"item": "h", "face": "-z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
    slot = {"id": "s", "kind": "slot", "words": cite(b, "slots"), "width": assumed("wide", 1.13),
            "length": assumed("long", 2.27), "depth": assumed("deep", 1.13), "ends": {"choose": "square", "from": SO},
            "on": {"item": "k", "face": "bottom"}, "place": {"u": MIDDLE, "v": MIDDLE},
            "along": {"choose": "u", "from": SO}}  # fmt: skip
    bevel = {"id": "e", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("so", 0.6),
             "edges": {"of": "s", "which": "top"}}  # fmt: skip
    return [block, pocket, slot, bevel]


def _slots(b: Any, deep: float, angle: float = 230.9) -> list[dict[str, Any]]:
    """A rod 18.9 across, a square-ended slot 6.05 long, 1.51 wide and 3.02 deep round its side at 226.4 degrees,
    and a round-ended one 3.02 long, as wide and ``deep`` at ``angle`` (a fuzz's: 1.51, 230.9)."""
    rod = {"id": "h", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 18.9),
           "length": assumed("long", 11.34)}  # fmt: skip

    def slot(ident: str, long: float, depth: float, ends: str, at: float) -> dict[str, Any]:
        return {"id": ident, "kind": "slot", "words": cite(b, "slots"), "width": assumed("wide", 1.51),
                "length": assumed("long", long), "depth": assumed("deep", depth), "ends": {"choose": ends, "from": SO},
                "on": {"item": "h", "face": "side"}, "place": {"angle": assumed("so", at, "deg")},
                "along": {"choose": "x", "from": SO}}  # fmt: skip

    return [rod, slot("i1", 6.05, 3.02, "square", 226.4), slot("i2", 3.02, deep, "round", angle)]


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


class ManyCopies(unittest.TestCase):
    def test_thousands_are_checked_in_seconds(self) -> None:
        """1600 posts on a plate, their joint rounded, and 1600 holes, their rims rounded: each pair whose boxes are
        apart passed over, what is on the face read once (400 posts took a minute and a half, 1600 holes nearly a
        minute: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-eighth part)."""
        import time

        for name, make in (("posts", _many_posts), ("holes", _many_holes)):
            with self.subTest(name):
                start = time.perf_counter()
                self.assertEqual([p.message for p in _report(make).problems], [])
                self.assertLess(time.perf_counter() - start, 60.0)


def _grid() -> dict[str, Any]:
    return {"u": MIDDLE, "v": MIDDLE, "pattern": {"grid": {
        "count_u": {"count": 40, "from": {"assumed": "evenly"}}, "pitch_u": assumed("pitch", 6.0),
        "count_v": {"count": 40, "from": {"assumed": "evenly"}}, "pitch_v": assumed("pitch", 6.0)}}}  # fmt: skip


def _big_plate(b: Any) -> dict[str, Any]:
    return {**_plate(b), "length": assumed("long", 400.0), "width": assumed("wide", 400.0)}


def _many_posts(b: Any) -> list[dict[str, Any]]:
    return [_big_plate(b), _posts(b, "+z", _grid()), _joint(b, 0.3, False)]


def _many_holes(b: Any) -> list[dict[str, Any]]:
    holes = {"id": "o", "kind": "hole", "words": cite(b, "posts"), "diameter": assumed("across", 1.0),
             "depth": assumed("deep", 1.0), "on": {"item": "h", "face": "-z"}, "place": _grid()}  # fmt: skip
    rim = {"id": "r", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", 0.2),
           "edges": {"of": "o", "which": "top"}}  # fmt: skip
    return [_big_plate(b), holes, rim]


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(make), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: a hole countersunk from inside a bore UNABLE, one out through everything past letters embossed round its mouth,
and a counterbore leaving a sliver of its hole asked about (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-sixth
and sixty-eighth parts; placement._side_instances, placement._placed_corners, forge_checks.place._placed_corners,
Hole.check_shape).

A fuzz found a hole countersunk from inside a tube's bore refused by
OpenCascade: from inside, the countersink's cylinder in front of it and its
cone meet in the plane touching the bore at its point, a circle the bore
touches at either end of the line along it there, and the cut warned or made
an invalid solid at most angles round the bore. Forge countersinks a hole
into a round side from outside, and counterbores one from inside, for now
(UNABLE, closed with 4b.2's hole wizard).

And a hole out through everything in front of a face (its second direction)
where letters 1.32 mm high were embossed round its mouth: through everything
went on 1 mm out, as past nothing, the letters having no box, and left their
tops over it. Letters embossed on a flat face reach as high as they stand.

And a counterbored hole on a ball 0.04 mm deeper than its counterbore,
another hole into the counterbore's edge: OpenCascade's cut left the ball's
surface over part of the second's mouth, and the judge failed it. A
counterbore or a countersink leaving less than 0.1 mm of a blind hole below
it, a sliver of its wall, is asked about (its sixty-eighth part;
``Hole.check_shape``). And a countersunk hole's rim bevelled 0.86 mm of its
countersink's 1.2 mm slant: the judge's points didn't fix the strip of cone
left; it is covered as finely as that strip needs
(``forge_checks.items.compile.hole``); so too a hole's wall below its
counterbore, 0.21 mm of it in a tube's side.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TUBE = "A tube with a hole out of its bore."
_PLATE = "A block with letters on its side and a hole out through them."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _tube(b: Any, recess: dict[str, Any], face: str = "bore") -> list[dict[str, Any]]:
    return [
        {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 40.0),
         "inner_diameter": assumed("bore", 20.0), "length": assumed("long", 20.0)},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 3.0),
         "depth": {"through": True, "from": SO}, "on": {"item": "t", "face": face},
         "place": {"angle": assumed("round", 45.0, "deg")}, **recess},
    ]  # fmt: skip


_SINK = {"countersink": {"diameter": assumed("across", 6.0), "angle": assumed("sink", 90.0, "deg")}}
_BORE = {"counterbore": {"diameter": assumed("across", 6.0), "depth": assumed("deep", 0.8)}}


def _lettered(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: letters 1.32 mm high embossed round a hole's mouth, the hole out through everything in front."""
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 16.38),
         "width": assumed("wide", 26.18), "height": assumed("high", 24.35)},
        {"id": "w", "kind": "text", "words": cite(b, "letters"), "text": {"text": "Forge", "from": SO},
         "height": assumed("high", 2.53), "depth": assumed("deep", 1.32), "mode": {"choose": "emboss", "from": SO},
         "on": {"item": "k", "face": "+y"}, "place": {"u": MIDDLE, "v": {"offset": assumed("off", 1.75)}}},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 2.91),
         "depth": {"through": True, "from": SO}, "on": {"item": "k", "face": "+y"}, "place": {"u": MIDDLE, "v": MIDDLE},
         "second": {"through_all": True, "from": SO}},
    ]  # fmt: skip


_UNABLE = "from inside a bore or a hollow, h's countersink would meet the side's surface at a point either side of it"

#: Each part's brief and items, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[str, Any, str | None]] = {
    "countersunk from inside the bore (a fuzz's)": (_TUBE, lambda b: _tube(b, _SINK), _UNABLE),
    "counterbored from inside it": (_TUBE, lambda b: _tube(b, _BORE), None),
    "countersunk from outside": (_TUBE, lambda b: _tube(b, _SINK, "side"), None),
    "out through letters embossed round its mouth (a fuzz's)": (_PLATE, _lettered, None),
}  # fmt: skip


def _report(text: str, make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(text), draft("part", make(number_words(text))), strict=False)


def _ball(b: Any, deep: float) -> list[dict[str, Any]]:
    """The fuzz's: three holes counterbored 1.2 mm on a ball, ``deep``; another hole into one's counterbore's edge."""
    def on(lat: float, angle: float) -> dict[str, Any]:
        return {"latitude": assumed("lat", lat, "deg"), "angle": assumed("round", angle, "deg")}

    return [
        {"id": "s", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 26.57),
         "portion": {"choose": "whole", "from": SO}},
        {"id": "h", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", 2.51),
         "depth": assumed("deep", deep), "counterbore": {"diameter": assumed("across", 3.54),
                                                          "depth": assumed("deep", 1.2)},
         "on": {"item": "s", "face": "surface"},
         "place": {**on(63.39, 303.44), "pattern": {"circle": {"count": {"count": 3, "from": {"assumed": "evenly"}}}}}},
        {"id": "g", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 1.66),
         "depth": assumed("deep", 2.31), "on": {"item": "s", "face": "surface"}, "place": on(70.11, 289.04)},
    ]  # fmt: skip


_BALL = "A ball with holes counterbored in it, and a hole by them."
_SUNK = "A block with a countersunk hole, its rim bevelled."


def _sunk(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: a hole 2.06 mm across countersunk 4.15 mm at 120 degrees, its rim bevelled 0.86 mm of the
    countersink's 1.2 mm slant."""
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 38.44),
         "width": assumed("wide", 32.1), "height": assumed("high", 14.14)},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 2.06),
         "depth": {"through_all": True, "from": SO},
         "countersink": {"diameter": assumed("across", 4.15), "angle": assumed("sink", 120.0, "deg")},
         "on": {"item": "k", "face": "-z"}, "place": {"u": MIDDLE, "v": MIDDLE}},
        {"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.86),
         "edges": {"of": "h", "which": "top"}},
    ]  # fmt: skip


CASES["a countersunk hole's rim bevelled most of its slant (a fuzz's)"] = (_SUNK, _sunk, None)
_SIDE = "A tube with a counterbored hole in its side."


def _side(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: a hole counterbored in a tube's side, 0.21 mm of its wall below its counterbore."""
    return [
        {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 43.79),
         "inner_diameter": assumed("bore", 18.17), "length": assumed("long", 40.35)},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 2.07),
         "depth": assumed("deep", 1.19), "counterbore": {"diameter": assumed("across", 4.55),
                                                         "depth": assumed("deep", 0.98)},
         "on": {"item": "t", "face": "side"}, "place": {"angle": assumed("round", 102.52, "deg")}},
    ]  # fmt: skip


CASES["a counterbored hole in a tube's side, 0.21 mm of its wall below (a fuzz's)"] = (_SIDE, _side, None)
_SLIVER = "the counterbore (1.2 mm deep) leaves 0.04 mm of the hole (1.24 mm) below it, less than 0.1 mm"
CASES["a counterbore 0.04 mm short of the hole's floor (a fuzz's)"] = (_BALL, lambda b: _ball(b, 1.24), _SLIVER)
CASES["0.6 mm short of it"] = (_BALL, lambda b: _ball(b, 1.8), None)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (text, make, said) in CASES.items():
            with self.subTest(name):
                found = [(p.kind, p.message) for p in _report(text, make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for _, m in found), found)
                    if "countersink" in said:
                        self.assertTrue(any(kind == "unable" for kind, _ in found), found)

    def test_through_everything_reaches_past_the_letters(self) -> None:
        from forge_checks.place import place

        report = _report(_PLATE, _lettered)
        (copy,) = report.layout.instances["h"]
        self.assertAlmostEqual(copy.out, 1.32 + 1.0, places=6)  # the letters' height, and on past them
        self.assertTrue(report.spec is not None and place(report.spec).copies["h"])


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (text, make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(text, make), number_words(text), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

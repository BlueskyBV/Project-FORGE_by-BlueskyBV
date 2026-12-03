"""V2: a flared cone on a turned item's far face, as the judge bounds it (V2-stage4b-0c.md 3.5, revision 28, step 4's
sixty-fifth part; forge_checks.place._turned_copy).

The broad fuzz of the solver and the judge, run on (its seeds 20000 to
199999), found a cone 0.7 across at its foot and 2.78 at its far end on the
far face of a post turned 22.9 degrees: the judge bounded it by a box as
wide as its foot, the solver by one as wide as its far end. What is round,
turned in its face, is the same turned about its axis: its box is the one it
had, as wide as its widest.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a turned post under it, a cone on the post and a ball on the cone."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, base: float, top: float) -> list[dict[str, Any]]:
    """The fuzz's: a block, a post turned 22.9 degrees under it, a cone ``base`` across at its foot and ``top`` at its
    far end on the post's far face, 0.6 off its middle, and a ball on the cone's far end."""
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 17.4),
         "width": assumed("wide", 24.36), "height": assumed("high", 20.88)},
        {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 4.18),
         "width": assumed("wide", 4.18), "height": assumed("high", 6.96), "on": {"item": "k", "face": "-z"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", -1.7)}, "turn": assumed("so", 22.9, "deg")}},
        {"id": "c", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("base", base),
         "top_diameter": assumed("top", top), "length": assumed("long", 6.96), "on": {"item": "p", "face": "-z"},
         "place": {"u": {"offset": assumed("off", 0.6)}, "v": MIDDLE}},
        {"id": "s", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 6.96),
         "portion": {"choose": "whole", "from": SO}, "on": {"item": "c", "face": "+end"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", -1.6)}}},
    ]  # fmt: skip


CASES = {"flared, 0.7 across at its foot and 2.78 at its far end (a fuzz's)": (0.7, 2.78), "tapering": (2.78, 0.7)}


def _report(base: float, top: float) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    b = number_words(_TEXT)
    return check_draft(b, draft("part", _part(b, base, top)), strict=False)


class Placed(unittest.TestCase):
    def test_the_judge_bounds_it_as_the_solver_does(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        for name, (base, top) in CASES.items():
            with self.subTest(name):
                report = _report(base, top)
                self.assertEqual([p.message for p in report.problems], [])
                spec = lock(report, number_words(_TEXT), by="draft", strict=False).spec
                self.assertEqual(compare_layouts(place(spec), report.layout), ())
                (cone,) = place(spec).copies["c"]
                assert cone.lo is not None and cone.hi is not None
                self.assertAlmostEqual(cone.hi[0] - cone.lo[0], max(base, top), places=6)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (base, top) in CASES.items():
            with self.subTest(name):
                spec = lock(_report(base, top), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

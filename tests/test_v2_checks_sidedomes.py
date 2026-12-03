"""V2: a hollowed dome standing on a block's side (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-first part;
forge_checks.items.place.sphere.Sphere.hollow).

A broad fuzz of the solver and the judge (seeds 1000 to 2999) found a dome
6.53 across on a block's -x face, hollowed with 1.2 mm walls: the solver
placed it, the judge refused it, its walls leaving no hollow inside. The
judge read the dome's radius off its box along x, which, standing out of -x,
is its height, half as much. Read across it now, square to its way up; the
hollow is the solver's, and it is built and graded.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a hollow dome on its side."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, face: str, across: float = 6.53, walls: float = 1.2) -> list[dict[str, Any]]:
    block = {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 22.44),
             "width": assumed("wide", 16.32), "height": assumed("high", 12.24)}  # fmt: skip
    dome = {"id": "d", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", across),
            "portion": {"choose": "upper_half", "from": SO}, "on": {"item": "b", "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
    shell = {"id": "s", "kind": "shell", "words": cite(b, "hollow"), "of": "d", "thickness": assumed("so", walls),
             "open": {"faces": [], "from": SO}}  # fmt: skip
    return [block, dome, shell]


#: Each part: the face the dome stands on, its diameter and its walls.
CASES = {
    "on -x, 6.53 across, 1.2 mm walls (a fuzz's)": ("-x", 6.53, 1.2),
    "on +y": ("+y", 6.53, 1.2),
    "on -z, hanging down": ("-z", 6.53, 1.2),
    "on +z, upright": ("+z", 6.53, 1.2),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Placed(unittest.TestCase):
    def test_the_judge_places_it_as_the_solver_does(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        for name, (face, across, walls) in CASES.items():
            with self.subTest(name):
                report = _report(lambda b, f=face, d=across, t=walls: _part(b, f, d, t))
                self.assertEqual([p.message for p in report.problems], [])
                spec = lock(report, number_words(_TEXT), by="draft", strict=False).spec
                self.assertEqual(compare_layouts(place(spec), report.layout), ())

    def test_walls_too_thick_are_said(self) -> None:
        """Walls 1.7 mm thick, as thick as the dome's 3.27 mm radius less its 1.7 mm floor: no hollow, said by both."""
        report = _report(lambda b: _part(b, "-x", 6.53, 1.7))
        self.assertTrue(any("walls leave no hollow inside d" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (face, across, walls) in CASES.items():
            with self.subTest(name):
                report = _report(lambda b, f=face, d=across, t=walls: _part(b, f, d, t))
                spec = lock(report, number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

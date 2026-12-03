"""V2: a dome whose pole lies on a hole's wall, made with its poles in the hole (V2-stage4b-0c.md 3.5, revision 28,
step 4's sixty-sixth part; forge_plan.items.plan.sphere._pole_on_a_wall).

A fuzz found a hole 2.08 mm across up through a dome 15.87 mm across from its
flat face, 1.04 mm off its middle: its wall ran through the dome's pole, and
OpenCascade's cut warned, every way. Where a pole the ball or the dome is
made with lies on the wall of a round cut through it, it is made with its
poles in the cut, where the cut's axis meets it (5.8): the pole is cut away
with it. Tried where all else is refused; a hair off the pole, the first way
builds it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A dome with a hole up through it."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, off: float) -> list[dict[str, Any]]:
    return [
        {"id": "d", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 15.87),
         "portion": {"choose": "upper_half", "from": SO}},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 2.08),
         "depth": {"through": True, "from": SO}, "on": {"item": "d", "face": "-end"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", off)}}},
    ]  # fmt: skip


#: Each hole's way off the dome's middle, and whether the dome is made poled.
CASES = {"its wall through the pole (a fuzz's)": (-1.04, True), "a hair off it": (-1.1, False)}


def _locked(off: float) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    b = number_words(_TEXT)
    report = check_draft(b, draft("part", _part(b, off)), strict=False)
    assert not report.problems, report.problems
    return lock(report, b, by="draft", strict=False)


class Planned(unittest.TestCase):
    def test_its_poles_where_the_holes_axis_meets_it(self) -> None:
        from forge_plan import plan

        for name, (off, poled) in CASES.items():
            with self.subTest(name):
                found = plan(_locked(off))
                (dome,) = [p for p in found.items if p.item == "d"]
                names = [c.name for c in dome.constructions]
                self.assertEqual("flush poled" in names, poled, names)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (off, _) in CASES.items():
            with self.subTest(name):
                spec = _locked(off)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

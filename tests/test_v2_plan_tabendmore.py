"""V2: a hole into a round-ended tab's end through everything or up to a face, and what goes on a turned tab's round end
(V2-stage4b-0c.md 3.5, revision 28, step 4; place.md, "On a round-ended tab's end").

A tab 14 long, 12 wide and 8 thick standing on a plate, its end round: a hole 2 across into its round end, 30 degrees
round it or at its tip, through everything, or from its tip down to the plate's top less 2 (12 mm). The tab turned 30
degrees in the plate's top: a hole 10 degrees round its end, a boss at its tip, a hole through everything there.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (through everything and up to a face from a tab's round
  end were UNABLE; a turned tab's end took nothing).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; turned a degree more, it fails it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_faceaxes import _judged, _planned
from test_v2_plan_tabend import _on, _tab
from v2_drafts import assumed
from v2_occ import needs_occ

EVERYTHING = {"through_all": True, "from": {"assumed": "through"}}
UP_TO = {"up_to": {"item": "plate", "face": "+z"}, "offset": assumed("short", 2.0), "from": {"assumed": "to it"}}


def _hole(b: Any, angle: float | None, depth: dict[str, Any] | None = None) -> dict[str, Any]:
    found = _on(b, "hole", angle)
    if depth is not None:
        found["depth"] = depth
    return found


CASES: dict[str, Any] = {
    "through everything, 30 degrees round": lambda b: [_tab(b), _hole(b, 30.0, EVERYTHING)],
    "through everything, at its tip": lambda b: [_tab(b), _hole(b, None, EVERYTHING)],
    "up to the plate's top less 2": lambda b: [_tab(b), _hole(b, None, UP_TO)],
    "turned 30 degrees, a hole 10 degrees round": lambda b: [_tab(b, turn=30.0), _hole(b, 10.0)],
    "so, a boss at its tip": lambda b: [_tab(b, turn=30.0), _on(b, "boss")],
    "so, through everything": lambda b: [_tab(b, turn=30.0), _hole(b, 10.0, EVERYTHING)],
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, make in CASES.items():
            with self.subTest(name):
                spec, _ = _planned(make)
                self.assertEqual(compare_layouts(place(spec.spec), solve(spec.spec)), ())

    def test_up_to_the_plate(self) -> None:
        # From its tip, 14 mm out of the plate's top, down to 2 mm short of it.
        from forge_spec.placement import solve

        spec, _ = _planned(CASES["up to the plate's top less 2"])
        (hole,) = solve(spec.spec).instances["hole"]
        assert hole.depth is not None
        self.assertAlmostEqual(hole.depth, 12.0, places=9)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict

        for name, make in CASES.items():
            with self.subTest(name):
                built, accounting, failed = _judged(make)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan

        _, planned = _planned(CASES["so, through everything"])
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_turned_a_degree_more_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView

        spec, _ = _planned(CASES["turned 30 degrees, a hole 10 degrees round"])
        _, more = _planned(lambda b: [_tab(b, turn=31.0), _hole(b, 10.0)])
        built = build_plan(more)
        assert built.result is not None
        self.assertIsNotNone(Judge.of(spec.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


if __name__ == "__main__":
    unittest.main()


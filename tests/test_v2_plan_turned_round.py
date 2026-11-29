"""V2: round a round item's side where it is turned with its face (V2-stage4b-0c.md 3.5, revision 26, item 2; place.md,
"A turned item's far face").

A boss standing on the far face of a block turned 30 degrees on a plate is turned with that face: its far face is
turned so, and its round side, where it was, is placed on as unturned and moved by the turn (as the side of what
stands on a turned item's face is), so an angle round it is from its own turned axes: a hole or a boss at 0 degrees
round it faces 30 degrees from the part's x.

- **Placed:** the solver and the judge each put it so.
- **Built and judged:** it passes its own spec's judge and the second
  kernel; at 5 degrees round, it fails it.
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_roles.spec_writer import read_answer
from forge_spec import number_words
from forge_spec.checks import check_draft
from v2_drafts import assumed, draft
from v2_occ import needs_occ

BRIEF = number_words("A plate with a block turned on it, a boss on the block, and a hole or a boss round its side.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _part(kind: str = "hole", angle: float = 0.0) -> dict[str, Any]:
    plate = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
    block = {"id": "blk", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(10),
             "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30.0, "deg")}}  # fmt: skip
    boss = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(20), "height": _a(15),
            "on": {"item": "blk", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
    sizes = {"depth": _a(5)} if kind == "hole" else {"height": _a(5)}
    side = {"id": "h", "kind": kind, "words": [0], "diameter": _a(4), **sizes, "on": {"item": "b", "face": "side"},
            "place": {"angle": _a(angle, "deg"), "z": MIDDLE}}  # fmt: skip
    found = draft("p", [plate, block, boss, side])
    found["schema_version"] = "1.16"
    return found


#: Where a copy at 0 degrees round the boss is: on its side, 10 mm out from its axis 30 degrees from x, halfway up it.
WHERE = (10.0 * math.cos(math.radians(30.0)), 10.0 * math.sin(math.radians(30.0)), 18.0 + 7.5)
FACING = (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), 0.0)


class Placed(unittest.TestCase):
    def test_from_its_turned_axes(self) -> None:
        from forge_checks.place import place
        from forge_spec.draft import read_draft
        from forge_spec.placement import solve

        for kind in ("hole", "boss"):
            with self.subTest(kind):
                d = _part(kind)
                report = check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                spec, _ = read_draft(copy.deepcopy(d))
                assert spec is not None
                (solved,) = solve(spec).instances["h"]
                (judged,) = place(spec).copies["h"]
                for found in (solved.origin, judged.point):
                    for got, want in zip(found, WHERE, strict=True):
                        self.assertAlmostEqual(got, want, places=9)
                for found in (solved.normal, judged.direction):
                    for got, want in zip(found, FACING, strict=True):
                        self.assertAlmostEqual(got, want, places=9)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def _confirmed(self, d: dict[str, Any]) -> Any:
        from forge_spec.lock import lock

        return lock(check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False), BRIEF, by="draft", strict=False)

    def test_each_passes_and_a_wrong_one_fails(self) -> None:
        from forge_checks.classes import Verdict
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for kind in ("hole", "boss"):
            with self.subTest(kind):
                confirmed = self._confirmed(_part(kind))
                planned = plan(confirmed)
                built, accounting, failed = judged_plan(confirmed.spec, planned)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))
                wrong = build_plan(plan(self._confirmed(_part(kind, 5.0))))
                assert wrong.result is not None
                self.assertIsNotNone(Judge.of(confirmed.spec).first_failure(ViewProxy(BrepView(wrong.result.shape)), 1))


if __name__ == "__main__":
    unittest.main()

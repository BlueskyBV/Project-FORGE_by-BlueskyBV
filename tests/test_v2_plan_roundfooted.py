"""V2: what goes on the round side of a boss standing round a rod's side (V2-stage4b-0c.md 3.5, revision 28, step 3;
place.md, "Round a side").

A rod 30 across and 60 long, a boss 12 across and 10 tall standing round its side at 0 or 30 degrees, halfway along
it: a hole 3 across into the boss's side, 90 or 45 degrees round it and 2 mm out from its middle, or 170 degrees
round and 3 mm in from it, or right through it. The boss's side from its point out is clear of the rod, where its
foot follows the curve below it, as its flat sides are a post's.

- **Placed:** the solver and the judge each put each copy where the other
  does (a boss's side round a side took nothing).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
"""

from __future__ import annotations

import copy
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

BRIEF = number_words("A rod with a boss round its side, a hole into the boss's side.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


ROD = {"id": "c", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}


def _boss(angle: float) -> dict[str, Any]:
    return {"id": "b", "kind": "boss", "words": [0], "diameter": _a(12), "height": _a(10), "on": {"item": "c", "face": "side"},
            "place": {"angle": _a(angle, "deg"), "z": MIDDLE}}  # fmt: skip


def _hole(angle: float, out: float, depth: dict[str, Any] | None = None) -> dict[str, Any]:
    # Along the boss's side, its axis as it stands at its frame axis (x, at 0 degrees round the rod).
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": depth or _a(4), "on": {"item": "b", "face": "side"},
            "place": {"angle": _a(angle, "deg"), "x": {"offset": _a(out)}}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(ROD), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


CASES: dict[str, dict[str, Any]] = {
    "a boss at 0, a hole into its side": _part(_boss(0), _hole(90, 2.0)),
    "a boss at 30, a hole into its side": _part(_boss(30), _hole(45, 2.0)),
    "so, low on its side": _part(_boss(30), _hole(170, -3.0)),
    "so, right through its side": _part(_boss(30), _hole(45, 2.0, {"through": True, "from": {"assumed": "through"}})),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, d in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_where_it_is(self) -> None:
        # At 0 degrees the boss stands along +x from the rod's side, 15 mm out: 2 mm past its side's middle, 90 degrees
        # round it, its mouth is 6 mm round its axis from it, up z.
        report = _report(CASES["a boss at 0, a hole into its side"])
        (hole,) = report.layout.instances["h"]
        for got, want in zip(hole.origin, (15.0 + 5.0 + 2.0, 0.0, 30.0 + 6.0), strict=True):
            self.assertAlmostEqual(got, want, places=9)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(_report(d), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, d in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(d)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        planned = plan(_confirmed(CASES["so, right through its side"]))
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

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
- **The generator draws it:** a hole into a boss's side standing round a
  rod's side at 0, 90 or 180 degrees, blind or right through, as its own
  shape, where the solver places it (revision 28, step 4's sixth part).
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


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})

        def boss(angle: float) -> Any:
            return Feature("i0", "boss", {"diameter": 12.0, "height": 10.0}, ("body", "side"), None, {}, None,
                           {"z": Position("offset", 4.0)}, angle)  # fmt: skip

        def hole(axis: str, angle: float, depth: float | None, at: float) -> Any:
            return Feature("i1", "hole", {"diameter": 3.0}, ("i0", "side"), depth, {}, None,
                           {axis: Position("offset", at)}, angle)  # fmt: skip

        return [(rod, boss(0.0), hole("x", 90.0, 3.0, 0.0)), (rod, boss(90.0), hole("y", 30.0, None, 1.0)),
                (rod, boss(180.0), hole("x", 200.0, 2.0, -1.0))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import _build, render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle):
                self.assertTrue(_build(plan[:2], True).rounds[("i0", 0, "side")].footed)
                solved_like_drawn(self, render(plan), plan[2])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

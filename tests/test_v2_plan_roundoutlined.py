"""V2: a hexagonal pocket, or one of its own outline, round a side (V2-stage4b-0c.md 3.5, revision 28, step 4;
pocket.md, "Round a side").

A shaft 20 across, or a tube 30 across with a 20 mm bore, 60 long, 10 mm up from the middle: a hexagonal pocket 6
across its flats, 3 deep at 30 degrees round (its two corners round the side); one 5 across right through the tube's
wall at 200; a D (a circle 5 across cut flat 2 from its centre), 3 deep at 90; an L 6 by 5, 4 deep at 45, and right
through the shaft at 0. Its outline lies on the plane touching the side along the line through its point, its first
axis round the side the way the side's frame's ``u`` goes there (the side's axis across its way out), its second along
the axis: an L, not the same turned over, is built so, as the oracle has it.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (each was UNABLE).
- **Built and judged:** each passes its own spec's judge, a hexagon's
  across its flats, its depth and its place along the axis checked; an
  outline's held by face accounting, as on a flat face; the second kernel
  agreeing; an L built turned half round fails it.
- **The generator draws it:** a hexagonal pocket, and an L, into a rod's
  side, blind or right through, as its own shape, where the solver places
  it.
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

BRIEF = number_words("A shaft or a tube with a hexagonal or an outlined pocket in its side.")
THROUGH = {"through": True, "from": {"assumed": "out"}}
D = {"start": [1.5, 2.0], "segments": [{"line_to": [-1.5, 2.0]}, {"arc_to": [1.5, 2.0], "centre": [0.0, 0.0]}]}
L = {"start": [0.0, 0.0], "segments": [{"line_to": [6.0, 0.0]}, {"line_to": [6.0, 2.0]}, {"line_to": [2.0, 2.0]},
                                       {"line_to": [2.0, 5.0]}, {"line_to": [0.0, 5.0]}, {"line_to": [0.0, 0.0]}]}  # fmt: skip


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _shaft(kind: str = "cylinder") -> dict[str, Any]:
    found = {"id": "shaft", "kind": kind, "words": [0], "length": _a(60)}
    if kind == "tube":
        found.update(outer_diameter=_a(30), inner_diameter=_a(20))
    else:
        found["diameter"] = _a(20)
    return found


def _pocket(depth: dict[str, Any], angle: float, *, flats: float | None = None,
            outline: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "key", "kind": "pocket", "words": [0], "on": {"item": "shaft", "face": "side"},
                             "depth": depth, "place": {"angle": _a(angle, "deg"), "z": {"offset": _a(10)}}}  # fmt: skip
    if flats is not None:
        found["shape"] = {"choose": "hexagon", "from": {"assumed": "so"}}
        found["across_flats"] = _a(flats)
    else:
        found["shape"] = {"choose": "profile", "from": {"assumed": "so"}}
        found["profile"] = {**(outline or D), "unit": "mm", "from": {"assumed": "as drawn"}}
    return found


#: Each part, and how deep its pocket goes from its point.
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "a hexagon, 3 deep at 30": ([_shaft(), _pocket(_a(3.0), 30.0, flats=6.0)], 3.0),
    "a hexagon through the tube's wall at 200": ([_shaft("tube"), _pocket(THROUGH, 200.0, flats=5.0)],
                                                 15.0 - (100.0 - 25.0 / 3.0) ** 0.5),
    "a D, 3 deep at 90": ([_shaft(), _pocket(_a(3.0), 90.0, outline=D)], 3.0),
    "an L, 4 deep at 45": ([_shaft(), _pocket(_a(4.0), 45.0, outline=L)], 4.0),
    "an L right through the shaft at 0": ([_shaft(), _pocket(THROUGH, 0.0, outline=L)], 20.0),
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                (span,) = [c.span for c in judged.copies["key"]]
                assert span is not None
                self.assertAlmostEqual(span[1], deep, places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_checks.compiler import compile_checks
        from forge_checks.oracle import oracle
        from forge_checks.place import place
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (items, _) in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                placed = place(confirmed.spec)
                suite = compile_checks(confirmed.spec, placed, oracle(confirmed.spec, placed))
                found = {c.id.split("/")[1] for c in suite.checks if c.id.startswith("key/")}
                self.assertLessEqual({"depth", *(("across_flats", "place.z") if "hexagon" in name else ())}, found)
                self.assertEqual([u.field for u in suite.unchecked if u.item == "key" and u.held_by is None], [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a hexagon, 3 deep at 30", "an L, 4 deep at 45"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_an_l_turned_half_round_fails(self) -> None:
        # Built with its outline's axes both reversed (the L turned half round about its point), the judge of the L
        # as drawn fails it.
        from unittest import mock

        import forge_plan.items.plan.slot as plan_slot
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        real = plan_slot.__dict__["_outline_along"]

        def turned(*args: Any) -> Any:
            *head, along_axis, mouth, far = args
            return real(*head, (-along_axis[0], -along_axis[1], -along_axis[2]), mouth, far)

        confirmed = _confirmed(CASES["an L, 4 deep at 45"][0])
        with mock.patch.object(plan_slot, "_outline_along", turned):
            built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
        self.assertIsNone(built.gap)
        self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        rod = Feature("body", "cylinder", {"diameter": 24.0, "length": 50.0})
        hexagon = Feature("i0", "pocket", {"across_flats": 5.0}, ("body", "side"), 3.0, {"shape": "hexagon"}, None,
                          {"z": Position("offset", 6.0)}, 40.0)  # fmt: skip
        el = Feature("i0", "pocket", {}, ("body", "side"), None, {"shape": "profile"}, None,
                     {"z": Position("offset", -5.0)}, 120.0, outline=("L", (("a", 6.0), ("b", 8.0), ("t", 2.0))))  # fmt: skip
        return [(rod, hexagon), (rod, el)]

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(shape=plan[1].choices["shape"]):
                solved_like_drawn(self, render(plan), plan[1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(shape=plan[1].choices["shape"]):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

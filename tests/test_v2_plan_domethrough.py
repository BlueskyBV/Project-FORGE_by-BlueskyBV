"""V2: a hole right through a dome (V2-stage4b-0c.md 3.5, revision 28, step 4; place.md, "On a ball's surface").

A dome 50 across, the first body: a hole 4 across right through it at its pole, or at latitude 50, 30 degrees round
it; a circle of three 3 across at latitude 60. Right through, a hole there goes along its axis, which runs through the
dome's centre on its flat face, until it is out of that face all across: ``R + r cot(latitude)`` in (25 at the pole).
Standing on a block 10 thick, it goes on through the block from the dome's centre, as a leaning cut right through it
is, until its whole circle is past the block's underside: ``R + (T + r cos(latitude)) / sin(latitude)`` (35 at the
pole). Right through a whole ball standing on something is still UNABLE (through the next face or through everything
is how).

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (each was UNABLE); coming out of the flat face, or the
  block's underside, under a boss standing there is asked about, beside it
  not; a whole ball standing on something said and refused.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short of through, it fails it.
- **The generator draws it:** right through a dome at its pole and at a
  latitude, and through one standing on a block, as its own shape, where
  the solver places it.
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

BRIEF = number_words("A dome with a hole right through it.")
THROUGH = {"through": True, "from": {"assumed": "through"}}
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip


def _hole(latitude: float, diameter: float = 4.0, angle: float = 30.0, count: int | None = None,
          depth: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(diameter), "depth": depth or THROUGH,
                             "on": {"item": "d", "face": "surface"},
                             "place": {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}}  # fmt: skip
    if count is not None:
        many = {"count": count, "from": {"assumed": "evenly"}}
        found["place"]["pattern"] = {"circle": {"count": many}}
        found["count"] = many
    return found


def _cot(degrees: float) -> float:
    return math.cos(math.radians(degrees)) / math.sin(math.radians(degrees))


BLOCK = {"id": "b", "kind": "block", "words": [0], "length": _a(80), "width": _a(80), "height": _a(10)}
STANDING = {**DOME, "on": {"item": "b", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}


def _on_block(latitude: float, r: float) -> float:
    """Right through the dome and the block 10 thick it stands on, ``r`` round, at ``latitude``."""
    s = math.sin(math.radians(latitude))
    return 25.0 + (10.0 + r * math.cos(math.radians(latitude))) / s


CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "at its pole": ([DOME, _hole(90.0)], 25.0),
    "at latitude 50": ([DOME, _hole(50.0)], 25.0 + 2.0 * _cot(50.0)),
    "three at latitude 60": ([DOME, _hole(60.0, 3.0, 0.0, 3)], 25.0 + 1.5 * _cot(60.0)),
    "standing on a block, at its pole": ([BLOCK, STANDING, _hole(90.0)], 35.0),
    "standing on a block, at latitude 50": ([BLOCK, STANDING, _hole(50.0)], _on_block(50.0, 2.0)),
    "standing on a block, three at latitude 60": ([BLOCK, STANDING, _hole(60.0, 3.0, 0.0, 3)], _on_block(60.0, 1.5)),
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
                assert report.spec is not None
                for copy_ in report.layout.instances["h"]:
                    assert copy_.depth is not None
                    self.assertAlmostEqual(copy_.depth, deep, places=9)
                judged = place(report.spec)
                for c in judged.copies["h"]:
                    assert c.span is not None
                    self.assertAlmostEqual(c.span[1], deep, places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_a_whole_ball_standing_on_something_waits(self) -> None:
        from forge_checks.place import PlaceError, place

        ball = {**STANDING, "portion": {"choose": "whole", "from": {"assumed": "so"}}, "diameter": _a(30)}
        report = _report([BLOCK, ball, _hole(50.0)])
        self.assertTrue(any(p.kind == "unable" and "a ball standing on nothing, only" in p.message
                            for p in report.problems), [p.message for p in report.problems])  # fmt: skip
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "a ball standing on nothing, only"):
            place(report.spec)

    def test_coming_out_under_what_stands_on_its_flat_face_is_asked(self) -> None:
        for off, asked in ((0.0, True), (20.0, False)):
            boss = {"id": "k", "kind": "boss", "words": [0], "diameter": _a(6), "height": _a(4),
                    "on": {"item": "d", "face": "-end"}, "place": {"x": {"offset": _a(off)}, "y": MIDDLE}}  # fmt: skip
            with self.subTest(off=off):
                said = [p.message for p in _report([DOME, boss, _hole(50.0)]).problems]
                self.assertEqual(any("comes out of its flat face under k copy 1" in m for m in said), asked, said)

    def test_coming_out_under_what_stands_on_the_blocks_underside_is_asked(self) -> None:
        # At latitude 50, 30 degrees round, its axis comes out of the block's underside 10 / tan 50 from under the
        # dome's centre, against its way round.
        out = 10.0 / math.tan(math.radians(50.0))
        for (x, y), asked in (((-out * math.cos(math.radians(30.0)), -out * math.sin(math.radians(30.0))), True),
                              ((20.0, 20.0), False)):  # fmt: skip
            boss = {"id": "k", "kind": "boss", "words": [0], "diameter": _a(6), "height": _a(4),
                    "on": {"item": "b", "face": "-z"}, "place": {"x": {"offset": _a(x)}, "y": {"offset": _a(y)}}}  # fmt: skip
            with self.subTest(x=x, y=y):
                said = [p.message for p in _report([BLOCK, STANDING, _hole(50.0), boss]).problems]
                self.assertEqual(any("and what it stands on, and comes out under k copy 1 on -z" in m for m in said),
                                 asked, said)  # fmt: skip


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (items, _) in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("at latitude 50", "standing on a block, at latitude 50"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_millimetre_short_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.hole as plan_hole
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        def short(item: Any, copy_: Any, layout: Any) -> float | None:  # built a millimetre short of through
            return None if copy_.depth is None else copy_.depth - 1.0

        for name in ("at its pole", "at latitude 50", "standing on a block, at latitude 50"):
            with self.subTest(name), mock.patch.object(plan_hole, "cut_depth", short):
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        block = Feature("body", "block", {"length": 80.0, "width": 80.0, "height": 10.0})
        standing = Feature("d", "sphere", {"diameter": 40.0}, ("body", "+z"), choices={"portion": "upper_half"})

        def hole(latitude: float, on: str = "body") -> Any:
            return Feature("i0", "hole", {"diameter": 4.0}, (on, "surface"), None, {}, None, {}, 30.0, None,
                           latitude=latitude)  # fmt: skip

        return [(dome, hole(90.0)), (dome, hole(50.0)), (block, standing, hole(90.0, "d")),
                (block, standing, hole(55.0, "d"))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(latitude=plan[-1].latitude, standing=len(plan)):
                solved_like_drawn(self, render(plan), plan[-1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(latitude=plan[-1].latitude, standing=len(plan)):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

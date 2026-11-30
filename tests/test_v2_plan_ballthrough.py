"""V2: a hole right through a whole ball standing on a face (V2-stage4b-0c.md 3.5, revision 28, step 4; place.md, "On
a ball's surface").

A ball 30 across standing on a block 80 square, 10 thick (its lower half out of the block's underside, sphere.md) or
25 thick (all in it): a hole 4 across right through it at its pole, or at latitude 60 or 40, 30 degrees round it; at
latitude 50 on the thicker block, and a circle of three 3 across at latitude 60. Right through, a hole there goes along
its axis, through the ball's centre on the face it stands on, then on through that face's material as a leaning cut
right through it is, until its whole circle is past it, ``(T + r cos(latitude)) / sin(latitude)`` on; the ball's lower
half is in that material, or out of its far side, its axis in it a radius on and every other line of it less: ``R +
max(R, (T + r cos(latitude)) / sin(latitude))``. On the thinner block, at its pole or latitude 60, it comes out of the
ball's lower half below the block (30 in); at 40, out of the block's underside, past the ball (32.94).

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE); coming out of the thicker block's
  underside under a boss standing there is asked about, beside it not.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short of through, it fails it.
- **The generator draws it:** right through a ball standing on a block
  (one thicker than its radius: it draws no other), at its pole and at
  latitudes, as its own shape, where the solver places it.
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

BRIEF = number_words("A ball standing on a block with a hole right through it.")
THROUGH = {"through": True, "from": {"assumed": "through"}}
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _block(height: float) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": [0], "length": _a(80), "width": _a(80), "height": _a(height)}


BALL = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(30),
        "portion": {"choose": "whole", "from": {"assumed": "so"}}, "on": {"item": "b", "face": "+z"},
        "place": {"x": MIDDLE, "y": MIDDLE}}  # fmt: skip


def _hole(latitude: float, diameter: float = 4.0, angle: float = 30.0, count: int | None = None) -> dict[str, Any]:
    found: dict[str, Any] = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(diameter), "depth": THROUGH,
                             "on": {"item": "d", "face": "surface"},
                             "place": {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}}  # fmt: skip
    if count is not None:
        many = {"count": count, "from": {"assumed": "evenly"}}
        found["place"]["pattern"] = {"circle": {"count": many}}
        found["count"] = many
    return found


def _through(thick: float, latitude: float, r: float) -> float:
    """Right through the ball 30 across and the block ``thick`` it stands on, ``r`` round, at ``latitude``."""
    on = (thick + r * math.cos(math.radians(latitude))) / math.sin(math.radians(latitude))
    return 15.0 + max(15.0, on)


CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "thinner, at its pole": ([_block(10), BALL, _hole(90.0)], 30.0),
    "thinner, at latitude 60": ([_block(10), BALL, _hole(60.0)], 30.0),
    "thicker, at latitude 50": ([_block(25), BALL, _hole(50.0)], _through(25.0, 50.0, 2.0)),
    "thicker, three at latitude 60": ([_block(25), BALL, _hole(60.0, 3.0, 0.0, 3)], _through(25.0, 60.0, 1.5)),
}
#: Out of the block's underside past the ball, where it meets it: placed, not built here.
AT_40 = ([_block(10), BALL, _hole(40.0)], _through(10.0, 40.0, 2.0))


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        self.assertAlmostEqual(AT_40[1], 15.0 + (10.0 + 2.0 * math.cos(math.radians(40.0))) / math.sin(math.radians(40.0)))
        self.assertAlmostEqual(_through(25.0, 90.0, 2.0), 40.0)
        for name, (items, deep) in {**CASES, "thinner, at latitude 40": AT_40}.items():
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

    def test_coming_out_under_what_stands_on_the_blocks_underside_is_asked(self) -> None:
        # At latitude 50, 30 degrees round, its axis comes out of the block's underside 25 / tan 50 from under the
        # ball's centre, against its way round.
        out = 25.0 / math.tan(math.radians(50.0))
        for (x, y), asked in (((-out * math.cos(math.radians(30.0)), -out * math.sin(math.radians(30.0))), True),
                              ((30.0, 30.0), False)):  # fmt: skip
            boss = {"id": "k", "kind": "boss", "words": [0], "diameter": _a(6), "height": _a(4),
                    "on": {"item": "b", "face": "-z"}, "place": {"x": {"offset": _a(x)}, "y": {"offset": _a(y)}}}  # fmt: skip
            with self.subTest(x=x, y=y):
                said = [p.message for p in _report([_block(25), BALL, _hole(50.0), boss]).problems]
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

        for name in ("thinner, at latitude 60", "thicker, at latitude 50"):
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

        for name in ("thinner, at its pole", "thinner, at latitude 60", "thicker, at latitude 50"):
            with self.subTest(name), mock.patch.object(plan_hole, "cut_depth", short):
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


def _plan(height: float, latitude: float) -> Any:
    from forge_eval.generator import Feature

    block = Feature("body", "block", {"length": 80.0, "width": 80.0, "height": height})
    ball = Feature("d", "sphere", {"diameter": 30.0}, ("body", "+z"), choices={"portion": "whole"})
    hole = Feature("i0", "hole", {"diameter": 4.0}, ("d", "surface"), None, {}, None, {}, 30.0, None, latitude=latitude)
    return (block, ball, hole)


class TheGeneratorDrawsIt(unittest.TestCase):
    PLANS = ((25.0, 90.0), (25.0, 50.0), (20.0, 35.0))

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for height, latitude in self.PLANS:
            with self.subTest(height=height, latitude=latitude):
                plan = _plan(height, latitude)
                solved_like_drawn(self, render(plan), plan[-1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for height, latitude in self.PLANS:
            with self.subTest(height=height, latitude=latitude):
                case = render(_plan(height, latitude))
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

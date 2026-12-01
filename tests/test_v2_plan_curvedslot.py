"""V2: a slot on a ball's or a dome's surface and on a cone's side (V2-stage4b-0c.md 3.5, revision 28, step 4's
twenty-seventh part; slot.md, "On a ball's surface", "On a cone's side").

A dome 50 across, a ball 40 across, the dome hollowed 3 thick, or a cone 50 across its base, 20 at its top and 40 long:
a slot 12 long and 5 wide, its ends round (its outline reaching ``rho = 6`` from its point) or square (``sqrt(6^2 +
2.5^2)``), at latitude 50, 30 degrees round, 3 deep, ``along`` the ball's pole's axis, z (its meridian), or x or y
(round its pole); on the cone halfway along it, along z (up its slope) or x (round it). Right through: out of the
dome's flat face, ``25 + 6 cot 50``; across the free ball, 40; into the hollow, ``25 - sqrt(22^2 - 6^2)``; out of the
cone, as the solver finds it.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as worked out by hand.
- **It runs where it says:** built, the part is air 5.4 along the way it
  runs from its point and 1.5 in, and material as far the other way, the
  ways worked out by hand (east and north at its point on the ball; round
  and up the slope on the cone).
- **Said:** no deeper than the ball falls away under its reach is asked
  about; ``u`` names a flat face's own axis, not a ball's.
- **Built and judged:** each passes its own spec's judge, its rim rounded
  too, the second kernel agreeing; a millimetre short, it fails it.
- **The generator draws it:** on a dome along its meridian or round it,
  square-ended, right through, into a hollowed dome's hollow; on a cone up
  its slope or round it, right through: as its own shape, where the solver
  places it.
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

BRIEF = number_words("A ball, a dome or a cone with a slot in it.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
BALL = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(40), "portion": {"choose": "whole", "from": {"assumed": "so"}}}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3), "open": {"faces": [], "from": {"assumed": "so"}}}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}


def _slot(depth: Any, along: str, ends: str = "round", latitude: float = 50.0, angle: float = 30.0,
          on: str = "surface") -> dict[str, Any]:  # fmt: skip
    place = ({"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")} if on == "surface"
             else {"angle": _a(angle, "deg"), "z": MIDDLE})  # fmt: skip
    return {"id": "p", "kind": "slot", "words": [0], "length": _a(12), "width": _a(5), "depth": depth,
            "along": {"choose": along, "from": {"assumed": "so"}}, "ends": {"choose": ends, "from": {"assumed": "so"}},
            "on": {"item": "d", "face": on}, "place": place}  # fmt: skip


COT50 = math.cos(math.radians(50.0)) / math.sin(math.radians(50.0))

#: Each part, and how deep its slot goes from its point (None: as the solver finds it, right through a cone).
CASES: dict[str, tuple[list[dict[str, Any]], float | None]] = {
    "along its meridian, 3 deep": ([DOME, _slot(_a(3), "z")], 3.0),
    "round its pole, 3 deep": ([DOME, _slot(_a(3), "x")], 3.0),
    "round its pole by y, square, 3 deep": ([DOME, _slot(_a(3), "y", "square")], 3.0),
    "right through the dome": ([DOME, _slot(THROUGH, "x")], 25.0 + 6.0 * COT50),
    "right through a free ball at -30": ([BALL, _slot(THROUGH, "z", latitude=-30.0, angle=200.0)], 40.0),
    "into a hollowed dome's hollow": ([DOME, SHELL, _slot(THROUGH, "z")], 25.0 - math.sqrt(22.0 * 22.0 - 36.0)),
    "up a cone's slope, 3 deep": ([CONE, _slot(_a(3), "z", on="side")], 3.0),
    "round a cone, 3 deep": ([CONE, _slot(_a(3), "x", angle=130.0, on="side")], 3.0),
    "right through a cone": ([CONE, _slot(THROUGH, "y", "square", angle=200.0, on="side")], None),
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
                for copy_, judged_copy in zip(report.layout.instances["p"], judged.copies["p"], strict=True):
                    assert judged_copy.span is not None
                    if deep is not None:
                        self.assertAlmostEqual(judged_copy.span[1], deep, places=9)
                    if copy_.depth is not None:
                        self.assertAlmostEqual(copy_.depth, judged_copy.span[1], places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_what_is_said(self) -> None:
        # Asked (resting on an assumed value, the writer's to choose: a fault); u isn't a ball's.
        for items, kinds, words in (
            ([DOME, _slot(_a(0.5), "z")], ("question", "fault"), "is no deeper than d's surface falls away"),
            ([DOME, _slot(_a(3), "u")], ("fault",), "u and v name a flat face's own axes"),
            ([CONE, _slot(_a(3), "v", on="side")], ("fault",), "u and v name a flat face's own axes"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


def _ways(name: str) -> tuple[list[float], list[float], list[float], list[float]]:
    """Its point, its way out, and the ways it runs and across it, by hand: on the dome at latitude 50, 30 degrees round
    (east and north there); on the cone halfway along it, its normal leaning towards the top by its half angle (round it
    and up its slope)."""
    c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    if "cone" not in name:
        c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
        out = [c50 * c30, c50 * s30, s50]
        east, north = [-s30, c30, 0.0], [-s50 * c30, -s50 * s30, c50]
        return [25.0 * x for x in out], out, *((north, east) if "meridian" in name else (east, north))
    c130, s130 = math.cos(math.radians(130.0)), math.sin(math.radians(130.0))
    radial = [c30, s30, 0.0] if "slope" in name else [c130, s130, 0.0]
    k = -15.0 / 40.0
    q = math.sqrt(1.0 + k * k)
    normal = [radial[0] / q, radial[1] / q, -k / q]
    up = [k * radial[0] / q, k * radial[1] / q, 1.0 / q]
    round_ = [-radial[1], radial[0], 0.0]
    point = [17.5 * radial[0], 17.5 * radial[1], 20.0]
    return point, normal, *((up, round_) if "slope" in name else (round_, up))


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

    def test_it_runs_where_it_says(self) -> None:
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        for name in ("along its meridian, 3 deep", "round its pole, 3 deep", "round its pole by y, square, 3 deep",
                     "up a cone's slope, 3 deep", "round a cone, 3 deep"):  # fmt: skip
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name][0])))
                assert made.result is not None
                view = ViewProxy(BrepView(made.result.shape))
                point, out, runs, across = _ways(name)
                probes = [[point[i] + 5.4 * way[i] - 1.5 * out[i] for i in range(3)] for way in (runs, across)]
                self.assertEqual(list(view.classify(np.array(probes))), [Side.OUT, Side.IN])

    def test_its_rim_rounded(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        edge = {"id": "e", "kind": "fillet", "words": [0], "radius": _a(0.5), "edges": {"of": "p", "which": "top"}}
        for name in ("along its meridian, 3 deep", "round a cone, 3 deep"):
            with self.subTest(name):
                confirmed = _confirmed([*CASES[name][0], edge])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("round its pole, 3 deep", "into a hollowed dome's hollow", "round a cone, 3 deep"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_millimetre_short_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan._tools as tools
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        real = tools._cut_depth

        def short(*args: Any) -> float:  # built a millimetre short
            return float(real(*args)) - 1.0

        for name in ("round its pole, 3 deep", "into a hollowed dome's hollow", "up a cone's slope, 3 deep"):
            with self.subTest(name), mock.patch.object(tools, "_cut_depth", short):
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        shell = Feature("i9", "shell", {"thickness": 3.0}, of="body", faces=())

        def slot(depth: float | None, along: str, ends: str = "round", on: str = "surface") -> Any:
            place, latitude = ({}, 50.0) if on == "surface" else ({"z": Position("offset", 2.0)}, None)
            return Feature("i0", "slot", {"length": 10.0, "width": 4.0}, ("body", on), depth,
                           {"along": along, "ends": ends}, None, place, 30.0, latitude=latitude)  # fmt: skip

        return [(dome, slot(3.0, "z")), (dome, slot(3.0, "x", "square")), (dome, slot(None, "y")),
                (dome, shell, slot(None, "z")), (cone, slot(3.0, "z", on="side")), (cone, slot(3.0, "x", on="side")),
                (cone, slot(None, "y", "square", on="side"))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                solved_like_drawn(self, render(plan), plan[-1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

"""V2: on a hollowed ball's or dome's surface (V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-second part;
place.md, "On a ball's surface"; shell.md).

A dome 50 across or a ball 40 across, hollowed 3 thick (the dome sealed, its floor 3 thick, or open underneath): its
wall is the material under what goes on its surface, which goes only where all of it is over the hollow. A hole 4
across right through at latitude 50 goes into the hollow all across, ``R - sqrt((R - t)^2 - r^2)``: on the dome, ``25
- sqrt(22^2 - 2^2)``; on the ball at -30, ``20 - sqrt(17^2 - 2^2)``; a circle of three 3 across at 60, ``25 - sqrt(22^2
- 1.5^2)``. A hole 2 deep at 70 stays in the wall. A boss 10 across and 5 tall at latitude 50, a hole 3 across right
through its far face, on its axis: ``5 + 25 - sqrt(22^2 - 1.5^2)``; on the ball at -20, ``5 + 20 - sqrt(17^2 -
1.5^2)``.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as worked out by hand.
- **Said:** near a sealed dome's rim, where it would meet the floor or the
  wall over it before the hollow, it waits; deeper than the wall, or than
  the boss and the wall, is asked about.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short of through, it fails it.
- **The generator draws it:** on a hollowed dome, sealed or open, a hole
  blind or right through, a boss and a hole into or right through its far
  face, as its own shape, where the solver places it.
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

BRIEF = number_words("A hollow ball or dome with holes and a boss on it.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
BALL = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(40), "portion": {"choose": "whole", "from": {"assumed": "so"}}}


def _shell(*opened: str) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3),
            "open": {"faces": list(opened), "from": {"assumed": "so"}}}  # fmt: skip


def _hole(latitude: float, depth: Any = THROUGH, diameter: float = 4.0, angle: float = 30.0,
          count: int | None = None) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(diameter), "depth": depth,
                             "on": {"item": "d", "face": "surface"},
                             "place": {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}}  # fmt: skip
    if count is not None:
        many = {"count": count, "from": {"assumed": "evenly"}}
        found["place"]["pattern"] = {"circle": {"count": many}}
        found["count"] = many
    return found


def _boss(latitude: float) -> dict[str, Any]:
    return {"id": "b", "kind": "boss", "words": [0], "diameter": _a(10), "height": _a(5),
            "on": {"item": "d", "face": "surface"}, "place": {"latitude": _a(latitude, "deg"), "angle": _a(30, "deg")}}  # fmt: skip


def _far(depth: Any = THROUGH) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": depth, "on": {"item": "b", "face": "+end"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _into(big: float, inner: float, r: float) -> float:
    """Right through a ball's wall ``big`` round its centre, its hollow ``inner``, into the hollow all across."""
    return big - math.sqrt(inner * inner - r * r)


#: Each part, and how deep its hole goes (from the surface, or from the boss's far face).
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "right through a sealed dome at 50": ([DOME, _shell(), _hole(50.0)], _into(25.0, 22.0, 2.0)),
    "right through an open dome at 50": ([DOME, _shell("-end"), _hole(50.0)], _into(25.0, 22.0, 2.0)),
    "2 deep into a sealed dome at 70": ([DOME, _shell(), _hole(70.0, _a(2))], 2.0),
    "right through a ball at -30": ([BALL, _shell(), _hole(-30.0)], _into(20.0, 17.0, 2.0)),
    "three right through a sealed dome at 60": ([DOME, _shell(), _hole(60.0, THROUGH, 3.0, 0.0, 3)],
                                                _into(25.0, 22.0, 1.5)),
    "right through a boss's far face on a sealed dome": ([DOME, _shell(), _boss(50.0), _far()], 5.0 + _into(25.0, 22.0, 1.5)),
    "right through a boss's far face on a ball": ([BALL, _shell(), _boss(-20.0), _far()], 5.0 + _into(20.0, 17.0, 1.5)),
    "7 deep into a boss's far face on an open dome": ([DOME, _shell("-end"), _boss(50.0), _far(_a(7))], 7.0),
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        self.assertAlmostEqual(_into(25.0, 22.0, 2.0), 3.0910976997933552)
        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                for copy_, judged_copy in zip(report.layout.instances["h"], judged.copies["h"], strict=True):
                    assert judged_copy.span is not None
                    self.assertAlmostEqual(judged_copy.span[1], deep, places=9)
                    if items[-1]["depth"] is THROUGH:
                        assert copy_.depth is not None
                        self.assertAlmostEqual(copy_.depth, deep, places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_near_a_sealed_domes_rim_it_waits(self) -> None:
        # At latitude 8, a hole 4 across meets the floor 3 over the flat face before the hollow; open, it doesn't.
        for opened, waits in (((), True), (("-end",), False)):
            with self.subTest(opened=opened):
                said = [(p.kind, p.message) for p in _report([DOME, _shell(*opened), _hole(8.0)]).problems]
                self.assertEqual(any(kind == "unable" and "would meet its floor, or the wall over it, before its hollow"
                                     in m for kind, m in said), waits, said)  # fmt: skip

    def test_deeper_than_the_wall_is_asked(self) -> None:
        for items, message in (([DOME, _shell(), _hole(60.0, _a(3.5))], "3.5 mm deep in 3 mm of material"),
                               ([DOME, _shell(), _boss(50.0), _far(_a(9))], "9 mm deep in 8 mm of material")):  # fmt: skip
            with self.subTest(message):
                said = [p.message for p in _report(items).problems]
                self.assertTrue(any(message in m for m in said), said)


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

        for name in ("right through a sealed dome at 50", "right through a boss's far face on a ball"):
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

        real = plan_hole._cut_depth

        def short(*args: Any) -> float:  # built a millimetre short of through: on the boss's far face
            return float(real(*args)) - 1.0

        def short_here(item: Any, copy_: Any, layout: Any) -> float | None:  # on the ball's surface
            return None if copy_.depth is None else copy_.depth - 1.0

        for name in ("right through a sealed dome at 50", "right through a ball at -30",
                     "right through a boss's far face on a sealed dome"):  # fmt: skip
            with self.subTest(name), mock.patch.object(plan_hole, "_cut_depth", short), \
                    mock.patch.object(plan_hole, "cut_depth", short_here):  # fmt: skip
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})

        def shell(*opened: str) -> Any:
            return Feature("i9", "shell", {"thickness": 3.0}, of="body", faces=opened)

        def hole(latitude: float, depth: float | None) -> Any:
            return Feature("i0", "hole", {"diameter": 4.0}, ("body", "surface"), depth, {}, None, {}, 30.0,
                           latitude=latitude)  # fmt: skip

        boss = Feature("i0", "boss", {"diameter": 8.0, "height": 4.0}, ("body", "surface"), None, {}, None, {}, 30.0,
                       latitude=50.0)  # fmt: skip

        def far(depth: float | None) -> Any:
            return Feature("i1", "hole", {"diameter": 3.0}, ("i0", "+end"), depth, {}, None,
                           {"x": Position("centred"), "y": Position("centred")}, own_axes=("x", "y"))  # fmt: skip

        return [(dome, shell(), hole(50.0, None)), (dome, shell("-end"), hole(60.0, 2.0)),
                (dome, shell(), hole(90.0, None)), (dome, shell(), boss), (dome, shell(), boss, far(None)),
                (dome, shell("-end"), boss, far(6.5))]  # fmt: skip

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

    def test_near_a_sealed_domes_rim_it_isnt_drawn(self) -> None:
        from forge_eval.generator import DoesNotFitError, Feature, render

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        shell = Feature("i9", "shell", {"thickness": 3.0}, of="body", faces=())
        hole = Feature("i0", "hole", {"diameter": 4.0}, ("body", "surface"), None, {}, None, {}, 30.0, latitude=10.0)
        with self.assertRaises(DoesNotFitError):
            render((dome, shell, hole))


if __name__ == "__main__":
    unittest.main()

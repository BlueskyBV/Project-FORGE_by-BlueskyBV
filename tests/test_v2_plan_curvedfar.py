"""V2: right through the far face of a boss or a post standing on a ball's surface or a cone's side, on through the
ball or the cone (V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-first part; place.md, "On a ball's surface").

A hole 3 across on the axis of the far face of a boss 10 across and 5 tall: on a dome 50 across at latitude 50
degrees, through its height and on out of the dome's flat face, ``5 + 25 + 1.5 cot 50``; at its pole, ``5 + 25``; on
a free ball 40 across, a post 10 by 6 and 5 tall at latitude -20, across the ball, ``5 + 40``; on a ball 40 across
standing on a block 30 thick at latitude 50, on through the block, ``5 + 20 + (30 + 1.5 cos 50) / sin 50``. On a cone
50 across its base, 20 at its top and 40 long, the boss halfway along it at 40 degrees round: out of the cone, 5 and as
deep as a hole there (``ConeFace.through``).

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as worked out by hand.
- **Said:** off its axis, or on what stands on it, still waits.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short, it fails it.
- **The generator draws it:** right through the far face of a boss on a
  dome, at a latitude and at its pole, on a ball standing on a block, and on
  a cone, as its own shape, where the solver places it.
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

BRIEF = number_words("A ball, a dome or a cone with a boss or a post on it, a hole right through its end.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
BALL = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(40), "portion": {"choose": "whole", "from": {"assumed": "so"}}}
BLOCK = {"id": "k", "kind": "block", "words": [0], "length": _a(80), "width": _a(80), "height": _a(30)}
SEATED = {**BALL, "on": {"item": "k", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}


def _standing(latitude: float | None, angle: float, kind: str = "boss", face: str = "surface") -> dict[str, Any]:
    sizes = {"diameter": _a(10), "height": _a(5)} if kind == "boss" else {"length": _a(10), "width": _a(6), "height": _a(5)}
    place: dict[str, Any] = {"angle": _a(angle, "deg")}
    if latitude is not None:
        place["latitude"] = _a(latitude, "deg")
    else:
        place["z"] = MIDDLE
    return {"id": "b", "kind": kind, "words": [0], **sizes, "on": {"item": "d", "face": face}, "place": place}


def _hole(face: str = "+end") -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": THROUGH, "on": {"item": "b", "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft(items[0]["id"], copy.deepcopy(list(items)))
    found["schema_version"] = "1.16"
    return found


def _cot(degrees: float) -> float:
    return math.cos(math.radians(degrees)) / math.sin(math.radians(degrees))


def _cone_hole() -> float:
    """A hole 3 across at the middle of the cone 50 / 20 / 40, as its own (``ConeFace.through``)."""
    from forge_spec.geometry import ConeFace

    face = ConeFace("side", "z", (0.0, 0.0, 0.0), 40.0, 25.0, 10.0)
    return face.through(0.0, 1.5)[0]


#: Each part, and how deep its hole goes from the far face (None: worked out below).
CASES: dict[str, tuple[dict[str, Any], float | None]] = {
    "a boss at latitude 50 on a dome": (_part(DOME, _standing(50, 30), _hole()), 5 + 25 + 1.5 * _cot(50)),
    "a boss at the dome's pole": (_part(DOME, _standing(90, 0), _hole()), 30.0),
    "a post at latitude -20 on a free ball": (_part(BALL, _standing(-20, 100, "post"), _hole("+z")), 45.0),
    "a boss at latitude 50 on a ball standing on a block": (
        _part(BLOCK, SEATED, _standing(50, 30), _hole()),
        5 + 20 + (30 + 1.5 * math.cos(math.radians(50))) / math.sin(math.radians(50))),
    "a boss at 40 on a cone": (_part(CONE, _standing(None, 40, face="side"), _hole()), None),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (d, deep) in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                (copy_,), (judged_copy,) = report.layout.instances["h"], judged.copies["h"]
                assert copy_.depth is not None and judged_copy.span is not None
                self.assertAlmostEqual(judged_copy.span[1], copy_.depth, places=9)
                self.assertAlmostEqual(copy_.depth, deep if deep is not None else 5.0 + _cone_hole(), places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    report = _report(d)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (d, _) in CASES.items():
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

        for name in ("a boss at latitude 50 on a dome", "a boss at 40 on a cone"):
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

        def short(*args: Any) -> float:  # built a millimetre short of through
            return float(real(*args)) - 1.0

        for name in ("a boss at latitude 50 on a dome", "a post at latitude -20 on a free ball", "a boss at 40 on a cone"):
            with self.subTest(name), mock.patch.object(plan_hole, "_cut_depth", short):
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        block = Feature("body", "block", {"length": 80.0, "width": 80.0, "height": 30.0})
        seated = Feature("s", "sphere", {"diameter": 40.0}, ("body", "+z"), choices={"portion": "whole"})

        def boss(on: tuple[str, str], latitude: float | None, angle: float, along: float | None = None) -> Any:
            place = {"z": Position("offset", along)} if along is not None else {}
            return Feature("b", "boss", {"diameter": 10.0, "height": 5.0}, on, None, {}, None, place, angle,
                           latitude=latitude)  # fmt: skip

        def hole(axes: tuple[str, str] = ("x", "y")) -> Any:
            return Feature("i0", "hole", {"diameter": 3.0}, ("b", "+end"), None, {}, None,
                           {axes[0]: Position("centred"), axes[1]: Position("centred")}, own_axes=axes)  # fmt: skip

        return [(dome, boss(("body", "surface"), 50.0, 30.0), hole()), (dome, boss(("body", "surface"), 90.0, 0.0), hole()),
                (block, seated, boss(("s", "surface"), 50.0, 30.0), hole()),
                (cone, boss(("body", "side"), None, 30.0, 2.0), hole(("y", "z")))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(host=plan[-2].on, latitude=plan[-2].latitude):
                solved_like_drawn(self, render(plan), plan[-1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(host=plan[-2].on, latitude=plan[-2].latitude):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

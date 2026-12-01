"""V2: a ball standing round a side, on a ball's or a dome's surface and on a cone's side, and a dome on a ball's
(V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-third part; sphere.md; place.md, "Round a side", "On a ball's
surface", "On a cone's side"); and the edges of what stands there.

A dome 50 across, a cone 50 across its base, 20 at its top and 40 long, a rod 30 across and 60 long, or a tube 30
across with a 16 mm bore: a ball 8 across (6 round the tube), or a dome 8 across; on the dome at latitude 50, 30
degrees round, on the cone and round the rod halfway along. A ball stands centred on its point, its lower half in what
it stands on; a dome as a boss there does, its flat face's disc carried into the ball and following its curve.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE); three balls round a cone, four round a rod (one at
  90 degrees, where the ball's own seam ran along its cut till it was
  made with its poles along its way out), a ball on a hollowed dome and a
  hollowed cone, its joint rounded, a dome's.
- **It stands where it says:** built, the part is material within the
  ball and air past it; on a hollowed dome, the dome's hollow is air where
  the ball's lower half would reach into it (it fills no hollow: what of it
  is outside what it stands on, as a boss's foot is).
- **Said:** a dome round a rod or on a cone, its flat face's rim touching
  them along their axis, waits; anything into a ball standing there, or
  the ball hollowed (its hollow below its foot's plane), waits; a ball as wide as the rod is a fault; the
  bottom edges of what stands there are asked about (its foot carried into
  it, it has no base: a cylinder's was a planner's error).
- **Edges with its base:** a cylinder's both ends, a block's every edge, a
  tube's bore's two rims, standing on a dome: its top ones are rounded, as
  standing wholly on a flat face (they were a planner's error, or a gap).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a dome whose rim runs on into its foot's side, tangent
  to it, read on its cap alone (``Ball.cap``: a fuzz's).
- **The generator draws it:** a ball on a dome (three of them), a dome on
  one, a ball on a cone, round a rod (four of them) and round a tube, as
  its own shape, where the solver places it (a ball on a cone the exact
  model left out: a fuzz's); a dome round a rod it doesn't draw. A boss
  drawn there is a ball now and then (``_as_ball``).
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

BRIEF = number_words("A dome, a cone, a rod or a tube with a ball on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _c(value: str) -> dict[str, Any]:
    return {"choose": value, "from": {"assumed": "so"}}


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50), "portion": _c("upper_half")}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
WIDE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(16), "length": _a(40)}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3), "open": {"faces": [], "from": {"assumed": "so"}}}


def _place(on: str, angle: float, count: int | None) -> dict[str, Any]:
    found: dict[str, Any] = ({"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface"
                             else {"angle": _a(angle, "deg"), "z": MIDDLE})  # fmt: skip
    if count is not None:
        found["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return found


def _ball(on: str = "surface", angle: float = 30.0, count: int | None = None, portion: str = "whole",
          across: float = 8.0) -> dict[str, Any]:  # fmt: skip
    return {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(across), "portion": _c(portion),
            "on": {"item": "d", "face": on}, "place": _place(on, angle, count)}  # fmt: skip


def _standing(kind: str, sizes: dict[str, Any]) -> dict[str, Any]:
    return {"id": "r", "kind": kind, "words": [0], **sizes, "on": {"item": "d", "face": "surface"},
            "place": _place("surface", 30.0, None)}  # fmt: skip


def _round(which: str, radius: float = 0.5, kind: str = "fillet") -> dict[str, Any]:
    edges: dict[str, Any] = {"of": "r", "which": which}
    if which == "joint":
        edges["where_meets"] = "d"
    return {"id": "f", "kind": kind, "words": [0], "radius" if kind == "fillet" else "size": _a(radius), "edges": edges}


CYLINDER = _standing("cylinder", {"diameter": _a(6), "length": _a(7)})
BLOCK = _standing("block", {"length": _a(8), "width": _a(5), "height": _a(6)})
TUBE = _standing("tube", {"outer_diameter": _a(8), "inner_diameter": _a(4), "length": _a(7)})

CASES: dict[str, list[dict[str, Any]]] = {
    "a ball on a dome": [DOME, _ball()],
    "a dome on a dome": [DOME, _ball(portion="upper_half")],
    "a ball on a cone": [CONE, _ball("side", 200.0)],
    "three balls round a cone": [CONE, _ball("side", 10.0, 3)],
    "a ball round a rod": [ROD, _ball("side")],
    "four balls round a rod": [ROD, _ball("side", 0.0, 4)],
    "a ball round a tube": [WIDE, _ball("side", 45.0, across=6.0)],
    "a ball on a hollowed dome": [DOME, _ball(), SHELL],
    "a ball on a hollowed cone": [CONE, _ball("side", 200.0), SHELL],
    "a ball's joint with a dome rounded": [DOME, _ball(), _round("joint", 1.0)],
    "a dome's joint with a dome rounded": [DOME, _ball(portion="upper_half"), _round("joint", 1.0)],
    "a ball's joint with a rod bevelled": [ROD, _ball("side"), _round("joint", 0.8, "chamfer")],
    "a cylinder's both ends rounded, on a dome": [DOME, CYLINDER, _round("both")],
    "a block's every edge rounded, on a dome": [DOME, BLOCK, _round("all")],
    "a tube's bore's rims rounded, on a dome": [DOME, TUBE, _round("bore")],
    # A fuzz's: its rim runs on into its foot's side, tangent to it, and the oracle's points on its ball just below the
    # rim were read as on the part's surface (within OFF), a hair past the judge's tolerance from the side built there.
    "a dome on a dome 75 across, at 71.5": [{**DOME, "diameter": _a(75)},
                                           {**_ball(portion="upper_half", across=8.8),
                                            "place": {"latitude": _a(71.5, "deg"), "angle": _a(118, "deg")}}],
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_what_is_said(self) -> None:
        hole = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(2),
                "on": {"item": "r", "face": "surface"}, "place": {"latitude": _a(60, "deg"), "angle": _a(0, "deg")}}  # fmt: skip
        for items, kinds, words in (
            ([ROD, _ball("side", portion="upper_half")], ("unable",),
             "r would stand round a side, along its axis, its foot's rim touching the side where its foot has no "
             "height: Forge stands it so on a ball, not there, for now"),
            ([CONE, _ball("side", portion="upper_half")], ("unable",),
             "r would stand on a cone's side, up its slope, its foot's rim touching the side"),
            ([DOME, _ball(), hole], ("unable",), "r stands on a ball's surface: its faces take nothing, for now"),
            ([ROD, _ball("side"), hole], ("unable",), "r stands round a side: only its far face and its flat sides"),
            ([DOME, _ball(), {**SHELL, "of": "r", "thickness": _a(1)}], ("unable",),
             "Forge hollows a ball or a dome standing on a flat face, for now"),
            ([ROD, _ball("side", across=40.0)], ("fault",), "is as wide as the round side it is on"),
            ([DOME, _ball(portion="upper_half"), _round("bottom")], ("question", "fault"),
             "r stands on d's surface, its foot carried into it, so its base has no edges"),
            ([DOME, CYLINDER, _round("bottom")], ("question", "fault"),
             "r stands on d's surface, its foot carried into it, so its base has no edges"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)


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

        for name, items in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_it_stands_where_it_says(self) -> None:
        # Its point on the dome at latitude 50, 30 degrees round, its way out, by hand. A ball 8 across centred there:
        # material 3.5 out and air 4.5 out; on the dome hollowed 3 thick, the hollow's air 3.5 in (the ball's lower
        # half reaches 4 in), the wall's material 1.5 in.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
        out = [c50 * c30, c50 * s30, s50]
        for name, inside, outside in (("a ball on a dome", (3.5, -3.5), (4.5,)),
                                      ("a ball on a hollowed dome", (3.5, -1.5), (4.5, -3.5))):  # fmt: skip
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name])))
                assert made.result is not None
                view = ViewProxy(BrepView(made.result.shape))
                probes = [[(25.0 + reach) * out[i] for i in range(3)] for reach in (*inside, *outside)]
                found = list(view.classify(np.array(probes)))
                self.assertEqual(found, [Side.IN] * len(inside) + [Side.OUT] * len(outside))

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a ball on a dome", "a dome on a dome", "four balls round a rod", "a ball on a cone"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 14.0, "length": 40.0})

        def on(face: str, angle: float, pattern: Any = None, portion: str = "whole", across: float = 6.0) -> Any:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", "sphere", {"diameter": across}, ("body", face), None, {"portion": portion}, None,
                           place, angle, pattern, latitude=latitude)  # fmt: skip

        three, four = Pattern("circle", {}, {"count": 3}), Pattern("circle", {}, {"count": 4})
        # A fuzz's: the exact model's ball, a revolution of two faces, fused with the cone it stands on, left the cone
        # as it was (tests/v2_truth_occ.py makes a whole ball OpenCascade's own now).
        wide = Feature("body", "cone", {"base_diameter": 69.0, "top_diameter": 59.0, "length": 54.0})
        low = Feature("i0", "sphere", {"diameter": 8.3}, ("body", "side"), None, {"portion": "whole"}, None,
                      {"z": Position("offset", -7.0)}, 62.5)  # fmt: skip
        return [(dome, on("surface", 30.0)), (dome, on("surface", 200.0, portion="upper_half")),
                (dome, on("surface", 10.0, three)), (cone, on("side", 30.0)), (rod, on("side", 30.0)),
                (rod, on("side", 0.0, four)), (tube, on("side", 45.0, across=5.0)), (wide, low)]  # fmt: skip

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

    def test_what_it_doesnt_draw(self) -> None:
        from forge_eval.generator import (
            DoesNotFitError,
            Feature,
            Position,
            _as_ball,
            render,
        )

        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})
        dome = Feature("i0", "sphere", {"diameter": 6.0}, ("body", "side"), None, {"portion": "upper_half"}, None,
                       {"z": Position("centred")}, 30.0)  # fmt: skip
        with self.assertRaises(DoesNotFitError):
            render((rod, dome))
        boss = Feature("i0", "boss", {"diameter": 6.0, "height": 4.0}, ("body", "side"))
        post = Feature("i0", "post", {"length": 6.0, "width": 4.0, "height": 4.0}, ("body", "side"))
        self.assertEqual([(b.kind, b.sizes, b.choices) for b in (_as_ball(boss, 0.2, True), _as_ball(boss, 0.2, False))],
                         [("sphere", {"diameter": 6.0}, {"portion": "upper_half"}),
                          ("sphere", {"diameter": 6.0}, {"portion": "whole"})])  # fmt: skip
        self.assertIsNone(_as_ball(post, 0.2, True))


if __name__ == "__main__":
    unittest.main()

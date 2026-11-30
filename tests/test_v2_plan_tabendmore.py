"""V2: a hole into a round-ended tab's end through everything, up to a face or right through, a keyway or a pocket into
it, and what goes on a turned tab's round end (V2-stage4b-0c.md 3.5, revision 28, step 4; place.md, "On a round-ended
tab's end").

A tab 14 long, 12 wide and 8 thick standing on a plate, its end round: a hole 2 across into its round end, 30 degrees
round it or at its tip, through everything, or from its tip down to the plate's top less 2 (12 mm); right through at 60
degrees round it, or at -70, past the end's axis and out of the tab's far flat side all across (``R + R / sin + r
cot``); a keyway 3 wide and 6 long across its thickness at its tip, 2 deep, or 2 wide right through at 60; a pocket 4
by 4, 1.5 deep at 30; a slot running round it at its tip. The tab turned 30 degrees in the plate's top: a hole 10
degrees round its end, a boss at its tip, a hole through everything there, one right through at 60, a keyway at 20.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (through everything, up to a face and right through from a
  tab's round end were UNABLE; a turned tab's end took nothing); right
  through nearer its tip, down the tab and through its foot, said and
  refused.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; turned a degree more, it fails it.
- **The generator draws it:** right through a tab's round end, a keyway or
  a pocket into it, as its own shape, where the solver places it.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_faceaxes import _judged, _planned
from test_v2_plan_tabend import _on, _tab
from v2_drafts import assumed, cite
from v2_occ import needs_occ

EVERYTHING = {"through_all": True, "from": {"assumed": "through"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}
UP_TO = {"up_to": {"item": "plate", "face": "+z"}, "offset": assumed("short", 2.0), "from": {"assumed": "to it"}}


def _hole(b: Any, angle: float | None, depth: dict[str, Any] | None = None) -> dict[str, Any]:
    found = _on(b, "hole", angle)
    if depth is not None:
        found["depth"] = depth
    return found


CASES: dict[str, Any] = {
    "through everything, 30 degrees round": lambda b: [_tab(b), _hole(b, 30.0, EVERYTHING)],
    "through everything, at its tip": lambda b: [_tab(b), _hole(b, None, EVERYTHING)],
    "up to the plate's top less 2": lambda b: [_tab(b), _hole(b, None, UP_TO)],
    "turned 30 degrees, a hole 10 degrees round": lambda b: [_tab(b, turn=30.0), _hole(b, 10.0)],
    "so, a boss at its tip": lambda b: [_tab(b, turn=30.0), _on(b, "boss")],
    "so, through everything": lambda b: [_tab(b, turn=30.0), _hole(b, 10.0, EVERYTHING)],
    "right through at 60": lambda b: [_tab(b), _hole(b, 60.0, THROUGH)],
    "right through at -70": lambda b: [_tab(b), _hole(b, -70.0, THROUGH)],
    "so, right through at 60": lambda b: [_tab(b, turn=30.0), _hole(b, 60.0, THROUGH)],
    "a keyway across it at its tip": lambda b: [_tab(b), _flat(b, "slot", depth=2.0)],
    "a keyway right through at 60": lambda b: [_tab(b), _flat(b, "slot", 60.0, width=2.0)],
    "a pocket at 30": lambda b: [_tab(b), _flat(b, "pocket", 30.0, depth=1.5, width=4.0, length=4.0)],
    "a slot running round it at its tip": lambda b: [_tab(b), _flat(b, "slot", depth=2.0, along="x", ends="round")],
    "so, a keyway at 20": lambda b: [_tab(b, turn=30.0), _flat(b, "slot", 20.0, depth=2.0)],
}


def _flat(b: Any, kind: str, angle: float | None = None, *, depth: float | None = None, width: float = 3.0,
          length: float = 6.0, along: str = "y", ends: str = "square") -> dict[str, Any]:  # fmt: skip
    """A keyway (along the end's axis, across the tab's thickness, or running round it) or a pocket on the tab's
    round end."""
    found: dict[str, Any] = {"id": "key", "kind": kind, "words": cite(b, "post"), "on": {"item": "tab", "face": "+z"},
                             "width": assumed("wide", width), "length": assumed("long", length),
                             "depth": THROUGH if depth is None else assumed("deep", depth)}  # fmt: skip
    if kind == "slot":
        found["along"] = {"choose": along, "from": {"assumed": "across"}}
        found["ends"] = {"choose": ends, "from": {"assumed": "milled"}}
    else:
        found["shape"] = {"choose": "rectangle", "from": {"assumed": "so"}}
    if angle is not None:
        found["place"] = {"angle": assumed("round", angle, "deg")}
    return found


def _out_of_its_side(angle: float, r: float = 1.0, radius: float = 6.0) -> float:
    """Right through a tab's end ``radius`` round, ``r`` round, at ``angle`` from its tip: to its axis, then out of
    its far flat side, along its farther edge."""
    s, c = abs(math.sin(math.radians(angle))), math.cos(math.radians(angle))
    return radius + radius / s + r * c / s


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, make in CASES.items():
            with self.subTest(name):
                spec, _ = _planned(make)
                self.assertEqual(compare_layouts(place(spec.spec), solve(spec.spec)), ())

    def test_right_through_out_of_its_side(self) -> None:
        from forge_checks.place import place
        from forge_spec.placement import solve

        for name, angle in (("right through at 60", 60.0), ("right through at -70", -70.0),
                            ("so, right through at 60", 60.0), ("a keyway right through at 60", 60.0)):  # fmt: skip
            with self.subTest(name):
                spec, _ = _planned(CASES[name])
                cut = "key" if "keyway" in name else "hole"
                (hole,) = solve(spec.spec).instances[cut]
                (judged,) = place(spec.spec).copies[cut]
                assert hole.depth is not None and judged.span is not None
                self.assertAlmostEqual(hole.depth, _out_of_its_side(angle), places=9)
                self.assertAlmostEqual(judged.span[1], hole.depth, places=9)

    def test_right_through_down_the_tab_waits(self) -> None:
        from forge_checks.place import PlaceError, place
        from test_v2_plan_tabend import _report

        b_report = _report(lambda b: [_tab(b), _hole(b, 30.0, THROUGH)])
        self.assertTrue(any(p.kind == "unable" and "through its foot" in p.message for p in b_report.problems),
                        [p.message for p in b_report.problems])  # fmt: skip
        assert b_report.spec is not None
        with self.assertRaisesRegex(PlaceError, "through the tab's foot"):
            place(b_report.spec)

    def test_up_to_the_plate(self) -> None:
        # From its tip, 14 mm out of the plate's top, down to 2 mm short of it.
        from forge_spec.placement import solve

        spec, _ = _planned(CASES["up to the plate's top less 2"])
        (hole,) = solve(spec.spec).instances["hole"]
        assert hole.depth is not None
        self.assertAlmostEqual(hole.depth, 12.0, places=9)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict

        for name, make in CASES.items():
            with self.subTest(name):
                built, accounting, failed = _judged(make)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan

        _, planned = _planned(CASES["so, through everything"])
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_turned_a_degree_more_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView

        spec, _ = _planned(CASES["turned 30 degrees, a hole 10 degrees round"])
        _, more = _planned(lambda b: [_tab(b, turn=31.0), _hole(b, 10.0)])
        built = build_plan(more)
        assert built.result is not None
        self.assertIsNotNone(Judge.of(spec.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature

        plate = Feature("body", "block", {"length": 80.0, "width": 60.0, "height": 8.0})
        tab = Feature("t", "tab", {"length": 16.0, "width": 12.0, "thickness": 8.0}, ("body", "+z"),
                      choices={"thickness_along": "y", "end": "round"})  # fmt: skip

        def hole(angle: float) -> Any:
            return Feature("i0", "hole", {"diameter": 2.0}, ("t", "+z"), None, {}, None, {}, angle)

        def key(angle: float, depth: float | None, along: str = "y") -> Any:
            return Feature("i0", "slot", {"length": 5.0, "width": 2.0}, ("t", "+z"), depth,
                           {"along": along, "ends": "round"}, None, {}, angle)  # fmt: skip

        pocket = Feature("i0", "pocket", {"length": 3.0, "width": 4.0}, ("t", "+z"), 1.5, {"shape": "rectangle"}, None,
                         {}, 20.0)  # fmt: skip
        return [(plate, tab, hole(60.0)), (plate, tab, hole(-55.0)), (plate, tab, key(10.0, 2.0)),
                (plate, tab, key(60.0, None)), (plate, tab, key(0.0, 2.5, "x")), (plate, tab, pocket)]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[-1].angle):
                solved_like_drawn(self, render(plan), plan[-1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[-1].angle):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()


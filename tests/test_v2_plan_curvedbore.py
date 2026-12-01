"""V2: a ball's or a dome's surface, or a cone's side, standing in a tube's bore takes things, and what stands on a body
in a tube's bore keeps within it (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-seventh part; sphere.md; cone.md;
place.md, "Round a side").

A tube 30 across with a 16 mm bore and 40 long (test_v2_plan_curvedcone.py's), or one 12 across with an 8 mm bore and
10 long standing round a rod 30 across at 30 degrees: in its bore at 180 degrees, halfway along, a ball or a dome 4
across, or a cone 4 across its base, 2 at its top and 4 long, a cylinder 4 across and 2 long (in the small tube, a ball
2 across at 200 degrees, 1 along). On the ball's surface a hole 1 across and 2 deep at latitude 60, 45 degrees round, or
a boss 1 across and 1.5 high at latitude 45, 100 degrees round; on the cone's side, halfway along it, a hole 0.8 across
and 0.5 deep 45 degrees round, or a boss 0.8 across and 1 high at 100 degrees: placed as on a ball or a cone standing on
a face, as with it standing upright, then moved with it, as from outside a round side.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE): those, a hole into the dome, one 3 deep past the
  ball's centre, one through everything, on through the tube; a boss 3
  high at latitude 16, 90 degrees round (along the bore's axis, clear of
  its wall); a boss 1 across and 13 high on the cylinder's far face, past
  the bore's axis, 1 short of its far wall; a boss on the ball in the
  small tube round the rod.
- **Where:** the boss 3 high at latitude 16, 0 degrees round, worked out by
  hand: its top's centre alone is 8.18 off the bore's axis, in its wall.
- **Said, in both programs:** that boss, and a hole there (its mouth's
  rim in the wall: the wall rises round the ball from where it stands,
  where a rod's side falls away); a boss 5.5 high on the cone's side; a
  boss 14.5 high from the ball's pole, across the bore into its far wall;
  one 14.5 high on the cylinder's far face so.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.

The generator stands nothing in a tube's bore, so draws none of it.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_curvedcone import MIDDLE, TUBE, _a, _cone, _confirmed, _report
from test_v2_plan_curveddome import _dome
from v2_occ import needs_occ

SO = {"from": {"assumed": "so"}}
BALL = {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(4), "portion": {"choose": "whole", **SO},
        "on": {"item": "d", "face": "bore"}, "place": {"angle": _a(180, "deg"), "z": MIDDLE}}  # fmt: skip
DOME = _dome("bore", 180.0, 4.0)
CONE = _cone("bore", 180.0, 4.0, 2.0, 4.0)
DRUM = {"id": "r", "kind": "cylinder", "words": [0], "diameter": _a(4), "length": _a(2),
        "on": {"item": "d", "face": "bore"}, "place": {"angle": _a(180, "deg"), "z": MIDDLE}}  # fmt: skip
ROD = {"id": "q", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
SMALL = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(12), "inner_diameter": _a(8), "length": _a(10),
         "on": {"item": "q", "face": "side"}, "place": {"angle": _a(30, "deg"), "z": MIDDLE}}  # fmt: skip
LITTLE = {**BALL, "diameter": _a(2), "place": {"angle": _a(200, "deg"), "x": {"offset": _a(1)}}}


def _hole(face: str, place: dict[str, Any], across: float = 1.0, depth: float | str = 2.0) -> dict[str, Any]:
    deep = {"through_all": True, **SO} if depth == "all" else _a(float(depth))
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(across), "depth": deep,
            "on": {"item": "r", "face": face}, "place": place}  # fmt: skip


def _boss(face: str, place: dict[str, Any] | None, across: float = 1.0, high: float = 1.5) -> dict[str, Any]:
    boss = {"id": "h", "kind": "boss", "words": [0], "diameter": _a(across), "height": _a(high),
            "on": {"item": "r", "face": face}}  # fmt: skip
    return boss if place is None else {**boss, "place": place}


def _at(latitude: float, angle: float) -> dict[str, Any]:
    return {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}


def _round(angle: float) -> dict[str, Any]:
    return {"angle": _a(angle, "deg"), "x": MIDDLE}


CASES: dict[str, list[dict[str, Any]]] = {
    "a hole into a ball": [TUBE, BALL, _hole("surface", _at(60, 45))],
    "a boss on a ball": [TUBE, BALL, _boss("surface", _at(45, 100))],
    "a hole into a dome": [TUBE, DOME, _hole("surface", _at(60, 45), depth=1.0)],
    "a hole into a cone's side": [TUBE, CONE, _hole("side", _round(45), 0.8, 0.5)],
    "a boss on a cone's side": [TUBE, CONE, _boss("side", _round(100), 0.8, 1.0)],
    "a hole 3 deep past the ball's centre": [TUBE, BALL, _hole("surface", _at(60, 45), depth=3.0)],
    "a hole through everything from a ball": [TUBE, BALL, _hole("surface", _at(60, 45), depth="all")],
    "a boss 3 high along the bore's axis": [TUBE, BALL, _boss("surface", _at(16, 90), high=3.0)],
    "a boss 13 high on a cylinder's far face": [TUBE, DRUM, _boss("+end", None, high=13.0)],
    "a boss on a ball in a tube round a rod": [ROD, SMALL, LITTLE, _boss("surface", _at(50, 100), 0.6, 1.0)],
}

#: Each runs into the bore's wall.
SAID: dict[str, list[dict[str, Any]]] = {
    "a boss 3 high round the bore": [TUBE, BALL, _boss("surface", _at(16, 0), high=3.0)],
    "a hole there": [TUBE, BALL, _hole("surface", _at(16, 0), depth=1.0)],
    "a boss 5.5 high on a cone's side": [TUBE, CONE, _boss("side", _round(0), 0.8, 5.5)],
    "a boss 14.5 high from the ball's pole": [TUBE, BALL, _boss("surface", _at(90, 0), high=14.5)],
    "a boss 14.5 high on a cylinder's far face": [TUBE, DRUM, _boss("+end", None, high=14.5)],
    "a boss on a ball in a tube round a rod": [ROD, SMALL, LITTLE, _boss("surface", _at(30, 180), 0.6, 2.5)],
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_where_it_goes(self) -> None:
        # The ball 4 across centred on the bore's side at 180 degrees, halfway along: (-8, 0, 20), its pole +x (towards
        # the bore's axis), 0 degrees round it +y. At latitude 16 the boss stands from 2 (sin 16, cos 16, 0) off its
        # centre; its top's centre 3 further, 5 (sin 16, cos 16, 0) off, (-6.622, 4.806, 20): 8.18 off the bore's axis,
        # in its 8 mm radius's wall even at its own axis.
        from forge_spec.placement import solve

        report = _report(SAID["a boss 3 high round the bore"])
        assert report.spec is not None
        s16, c16 = math.sin(math.radians(16.0)), math.cos(math.radians(16.0))
        found = solve(report.spec)
        self.assertEqual(found.instances.get("h", []), [])
        moved = solve(_report(CASES["a boss 3 high along the bore's axis"]).spec).instances["h"][0]
        # 90 degrees round, along the bore's axis: 2 (sin 16, 0, cos 16) off its centre.
        for got, want in zip(moved.origin, (-8.0 + 2 * s16, 0.0, 20.0 + 2 * c16), strict=True):
            self.assertAlmostEqual(got, want, places=9)
        top = (-8.0 + 5 * s16, 5 * c16)
        self.assertAlmostEqual(math.hypot(*top), 8.18, places=2)

    def test_what_is_said(self) -> None:
        from forge_checks.place import PlaceError, place

        for name, items in SAID.items():
            with self.subTest(name):
                report = _report(items)
                said = [(p.kind, p.message) for p in report.problems]
                self.assertTrue(any(k in ("question", "fault") and "runs into its wall" in m for k, m in said), said)
                assert report.spec is not None
                with self.assertRaisesRegex(PlaceError, "it runs into the wall of d's bore, which r stands in"):
                    place(report.spec)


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

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a boss on a ball", "a hole into a cone's side"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

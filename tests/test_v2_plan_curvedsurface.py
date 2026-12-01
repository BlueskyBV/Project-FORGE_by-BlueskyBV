"""V2: a ball's or a dome's surface, standing round a side, on a ball's or a dome's surface and on a cone's side,
takes things (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-fourth part; sphere.md; place.md, "Round a side",
"On a ball's surface", "On a cone's side").

The parts of test_v2_plan_curvedball.py: a ball 8 across, or a dome, on a dome 50 across at latitude 50, 30 degrees
round, on a cone at 200 degrees, round a rod 30 across at 30 degrees halfway along. On its surface a hole 1 across and
2 deep at latitude 60, 45 degrees round its pole, or a boss 1.5 across and 1.5 high at latitude 45, 100 degrees round:
placed as on a ball standing on a face (above its equator, its lower half in what it stands on), as with it standing
upright, then moved with it, as what is on a turned item's ball is.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE): a hole and a boss on a ball round a rod, on a dome
  and on a cone; a hole into a dome on a dome, into each of four balls
  round a rod, one 5 deep past the ball's centre, one through everything,
  on through the rod; a round pocket on each of four balls round a tube (a
  fuzz's: OpenCascade held it loosely, its seam where it puts it; turned an
  eighth, it holds), a post on a dome on a ball seated on a block (a
  fuzz's: its foot was cut by the dome as it stood upright, not moved).
- **Where:** the hole's point on the ball round the rod, worked out by
  hand.
- **Said:** one reaching below its equator (into what it stands on), and
  one right through it (it stands on no flat face: not yet).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a hole and a boss on each of
  test_v2_plan_curvedball.py's generated balls and domes (three on a dome,
  four round a rod), where the solver places them and as their own shape.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_curvedball import CASES as STANDING
from test_v2_plan_curvedball import _a, _confirmed, _report
from v2_occ import needs_occ

HOLE = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(2), "on": {"item": "r", "face": "surface"},
        "place": {"latitude": _a(60, "deg"), "angle": _a(45, "deg")}}  # fmt: skip
BOSS = {"id": "h", "kind": "boss", "words": [0], "diameter": _a(1.5), "height": _a(1.5),
        "on": {"item": "r", "face": "surface"}, "place": {"latitude": _a(45, "deg"), "angle": _a(100, "deg")}}  # fmt: skip


def _on(name: str, what: dict[str, Any]) -> list[dict[str, Any]]:
    return [*STANDING[name], what]


#: A fuzz's: four balls 9.3 across round a tube 37 across (its bore 17) from 300 degrees, 2.5 below its middle, a round
#: pocket 2.3 across and 1.1 deep on each at latitude 75, 256 degrees round. Made upright and moved, with its seam
#: where OpenCascade puts it, the one at 120 degrees was held 1.05e-4 mm loosely, and turned a quarter, those at 30 and
#: 210: its last construction turns it an eighth, as a hole round a side is (5.7).
FOUR = [{"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(37), "inner_diameter": _a(17), "length": _a(70)},
        {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(9.3), "portion": {"choose": "whole", "from": {"assumed": "so"}},
         "on": {"item": "d", "face": "side"},
         "place": {"angle": _a(300, "deg"), "z": {"offset": _a(-2.5)},
                   "pattern": {"circle": {"count": {"count": 4, "from": {"assumed": "evenly"}}}}}},
        {"id": "h", "kind": "pocket", "words": [0], "shape": {"choose": "circle", "from": {"assumed": "so"}},
         "diameter": _a(2.3), "depth": _a(1.1), "on": {"item": "r", "face": "surface"},
         "place": {"latitude": _a(75, "deg"), "angle": _a(256, "deg")}}]  # fmt: skip


#: A fuzz's: a ball 47 across seated on a block off its middle, a dome 6.6 across on it at latitude 80, 165 degrees
#: round, and a post 1.7 by 1.6 and 2.9 high on the dome at latitude 61, 203.5 degrees round. The planner cut the
#: post's foot by the dome as it stood upright, not as the part has it, moved, 3.3 mm off: a sliver of its foot was
#: left out (the judge's face accounting, and the generator's own shape, saw it).
POSTED = [{"id": "k", "kind": "block", "words": [0], "length": _a(87), "width": _a(87), "height": _a(39)},
          {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(47), "portion": {"choose": "whole", "from": {"assumed": "so"}},
           "on": {"item": "k", "face": "+z"}, "place": {"x": {"offset": _a(4)}, "y": {"offset": _a(5.5)}}},
          {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(6.6),
           "portion": {"choose": "upper_half", "from": {"assumed": "so"}}, "on": {"item": "d", "face": "surface"},
           "place": {"latitude": _a(80, "deg"), "angle": _a(165, "deg")}},
          {"id": "h", "kind": "post", "words": [0], "length": _a(1.7), "width": _a(1.6), "height": _a(2.9),
           "on": {"item": "r", "face": "surface"}, "place": {"latitude": _a(61, "deg"), "angle": _a(203.5, "deg")}}]  # fmt: skip

CASES: dict[str, list[dict[str, Any]]] = {
    "a hole into a ball round a rod": _on("a ball round a rod", HOLE),
    "a boss on a ball round a rod": _on("a ball round a rod", BOSS),
    "a hole into a ball on a dome": _on("a ball on a dome", HOLE),
    "a boss on a ball on a dome": _on("a ball on a dome", BOSS),
    "a hole into a ball on a cone": _on("a ball on a cone", HOLE),
    "a boss on a ball on a cone": _on("a ball on a cone", BOSS),
    "a hole into a dome on a dome": _on("a dome on a dome", HOLE),
    "a hole into each of four balls round a rod": _on("four balls round a rod", HOLE),
    "a hole 5 deep into a ball round a rod, past its centre": _on("a ball round a rod", {**HOLE, "depth": _a(5)}),
    "a hole through everything from a ball round a rod": _on(
        "a ball round a rod", {**HOLE, "depth": {"through_all": True, "from": {"assumed": "so"}}}),
    "a round pocket on each of four balls round a tube": FOUR,
    "a post on a dome on a ball seated on a block": POSTED,
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())
                self.assertEqual(len(solve(report.spec).instances["h"]), 4 if "four" in name else 1)  # one on each

    def test_where_it_goes(self) -> None:
        # The ball 8 across round the rod at 30 degrees, halfway along: its centre on the rod's side, (15 cos 30,
        # 15 sin 30, 30); upright it stands along +x (the frame axis at or below 30 degrees), its zero meridian +y, a
        # quarter round its pole +z; turned with the side by 30 degrees, its pole (cos 30, sin 30, 0) and its zero
        # meridian (-sin 30, cos 30, 0). The hole at latitude 60, 45 degrees round: 4 (cos 60 (cos 45 u + sin 45 v) +
        # sin 60 n) from the centre.
        from forge_spec.placement import solve

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        c45, s45 = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
        c60, s60 = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
        centre, n, u, v = (15.0 * c30, 15.0 * s30, 30.0), (c30, s30, 0.0), (-s30, c30, 0.0), (0.0, 0.0, 1.0)
        want = [centre[i] + 4.0 * (c60 * (c45 * u[i] + s45 * v[i]) + s60 * n[i]) for i in range(3)]
        found = solve(_report(CASES["a hole into a ball round a rod"]).spec).instances["h"][0]
        for got, expected in zip(found.origin, want, strict=True):
            self.assertAlmostEqual(got, expected, places=9)
        for k, got in enumerate(found.normal):  # its way out there, along the ball's radius
            self.assertAlmostEqual(got, (want[k] - centre[k]) / 4.0, places=9)

    def test_what_is_said(self) -> None:
        low = {**HOLE, "place": {"latitude": _a(3, "deg"), "angle": _a(45, "deg")}}
        through = {**HOLE, "depth": {"through": True, "from": {"assumed": "so"}}}
        for items, kinds, words in (
            (_on("a ball round a rod", low), ("fault",), "runs into what the ball stands on"),
            (_on("a ball on a cone", low), ("fault",), "runs into what the ball stands on"),
            (_on("a ball round a rod", through), ("unable",), "goes right through r, which stands on a face that isn't flat"),
            (_on("a ball on a dome", through), ("unable",), "goes right through r, which stands on a face that isn't flat"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)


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

        for name in ("a hole into a ball round a rod", "a boss on a ball on a cone"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        # On each of test_v2_plan_curvedball.py's generated balls and domes, a hole 0.8 across and 1 deep at
        # latitude 50, 70 degrees round its pole, or a boss 1 across and 1 high at latitude 40, 200 degrees round.
        from forge_eval.generator import Feature
        from test_v2_plan_curvedball import TheGeneratorDrawsIt as Standing

        hole = Feature("i1", "hole", {"diameter": 0.8}, ("i0", "surface"), 1.0, {}, None, {}, 70.0, latitude=50.0)
        boss = Feature("i1", "boss", {"diameter": 1.0, "height": 1.0}, ("i0", "surface"), None, {}, None, {}, 200.0,
                       latitude=40.0)  # fmt: skip
        return [(*plan, what) for plan in Standing()._plans() for what in (hole, boss)]

    def test_its_surface_kept(self) -> None:
        # Each copy's surface, named as upright, its frame as it stands: its pole its way out at its point.
        from forge_eval.generator import _build

        for k, plan in enumerate(self._plans()[::2]):
            with self.subTest(k):
                part = _build(plan[:-1], False)
                count = plan[-2].pattern.counts["count"] if plan[-2].pattern else 1
                balls = {key: ball for key, ball in part.balls.items() if key[0] == "i0"}
                self.assertEqual(sorted(balls), [("i0", j, "surface") for j in range(count)])
                for j, ball in balls.items():
                    copy = part.copies["i0"][j[1]]
                    for got, want in zip(ball.frame.n, copy.direction, strict=True):
                        self.assertAlmostEqual(got, want, places=12)
                    self.assertTrue(ball.standing)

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

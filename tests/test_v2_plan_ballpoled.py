"""V2: a ball made with its poles on the one round thing on it (V2-stage4.md 5.8; V2-stage4b-0c.md 3.5, revision 28,
step 4's sixty-first part; forge_plan.planner._poled, forge_plan.items.plan.sphere.Sphere.poles_on).

A fuzz of balls, domes, cones and rods standing in a tube's bore (its seeds
401 to 600) found a ball 3.7 across in the bore of a tube standing round a
rod's side at 224.5 degrees, a hole 1.4 across right through it 22.5
degrees from its pole: the ball is made with its poles along its way out,
and the hole's side met it along a curve OpenCascade held 1.3e-4 mm
loosely, every way the hole was made. Made with its poles on the hole, the
two meet along one of its own circles, and it is built and graded: a
ball's or a dome's last construction but one, where one round thing alone
stands on its surface or is cut into it (a hole, a boss, a round pocket),
off its way out.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_curvedcone import MIDDLE, _a, _confirmed
from v2_occ import needs_occ

SO = {"from": {"assumed": "so"}}


def _part(on_it: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A rod 30 across, a tube 15 across with a bore 11.4 across standing round its side at 224.5 degrees, and in
    the bore a ball 3.7 across at 109 degrees (a fuzz's); ``on_it``, on the ball's surface."""
    return [
        {"id": "q", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)},
        {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(15.0), "inner_diameter": _a(11.4),
         "length": _a(13.2), "on": {"item": "q", "face": "side"}, "place": {"angle": _a(224.5, "deg"), "z": MIDDLE}},
        {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(3.7), "portion": {"choose": "whole", **SO},
         "on": {"item": "d", "face": "bore"}, "place": {"angle": _a(109.0, "deg"), "x": {"offset": _a(-0.9)}}},
        *on_it,
    ]  # fmt: skip


def _hole(ident: str = "h", latitude: float = 67.5, angle: float = 352.5) -> dict[str, Any]:
    return {"id": ident, "kind": "hole", "words": [0], "diameter": _a(1.4), "depth": {"through_all": True, **SO},
            "on": {"item": "r", "face": "surface"},
            "place": {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}}  # fmt: skip


def _post() -> dict[str, Any]:
    return {"id": "p", "kind": "post", "words": [0], "length": _a(0.8), "width": _a(0.8), "height": _a(1.0),
            "on": {"item": "r", "face": "surface"},
            "place": {"latitude": _a(67.5, "deg"), "angle": _a(352.5, "deg")}}  # fmt: skip


def _names(items: list[dict[str, Any]]) -> list[str]:
    from forge_plan import plan

    return [c.name for c in plan(_confirmed(items)).planned("r").constructions]


class Planned(unittest.TestCase):
    def test_offered_where_one_round_thing_is_on_it(self) -> None:
        # Before its last, in a bore (5.11), and any ball's, its poles elsewhere (5.8).
        self.assertEqual(_names(_part([_hole()])), ["flush", "flush poled", "flush widened", "flush askew", "flush aside"])

    def test_not_otherwise(self) -> None:
        for name, on_it in (("two holes", [_hole(), _hole("g", 60.0, 150.0)]), ("a post", [_post()]),
                            ("a hole on its way out", [_hole(latitude=90.0)]), ("nothing", [])):  # fmt: skip
            with self.subTest(name):
                self.assertEqual(_names(_part(on_it)), ["flush", "flush widened", "flush askew", "flush aside"])


def _dome_on_a_boss_on_a_ball(latitude: float) -> list[dict[str, Any]]:
    """A ball 30 across, a boss 10 across on it at latitude 40, on its far face a dome 6 across 1 off its middle, and a
    boss 1.2 across on the dome at ``latitude``: the dome is placed upright and moved with the boss."""
    return [
        {"id": "bb", "kind": "sphere", "words": [0], "diameter": _a(30), "portion": {"choose": "whole", **SO}},
        {"id": "s", "kind": "boss", "words": [0], "diameter": _a(10), "height": _a(4),
         "on": {"item": "bb", "face": "surface"}, "place": {"latitude": _a(40, "deg"), "angle": _a(30, "deg")}},
        {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(6.0), "portion": {"choose": "upper_half", **SO},
         "on": {"item": "s", "face": "+end"}, "place": {"u": {"offset": _a(1.0)}, "v": MIDDLE}},
        {"id": "h", "kind": "boss", "words": [0], "diameter": _a(1.2), "height": _a(0.8),
         "on": {"item": "r", "face": "surface"}, "place": {"latitude": _a(latitude, "deg"), "angle": _a(0.0, "deg")}},
    ]  # fmt: skip


class Seams(unittest.TestCase):
    def test_a_moved_dome_turned_clear_of_what_is_on_it(self) -> None:
        """A dome moved with what it stands on is made upright, its centre so: what is on it is seen so too (it was
        seen where it is on the part, from the upright centre, tens of millimetres off), and the turn it is made with
        keeps it clear of its poles and its seam (forge_plan.seams.ball_motion)."""
        from forge_plan.planner import Context
        from forge_plan.seams import CLEAR, _clearance, _unit, ball_motion
        from forge_spec.placement import placed_spec, solve

        spec = _confirmed(_dome_on_a_boss_on_a_ball(88.0)).spec
        layout = solve(spec)
        ctx = Context(placed_spec(spec, layout), layout)
        (dome,), (boss,) = layout.instances["r"], layout.instances["h"]
        assert dome.frame is not None and dome.local is not None
        centre, there = dome.local.origin, dome.frame.inverse().point(boss.origin)
        turn = ball_motion(ctx, "r", 0, centre, 3.0, dome.local.normal)
        self.assertIsNotNone(turn)
        way = _unit(tuple(there[k] - centre[k] for k in range(3)))
        spread = (0.6 + CLEAR) / 3.0
        pole, seam = turn.vector((0.0, 0.0, 1.0)), turn.vector((1.0, 0.0, 0.0))
        self.assertGreaterEqual(_clearance([(way, spread)], pole, seam), 0.0)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_the_fuzz_s(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        spec = _confirmed(_part([_hole()]))
        planned = plan(spec)
        poled = [c.name for c in planned.planned("r").constructions].index("flush poled")
        # By the loop (its first way, since a union that warned is made again of its solids remade), and so.
        for choice in (None, {"r": poled}):
            with self.subTest(choice=choice):
                built, accounting, failed = judged_plan(spec.spec, planned, choice)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

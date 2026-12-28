"""V2: what stands in a bore cut by the bore's side widened into its wall (V2-stage4.md 5.11; V2-stage4b-0c.md 3.5,
revision 28, step 4's sixty-first part; forge_plan.planner._widened, forge_plan.tools._round_side).

A fuzz of balls, domes, cones and rods standing in a tube's bore (its seeds
600 to 899) found a ball 1.6 across in the bore of a tube standing round a
rod's side at 225 degrees: what stands in a bore is cut by the bore's side,
so its own side lies on the bore's, and OpenCascade failed to intersect the
two (the union warned), every way the ball was made. Cut by the side
widened into the wall (half the wall, a tenth of a millimetre at most), the
part is the same, the wall's material past it, and it builds and passes.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_curvedcone import MIDDLE, _a, _confirmed
from v2_occ import needs_occ

SO = {"from": {"assumed": "so"}}


def _part(face: str = "bore") -> list[dict[str, Any]]:
    """A rod 30 across, a tube 15.1 across with a bore 10 across standing round its side at 225 degrees, and in the
    bore (or round the tube's side) a ball 1.6 across at 303 degrees with a boss on it (a fuzz's)."""
    return [
        {"id": "q", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)},
        {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(15.1), "inner_diameter": _a(10.0),
         "length": _a(11.2), "on": {"item": "q", "face": "side"}, "place": {"angle": _a(225.0, "deg"), "z": MIDDLE}},
        {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(1.6), "portion": {"choose": "whole", **SO},
         "on": {"item": "d", "face": face}, "place": {"angle": _a(303.0, "deg"), "x": {"offset": _a(0.1)}}},
        {"id": "h", "kind": "boss", "words": [0], "diameter": _a(0.6), "height": _a(4.2 if face == "bore" else 1.0),
         "on": {"item": "r", "face": "surface"},
         "place": {"latitude": _a(41.5, "deg"), "angle": _a(91.0, "deg")}},
    ]  # fmt: skip


def _names(items: list[dict[str, Any]], key: str) -> list[str]:
    from forge_plan import plan

    return [c.name for c in plan(_confirmed(items)).planned(key).constructions]


class Planned(unittest.TestCase):
    def test_offered_in_a_bore(self) -> None:
        names = _names(_part(), "r")
        self.assertEqual([n for n in names if not n.endswith(("unturned", "askew", "aside"))][-1], "flush widened")

    def test_not_round_a_side(self) -> None:
        self.assertNotIn("flush widened", _names(_part("side"), "r"))


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_the_fuzz_s(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        # Whichever way it is made first, and with its other ways than the widened kept from it.
        spec = _confirmed(_part())
        whole = plan(spec)
        planned = whole.planned("r")
        only = replace(planned, constructions=tuple(c for c in planned.constructions if c.name == "flush widened"))
        widened = replace(whole, items=tuple(only if p.key == "r" else p for p in whole.items))
        for ways, made in ((whole, ("flush", "flush widened")), (widened, ("flush widened",))):
            built, accounting, failed = judged_plan(spec.spec, ways)
            self.assertIsNone(built.gap, built.refusals)
            self.assertIn(built.made_by["r"], made)
            self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
            self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

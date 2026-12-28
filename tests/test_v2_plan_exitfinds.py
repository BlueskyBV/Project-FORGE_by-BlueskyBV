"""V2: four generated parts the exit pairs of the fifty-sixth part's commit failed, of 10,000 (V2-stage4b-0c.md 3.5,
revision 28, step 4's fifty-eighth part; placement._apart_there; forge_plan.planner._unseamed).

- Generated parts 4390 and 8495: a hole on a cone's side 1 mm below a
  post's foot, and a slot beside a block there, were asked the fifty-fifth
  part's question of a cut's mouth under what stands there, each held as
  the circle round its outline, the post's reaching past its corners: each
  outline as it lies, seen along the cut's axis, they are apart. Not asked.
- Generated parts 163 and 2266: rods on balls standing round a tube's side,
  and small balls on such balls: the balls are made with their poles along
  their way out (the fifty-sixth part), and what stands on them was cut by
  them turned alike; OpenCascade made the part two solids, or warned of the
  union, every way. A last construction cuts them by the ball made as
  before (V2-stage4.md 5.8: the same ball, its seam elsewhere).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ


def _spec(seed: int) -> Any:
    from forge_eval.generator import generate
    from v2_exit4 import _spec as spec_of

    return spec_of(generate(seed).items)


class NotAsked(unittest.TestCase):
    def test_a_cut_beside_what_stands_on_a_cone(self) -> None:
        from forge_spec.placement import solve

        for seed in (4390, 8495):
            with self.subTest(seed=seed):
                self.assertEqual([i.message for i in solve(_spec(seed)).issues], [])


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_what_stands_on_a_turned_ball(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan.planner import _plan
        from forge_spec.placement import solve
        from test_v2_plan_build import judged_plan

        for seed, item in ((163, "i4"), (2266, "i5")):
            with self.subTest(seed=seed):
                spec = _spec(seed)
                found = _plan(spec, solve(spec), digest=None)
                unseamed = [c.name for c in found.planned(item).constructions].index("flush unseamed")
                for choice in (None, {item: unseamed}):  # (by the loop, where its first way may be made remade)
                    built, accounting, failed = judged_plan(spec, found, choice)
                    self.assertIsNone(built.gap, built.refusals)
                    self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                    self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

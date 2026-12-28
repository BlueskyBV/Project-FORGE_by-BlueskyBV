"""V2: a part that meets itself with no thickness is said to, and where (V2-stage4b-0c.md 3.5, revision 28, step 4's
seventy-eighth part; forge_occ.pinched).

Two holes just side by side, one from each end of a rod; a turned foot
whose rim touches the bore under it from within: a fuzz drew each, every
way to build it was held by the judge for its topology (an edge four faces
meet at, a corner their fans only touch at), rightly, and the ending was
HELD, as if a kernel had misread it. It is the draft's, a CAN'T, and only
where the spec's own shape has it too.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from types import SimpleNamespace
from typing import Any

from v2_occ import needs_occ
from v2_short import confirmed, ending, item, outline


@needs_occ
class PinchedTests(unittest.TestCase):
    ROD = item("r", "cylinder", diameter=20, length=30)

    def holes(self, apart: float) -> list[dict[str, Any]]:
        """A hole 8 across from one end, 20 deep, and one 6 across from the other, 20 deep: ``apart`` between them."""
        return [self.ROD, item("a", "hole", on=("r", "+end"), diameter=8, depth=20, place={"x": -4.0}),
                item("b", "hole", on=("r", "-end"), diameter=6, depth=20, place={"x": 3.0 + apart})]  # fmt: skip

    def test_two_holes_side_by_side(self) -> None:
        outcome, why = ending(self.holes(0.0))
        self.assertEqual(outcome, "said")
        self.assertIn("a and b only touch along a line, at (0, 0, ", why)

    def test_a_thin_wall_or_none_is_no_touch(self) -> None:
        for apart in (0.05, -0.05):
            with self.subTest(apart=apart):
                self.assertEqual(ending(self.holes(apart)), ("passed", ""))

    def test_a_rim_touching_from_within(self) -> None:
        ring = item("r", "tube", outer_diameter=18, inner_diameter=3.28, length=4)
        knob = item("k", "revolution", on=("r", "+end"), place={"y": -0.02},
                    profile=outline((0.0, 0.0), (1.66, 0.0), (1.66, 5.0), (0.0, 5.0)))  # fmt: skip
        outcome, why = ending([ring, knob])
        self.assertEqual(outcome, "said")
        self.assertIn("touch", why)

    def test_only_where_the_spec_has_it(self) -> None:
        # The same part held to a spec whose holes stand apart: a kernel's misreading, and nothing is said of it.
        from forge_checks.judge import Judge
        from forge_occ.pinched import meets_itself
        from forge_occ.planned import build_plan
        from forge_plan import plan

        planned = plan(confirmed(self.holes(0.0)))
        built = build_plan(planned)
        mine, other = (Judge.of(confirmed(self.holes(apart)).spec) for apart in (0.0, 2.0))
        found = meets_itself(planned, built, mine)
        assert found is not None
        self.assertEqual((found.line, found.items), (True, ("a", "b")))
        self.assertIsNone(meets_itself(planned, built, other))
        self.assertIsNone(meets_itself(planned, SimpleNamespace(result=None), mine))


if __name__ == "__main__":
    unittest.main()

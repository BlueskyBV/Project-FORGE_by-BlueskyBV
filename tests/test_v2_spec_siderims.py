"""V2: the largest rounding of a cut's rim round a rod's side, on a cone's and on a ball right through it
(V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part;
forge_spec.items.checks._common.curved_rim_rounding).

The side falls away under a hole's mouth: the round's own ball, touching
the side and the hole's wall, no longer fits between them past
``(R - w) / 2``, ``w`` the mouth's half size round the side. A fuzz's hole
6.65 mm across in a cone 13.4 mm across there, its rim rounded 2 mm, and one
1.29 across in a ball 2.667 across, 0.58 mm, were refused by OpenCascade
every way, and nothing said why.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, ending, item, said


def _rounded(host: dict, face: str, place: dict, across: float, radius: float, **hole: object) -> list[dict]:
    return [host, item("h", "hole", on=(host["id"], face), diameter=across, depth=hole.pop("depth", THROUGH), place=place,
                       **hole), item("f", "fillet", radius=radius, edges=("h", "top"))]  # fmt: skip


class SideRimTests(unittest.TestCase):
    ROD = item("r", "cylinder", diameter=20, length=40)

    def test_round_a_rod(self) -> None:
        # (10 - 4) / 2 = 3
        self.assertEqual(said(_rounded(self.ROD, "side", {"angle": 0.0}, 8, 2.9)), [])
        self.assertIn("at most 3 mm", said(_rounded(self.ROD, "side", {"angle": 0.0}, 8, 3.1))[0])

    def test_a_counterbore_s_mouth(self) -> None:
        # Its counterbore 10 across, 3 deep: (R^2 - w^2 - (R - 3)^2) / (2 (R + w)) = 26 / 30.
        found = said(_rounded(self.ROD, "side", {"angle": 0.0}, 5, 1.0, counterbore=(10, 3)))
        self.assertIn("at most 0.866667 mm", found[0])

    def test_on_a_cone(self) -> None:
        cone = item("r", "cone", base_diameter=14.89, top_diameter=11.912, length=20)
        self.assertIn("at most 1.6877", said(_rounded(cone, "side", {"angle": 0.0}, 6.65, 2.0))[0])
        self.assertEqual(said(_rounded(cone, "side", {"angle": 0.0}, 6.65, 1.5)), [])

    def test_through_a_ball(self) -> None:
        ball = item("r", "sphere", diameter=20, portion="whole")
        self.assertIn("at most 3.5 mm", said(_rounded(ball, "surface", {"latitude": 90.0, "angle": 0.0}, 6, 3.6))[0])

    @needs_occ
    def test_just_what_fits_is_made(self) -> None:
        self.assertEqual(ending(_rounded(self.ROD, "side", {"angle": 0.0}, 8, 2.9)), ("passed", ""))


if __name__ == "__main__":
    unittest.main()

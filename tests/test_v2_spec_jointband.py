"""V2: how far a joint's rounding runs out over the face it stands on, where that is no rectangle, and a round foot at
its edge (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part; edges.md, "``joint``";
forge_spec.items.checks._common.joint_room).

A fuzz stood a tab on a rod's end, its corners nearer the rim than its
sides, and bevelled its joint 2.29 mm: the bevel's corner, square, ran off
the rim, and OpenCascade made none. The band the rounding runs out over is
held on the face itself: a fillet's round at the foot's corners, a bevel's
square. So too a round foot that touches a plate's edge at a point, past
which there is no face.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_short import item, said


class BandTests(unittest.TestCase):
    ROD = item("r", "cylinder", diameter=26, length=8)
    POST = item("p", "post", length=5, width=17.5, height=12, on=("r", "+end"), place={"u": -2.0, "v": 0.0})

    def joint(self, kind: str, size: float) -> list[str]:
        sized = {"radius": size} if kind == "fillet" else {"size": size}
        return said([self.ROD, self.POST, item("f", kind, edges=("p", "joint", "r"), **sized)])

    def test_a_bevel_s_corners_are_square(self) -> None:
        # The foot's far corner is at (4.5, 8.75), 9.84 from the middle; the bevel's at (4.5 + s, 8.75 + s), on the
        # rim, 13 from it, where s = 2.318.
        self.assertEqual(self.joint("chamfer", 2.1), [])
        self.assertIn("doesn't fit where p meets r (at most 2.3184 mm)", self.joint("chamfer", 2.5)[0])

    def test_a_fillet_s_corners_are_round(self) -> None:
        self.assertEqual(self.joint("fillet", 3.1), [])
        self.assertIn("doesn't fit where p meets r (at most 3.1", self.joint("fillet", 3.3)[0])

    def test_a_round_foot_touching_the_edge(self) -> None:
        plate = item("b", "block", length=20, width=20, height=5)
        round_ = [item("c", "cone", base_diameter=6, top_diameter=2, length=6, on=("b", "+z"), place={"x": x, "y": 0.0})
                  for x in (7.0, 6.0)]  # fmt: skip
        bevel = item("f", "chamfer", size=0.5, edges=("c", "joint", "b"))
        self.assertIn("touches the edge of b's +z face", said([plate, round_[0], bevel])[0])
        self.assertEqual(said([plate, round_[1], bevel]), [])


if __name__ == "__main__":
    unittest.main()

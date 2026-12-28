"""V2: a cut's rim rounded by a ring or a flare taken from the part, and its rounding on a ball told exactly
(V2-stage4.md, 5.14; V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part; forge_plan.rims).

OpenCascade refused the fillet of a small hole's rim nearly as wide as the
ball it is in, and made no valid solid of a sharp-cornered pocket's rim on a
rod's end; its bevel of a hole's rim on a ball is the definitions' to within
0.0004 mm, and no nearer. Each is now also made, exactly, as what it takes:
a ring turned round the hole's axis; for a mouth with sharp corners, the
two sections across it, each pushed along the other's walls.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import math

from forge_plan.rims import flared_section, rim_section
from v2_occ import needs_occ
from v2_short import THROUGH, ending, item, ways


class SectionTests(unittest.TestCase):
    def test_a_flat_face(self) -> None:
        for bevel in (True, False):
            with self.subTest(bevel=bevel):
                found = rim_section(3.0, (0.0, -1.0), 10.0, 1.0, bevel, None)
                assert found is not None
                self.assertAlmostEqual(math.dist(found[0], (4.0, 0.0)), 0.0)
                self.assertAlmostEqual(math.dist(found[1][:2], (3.0, -1.0)), 0.0)
                if not bevel:  # its middle on the round about (4, -1)
                    self.assertAlmostEqual(math.dist(found[1][2:], (4.0, -1.0)), 1.0)
        self.assertIsNone(rim_section(3.0, (0.0, -1.0), 0.8, 1.0, False, None))  # deeper than its wall

    def test_a_ball(self) -> None:
        # A bevel goes its size round along the ball: 0.1 rad on a ball 10 in radius.
        found = rim_section(3.0, (0.0, -1.0), 20.0, 1.0, True, 10.0)
        assert found is not None
        at = math.asin(0.3) + 0.1
        self.assertAlmostEqual(math.dist(found[0], (10 * math.sin(at), 10 * math.cos(at) - 10)), 0.0)
        # A round touches the ball and the wall: its centre 9 from the ball's, 4 from the axis.
        found = rim_section(3.0, (0.0, -1.0), 20.0, 1.0, False, 10.0)
        assert found is not None
        centre = (4.0, math.sqrt(81 - 16) - 10)
        self.assertAlmostEqual(math.dist(found[1][:2], (3.0, centre[1])), 0.0)
        self.assertAlmostEqual(math.dist(found[0], centre), 1.0)
        self.assertIsNone(rim_section(9.5, (0.0, -1.0), 20.0, 2.0, False, 10.0))

    def test_a_flare(self) -> None:
        self.assertEqual([p[:2] for p in flared_section(5.0, 1.0, True)][:4],
                         [(-5.0, -1.0), (5.0, -1.0), (6.0, 0.0), (6.0, 0.05)])  # fmt: skip


@needs_occ
class RimTests(unittest.TestCase):
    def made(self, *items: dict) -> dict[str, bool]:
        return ways(list(items), "f")

    def test_round_mouths(self) -> None:
        plate = item("e", "block", length=20, width=24, height=10)
        ball = item("e", "sphere", diameter=20, portion="whole")
        for name, items in {
            "a hole's fillet": (plate, item("h", "hole", on=("e", "+z"), diameter=6, depth=THROUGH),
                                item("f", "fillet", radius=1.5, edges=("h", "top"))),
            "a countersink's bevel": (plate, item("h", "hole", on=("e", "+z"), diameter=6, countersink=(9, 90), depth=THROUGH),
                                      item("f", "chamfer", size=0.5, edges=("h", "top"))),
            "a round pocket's": (plate, item("h", "pocket", shape="circle", on=("e", "+z"), diameter=9, depth=3),
                                 item("f", "fillet", radius=1, edges=("h", "top"))),
            "on a ball": (ball, item("h", "hole", on=("e", "surface"), diameter=6, depth=THROUGH,
                                     place={"latitude": 40.0, "angle": 25.0}), item("f", "fillet", radius=2, edges=("h", "top"))),
        }.items():  # fmt: skip
            with self.subTest(name):
                found = self.made(*items)
                self.assertTrue(found["rim_turned"] and found["on_the_part"], found)

    def test_a_ball_s_bevel(self) -> None:
        # Not OpenCascade's own, 0.0004 mm out: the ring's, first.
        items = (item("e", "sphere", diameter=20, portion="whole"),
                 item("h", "hole", on=("e", "surface"), diameter=6, depth=THROUGH, place={"latitude": 90.0, "angle": 0.0}),
                 item("f", "chamfer", size=1, edges=("h", "top")))  # fmt: skip
        self.assertEqual(self.made(*items), {"rim_turned": True, "on_the_part": False})
        self.assertEqual(ending(list(items)), ("passed", ""))

    def test_sharp_corners(self) -> None:
        rod = item("e", "cylinder", diameter=40, length=20, axis="x")
        for name, cut in {
            "a pocket": item("h", "pocket", shape="rectangle", on=("e", "+end"), length=14, width=9, depth=6, place={"u": 3.0}),
            "a slot": item("h", "slot", on=("e", "-end"), length=14, width=6, along="v", ends="square", depth=THROUGH,
                           place={"u": 3.0}),
        }.items():  # fmt: skip
            for rounding in (item("f", "fillet", radius=2, edges=("h", "top")), item("f", "chamfer", size=1.5, edges=("h", "top"))):
                with self.subTest(name, kind=rounding["kind"]):
                    self.assertTrue(self.made(rod, cut, rounding)["rim_flared"])


if __name__ == "__main__":
    unittest.main()

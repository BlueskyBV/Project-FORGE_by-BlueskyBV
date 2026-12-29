"""V2: a thread's groove cut through its rod's wall, or into the rounding of its foot's joint, is asked about
(V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part; thread.md; forge_spec.items.checks.thread).

A fuzz threaded a rod hollowed 0.48 mm thick with an M6 thread, 0.54 mm
deep; an M20 rod with a hole along it 0.15 mm under its side; and an M16
boss all the way down to its foot, whose joint was bevelled. The first two
were cut through and came to pieces, the third cut into the bevel.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_short import THROUGH, item, said


class ThreadWallTests(unittest.TestCase):
    ROD = item("r", "cylinder", diameter=20, length=30)

    def test_a_wall_thinner_than_the_groove(self) -> None:
        for wall, asked in ((1.3, True), (1.4, False)):  # an M20's groove is 0.541 * 2.5 = 1.35 mm deep
            with self.subTest(wall=wall):
                found = said([self.ROD, item("s", "shell", of="r", thickness=wall, open=["+end"]),
                              item("t", "thread", of="r", designation="M20", hand="right", length=20)])  # fmt: skip
                self.assertEqual(any("the thread would cut through it" in f for f in found), asked, found)

    def test_a_hole_along_the_rod(self) -> None:
        for offset, asked in ((3.4, True), (1.5, False), (9.0, False)):  # 0.15 mm left, 2 left, out of the side
            with self.subTest(offset=offset):
                found = said([self.ROD, item("h", "hole", on=("r", "+end"), diameter=12.9, depth=THROUGH, place={"x": offset}),
                              item("t", "thread", of="r", designation="M20", hand="right", length=20)])  # fmt: skip
                self.assertEqual(any("mm of wall under its side" in f for f in found), asked, found)

    def test_a_hole_short_of_the_thread(self) -> None:
        self.assertEqual(said([self.ROD, item("h", "hole", on=("r", "-end"), diameter=12.9, depth=8, place={"x": 3.4}),
                               item("t", "thread", of="r", designation="M20", hand="right", length=20)]), [])  # fmt: skip

    def test_at_its_foot_in_a_round_hollow(self) -> None:
        """The hollow's wall rises either side of a rod's foot on it, as a bore's does (a fuzz's M3 rod in a shelled
        cylinder, its groove cut into the wall, refused by OpenCascade)."""
        tube = item("c", "cylinder", diameter=20, length=50, axis="x")
        hollow = item("s", "shell", of="c", thickness=2, open=["+end"])
        rod = item("r", "cylinder", diameter=3, length=4, on=("c", "inner side"), place={"angle": 135.0})
        for long, asked in (({}, True), ({"length": 3.9}, True), ({"length": 3.8}, False)):  # it rises 0.143 mm
            with self.subTest(long=long):
                found = said([tube, hollow, rod, item("t", "thread", of="r", designation="M3", hand="right", **long)])
                self.assertEqual(any("groove is cut round r" in f for f in found), asked, found)

    def test_down_to_its_joint(self) -> None:
        plate = item("p", "block", length=60, width=60, height=6)
        boss = item("b", "boss", diameter=16, height=20, on=("p", "+z"))
        bevel = item("c", "chamfer", size=2, edges=("b", "joint", "p"))
        for long, asked in (({}, True), ({"length": 19}, True), ({"length": 15}, False)):
            with self.subTest(long=long):
                found = said([plate, boss, bevel, item("t", "thread", of="b", designation="M16", hand="right", **long)])
                self.assertEqual(any("the thread would cut into that" in f for f in found), asked, found)


if __name__ == "__main__":
    unittest.main()

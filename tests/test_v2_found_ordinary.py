"""V2: ordinary parts a fuzz found held, refused or never said, its sizes and places round numbers that fall together as a
person's do, each cut down to what made it so (V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fourth part).

- Built: a box or a rod standing on a plate, all its edges rounded, then
  hollowed (its foot's edges are joined, and no edges); a box's joint and all
  its edges rounded, in either order, on a rod, a cone or a ball; a slot's rim
  on a ball, its square corners' rounds mitred by Forge's own sections; the
  rim of a tube standing over a plate's side; a leaning rod on a moved tube,
  hollowed.
- Said: a pocket that cuts nothing, its wall just reaching another's from
  within; a piece a cut leaves standing on the edge of the rest, and one a
  thread's groove cuts off.
- Judged: a rounded edge and a hollow's rounded corner about one line, as far
  apart all over; a slot flush with the edge of what it is cut into; a hole
  down along a rounded edge under a dome.
"""

from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, THROUGH_ALL, ending, item, outline


def rounded(name: str, size: float, *of: str, bevel: bool = False) -> dict[str, Any]:
    kind, field = ("chamfer", "size") if bevel else ("fillet", "radius")
    return item(name, kind, edges=of, **{field: size})


PLATE = item("p", "block", length=40, width=30, height=5)
#: What a box stands on, and where on it.
HOSTS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "rod": (item("h", "cylinder", diameter=20, length=30), {"on": ("h", "side"), "place": {"angle": 100.0}}),
    "cone": (item("h", "cone", base_diameter=20, top_diameter=8, length=20), {"on": ("h", "side"), "place": {"angle": 100.0, "z": -2}}),
    "ball": (item("h", "sphere", diameter=24, portion="whole"), {"on": ("h", "surface"), "place": {"latitude": 30.0, "angle": 20.0}}),
}  # fmt: skip


@needs_occ
class BuiltTests(unittest.TestCase):
    def passes(self, *items: dict[str, Any]) -> None:
        outcome, why = ending(list(items))
        self.assertEqual(outcome, "passed", why)

    def test_a_box_or_a_rod_on_a_plate_rounded_all_over_then_hollowed(self) -> None:
        for bevel, over in ((False, 0), (True, 0), (False, 12), (False, 17)):  # in its middle, at its edge, and past it
            with self.subTest(bevel=bevel, over=over):
                box = item("b", "block", length=16, width=12, height=10, on=("p", "+z"), place={"u": over})
                self.passes(PLATE, box, rounded("r", 2, "b", "all", bevel=bevel), item("s", "shell", of="b", thickness=1, open=()))
        rod = item("b", "cylinder", diameter=12, length=10, on=("p", "+z"), place={})
        self.passes(PLATE, rod, rounded("r", 2, "b", "both"), item("s", "shell", of="b", thickness=1, open=()))

    def test_a_boxs_joint_and_all_its_edges_whatever_the_order(self) -> None:
        for (name, (host, on)), first in itertools.product(HOSTS.items(), (True, False)):
            box = item("b", "block", length=6, width=5, height=4, **on)
            for joint_bevel, bevel in ((False, True), (True, False)) if first else ((True, True),):
                with self.subTest(host=name, joint_first=first, joint_bevel=joint_bevel, bevel=bevel):
                    joint, edges = rounded("j", 1, "b", "joint", "h", bevel=joint_bevel), rounded("e", 0.5, "b", "all", bevel=bevel)
                    self.passes(host, box, *((joint, edges) if first else (edges, joint)))

    def test_a_slots_rim_on_a_ball(self) -> None:
        ball = item("b", "sphere", diameter=32, portion="whole")
        slot = item("s", "slot", on=("b", "surface"), width=10, length=11, along="y", ends="square", depth=20,
                    place={"latitude": 0.0, "angle": 200.0})  # fmt: skip
        self.passes(ball, slot, rounded("r", 4, "s", "top"))

    def test_a_tubes_rim_over_a_plates_side(self) -> None:
        # OpenCascade's subtract of the two rims' rounds leaves the outer one as it was, and says nothing.
        ell = item("p", "extrusion", length=61.6,
                   profile=outline((-13.33, -15), (13.33, -15), (13.33, 0.7), (1.98, 0.7), (1.98, 15), (-13.33, 15)))  # fmt: skip
        tube = item("t", "tube", outer_diameter=26.667, inner_diameter=11.01, length=16, at=(-12.54, 1.83, 0))
        self.passes(ell, tube, rounded("r", 0.17, "t", "bottom"))

    def test_a_leaning_rod_on_a_moved_tube_hollowed(self) -> None:
        tube = item("t", "tube", outer_diameter=28, inner_diameter=12, length=14)
        pipe = item("q", "tube", outer_diameter=4, inner_diameter=2, length=6, on=("t", "side"), place={"angle": 100.6})
        rod = item("r", "cylinder", diameter=0.8, length=2, on=("q", "+end"), place={"v": -1.5}, tilt=5.6, tilt_towards="-u")
        self.passes(tube, pipe, rod, item("s", "shell", of="r", thickness=0.2, open=("+end",)))

    def test_a_rounded_edge_and_its_hollows_corner_about_one_line(self) -> None:
        box = item("b", "block", length=6, width=4, height=8)
        pocket = item("k", "pocket", on=("b", "-y"), shape="circle", diameter=1, depth=0.4, place={"u": -0.75})
        self.passes(box, rounded("r", 1.6, "b", "all"), pocket, item("s", "shell", of="b", thickness=1, open=()))

    def test_a_slot_flush_with_the_edge_it_is_cut_by(self) -> None:
        tee = item("t", "extrusion", length=7, profile=outline((-1.5, -3.5), (1.5, -3.5), (1.5, 1), (2.5, 1), (2.5, 3.5),
                                                               (-2.5, 3.5), (-2.5, 1), (-1.5, 1)))  # fmt: skip
        slot = item("s", "slot", on=("t", "+end"), width=1.8, length=2, along="u", ends="round", depth=3.5, place={"v": -2.6})
        self.passes(tee, slot)

    def test_a_hole_down_along_a_rounded_edge_under_a_dome(self) -> None:
        ell = item("e", "extrusion", length=1.71, axis="y",
                   profile=outline((-3.63, -3), (3.63, -3), (3.63, -1.04), (0.01, -1.04), (0.01, 3), (-3.63, 3)))  # fmt: skip
        dome = item("d", "sphere", diameter=6, portion="upper_half", at=(0, 3.89, 0), turns=(("y", 30), ("x", 45)))
        hole = item("h", "hole", on=("d", "-end"), diameter=3.32, depth=THROUGH_ALL, place={"v": 0.46})
        self.passes(ell, dome, hole, rounded("r", 0.1, "e", "all"))


@needs_occ
class SaidTests(unittest.TestCase):
    def says(self, told: str, *items: dict[str, Any]) -> None:
        outcome, why = ending(list(items))
        self.assertEqual(outcome, "said", why)
        self.assertIn(told, why)

    def test_a_pocket_all_within_anothers(self) -> None:
        # Its wall just reaches the hole's top, from within.
        big = item("k", "pocket", on=("p", "+x"), shape="rectangle", length=10, width=4, depth=THROUGH, place={})
        deep = item("m", "pocket", on=("p", "+y"), shape="rectangle", length=6, width=4, depth=12, place={"v": 0.5})
        small = item("s", "pocket", on=("m", "bottom"), shape="circle", diameter=1, depth=1.5, place={"v": 1.0})
        self.says("s would cut nothing", item("p", "block", length=40, width=30, height=8), big, deep, small)

    def test_a_wall_left_standing_on_the_edge_of_the_rest(self) -> None:
        block = item("b", "block", length=20, width=10, height=13.333)
        down = item("s", "slot", on=("b", "+z"), width=3, length=6, along="v", ends="square", depth=8, place={"u": -5, "v": 2})
        across = item("t", "slot", on=("b", "+y"), width=4, length=14, along="u", ends="square", depth=THROUGH,
                      place={"u": 2, "v": ("+v", 6, "centre")})  # fmt: skip
        hole = item("h", "hole", on=("b", "+z"), diameter=8, depth=8, place={"u": 0, "v": 1}, tilt=10, tilt_towards="+u")
        self.says("h would cut a piece of b off the part: as drafted it comes apart into 2 pieces", block, down, across, hole)

    def test_a_piece_a_threads_groove_cuts_off(self) -> None:
        dome = item("d", "sphere", diameter=13, portion="upper_half")
        boss = item("b", "boss", diameter=5, height=1.148, on=("d", "-end"), place={"u": -0.32, "v": 1.6})
        self.says("t would cut a piece of b off the part", dome, boss, item("t", "thread", of="b", designation="M5", hand="right"),
                  item("h", "hole", on=("d", "-end"), diameter=6.28, depth=3.5, place={"u": 0.45, "v": 0.54}),
                  item("k", "hole", on=("d", "surface"), diameter=7, depth=THROUGH_ALL, place={"latitude": 42.5, "angle": 60.0}),
                  item("m", "hole", on=("d", "-end"), diameter=1.148, depth=THROUGH, place={"v": 4.31}))  # fmt: skip


if __name__ == "__main__":
    unittest.main()

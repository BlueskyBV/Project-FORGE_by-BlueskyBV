"""V2: more parts a fuzz found held, refused or never said, each cut down to what made it so (V2-stage4b-0c.md 3.5,
revision 28, step 4's eighty-third part).

- Said: a rounding with no room where the rounds either side of an edge leave
  nothing of it, a corner's own round is narrower than the bevel, or the two
  rounds of a foot's corner meet past the face's end; what a cut leaves in
  pieces though a rounding after it is refused, or bounds what is known of a
  piece; an outline standing on a thread.
- Built: a rounding of a cut in a hollow's wall made before what crosses it; a
  turned arc's stretch; a rim beside a bulging side, up to what covers it; a
  joint on a foot over a tube's bore; a pocket turned on a turned post, right
  through a dome.
- Judged: a rod's end's round almost as wide as the rod; an edge's place where
  all the wall beside it is bevelled.
- Found: how deep a pocket goes whose mouth is all by a hollow's rounded
  corners, one between five slots, and one with a post in front of it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, THROUGH_ALL, THROUGH_NEXT, ending, item, outline, said


def rounded(name: str, size: float, *of: str, bevel: bool = False) -> dict[str, Any]:
    kind, field = ("chamfer", "size") if bevel else ("fillet", "radius")
    return item(name, kind, edges=of, **{field: size})


#: A block hollowed, its top's edges rounded, which its upright ones' rounding would run on into.
BOX = [item("p", "block", length=5.333, width=6, height=8), rounded("u", 1.067, "p", "top"),
       item("s", "shell", of="p", thickness=1.333, open=())]  # fmt: skip
BALL = item("b", "sphere", diameter=16, portion="whole")
#: One as wide as two of its hollow's bevels and less.
BIG = item("p", "block", length=20, width=16.31, height=30)
#: A block bulging out at one end, as a rod's side does.
BULGE = item("p", "extrusion", length=8,
             profile=outline((-18, -17.5), (0.5, -17.5), (0.5, 17.5, 0.5, 0), (-18, 17.5)))  # fmt: skip


@needs_occ
class SaidTests(unittest.TestCase):
    def test_no_room(self) -> None:
        post = item("q", "post", length=15.52, width=13, height=8, on=("p", "-end"),
                    place={"u": ("+u", 4.36, "edge"), "turn": 178.2})  # fmt: skip
        for name, items, told in (
            ("a corner's round", [BIG, item("s", "shell", of="p", thickness=2.8, open=()), rounded("u", 2.01, "p", "top"),
                                  rounded("t", 8, "p", "bottom", bevel=True), rounded("v", 6.524, "p", "vertical")], "on past the middle of that round"),
            ("past the face's end", [BULGE, post, rounded("j", 2.848, "q", "joint", "p")],
             "out from the corner between them on a face of p, and it ends"),
        ):  # fmt: skip
            with self.subTest(name):
                outcome, why = ending(items)
                self.assertEqual(outcome, "said", why)
                self.assertIn(told, why)

    def test_an_edge_between_two(self) -> None:
        """Bevels all but meeting between two upright edges: no room till each edge was made alone and what they take
        taken together (V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-seventh part)."""
        outcome, why = ending([*BOX, rounded("t", 1.4, "p", "bottom", bevel=True), rounded("v", 2.6, "p", "vertical", bevel=True)])
        self.assertEqual((outcome, why), ("passed", ""))

    def test_a_countersink_its_hole_goes_out_past(self) -> None:
        rod = item("r", "cylinder", diameter=30, length=40)
        hole = item("h", "hole", on=("r", "side"), diameter=16.35, countersink=(20.438, 82), depth=11.38,
                    place={"angle": 248.4})  # fmt: skip
        outcome, why = ending([rod, hole, rounded("c", 0.73, "h", "top", bevel=True)])
        self.assertEqual(outcome, "said", why)
        self.assertIn("c has no room", why)

    def test_a_bevel_made_a_last_way_and_held(self) -> None:
        # Holes right through a rod, their rims bevelled down over the cone it stands in, 0.18 mm from them.
        base = item("a", "cone", base_diameter=35, top_diameter=13.87, length=62.46, axis="y")
        rod = item("r", "cylinder", diameter=13.333, length=13.333, at=(0, 0, 12.31))
        twice = {"circle": {"count": {"count": 2, "from": {"assumed": "so"}}}}
        hole = item("h", "hole", on=("r", "side"), diameter=5.54, depth=THROUGH_ALL, place={"angle": 315.8, "pattern": twice})
        outcome, why = ending([base, rod, hole, rounded("c", 1.5, "h", "top", bevel=True)])
        self.assertEqual(outcome, "said", why)
        self.assertIn("c has no room", why)

    def test_a_box_and_its_hollow_whatever_the_order(self) -> None:
        """Its ends' edges rounded, then its upright ones, then hollowed: refused, the hollow's upright ones made after its
        ends'. Any order of the three a person would write."""
        box, hollow = item("p", "block", length=60, width=40, height=20), item("s", "shell", of="p", thickness=2, open=("+z",))
        ends, upright = rounded("u", 3, "p", "bottom"), rounded("v", 5, "p", "vertical")
        for items in ([ends, upright, hollow], [upright, ends, hollow], [hollow, ends, upright], [ends, hollow, upright]):
            with self.subTest([i["id"] for i in items]):
                outcome, why = ending([box, *items])
                self.assertEqual(outcome, "passed", why)

    def test_what_comes_apart_with_a_rounding_after(self) -> None:
        # A ball hanging from a rod's end by 0.004 mm, bored down the middle, the bore's rim rounded.
        rod = item("a", "cylinder", diameter=12, length=25)
        ball = item("b", "sphere", diameter=14.68, portion="whole", at=(-1.61, 0, 0), turns=(("z", 22.8), ("x", 178.2)))
        hole = item("h", "hole", on=("b", "surface"), diameter=4.57, depth=THROUGH, place={"latitude": 90, "angle": 315})
        outcome, why = ending([rod, ball, hole, rounded("f", 1.828, "h", "top"), rounded("c", 3.41, "a", "bottom", bevel=True)])
        self.assertEqual(outcome, "said", why)
        self.assertIn("h would cut b off the part", why)

    def test_an_outline_on_a_thread(self) -> None:
        rod = item("a", "cylinder", diameter=16, length=54)
        foot = outline((-1.87, -0.94), (1.87, -0.94), (1.87, -0.4), (0.23, -0.4), (0.23, 0.94), (-1.87, 0.94))
        on = item("e", "extrusion", length=2.87, profile=foot, on=("a", "side"), place={"angle": 36.7, "z": -9})
        found = said([rod, item("t", "thread", of="a", designation="M16", hand="right"), on])
        self.assertTrue(found and "the thread would cut into it too" in found[0], found)


@needs_occ
class BuiltTests(unittest.TestCase):
    def built(self, *items: dict[str, Any]) -> None:
        outcome, why = ending(list(items))
        self.assertEqual(outcome, "passed", why)

    def test_a_slots_rim_in_a_hollow_a_hole_crosses(self) -> None:
        self.built(item("a", "cylinder", diameter=4, length=4), item("h", "hole", on=("a", "+end"), diameter=2.12,
                   depth=THROUGH_NEXT, place={"u": ("-u", 0.565, "edge"), "v": ("+v", 1.58, "edge")}),
                   item("s", "shell", of="a", thickness=0.81, open=()),
                   item("l", "slot", on=("a", "inner -end"), width=0.2, length=1, along="u", ends="round", depth=THROUGH,
                        place={"v": 0.23}), rounded("c", 0.05, "l", "top", bevel=True))  # fmt: skip

    def test_a_turned_arcs_stretch(self) -> None:
        foot = outline((-2.9, -2.4), (0.5, -2.4), (0.5, 2.4, 0.5, 0), (-2.9, 2.4))
        self.built(item("a", "block", length=20, width=20, height=10),
                   item("e", "extrusion", length=2.3, profile=foot, on=("a", "-z"), place={"turn": 30}),
                   item("l", "slot", on=("e", "+end"), width=0.96, length=2, along="u", ends="round", depth=THROUGH_ALL,
                        place={"u": 0.9, "v": -1.55}), rounded("f", 0.05, "e", "all"))  # fmt: skip

    def test_a_bulging_sides_rim_up_to_what_covers_it(self) -> None:
        side = outline((0, 0), (15, 0), (15, 24, -2.59, 12), (0, 24))
        ring = outline((1.92, 0), (12, 0), (12, 24.61), (1.92, 24.61))
        self.built(item("a", "revolution", profile=side), rounded("f", 0.34, "a", "bottom"),
                   item("b", "revolution", profile=ring, at=(-13.26, 0, 0), turns=(("x", 180),)),
                   rounded("g", 2.55, "b", "bottom"))  # fmt: skip

    def test_a_foot_over_a_bores_rim(self) -> None:
        self.built(item("a", "block", length=6, width=6, height=2),
                   item("t", "tube", outer_diameter=0.5, inner_diameter=0.22, length=0.335, on=("a", "+z"), place={}),
                   item("q", "block", length=0.13, width=0.118, height=0.657, on=("t", "+end"), place={"v": 0.09}),
                   rounded("c", 0.05, "q", "joint", "t", bevel=True))  # fmt: skip

    def test_a_pocket_turned_on_a_turned_post_through_a_dome(self) -> None:
        self.built(item("d", "sphere", diameter=32.77, portion="upper_half"),
                   item("q", "post", length=10, width=5.79, height=11.28, on=("d", "-end"),
                        place={"u": ("-u", 9, "edge"), "v": -4.52, "turn": 88.6}),
                   item("k", "pocket", shape="rectangle", length=4, width=3.3, on=("q", "-z"), depth=THROUGH,
                        place={"u": ("-u", 2.5, "edge"), "turn": 127.4}))  # fmt: skip

    def test_a_round_almost_as_wide_as_its_rod(self) -> None:
        self.built(BALL, item("r", "cylinder", diameter=6.971, length=12.64, on=("b", "surface"),
                              place={"latitude": 47, "angle": 20.8}), rounded("f", 3.43, "r", "top"))  # fmt: skip

    def test_a_place_measured_from_an_edge_bevelled_away(self) -> None:
        self.built(item("p", "block", length=44, width=40, height=64), item("s", "shell", of="p", thickness=10, open=("+x", "-x")),
                   item("b", "sphere", diameter=10, portion="whole", on=("p", "+y"), place={"u": 7.28}),
                   rounded("c", 4.5, "p", "vertical", bevel=True))  # fmt: skip

    def test_how_deep_to_the_next_face(self) -> None:
        for name, items in (
            ("all by a hollow's rounded corners",
             [item("p", "block", length=4.8, width=4.32, height=9.44), rounded("f", 1.48, "p", "bottom"),
              item("s", "shell", of="p", thickness=1.1, open=()),
              item("k", "pocket", shape="circle", diameter=1.04, on=("p", "+x"), depth=THROUGH_NEXT, place={"v": -2.66})]),
            ("a wider end in front of it",
             [item("a", "cylinder", diameter=20, length=10),
              item("q", "post", length=4.7, width=6, height=5.5, on=("a", "-end"), place={}),
              item("k", "cone", base_diameter=2.2, top_diameter=1.69, length=5.33, on=("q", "+x"), place={"v": 1.4}),
              item("s", "shell", of="k", thickness=0.22, open=("+end",)),
              item("c", "pocket", shape="circle", diameter=0.34, on=("k", "side"), depth=THROUGH_NEXT, place={"angle": 0})]),
        ):  # fmt: skip
            with self.subTest(name):
                self.built(*items)


if __name__ == "__main__":
    unittest.main()

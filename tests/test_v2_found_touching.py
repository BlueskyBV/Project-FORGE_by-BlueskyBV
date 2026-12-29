"""V2: more parts a fuzz found held or refused though sound, or not said, each cut down to what made it so
(V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-second part; the faults of its seeds 20000 on).

- Two slots a wall's width apart, the shorter one's straight wall on the longer
  one's: past it, its round end leaves the wall at no angle, and what is left
  between them starts from nothing. On one face, or one from each side.
- A post's top rounded with no room once its upright edges are bevelled, said
  so though the bevel was refused last.
- A post's joint rounded and then its upright edges bevelled twice as wide:
  where the bevel stops at the joint's round.
- A post's joint with a ball and its upright edges bevelled: eight walls round
  its foot.
- A cone's narrower end bevelled whole, down to a point.
- The rim of a pocket in an end a rounding takes whole.
- A standing outline's far rim, its side an arc, a cone or a rib over it.
- A post on a ball, its joint rounded, its top bevelled and then its upright
  edges.
- A block's upright edges rounded to half its width, a side of it gone: its
  other edges rounded and bevelled round the whole round, a post's joint, a
  hollow's rim; and what stands on the side that is gone, asked about.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, ending, item, outline, said

BLOCK = item("p", "block", length=30, width=20, height=16)


PLATE = item("a", "block", length=40, width=40, height=5)
#: A block with two of its sides as wide as twice :data:`HALF`'s radius, alone, and as a post on a plate.
NARROW = item("p", "block", length=10, width=24, height=16)
POST = item("p", "post", length=10, width=24, height=16, on=("a", "+z"), place={})
HALF = item("v", "fillet", radius=5, edges=("p", "vertical"))
HOLLOW = item("s", "shell", of="p", thickness=2, open=("+z",))


def rounded(name: str, size: float, *of: str, bevel: bool = False) -> dict[str, Any]:
    kind, field = ("chamfer", "size") if bevel else ("fillet", "radius")
    return item(name, kind, edges=of, **{field: size})


def slot(name: str, u: float, length: float, face: str = "+z", depth: Any = 8, ends: str = "round") -> dict[str, Any]:
    return item(name, "slot", on=("p", face), width=2, length=length, along="v", ends=ends, depth=depth,
                place={"u": u})  # fmt: skip


class ToldTests(unittest.TestCase):
    def test_a_round_end_that_leaves_anothers_wall(self) -> None:
        long = slot("c", 2, 6.13)
        for name, items, told in (
            ("on one face", [slot("a", 0, 2.2), long], "on the face they share, they just touch"),
            ("from the far face", [slot("a", 0, 2.2, "-z", THROUGH), long],
             "which comes out on the face it is cut into (+z of p), just touch there"),
            ("blind, from the far face", [slot("a", 0, 2.2, "-z"), slot("c", 2, 6.13, depth=7)], None),
            ("square ends", [slot("a", 0, 2.2, "-z", THROUGH, "square"), slot("c", 2, 6.13, ends="square")], None),
            ("a tenth over it", [slot("a", 0, 2.2, "-z", THROUGH), slot("c", 1.9, 6.13)], None),
            ("a tenth clear of it", [slot("a", 0, 2.2, "-z", THROUGH), slot("c", 2.1, 6.13)], None),
        ):  # fmt: skip
            with self.subTest(name):
                found = said([BLOCK, *items])
                self.assertEqual(bool(found), told is not None, found)
                if told is not None:
                    self.assertIn(told, found[0])

    def test_what_is_on_a_side_that_is_gone(self) -> None:
        for name, on in (
            ("a boss", item("b", "boss", diameter=3, height=5, on=("p", "+y"), place={})),
            ("a hole", item("b", "hole", diameter=3, depth=5, on=("p", "+y"), place={})),
        ):
            with self.subTest(name):
                found = said([NARROW, on, HALF])
                self.assertTrue(found and "an edge that v rounds" in found[0], found)

    def test_a_rim_beside_an_end_rounded_away(self) -> None:
        # A hollowed rod's open end, all of it the round's of its rim: the pocket in it drafted first.
        items = [item("c", "cylinder", diameter=32.84, length=26.667), rounded("f", 3.333, "c", "both"),
                 item("p", "pocket", shape="circle", diameter=9, depth=8.9, on=("c", "+end"), place={}),
                 rounded("r", 1.5, "p", "top", bevel=True),
                 item("s", "shell", of="c", thickness=3.333, open=("+end",))]  # fmt: skip
        self.assertTrue(said(items))


@needs_occ
class BuiltTests(unittest.TestCase):
    def test_edges_rounded_to_half_a_blocks_width(self) -> None:
        top, bottom = rounded("t", 1, "p", "top"), rounded("c", 1, "p", "bottom", bevel=True)
        joint = rounded("j", 1, "p", "joint", "a")
        for name, items in (
            ("then its ends' edges", [NARROW, HALF, bottom, top]),
            ("its ends' edges first", [NARROW, bottom, top, HALF]),
            ("then its top's nearly to the middle", [NARROW, HALF, rounded("t", 4.5, "p", "top")]),
            ("a square one: a rod", [{**NARROW, "width": NARROW["length"]}, HALF, bottom, top]),
            ("hollowed, its rim too", [NARROW, HALF, HOLLOW, rounded("t", 0.5, "p", "top")]),
            ("a post, its top, them, its joint", [PLATE, POST, top, HALF, joint]),
            ("a post, them, its top, its joint", [PLATE, POST, HALF, top, joint]),
        ):
            with self.subTest(name):
                outcome, why = ending(items)
                self.assertEqual(outcome, "passed", why)

    def test_a_cones_end_bevelled_down_to_a_point(self) -> None:
        for name, base, long in (("shallow", 48, 30), ("steep", 12, 30)):
            cone = item("c", "cone", base_diameter=base, top_diameter=9.6, length=long)
            with self.subTest(name):
                outcome, why = ending([cone, rounded("b", 1, "c", "bottom", bevel=True),
                                       rounded("t", 4.8, "c", "top", bevel=True)])  # fmt: skip
                self.assertEqual(outcome, "passed", why)

    def test_a_bevelled_foots_joint_on_a_ball(self) -> None:
        ball = item("d", "sphere", diameter=30, portion="whole")
        post = item("p", "post", length=12.6, width=12.64, height=15.75, on=("d", "surface"),
                    place={"latitude": 48.3, "angle": 334.7})  # fmt: skip
        joint, upright = rounded("j", 5.04, "p", "joint", "d", bevel=True), rounded("v", 6, "p", "vertical", bevel=True)
        for name, items in (("the joint first", [joint, upright]), ("last", [upright, joint])):
            with self.subTest(name):
                outcome, why = ending([ball, post, *items])
                self.assertEqual(outcome, "passed", why)

    def test_a_standing_outlines_far_rim_a_cone_reaches_over(self) -> None:
        """Its side an arc, so OpenCascade's own bevel isn't the definition's, and a cone beside it over some of the
        bevel, so no ring can be taken from the part: taken from the outline's own tool."""
        dome = item("d", "sphere", diameter=30, portion="upper_half")
        turned = item("r", "revolution", on=("d", "-end"), place={"v": -1.84},
                      profile=outline((0, 0), (4.9, 0), (4.9, 5.2, -7.74, 2.6), (0, 5.2)))  # fmt: skip
        tube = item("t", "tube", outer_diameter=8.86, inner_diameter=5.88, length=4.56, on=("d", "-end"),
                    place={"v": -1.06})  # fmt: skip
        cone = item("c", "cone", base_diameter=1.87, top_diameter=1.31, length=2, on=("t", "+end"),
                    place={"u": -3.48, "v": -1.23})  # fmt: skip
        outcome, why = ending([dome, tube, turned, cone, rounded("b", 0.6, "r", "top", bevel=True)])
        self.assertEqual(outcome, "passed", why)

    def test_a_far_rim_on_a_ball(self) -> None:
        """So too where the outline stands on a ball, its foot carried into it."""
        ball = item("d", "sphere", diameter=30, portion="whole")
        turned = item("r", "revolution", on=("d", "surface"), place={"latitude": 40.0, "angle": 50.0},
                      profile=outline((0, 0), (4.9, 0), (4.9, 5.2, -7.74, 2.6), (0, 5.2)))  # fmt: skip
        beside = item("w", "cylinder", on=("d", "surface"), diameter=5, length=8, place={"latitude": 62.0, "angle": 50.0})
        for bevel in (False, True):
            with self.subTest(bevel=bevel):
                outcome, why = ending([ball, turned, beside, rounded("b", 0.6, "r", "top", bevel=bevel)])
                self.assertEqual(outcome, "passed", why)

    def test_upright_edges_bevelled_before_the_joints_round(self) -> None:
        """A post on a ball: its joint's round leaves mitres that run on smoothly into its upright edges, which no bevel
        goes without; and made first of all, their bevels leave nothing of the top's for its corners. So they are made
        after the top's and before the joint's round, whose surfaces OpenCascade holds as closely as the post."""
        ball = item("d", "sphere", diameter=53.333, portion="whole")
        post = item("p", "block", length=27.043, width=22.536, height=45, on=("d", "surface"),
                    place={"latitude": 73.7, "angle": 315.0})  # fmt: skip
        outcome, why = ending([ball, post, rounded("j", 5.634, "p", "joint", "d"), rounded("t", 10, "p", "top", bevel=True),
                               rounded("v", 2.77, "p", "vertical", bevel=True)])  # fmt: skip
        self.assertEqual(outcome, "passed", why)

    def test_a_cut_through_the_next_face_by_a_corner_left_open(self) -> None:
        """Where it comes out is within what two wide bevels' corner leaves open: the preview's depth is held to the
        depths the judge can't rule out."""
        block = item("p", "block", length=16.44, width=35, height=25)
        items = [block, rounded("t", 7.36, "p", "top", bevel=True), item("s", "shell", of="p", thickness=2.055, open=[]),
                 item("c", "slot", on=("p", "+x"), width=6.6, length=7.46, along="u", ends="round",
                      depth={"through_next": True, "from": {"assumed": "so"}}, place={"u": -3.09})]  # fmt: skip
        outcome, why = ending(items)
        self.assertEqual(outcome, "passed", why)

    def test_a_cut_on_the_line_of_an_outlines_edge(self) -> None:
        """Its point, asked what is under it, lies on an edge of what its face's item stands on: a point on no face, not
        a disc of no size; and one well on it goes on through both."""
        from forge_spec.items.checks._common import material_of_cut
        from forge_spec.placement import solve
        from v2_short import confirmed

        wedge = item("w", "extrusion", length=20, profile=outline((-6, -11), (6, -11), (6, 11)))
        boss = item("b", "cylinder", on=("w", "+end"), diameter=10, length=2)
        for v, deep in ((-11.0, 2.0), (-8.0, 22.0)):
            with self.subTest(v=v):
                spec = confirmed([wedge, {**boss, **item("b", "cylinder", place={"u": 2.0, "v": v})},
                                  item("c", "pocket", on=("b", "+end"), shape="hexagon", across_flats=2, depth=THROUGH)]).spec  # fmt: skip
                cut = next(i for i in spec.items if i.id == "c")
                self.assertAlmostEqual(material_of_cut(cut, solve(spec)) or 0.0, deep)

    def test_an_edge_bevelled_down_to_a_joints_round(self) -> None:
        dome = item("d", "sphere", diameter=32, portion="upper_half")
        post = item("p", "post", length=5.78, width=6.05, height=13.28, on=("d", "-end"),
                    place={"v": ("-v", 8.55, "edge")})  # fmt: skip
        outcome, why = ending([dome, post, rounded("j", 0.55, "p", "joint", "d"), rounded("t", 0.723, "p", "top", bevel=True),
                               rounded("v", 1.08, "p", "vertical", bevel=True)])  # fmt: skip
        self.assertEqual(outcome, "passed", why)

    def test_walls_that_meet_and_part_at_a_corner(self) -> None:
        for name, items in (
            ("square ends", [slot("a", 0, 2.2, "-z", THROUGH, "square"), slot("c", 2, 6.13, ends="square")]),
            ("a tenth over it", [slot("a", 0, 2.2, "-z", THROUGH), slot("c", 1.9, 6.13)]),
        ):
            with self.subTest(name):
                self.assertEqual(ending([BLOCK, *items])[0], "passed")

    def test_a_rounded_top_with_no_room_beside_bevelled_edges(self) -> None:
        post = item("b", "post", length=9, width=15.848, height=17, on=("p", "+z"), place={"turn": 45})
        items = [item("p", "block", length=40, width=40, height=10), post,
                 item("t", "fillet", radius=4.43, edges=("b", "top")),
                 item("v", "chamfer", size=4, edges=("b", "vertical")),
                 item("s", "boss", diameter=2, height=2, on=("p", "+z"), place={"u": 17})]  # fmt: skip
        outcome, why = ending(items)
        self.assertEqual(outcome, "said", why)
        self.assertIn("t has no room", why)


if __name__ == "__main__":
    unittest.main()

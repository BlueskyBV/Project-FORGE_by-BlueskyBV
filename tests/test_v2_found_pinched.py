"""V2: ordinary parts a fuzz found held, refused or never said for what only touches in them, or all but does, and for the
ways tried to make them (V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fifth part).

- Said: four holes through a ball, each round's edge touching the next's at a
  point of the ball; a cone whose base only touches a turned part's side; a
  ball a pocket cuts right through, whatever is cut after it.
- Built: a hole whose end, a cone's side and an end across it all but meet at
  one point; a rib's upright edges rounded after its joint, by a way tried
  only once its judge held another.
- Judged: an outline's side both its corners' rounds take all of.
- The corners of a shape whose faces make more than one fan, and those that
  don't.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from v2_occ import needs_occ
from v2_short import (
    THROUGH,
    THROUGH_ALL,
    THROUGH_NEXT,
    confirmed,
    ending,
    item,
    outline,
)

CENTRED = {"centred": {"assumed": "so"}}


def around(count: int) -> dict[str, Any]:
    return {"circle": {"count": {"count": count, "from": {"assumed": "so"}}}}


BALL = item("b", "sphere", diameter=40, portion="whole")
#: Four holes a ball's radius across, 30 degrees up it: each one's edge touches the opposite one's, at the ball's middle.
HOLES = item("h", "hole", on=("b", "surface"), diameter=20, depth=THROUGH_ALL,
             place={"latitude": 30.0, "angle": 100.0, "pattern": around(4)})  # fmt: skip


@needs_occ
class SaidTests(unittest.TestCase):
    def says(self, told: str, *items: dict[str, Any]) -> None:
        outcome, why = ending(list(items))
        self.assertEqual(outcome, "said", why)
        self.assertIn(told, why)

    def test_holes_touching_at_a_point_of_a_ball(self) -> None:
        self.says("two faces of h only touch at a point, at (", BALL, HOLES)

    def test_a_cone_that_only_touches_a_side_it_stands_on(self) -> None:
        cup = item("r", "revolution", profile=outline((0, 0), (20, 0), (20, 30), (12, 50), (0, 50)))
        cone = item("c", "cone", base_diameter=40, top_diameter=28, length=50, at=(20, 0, 0), turns=(("y", 90),))
        self.says("c doesn't meet what it is joined to: it only touches the part", cup, cone)

    def test_a_ball_a_pocket_cuts_right_through(self) -> None:
        ball = item("b", "sphere", diameter=4, portion="whole")
        slots = item("p", "pocket", on=("b", "surface"), shape="rectangle", length=2.24, width=0.5, depth=THROUGH,
                     place={"latitude": 0.0, "angle": 315.0, "pattern": around(3)})  # fmt: skip
        holes = item("h", "hole", on=("b", "surface"), diameter=1.68, countersink=(2.5, 100), depth=THROUGH_ALL,
                     place={"latitude": 0.0, "angle": 300.0, "pattern": around(4)})  # fmt: skip
        found = v2_fuzz.ends([ball, slots, holes])
        self.assertEqual(found["outcome"], "said", found)
        self.assertIn("p would cut a piece of b off the part: as drafted it comes apart into 2 pieces", found["why"][0])
        # At the pocket, not at the holes OpenCascade makes only loosely after it (sixty-four builds, seven minutes).
        self.assertLess(found["seconds"]["build"], 120.0)


@needs_occ
class BuiltTests(unittest.TestCase):
    def passes(self, *items: dict[str, Any], files: bool = False) -> None:
        found = v2_fuzz.ends(list(items), files=files)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_three_faces_that_all_but_meet_at_a_point(self) -> None:
        # Its files too: the edge between them is a hundred thousandth of a millimetre long.
        barrel = item("r", "revolution", axis="x",
                      profile=outline((0, 0), (4, 0), (4, 4, -1.63, 2), (0, 4)))  # fmt: skip
        cone = item("c", "cone", base_diameter=6.32, top_diameter=0, length=5, at=(0, 0, 0), turns=(("z", 45),))
        self.passes(barrel, cone, item("h", "hole", on=("c", "side"), diameter=1.5, depth=THROUGH_NEXT,
                                       place={"angle": 45.2, "z": CENTRED}), files=True)  # fmt: skip

    def test_a_ribs_upright_edges_after_its_joint(self) -> None:
        ball = item("b", "sphere", diameter=8, portion="whole")
        rib = item("r", "rib", length=3.733, thickness=1, height=3, along="z", on=("b", "surface"),
                   place={"latitude": 0.0, "angle": 0.0})  # fmt: skip
        self.passes(ball, rib, item("j", "fillet", radius=0.4, edges=("r", "joint", "b")),
                    item("t", "chamfer", size=0.2, edges=("r", "top")),
                    item("u", "fillet", radius=0.1, edges=("r", "vertical")))  # fmt: skip

    def test_a_side_its_corners_rounds_take_all_of(self) -> None:
        # The oracle of it alone: a side 6 mm long between two corners rounded 3 mm, each way they turn.
        cross = item("e", "extrusion", length=40, profile=outline(
            (-4, -16), (4, -16), (4, -9.6), (10, -9.6), (10, 9.6), (4, 9.6), (4, 16), (-4, 16), (-4, 9.6), (-10, 9.6),
            (-10, -9.6), (-4, -9.6)))  # fmt: skip
        self.passes(cross, item("f", "fillet", radius=3, edges=("e", "top")),
                    item("c", "chamfer", size=3, edges=("e", "bottom")))  # fmt: skip


@needs_occ
class FansTests(unittest.TestCase):
    def corners(self, *items: dict[str, Any]) -> list[tuple[float, ...]]:
        from forge_occ.fans import corners_in_pieces
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from OCP.BRep import BRep_Tool

        built = build_plan(plan(confirmed(list(items)))).result
        assert built is not None
        found = [BRep_Tool.Pnt_s(v) for v in corners_in_pieces(built.shape)]
        return sorted((round(p.X(), 3) + 0.0, round(p.Y(), 3) + 0.0, round(p.Z(), 3) + 0.0) for p in found)

    def test_where_a_face_comes_to_a_corner_twice(self) -> None:
        # The ball's face is on both sides of where two holes' edges touch: its faces are all joined there, and it is two.
        found = self.corners(BALL, HOLES)
        self.assertEqual(len(found), 4)
        self.assertEqual({p[2] for p in found}, {20.0})

    def test_a_sound_part_has_none(self) -> None:
        plate = item("p", "block", length=30, width=20, height=5)
        sound = (
            [plate, item("k", "boss", diameter=10, height=4, on=("p", "+z"), place={"u": 10})],  # its foot touches an edge
            [plate, item("k", "boss", diameter=10, height=4, on=("p", "+z"), place={"u": 10, "v": 5})],  # and two
            [item("c", "cone", base_diameter=20, top_diameter=0, length=20)],
            [item("b", "sphere", diameter=20, portion="whole")],
            [item("t", "tube", outer_diameter=20, inner_diameter=10, length=20)],
        )
        for items in sound:
            with self.subTest(items=[i["kind"] for i in items]):
                self.assertEqual(self.corners(*items), [])


if __name__ == "__main__":
    unittest.main()

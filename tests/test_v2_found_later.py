"""V2: more parts a fuzz found held, refused or crashed though sound, or not said, each cut down to what made it so
(V2-stage4b-0c.md 3.5, revision 28, step 4's eightieth part; the faults of its seeds 8000 to 10000).

- A hole leaning in a boss on a rib on a tube's end: the same material under
  the boss through both, in the judge as in the spec.
- A pocket through the next face, its wall flush with what its post stands on;
  a wall thinner than the judge steps in.
- A hollow in a body turned at its own place, and one that takes the face
  another body's length ends at.
- A tab on the side of a tube turned: one axis, written twice.
- A bevel of a dome's rim beside a block over some of it; a block's upright
  edges bevelled where a bar comes out of its side; a round pocket's floor
  bevelled to a point; a rod's joint with a dome another dome covers some of;
  one made before a hollow the rod stands through.
- Two crossing holes that only touch, at a point.
- A hole out through everything from a face of a body turned at its own place.
- The rim of a hole across a threaded rod, rounded.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import SO, THROUGH, THROUGH_ALL, confirmed, ending, item, said, ways


class ToldTests(unittest.TestCase):
    """What needs no kernel."""

    def test_the_same_material_through_two_hosts(self) -> None:
        from forge_checks.place import place

        placed = place(confirmed([
            item("a", "tube", outer_diameter=21.5, inner_diameter=13.4, length=26),
            item("r", "rib", length=1.8, thickness=0.6, height=2, along="u", on=("a", "+end"), place={"u": -8.7}),
            item("b", "boss", diameter=0.3, height=0.3, on=("r", "+z"))]).spec)  # fmt: skip
        self.assertAlmostEqual(placed.face(("b", 0, "+end")).same_under, 28.3, places=9)
        # Over a block that overhangs the tube's end, it isn't the same under all of it.
        placed = place(confirmed([
            item("a", "tube", outer_diameter=21.5, inner_diameter=13.4, length=26),
            item("r", "block", length=6, width=0.6, height=2, on=("a", "+end"), place={"u": -8.7}),
            item("b", "boss", diameter=0.3, height=0.3, on=("r", "+z"))]).spec)  # fmt: skip
        self.assertIsNone(placed.face(("b", 0, "+end")).same_under)

    def test_numbers_are_written_as_closely_as_held(self) -> None:
        from forge_plan.write import direction, point

        third, far = 1.0 / 3.0**0.5, 12.3 + 1.0 / 3.0
        self.assertEqual(direction((third, third, third))["vector"], [round(third, 15)] * 3)
        self.assertEqual(point((far, 0.1 + 0.2, 0.0))["vector"], [far, 0.3, 0.0])

    def test_a_rim_rounded_after_its_thread(self) -> None:
        def rod(first: str, last: str, **thread: object) -> list[dict[str, object]]:
            made = {"t": item("t", "thread", of="a", designation="M8", hand="right", **thread),
                    "f": item("f", "fillet", radius=0.4, edges=("h", "top"))}  # fmt: skip
            return [item("a", "cylinder", diameter=8, length=27),
                    item("h", "hole", on=("a", "side"), diameter=2.4, depth=3, place={"angle": 30.0, "z": -3.0}),
                    made[first], made[last]]  # fmt: skip

        self.assertIn("f rounds the rim of h in a's side where t threads it, but comes after the thread",
                      said(rod("t", "f"))[0])  # fmt: skip
        self.assertEqual(said(rod("f", "t")), [])
        self.assertEqual(said(rod("t", "f", length=10)), [])  # below where it is threaded


    def test_a_joint_that_runs_into_a_bevelled_rim(self) -> None:
        for host, face, which in (
                (item("a", "tube", outer_diameter=15, inner_diameter=8.5, length=16), "-end", "outer"),
                (item("a", "cylinder", diameter=15, length=16), "-end", "bottom"),
                (item("a", "block", length=15, width=15, height=16), "-z", "bottom")):  # fmt: skip
            def part(u: float, host: dict[str, object] = host, face: str = face,
                     which: str = which) -> list[dict[str, object]]:  # fmt: skip
                return [host, item("c", "chamfer", size=0.9, edges=("a", which)),
                        item("r", "rib", length=2.7, thickness=0.852, height=1.62, along="v", on=("a", face), place={"u": u}),
                        item("f", "chamfer", size=0.28, edges=("r", "joint", "a"))]  # fmt: skip

            with self.subTest(host["kind"]):
                self.assertIn(f"is within 0.28 mm of where c's chamfer of a's {which} edges starts", said(part(-5.95))[0])
                self.assertEqual(said(part(-5.7)), [])

    def test_a_countersink_hardly_wider_than_its_hole(self) -> None:
        def hole(**wider: tuple[float, float]) -> list[dict[str, object]]:
            return [item("a", "block", length=20, width=20, height=5),
                    item("h", "hole", on=("a", "+z"), diameter=2, depth=THROUGH, **wider)]  # fmt: skip

        for wider in ({"countersink": (2.01, 120.0)}, {"counterbore": (2.01, 1.0)}):
            self.assertIn("too little to make or to measure", said(hole(**wider))[0])
        self.assertEqual(said(hole(countersink=(2.02, 90.0))), [])


@needs_occ
class FoundLaterTests(unittest.TestCase):
    def assertPasses(self, items: list[dict[str, object]]) -> None:  # noqa: N802 - unittest's way
        self.assertEqual(ending(items), ("passed", ""))

    def test_a_hole_leaning_through_what_stands(self) -> None:
        self.assertPasses([
            item("a", "tube", outer_diameter=21.5, inner_diameter=13.35, length=26.667),
            item("r", "rib", length=1.782, thickness=0.535, height=1.96, along="u", on=("a", "+end"),
                 place={"u": -8.694, "v": -0.81}),
            item("b", "boss", diameter=0.214, height=0.3, on=("r", "+z")),
            item("h", "hole", on=("b", "+end"), diameter=0.05, depth=5.785, tilt=15, tilt_towards="-v")])  # fmt: skip

    def test_a_cut_flush_with_what_its_body_stands_on(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=12, length=10),
            item("p", "post", length=1.6, width=4.3, height=1, on=("a", "+end"), place={"u": -1.5, "v": 0.1}),
            item("c", "pocket", shape="rectangle", on=("p", "+y"), length=1, width=1,
                 depth={"through_next": True, "from": SO})])  # fmt: skip

    def test_a_wall_thinner_than_a_step(self) -> None:
        self.assertPasses([
            item("a", "block", length=20, width=10, height=10),
            item("p", "pocket", shape="rectangle", on=("a", "+z"), length=5, width=4, depth=6, place={"u": -7.46}),
            item("s", "slot", on=("a", "-x"), width=2, length=3, along="y", ends="square",
                 depth={"through_next": True, "from": SO})])  # fmt: skip

    def test_a_hollow_in_a_turned_body(self) -> None:
        plate = item("a", "block", length=60, width=60, height=10)
        for kind, sizes, opened in (("cylinder", {"diameter": 20, "length": 24}, ("+end",)),
                                    ("cone", {"base_diameter": 24, "top_diameter": 14, "length": 24}, ("+end",)),
                                    ("sphere", {"diameter": 26, "portion": "whole"}, ())):  # fmt: skip
            with self.subTest(kind):
                self.assertPasses([plate, item("b", kind, at=(5.0, 3.0, 12.0), turns=(("x", 35.0),), **sizes),
                                   item("s", "shell", of="b", thickness=2, open=opened)])  # fmt: skip
        with self.subTest("a ring, its axis along another's"):
            self.assertPasses([
                item("a", "block", length=10, width=10, height=10),
                item("b", "cylinder", diameter=18, length=4.5, at=(8.13, 0.0, 5.0), turns=(("x", 45.0), ("y", 90.0))),
                item("s", "shell", of="b", thickness=0.48, open=("+end", "-end"))])  # fmt: skip

    def test_a_hollow_that_takes_another_s_end(self) -> None:
        self.assertPasses([
            item("a", "cone", base_diameter=20, top_diameter=30, length=30),
            item("b", "cone", base_diameter=32.37, top_diameter=20.71, length=13.333, at=(0.0, 0.0, 0.0)),
            item("s", "shell", of="b", thickness=3.333, open=("-end",))])  # fmt: skip

    def test_a_tab_on_a_tube_turned(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=40, length=35),
            item("b", "tube", outer_diameter=39.09, inner_diameter=27.56, length=20, at=(0.0, -2.72, 0.0),
                 turns=(("x", -145.9), ("y", 35.1))),
            item("t", "tab", length=5, width=10, thickness=4, thickness_along="x", end="round", on=("b", "side"),
                 place={"angle": 120.0, "z": 1.44})])  # fmt: skip

    def test_a_dome_s_rim_beside_a_block(self) -> None:
        items = [item("a", "sphere", diameter=35, portion="upper_half"),
                 item("b", "block", length=25.41, width=26.8, height=24.8, at=(0.0, -12.22, 0.0)),
                 item("f", "chamfer", size=2.188, edges=("a", "bottom"))]  # fmt: skip
        found = list(ways(items, "f"))
        self.assertLess(found.index("turned early"), found.index("turned"))  # the ring that would run into it, last
        self.assertPasses(items)

    def test_upright_edges_where_a_bar_comes_out(self) -> None:
        self.assertPasses([
            item("a", "block", length=20, width=18, height=16),
            item("f", "fillet", radius=5.96, edges=("a", "top")),
            item("c", "chamfer", size=7.53, edges=("a", "vertical")),
            item("b", "block", length=16, width=8, height=4, at=(5.0, -0.5, 2.22))])  # fmt: skip

    def test_a_floor_bevelled_to_a_point(self) -> None:
        items = [item("a", "block", length=10, width=10, height=6),
                 item("p", "pocket", shape="circle", on=("a", "+z"), diameter=2, depth=3),
                 item("f", "chamfer", size=1, edges=("p", "bottom"))]  # fmt: skip
        self.assertTrue(ways(items, "f")["floor_turned"])
        self.assertPasses(items)

    def test_a_joint_another_body_covers_some_of(self) -> None:
        items = [item("a", "sphere", diameter=33.89, portion="upper_half"),
                 item("b", "sphere", diameter=26.667, portion="upper_half", at=(5.17, -6.37, 8.01)),
                 item("c", "cylinder", diameter=8.37, length=36.62, on=("a", "surface"),
                      place={"latitude": 45.0, "angle": 245.7}),
                 item("f", "chamfer", size=3.52, edges=("c", "joint", "a"))]  # fmt: skip
        self.assertTrue(ways(items, "f")["first of all"])
        self.assertPasses(items)

    def test_a_joint_made_before_the_hollow_its_rod_stands_through(self) -> None:
        # The rod is joined after the block beside it is hollowed, so it fills what it takes of the hollow; its joint made
        # first of all, the hollow then cut the rod away there.
        items = [item("a", "tube", outer_diameter=35, inner_diameter=17.55, length=40, axis="y"),
                 item("r", "cylinder", diameter=1.433, length=5.346, on=("a", "side"), place={"angle": 130.4}),
                 item("b", "block", length=0.64, width=1.388, height=1.08, on=("r", "side"), place={"angle": 90.0}),
                 item("h", "shell", of="b", thickness=0.13, open=()),
                 item("p", "cylinder", diameter=1.059, length=1.5, on=("r", "side"), place={"angle": 100.1}),
                 item("f", "chamfer", size=0.212, edges=("p", "joint", "r"))]  # fmt: skip
        self.assertTrue(ways(items, "f")["first of all"])
        self.assertPasses(items)

    def test_a_rod_a_round_cuts_off(self) -> None:
        # A rod that meets a dome only where its rim's round takes the dome away: OpenCascade's fillet drops the rod
        # without a word, and the ways that keep it leave two solids.
        outcome, why = ending([
            item("a", "sphere", diameter=38.02, portion="upper_half"),
            item("f", "fillet", radius=7.604, edges=("a", "bottom")),
            item("c", "cylinder", diameter=9, length=13, at=(18.62, -1.44, 10.72))])  # fmt: skip
        self.assertEqual(outcome, "said", why)
        self.assertRegex(why, "f would cut c .*off the part: as drafted it comes apart into 2 pieces")

    def test_what_a_rounding_takes(self) -> None:
        # Where a bar comes through the corner a block's upright edge is rounded: what the block's own tool loses.
        items = [item("a", "block", length=20, width=20, height=20),
                 item("f", "fillet", radius=4, edges=("a", "vertical")),
                 item("b", "block", length=10, width=4, height=6, at=(10.0, 7.5, 5.0))]  # fmt: skip
        self.assertTrue(ways(items, "f")["what_it_takes"])

    def test_two_holes_that_only_touch(self) -> None:
        # 15.625 mm between their axes, square to each other: their radii's sum.
        outcome, why = ending([
            item("a", "block", length=40, width=40, height=41.56),
            item("g", "hole", on=("a", "+y"), diameter=20, depth=THROUGH, place={"u": 8.3, "v": -6.4}),
            item("h", "hole", on=("a", "+x"), diameter=11.25, depth=THROUGH, place={"v": 9.225})])  # fmt: skip
        self.assertEqual(outcome, "said", why)
        self.assertIn("g and h only touch at a point, at (8.3, 0, 24.38)", why)

    def test_out_through_everything_from_a_turned_body(self) -> None:
        # Out of a slanting rod's end, and on through a tower it faces.
        self.assertPasses([
            item("a", "block", length=60, width=40, height=10),
            item("t", "block", length=10, width=40, height=60, at=(-20.0, 0.0, 0.0)),
            item("b", "cylinder", diameter=10, length=20, at=(5.0, 0.0, 22.0), turns=(("y", 135.0),)),
            item("h", "hole", on=("b", "-end"), diameter=4, depth=3, second=THROUGH_ALL)])  # fmt: skip

    def test_a_rim_on_a_thread(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=8, length=16),
            item("h", "hole", on=("a", "side"), diameter=2.4, depth=THROUGH, place={"angle": 215.3}),
            item("f", "fillet", radius=0.4, edges=("h", "top")),
            item("t", "thread", of="a", designation="M8", hand="right")])  # fmt: skip


if __name__ == "__main__":
    unittest.main()

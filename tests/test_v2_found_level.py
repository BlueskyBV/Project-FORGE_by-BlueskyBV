"""V2: more parts a fuzz found held, refused or crashed though sound, or not said, each cut down to what made it so
(V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-eighth part; the faults of its seeds 402000 to 406000 and of the
kept drafts' files, as Forge's own reader reads them).

Level with one another:

- A hole through a cup's side whose lowest line is its floor's: the two edges
  touch, and OpenCascade's mesher leaves the cup's wall without a triangle.
- A half ball on a cone's end whose rounded edge comes down 2e-5 mm from it.
- A hexagonal pocket's flat in the block's own side.
- A post on a rod's side level with the rod's end, and a round-ended tab level
  with its block's side, their joints bevelled.
- Slots side by side, each as wide as they are apart.
- A block, all its edges rounded and hollowed, standing on a cone's base.

What was in the way of what was looked for:

- A hole's rim bevelled 4 mm, and its depth from the face round that.
- Holes all round a rod where its thread starts, their rims rounded.
- A pocket's walls 0.001 mm wide between their rounded corners.
- A hollowed block's bottom's edges and then its upright ones rounded.
- A countersink 0.014 mm along its slant.

And said now:

- A ball that only touches a shaft, a rod that only touches a block's side.
- Holes side by side, and what a slot across them leaves between them.
- A joint's round with no room on a rod's end, the thread cut after it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from v2_occ import needs_occ
from v2_short import (
    SO,
    THROUGH,
    THROUGH_ALL,
    THROUGH_NEXT,
    confirmed,
    ending,
    item,
    outline,
)

ROW = lambda axis, count, pitch: {"row": {"axis": {"choose": axis, "from": SO}, "count": {"count": count, "from": SO},  # noqa: E731
                                          "pitch": {"value": pitch, "unit": "mm", "from": SO}}}  # fmt: skip


@needs_occ
class LevelTests(unittest.TestCase):
    def assertPasses(self, *items: dict[str, object], files: bool = False) -> None:  # noqa: N802 - unittest's way
        found = v2_fuzz.ends(list(items), files=files)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_a_hole_level_with_a_cups_floor(self) -> None:
        self.assertPasses(
            item("c", "cylinder", diameter=10, length=10),
            item("s", "shell", of="c", thickness=2, open=("+end",)),
            item("h", "hole", on=("c", "side"), diameter=4, depth=THROUGH_NEXT, place={"angle": 300.0, "z": ("+z", 6, "centre")}),
            files=True)  # fmt: skip

    def test_a_half_ball_by_an_edge_rounded_up_to_it(self) -> None:
        self.assertPasses(
            item("c", "cone", base_diameter=10, top_diameter=3.333, length=8),
            item("f", "fillet", radius=1.5, edges=("c", "both")),
            item("b", "sphere", diameter=1, portion="upper_half", on=("c", "+end"), place={"u": ("-u", 1, "edge")}),
            item("p", "pocket", shape="circle", on=("b", "surface"), diameter=0.5, depth=0.125,
                 place={"latitude": 45.0, "angle": 180.0}),
            files=True)  # fmt: skip

    def test_a_hexagon_s_flat_in_the_side(self) -> None:
        # Its flats are across its second axis: one in the block's own side, 3 mm from its middle.
        self.assertPasses(
            item("a", "block", length=10, width=6, height=8),
            item("p", "pocket", shape="hexagon", across_flats=4, on=("a", "+z"), depth=3, place={"v": 1}))  # fmt: skip

    def test_joints_level_with_an_edge(self) -> None:
        self.assertPasses(
            item("c", "cylinder", diameter=20, length=10),
            item("p", "post", length=3.333, width=2, height=4, on=("c", "side"), place={"angle": 300.0, "z": -4}),
            item("j", "chamfer", size=0.8, edges=("p", "joint", "c")))  # fmt: skip
        self.assertPasses(
            item("a", "block", length=6, width=4, height=3.296),
            item("t", "tab", length=3, width=2, thickness=1, thickness_along="v", end="round", on=("a", "+y"),
                 place={"u": ("+u", 1, "centre")}),
            item("j", "chamfer", size=0.4, edges=("t", "joint", "a")))  # fmt: skip

    def test_slots_side_by_side(self) -> None:
        self.assertPasses(
            item("a", "block", length=6, width=6, height=12),
            item("h", "shell", of="a", thickness=1.5, open=("+x",)),
            item("b", "boss", diameter=2, height=1, on=("a", "inner +z"), place={}),
            item("s", "slot", on=("b", "side"), width=0.2, length=0.4, along="y", ends="round", depth=1,
                 place={"angle": 100.0, "pattern": ROW("z", 3, 0.2)}))  # fmt: skip

    def test_a_rounded_hollow_block_on_a_cone(self) -> None:
        self.assertPasses(
            item("a", "block", length=12, width=20, height=8),
            item("f", "fillet", radius=2, edges=("a", "all")),
            item("s", "shell", of="a", thickness=0.6, open=()),
            item("c", "cone", base_diameter=30, top_diameter=24, length=6, at=(0, 0, 0), turns=[("y", 180)]))  # fmt: skip


@needs_occ
class InTheWayTests(unittest.TestCase):
    assertPasses = LevelTests.assertPasses  # noqa: N815 - unittest's way

    def test_a_depth_from_past_a_wide_bevel(self) -> None:
        self.assertPasses(
            item("e", "extrusion", length=30, profile=outline((-7.5, -13.33), (7.5, -13.33), (15, 0), (7.5, 13.33), (-7.5, 13.33), (-15, 0))),
            item("h", "hole", on=("e", "+end"), diameter=15, depth=14, place={}),
            item("b", "chamfer", size=4, edges=("h", "top")), files=True)  # fmt: skip

    def test_walls_of_no_width(self) -> None:
        from forge_checks.judge import Judge

        items = [item("a", "block", length=20, width=20, height=10),
                 item("p", "pocket", shape="rectangle", on=("a", "+z"), length=4.667, width=10, corner_radius=2.333, depth=5, place={}),
                 item("f", "fillet", radius=1, edges=("p", "bottom"))]  # fmt: skip
        resolution = Judge.of(confirmed(items).spec).suite.resolution
        self.assertGreater(min([resolution.radius, *(r for _, r in resolution.finer)]), 0.1)
        self.assertPasses(*items)

    def test_a_hollowed_block_s_bottom_and_upright_edges(self) -> None:
        self.assertPasses(
            item("a", "block", length=10, width=20, height=10),
            item("b", "fillet", radius=1, edges=("a", "bottom")),
            item("s", "shell", of="a", thickness=3, open=("+y", "-z")),
            item("f", "fillet", radius=1, edges=("a", "vertical")))  # fmt: skip

    def test_a_countersink_of_no_length_to_speak_of(self) -> None:
        self.assertPasses(
            item("a", "tube", outer_diameter=3, inner_diameter=2.4, length=12),
            item("h", "hole", on=("a", "-end"), diameter=0.1, countersink=(0.125, 120.0), depth=THROUGH_NEXT, place={"u": 1.35}),
            files=True)  # fmt: skip

    def test_holes_where_a_thread_starts(self) -> None:
        from forge_checks.judge import Judge

        ring = {"circle": {"count": {"count": 5, "from": SO}}}
        items = [item("c", "cylinder", diameter=10, length=20),
                 item("s", "shell", of="c", thickness=2, open=("+end", "-end")),
                 item("h", "hole", on=("c", "side"), diameter=2.333, depth=THROUGH_ALL, place={"angle": 300.0, "pattern": ring}),
                 item("t", "thread", of="c", designation="M10", hand="right", length=10)]  # fmt: skip
        length = lambda items: [c.id for c in Judge.of(confirmed(items).spec).suite.checks if c.id == "t/length/0"]  # noqa: E731
        self.assertEqual(length(items), ["t/length/0"])  # (between the holes)
        rims = item("f", "fillet", radius=0.5, edges=("h", "top"))
        self.assertEqual(length([*items[:3], rims, items[3]]), [])  # their rims' rounds, where no one knows


@needs_occ
class ToldTests(unittest.TestCase):
    def test_what_only_touches(self) -> None:
        shaft = item("s", "cylinder", diameter=40, length=60)
        ball = item("b", "sphere", diameter=40, portion="whole", at=(0, -40, 0))
        beside = item("r", "cylinder", diameter=5, length=20, at=(-10, 0, 10))
        for items in ([shaft, ball], [item("s", "block", length=15, width=15, height=12), beside]):
            outcome, why = ending(items)
            self.assertEqual(outcome, "said", why)
            self.assertIn("it only touches the part made before it", why)

    def test_what_is_left_between_holes_side_by_side(self) -> None:
        outcome, why = ending([
            item("a", "block", length=20, width=30, height=50),
            item("b", "boss", diameter=13.333, height=10, on=("a", "-y"), place={}),
            item("h", "hole", on=("b", "side"), diameter=2, depth=8, place={"angle": 120.0, "pattern": ROW("y", 4, 2)}),
            item("s", "slot", on=("b", "+end"), width=2, length=4, along="u", ends="square", depth=THROUGH_ALL, place={"v": -2}),
            item("d", "hole", on=("b", "+end"), diameter=6, depth=THROUGH, place={"v": ("+v", 5, "centre")}, start=3.769)])  # fmt: skip
        self.assertEqual(outcome, "said", why)

    def test_no_room_that_a_thread_takes(self) -> None:
        outcome, why = ending([
            item("c", "cylinder", diameter=20, length=20, axis="y"),
            item("t", "thread", of="c", designation="M20", hand="left"),
            item("b", "block", length=15, width=15, height=5.654, on=("c", "-end"), place={"u": 2, "v": -2}),
            item("f", "fillet", radius=0.5, edges=("b", "joint", "c"))])  # fmt: skip
        self.assertEqual(outcome, "said", why)
        self.assertIn("f has no room", why)


if __name__ == "__main__":
    unittest.main()

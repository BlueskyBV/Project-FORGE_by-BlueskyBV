"""V2: more parts a fuzz found held, refused or crashed though sound, or not said, each cut down to what made it so
(V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-first part; the faults of its seeds 10000 to 15000).

- A hollow box, its upright edges rounded and then those round its bottom; one
  rounded all over: the ball of the corner, and one void.
- A block bevelled round its top, then its upright edges, then its bottom.
- A rod in a block exactly as wide; a hole a billionth of its part.
- A bevelled joint of a sharp-cornered foot on a ball or a rod; one that runs
  past a dome's rim; one whose bevels never meet at the foot's corner.
- A joint's bevel across a thin rib's foot from a hole.
- A hole through the floor of a pocket turned in its face, by another face.
- A thread past the rounded rim of a hole; one that cuts into a boss's second
  length.
- What is cut into a face turned in its plane, or letters turned on one, within
  a rounding's reach of its edge.
- Upright and far edges bevelled at once, on a ball: OpenCascade made none of
  it; Forge's own stops at the ball.
- A ball in a block exactly as wide: a speck of it left on the block's side.
- Letters over the mouth of a slanted hole, held by the second kernel.
- A hole whose wall just touches a round one's: asked about.
- Three ribs in a circle 0.75 mm across, whose angles a mesh told too coarsely.
- A ball five cuts cross, whose STEP reads back another part but where its seam
  lies elsewhere.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import (
    SO,
    THROUGH,
    THROUGH_ALL,
    confirmed,
    ending,
    item,
    outline,
    said,
    value,
    ways,
)

BOX = item("a", "block", length=20, width=16, height=24)
UPRIGHT = item("u", "fillet", radius=4, edges=("a", "vertical"))
PLATE = item("p", "block", length=60, width=60, height=10)
BALL = item("d", "sphere", diameter=40, portion="whole")
DOME = item("d", "sphere", diameter=40, portion="upper_half")
ROD = item("d", "cylinder", diameter=40, length=60)


def edges(name: str, size: float, bevel: bool, *of: str) -> dict[str, Any]:
    kind, field = ("chamfer", "size") if bevel else ("fillet", "radius")
    return item(name, kind, edges=of, **{field: size})


def on_dome(length: float, size: float) -> list[dict[str, Any]]:
    foot = item("b", "block", length=length, width=12, height=10, on=("d", "surface"), place={"latitude": 90})
    return [DOME, foot, edges("j", size, True, "b", "joint", "d")]


class ToldTests(unittest.TestCase):
    """What needs no kernel."""

    def test_the_ball_of_a_corner(self) -> None:
        import numpy as np
        from forge_checks.csg import bound
        from forge_checks.rounds import RoundCorner

        corner = RoundCorner((0.0, 0.0, 0.0), ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
                             ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 4.0, (4.0, 4.0, 4.0), (4.0, 4.0, 4.0))  # fmt: skip
        taken = corner.node()
        self.assertEqual((taken.lo, taken.hi), ((0.0, 0.0, 0.0), (4.0, 4.0, 4.0)))
        near, wall = corner.reach(1.0, (1.0, 1.0, 1.0)), corner.reach(1.0, (3.0, 1.0, 1.0))

        def within(node: Any, *points: tuple[float, float, float]) -> list[bool]:
            return [bool(x) for x in bound(node, np.array(points)) < 0.0]

        inwards = [4.0 - r / 3**0.5 for r in (4.5, 3.5, 2.5)]
        self.assertEqual(within(near, *((x, x, x) for x in inwards)), [True, True, False])
        self.assertEqual(within(wall, (2.5, 4.0, 4.0)), [True])  # that face's thicker wall
        self.assertEqual(within(near, (2.5, 4.0, 4.0)), [False])

    def test_three_walls_that_meet_at_a_small_angle(self) -> None:
        """Two holes side by side that all but touch, in a flat face: the tip of what is left between them."""
        import numpy as np
        from forge_checks.oracle import Patch, _corner_steeply  # noqa: F401

        class Rod:
            def __init__(self, x: float, r: float) -> None:
                self.x, self.r = x, r

            def foot(self, p: Any) -> Any:
                off = np.array([p[0] - self.x, p[1], 0.0])
                return np.array([self.x, 0.0, p[2]]) + off * self.r / float(np.sqrt((off * off).sum()))

        class Flat:
            def foot(self, p: Any) -> Any:
                return np.array([p[0], p[1], 0.0])

        # Two rods 6 mm across, 5.99 mm apart: they cross 0.17 mm to either side, at a few degrees.
        high = float(np.sqrt(3.0**2 - 2.995**2))
        found = _corner_steeply([Rod(-2.995, 3.0), Rod(2.995, 3.0), Flat()], np.array([0.01, 0.2, 0.01]))
        self.assertIsNotNone(found)
        self.assertLess(float(np.abs(found - np.array([0.0, high, 0.0])).max()), 1e-9)
        self.assertIsNone(_corner_steeply([Flat(), Flat(), Rod(0.0, 1.0)], np.array([1.0, 0.0, 0.0])))

    def test_what_a_step_is_made_of(self) -> None:
        from forge_plan.write import Chain

        steps = [{"id": "a"}, {"id": "b", "inputs": ("a",)}, {"id": "c"}, {"id": "d", "inputs": ("b", "c")}, {"id": "e"}]
        chain = Chain(steps=steps)
        self.assertEqual(chain.made_of("d"), {"a", "b", "c", "d"})
        self.assertEqual(chain.made_of("e"), {"e"})

    def test_bevels_that_never_meet(self) -> None:
        self.assertIn("they never meet at its foot's corner", said(on_dome(36, 2))[0])
        self.assertEqual(said(on_dome(36, 1)), [])

    def test_a_boss_both_ways_and_a_thread(self) -> None:
        def part(second: float) -> list[dict[str, Any]]:
            return [item("a", "block", length=35, width=12, height=11),
                    item("b", "boss", diameter=8, height=5, on=("a", "+z"), second=second),
                    item("c", "cylinder", diameter=3, length=4, on=("a", "-z"), place={}),
                    item("t", "thread", of="c", designation="M3", hand="right")]  # fmt: skip

        self.assertIn("b copy 1 is where t's groove is cut", said(part(13))[0])
        self.assertNotIn("groove", " ".join(said(part(8))))  # it stops in the block

    def test_near_a_rounded_edge_of_a_turned_face(self) -> None:
        for turn in (0, 30):
            post = item("b", "post", length=30, width=20, height=20, on=("p", "+z"), place={"turn": turn})
            for u, asked in ((10.5, True), (9.5, False)):  # its wall 12.5 and 11.5 mm out: the round starts at 12
                with self.subTest(turn=turn, u=u):
                    found = said([PLATE, post, edges("r", 3, False, "b", "top"),
                                  item("h", "hole", on=("b", "+z"), diameter=4, depth=5, place={"u": u})])
                    self.assertEqual(["is within 3 mm of an edge that r rounds" in x for x in found], [True] * asked)
            for u, asked in ((11.0, True), (6.0, False)):  # up through the plate, out at the post's top
                with self.subTest(turn=turn, u=u, up=True):
                    found = said([PLATE, post, edges("r", 3, False, "b", "top"),
                                  item("h", "hole", on=("p", "-z"), diameter=4, depth=THROUGH_ALL, place={"u": u})])
                    self.assertEqual(["h copy 1 coming out on b's +z face is within 3 mm" in x for x in found],
                                     [True] * asked)  # fmt: skip

    def test_near_a_turned_pockets_floors_rounded_edge(self) -> None:
        for turn in (0, 90, 25):
            pocket = item("q", "pocket", on=("p", "+z"), shape="rectangle", length=30, width=20, depth=6, place={"turn": turn})
            for u, asked in ((12.0, True), (9.0, False)):
                with self.subTest(turn=turn, u=u):
                    found = said([PLATE, pocket, edges("r", 4, False, "q", "bottom"),
                                  item("h", "hole", on=("q", "bottom"), diameter=2, depth=THROUGH, place={"u": u})])
                    self.assertEqual(["is within 4 mm of an edge that r rounds" in x for x in found], [True] * asked)

    def test_letters_turned_near_a_rounded_edge(self) -> None:
        def part(turn: float) -> list[dict[str, Any]]:
            return [item("a", "block", length=40, width=30, height=8), edges("f", 2, False, "a", "top"),
                    item("x", "text", text="WWWW", height=4.7, depth=0.4, mode="engrave", on=("a", "+z"),
                         place={"turn": turn} if turn else {})]  # fmt: skip

        self.assertEqual(said(part(0)), [])  # 27 mm or so along the block
        self.assertIn("is within 2 mm of an edge that f rounds", said(part(90))[0])


    def test_a_hole_that_just_touches_a_round_wall(self) -> None:
        cup = [item("a", "cylinder", diameter=16, length=12), item("s", "shell", of="a", thickness=1, open=("+end",))]
        boss = [PLATE, item("b", "boss", diameter=20, height=10, on=("p", "+z"))]
        for part, name, on, face, axis, just in ((cup, "a", 1.0, "-end", "v", 6.5), (boss, "b", 4.0, "-z", "u", 8.0)):
            for off in (-0.1, 0.0, 0.1):
                with self.subTest(name=name, off=off):
                    found = said([*part, item("h", "hole", on=(part[0]["id"], face), diameter=on, depth=THROUGH_ALL,
                                              place={axis: just + off})])  # fmt: skip
                    self.assertEqual([f"wall just touches the {'inner ' * (name == 'a')}side of {name} copy 1" in x for x in found],
                                     [True] * (off == 0.0))  # fmt: skip
        # As wide as the bore it goes on from, about one axis: one wall.
        tube = item("t", "tube", outer_diameter=30, inner_diameter=20, length=20, on=("p", "+z"))
        self.assertEqual(said([PLATE, tube, item("h", "hole", on=("p", "-z"), diameter=20, depth=THROUGH_ALL)]), [])

    def test_ribs_in_a_small_circle(self) -> None:
        """A mesh as fine as their angle needs of what is so near their circle's middle; round a wide one, no finer."""
        from forge_checks.judge import Judge
        from forge_cli.meshes import COARSEST, export_tolerance

        def tolerance(across: float) -> Any:
            judge = Judge.of(confirmed([PLATE, item("r", "rib", length=0.13, thickness=0.056, height=0.13, along="u",
                                                    on=("p", "+z"), place={"pattern": {"arc": {
                                                        "diameter": value(across), "count": {"count": 3, "from": SO},
                                                        "step": value(60, "deg")}}})]).spec)  # fmt: skip
            return export_tolerance(judge.suite, judge.as_turned)

        small, wide = tolerance(0.747), tolerance(40.0)
        self.assertLess(small.finest, 0.001)
        self.assertLessEqual(wide.finest, COARSEST)
        self.assertGreater(wide.finest, small.finest)

    def test_whose_seam_is_moved_first(self) -> None:
        from forge_cli.again import _seamed
        from forge_plan import plan

        ball = item("d", "sphere", diameter=30, portion="whole")
        cuts = [item(f"h{k}", "hole", on=("d", "surface"), diameter=3, depth=5, place={"latitude": 40.0, "angle": 60.0 * k})
                for k in range(3)]  # fmt: skip
        self.assertEqual(_seamed(plan(confirmed([ball, *cuts])))[0], "d")
        self.assertNotIn("h1", _seamed(plan(confirmed([ball, *cuts]))))


@needs_occ
class BuiltTests(unittest.TestCase):
    def passed(self, items: list[dict[str, Any]]) -> None:
        self.assertEqual(ending(items), ("passed", ""))

    def test_a_hollow_box_rounded_and_then_its_bottom(self) -> None:
        for bevel in (True, False):
            with self.subTest(bevel=bevel):
                self.passed([BOX, UPRIGHT, edges("b", 2, bevel, "a", "bottom"), item("s", "shell", of="a", thickness=1, open=())])
        self.passed([BOX, UPRIGHT, edges("b", 2, False, "a", "bottom"), item("s", "shell", of="a", thickness=1, open=("+z",))])

    def test_a_hollow_box_rounded_all_over(self) -> None:
        self.passed([BOX, edges("b", 4, False, "a", "all"), item("s", "shell", of="a", thickness=1, open=())])

    def test_a_block_bevelled_in_turn(self) -> None:
        self.passed([BOX, edges("t", 5, True, "a", "top"), edges("v", 3, True, "a", "vertical"), edges("b", 1, True, "a", "bottom")])

    def test_a_rod_in_a_block_as_wide(self) -> None:
        self.passed([PLATE, item("a", "block", length=20, width=16, height=12, on=("p", "+z")),
                     item("c", "cylinder", diameter=16, length=20, on=("p", "+z"))])  # fmt: skip

    def test_a_hole_a_billionth_of_its_part(self) -> None:
        self.passed([item("a", "block", length=100, width=100, height=20),
                     item("h", "hole", on=("a", "+z"), diameter=0.05, depth=0.05, place={"u": 3})])  # fmt: skip

    def test_a_flared_joint(self) -> None:
        """The joint's bevel as its walls' sections, the same as OpenCascade's, on a ball and on a rod."""
        side = {"on": ("d", "side"), "place": {"angle": 40.0}}
        for host, foot in (
                (BALL, item("b", "post", length=10, width=6, height=8, on=("d", "surface"), place={"latitude": 30.0, "angle": 40.0})),
                (ROD, item("b", "post", length=16, width=9, height=8, **side))):  # fmt: skip
            with self.subTest(host=host["kind"], foot=foot["kind"]):
                found = ways([host, foot, edges("j", 1.5, True, "b", "joint", "d")], "j")
                self.assertEqual({k: v for k, v in found.items() if k in ("on_the_part", "flared")},
                                 {"on_the_part": True, "flared": True})  # fmt: skip

    def test_patches_that_run_through_each_other(self) -> None:
        """A slot's rim on a dome, rounded: OpenCascade's rounds run through each other at its corners, which its own
        check finds nothing wrong in, and no mesh of is sound. Never taken: Forge's own sections make it, and its flared
        mouth is what it should be too."""
        from forge_occ.backend import OccBackend
        from forge_occ.crossing import fitted_faces, patches_cross
        from forge_occ.make import _rounder
        from forge_occ.room import resolve_reference
        from forge_plan import plan
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        items = [item("d", "sphere", diameter=14, portion="upper_half"),
                 item("s", "slot", on=("d", "surface"), width=2.52, length=4.9, along="y", ends="square", depth=THROUGH,
                      place={"latitude": 76.6, "angle": 235.0}),
                 edges("f", 1, False, "s", "top")]  # fmt: skip
        kept: dict[str, Any] = {}
        document = plan(confirmed(items)).written({}).document
        OccBackend().build(document, "part", kept=kept)
        step = next(s for s in document.steps("part") if s.id.startswith("f."))
        slotted = kept[step.inputs[0]]
        rim = resolve_reference(slotted, step.references["edges"], tangent=True).edges
        theirs = _rounder(slotted.shape, rim, [1.0] * len(rim), False, None).Shape()
        self.assertTrue(patches_cross(fitted_faces(slotted.shape, theirs), theirs))
        self.assertEqual(fitted_faces(slotted.shape, kept[step.id].shape), [])
        found = ways(items, "f")
        self.assertTrue(found["on_the_part"], found)
        self.assertTrue(found["rim_flared"], found)
        self.passed(items)
        # A box rounded has no fitted face, and nothing to cross.
        from forge_occ.occt import edges as edges_of

        box = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
        made = _rounder(box, edges_of(box), [2.0] * 12, False, None).Shape()
        self.assertEqual(fitted_faces(box, made), [])
        self.assertFalse(patches_cross([], made))

    def test_edges_bevelled_down_to_a_ball(self) -> None:
        """OpenCascade makes no bevel of a tapered foot's upright and far edges at once."""
        foot = item("b", "extrusion", profile=outline((-1, -0.62), (1, -0.62), (0.34, 0.62), (-0.34, 0.62)), length=2,
                    on=("d", "surface"), place={"latitude": 45.0, "angle": 297.0})  # fmt: skip
        self.passed([item("d", "sphere", diameter=13, portion="whole"), foot, edges("c", 0.05, True, "b", "all")])

    def test_a_ball_in_a_block_as_wide(self) -> None:
        from forge_occ.aftercheck import hairs
        from forge_occ.planned import build_plan
        from forge_plan import plan

        items = [item("d", "sphere", diameter=20, portion="whole"),
                 item("s", "boss", diameter=7, height=1.4, on=("d", "surface"), place={"latitude": 90.0}),
                 item("a", "block", length=26.667, width=20, height=19.03, at=(0.0, 0.0, 0.0))]  # fmt: skip
        built = build_plan(plan(confirmed(items)))
        assert built.result is not None
        self.assertEqual(hairs(built.result.shape), 0)
        self.passed(items)

    def test_letters_over_a_slanted_holes_mouth(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        planned = plan(confirmed([
            item("d", "sphere", diameter=17.51, portion="upper_half"),
            item("h", "hole", on=("d", "surface"), diameter=3.5, depth=THROUGH, place={"latitude": 49.5, "angle": 30.0}),
            item("x", "text", text="M", height=5, depth=0.5, mode="engrave", on=("d", "-end"))]))  # fmt: skip
        built = build_plan(planned)
        self.assertEqual(agree(planned.document(built.choice), "part", exact=built.result).disagreements, 0)

    def test_a_joint_past_a_domes_rim(self) -> None:
        self.passed(on_dome(36, 1))

    def test_a_joint_across_a_thin_foot_from_a_hole(self) -> None:
        self.passed([PLATE, item("b", "rib", length=20, thickness=1, height=8, along="u", on=("p", "+z")),
                     item("h", "hole", on=("p", "+z"), diameter=4, depth=THROUGH, place={"v": -6}),
                     edges("j", 2, True, "b", "joint", "p")])  # fmt: skip

    def test_a_hole_through_a_turned_pockets_floor(self) -> None:
        """Over a dome, the material under the floor deeper the further in: read where the hole is, turned as it is."""
        self.passed([DOME, item("b", "boss", diameter=9, height=12, on=("d", "-end"), place={"u": 6}),
                     item("q", "pocket", on=("b", "+end"), shape="rectangle", length=4, width=2, depth=13, place={"turn": 70}),
                     item("h", "hole", on=("q", "bottom"), diameter=0.6, depth=THROUGH, place={"u": 1.2})])  # fmt: skip

    def test_a_thread_past_a_rounded_rim(self) -> None:
        self.passed([item("a", "cylinder", diameter=8, length=16),
                     item("h", "hole", on=("a", "side"), diameter=2.7, depth=4, place={"angle": 200.0, "z": 4}),
                     edges("f", 0.7, False, "h", "top"),
                     item("t", "thread", of="a", designation="M8", hand="right", length=7)])  # fmt: skip


if __name__ == "__main__":
    unittest.main()

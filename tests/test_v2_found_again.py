"""V2: more parts a fuzz found held, refused or crashed though sound, each cut down to what made it so (V2-stage4b-0c.md
3.5, revision 28, step 4's seventy-ninth part; the faults of its seeds 5600 to 8000).

- A ball at its own place at a block's corner, turned, and a dome by whose pole
  a hole's wall goes 0.04 mm off: made with their poles elsewhere (5.8).
- A hole leaning right through a block on a plate's side, out beside the plate
  and on into it: to its own square end there (5.7).
- What a rib, a tab or a slot runs along on a ball or a cone whose pole isn't
  z: named by the copy's own axes, in the checks and in the preview.
- A cone all inside a tube's wall, and one a rounding leaves a sliver of.
- A peg standing 0.02 mm over a thread's end.
- A ball's bevelled joint where what it stands on is moved, and a dome's
  bevelled rim under a boss leaning out over it.
- A bevelled block inside a tube but for its corners; a floor's rounding made
  sooner than a boss's joint with it.
- A keyway's rim, rounded in one, taken from the rod it is tangent to.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import SO, THROUGH, ending, item, said, ways


def _along(kind: str, along: str, host: str, face: str, place: dict[str, object]) -> list[dict[str, object]]:
    sizes = {"rib": {"length": 5, "thickness": 1.6, "height": 3, "along": along},
             "tab": {"length": 5, "width": 4, "thickness": 1.6, "thickness_along": along, "end": "square"},
             "slot": {"length": 5, "width": 1.6, "along": along, "ends": "square", "depth": 1.5}}[kind]  # fmt: skip
    on = item("b", "sphere", diameter=16, portion="whole", on=("e", "+y")) if host == "sphere" else \
        item("b", "cone", base_diameter=16, top_diameter=8, length=14, on=("e", "+y"))  # fmt: skip
    return [item("e", "block", length=20, width=20, height=20), on,
            item("r", kind, on=("b", face), place=place, **sizes)]  # fmt: skip


@needs_occ
class FoundAgainTests(unittest.TestCase):
    def assertPasses(self, items: list[dict[str, object]]) -> None:  # noqa: N802 - unittest's way
        self.assertEqual(ending(items), ("passed", ""))

    def test_a_ball_s_poles_elsewhere(self) -> None:
        corner = [item("a", "block", length=30, width=35, height=50),
                  item("b", "sphere", diameter=30.59, portion="whole", at=(-12.71, 12.47, 0.0),
                       turns=(("z", 180.0), ("x", 12.1)))]  # fmt: skip
        self.assertPasses(corner)
        found = ways(corner, "b")
        self.assertTrue(found["flush askew"] and found["flush aside"], found)
        dome = [item("a", "sphere", diameter=30, portion="upper_half"),
                item("h", "hole", on=("a", "-end"), diameter=9, depth=THROUGH, place={"u": 4.54})]  # fmt: skip
        self.assertPasses(dome)
        self.assertTrue(all(ways(dome, "a").values()), ways(dome, "a"))

    def test_a_leaning_hole_on_into_a_plate(self) -> None:
        self.assertPasses([
            item("a", "block", length=32, width=60, height=14),
            item("b", "block", length=7, width=4.2, height=5, on=("a", "-x"), place={"u": -6.4}),
            item("h", "hole", on=("b", "-y"), diameter=1.2, depth=THROUGH, tilt=45, tilt_towards="-u")])  # fmt: skip

    def test_what_runs_along_a_ball_or_a_cone(self) -> None:
        for host, face, place in (("sphere", "surface", {"latitude": 40.0, "angle": 20.0}), ("cone", "side", {"angle": 20.0})):
            for kind in ("rib", "tab", "slot"):
                for along in "xyz":
                    with self.subTest(host=host, kind=kind, along=along):
                        self.assertPasses(_along(kind, along, host, face, place))

    def test_a_slot_through_the_next_face_round_a_dome(self) -> None:
        # Long round the dome, not down it: found to come out where it does so.
        self.assertPasses([
            item("a", "sphere", diameter=80, portion="upper_half"),
            item("s", "slot", on=("a", "surface"), width=20, length=42, along="x", ends="round",
                 depth={"through_next": True, "from": SO},
                 place={"latitude": 45.0, "angle": 45.0})])  # fmt: skip

    def test_a_cone_not_seen(self) -> None:
        self.assertPasses([item("a", "cone", base_diameter=4.08, top_diameter=3.32, length=8),
                           item("t", "tube", outer_diameter=5.34, inner_diameter=2.54, length=9.9, at=(0.0, 0.0, 0.0))])  # fmt: skip

    def test_a_countersink_a_rounding_leaves_little_of(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=20, length=6),
            item("h", "hole", on=("a", "+end"), diameter=4.7, countersink=(5.9, 90), depth=1.75),
            item("f", "fillet", radius=1.5, edges=("h", "top"))])  # fmt: skip

    def test_a_peg_over_a_thread_s_end(self) -> None:
        def items(x: float) -> list[dict[str, object]]:
            return [item("a", "cylinder", diameter=3, length=5.86, axis="x"),
                    item("t", "thread", of="a", designation="M3", hand="right", length=2.39),
                    item("p", "cylinder", diameter=1, length=2, on=("a", "side"), place={"angle": 45.0, "x": x})]  # fmt: skip

        self.assertIn("the thread would cut into it too", said(items(0.06))[0])
        self.assertEqual(said(items(0.04)), [])  # its foot ends where the thread does

    def test_a_joint_moved_and_a_rim_under_a_boss(self) -> None:
        joint = [item("a", "sphere", diameter=40, portion="whole"),
                 item("b", "cylinder", diameter=7, length=16, on=("a", "surface"), place={"latitude": 19.0, "angle": 315.0}),
                 item("c", "sphere", diameter=2.5, portion="whole", on=("b", "+end"), place={"u": -0.64}),
                 item("f", "chamfer", size=0.8, edges=("c", "joint", "b"))]  # fmt: skip
        self.assertEqual(ways(joint, "f")["turned"], True)
        self.assertPasses(joint)
        self.assertPasses([
            item("a", "sphere", diameter=13.3, portion="upper_half"),
            item("f", "chamfer", size=1.67, edges=("a", "bottom")),
            item("b", "boss", diameter=3.5, height=3.5, on=("a", "surface"), place={"latitude": 30.0, "angle": 225.0})])  # fmt: skip

    def test_edges_rounded_by_what_s_round_them(self) -> None:
        # A block bevelled all round its upright edges, a tube round it that its corners alone come out of.
        self.assertPasses([
            item("a", "block", length=10, width=10, height=12),
            item("f", "chamfer", size=1, edges=("a", "vertical")),
            item("t", "tube", outer_diameter=13, inner_diameter=9, length=4, at=(0.0, 0.0, 4.0))])  # fmt: skip

    def test_a_ring_joined_by_a_hole(self) -> None:
        # A hole by the foot of a dome whose joint is bevelled: the ring fills of it what the bevel does.
        self.assertPasses([
            item("a", "block", length=40, width=40, height=10),
            item("b", "sphere", diameter=20, portion="upper_half", on=("a", "+z")),
            item("h", "hole", on=("b", "surface"), diameter=2, depth=3, place={"latitude": 15.0, "angle": 30.0}),
            item("f", "chamfer", size=2, edges=("b", "joint", "a"))])  # fmt: skip

    def test_a_hollow_nothing_tells(self) -> None:
        # Its body's edges all rounded so far that the hollow runs into the rounded corners: their ball's, given; where
        # upright edges are bevelled and those round its bottom rounded, the definitions leave the corner open.
        from forge_checks.judge import Judge
        from v2_short import confirmed

        block = item("a", "block", length=30.7, width=25, height=30)
        hollow = item("s", "shell", of="a", thickness=5.4, open=())
        judge = Judge.of(confirmed([block, item("f", "fillet", radius=11, edges=("a", "all")), hollow]).spec)
        self.assertEqual(judge.expected.voids, 1)
        judge = Judge.of(confirmed([
            block, item("u", "chamfer", size=8, edges=("a", "vertical")),
            item("f", "fillet", radius=9, edges=("a", "bottom")), hollow]).spec)  # fmt: skip
        self.assertIsNone(judge.expected.voids)
        self.assertTrue(any("a corner whose shape isn't given" in why for why in judge.expected.unchecked), judge.expected)

    def test_made_sooner_in_order(self) -> None:
        # The floor's edges made sooner, the boss's joint with the floor in its own place: no box of it is made by then.
        items = [item("a", "block", length=30, width=30, height=20),
                 item("p", "pocket", shape="rectangle", on=("a", "+z"), length=12, width=20, depth=8),
                 item("b", "boss", diameter=4, height=3, on=("p", "bottom")),
                 item("h", "hole", on=("a", "+x"), diameter=3, depth=4),
                 item("j", "chamfer", size=0.3, edges=("b", "joint", "p")),
                 item("f", "chamfer", size=1, edges=("p", "bottom"))]  # fmt: skip
        found = ways(items, "f")
        self.assertTrue(found["on_the_part"] and found["sooner"], found)

    def test_faces_crowding_round_an_edge(self) -> None:
        from forge_occ.aftercheck import crowded_edges
        from forge_occ.backend import OccBackend
        from forge_plan import plan
        from v2_short import confirmed

        made = plan(confirmed([
            item("a", "cylinder", diameter=30, length=30, axis="x"),
            item("s", "slot", on=("a", "side"), length=14, width=6, along="x", ends="square", depth=6, place={"angle": 30.0}),
            item("f", "fillet", radius=1, edges=("s", "top"))]))  # fmt: skip
        names = [c.name for c in made.planned("f").constructions]
        built = OccBackend().build(made.document({"f": names.index("rim_flared")}), "part")
        self.assertEqual(crowded_edges(built.shape), 0)


if __name__ == "__main__":
    unittest.main()

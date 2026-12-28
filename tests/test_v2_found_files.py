"""V2: parts a fuzz found sound on their exact model and not in their files, or held by the second kernel, each cut down
to what made it so (V2-stage4b-0c.md 3.5, revision 28, step 4's eightieth part; what the kept drafts' files still
showed).

- A round-ended tab's joint rounded in a bore, and a pocket's rim through a
  hollow rod's side: OpenCascade's mesh of a fillet's corner crosses itself,
  and no mesh file was written.
- Two of a row of holes, all but taken by the cuts beside them, not counted on
  a mesh.
- A small rod's pocket, its angle told too coarsely on a mesh.
- A block's corners bevelled, a ball round most of it: held by the second
  kernel, which leaves bevels out.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from v2_occ import needs_occ
from v2_short import SO, THROUGH, THROUGH_ALL, confirmed, item, value


@needs_occ
class FoundInFilesTests(unittest.TestCase):
    def assertPasses(self, items: list[dict[str, object]]) -> None:  # noqa: N802 - unittest's way
        found = v2_fuzz.ends(items, files=True)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_a_joint_s_mesh_crossing_itself(self) -> None:
        self.assertPasses([
            item("a", "tube", outer_diameter=27.81, inner_diameter=17.98, length=9.73),
            item("t", "tab", length=5.15, width=4, thickness=2, thickness_along="x", end="round", on=("a", "bore"),
                 place={"angle": 292.9, "z": 1.13}),
            item("f", "fillet", radius=1, edges=("t", "joint", "a"))])  # fmt: skip

    def test_a_rim_s_mesh_crossing_itself(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=20.54, length=8),
            item("s", "shell", of="a", thickness=2.33, open=("-end",)),
            item("p", "pocket", shape="rectangle", on=("a", "side"), length=4.8, width=2.46, depth=THROUGH_ALL,
                 place={"angle": 225.0}),
            item("f", "fillet", radius=0.5, edges=("p", "top"))])  # fmt: skip

    def test_holes_all_but_taken_counted_on_a_mesh(self) -> None:
        def count(n: int) -> dict[str, object]:
            return {"count": n, "from": SO}

        self.assertPasses([
            item("a", "cylinder", diameter=27.5, length=35),
            item("h", "hole", on=("a", "-end"), diameter=7.8, depth=21, place={"v": 1.27}),
            item("p", "pocket", shape="hexagon", on=("a", "-end"), across_flats=4.34, depth=THROUGH,
                 place={"turn": 60.0, "pattern": {"grid": {"count_u": count(3), "count_v": count(2),
                                                           "pitch_u": value(6.0), "pitch_v": value(7.0)}}}),
            item("r", "hole", on=("a", "-end"), diameter=2.43, depth=30.32,
                 place={"pattern": {"row": {"axis": {"choose": "v", "from": SO}, "count": count(4),
                                            "pitch": value(5.0)}}})])  # fmt: skip

    def test_a_small_rod_s_angle_asks_a_finer_mesh(self) -> None:
        from forge_checks.judge import Judge
        from forge_cli.meshes import FINEST, export_tolerance

        def finer(across: float) -> tuple[object, ...]:
            judge = Judge.of(confirmed([
                item("a", "cylinder", diameter=across, length=7),
                item("p", "pocket", shape="rectangle", on=("a", "side"), length=across / 6, width=0.59, depth=across / 2,
                     place={"angle": 237.5})]).spec)  # fmt: skip
            return tuple(export_tolerance(judge.suite, judge.as_turned).finer)

        ((box, tolerance),) = finer(1.14)
        self.assertEqual(tolerance, FINEST)
        self.assertTrue(box.lo[2] < 3.5 < box.hi[2] and box.hi[2] - box.lo[2] <= 2.0 + 1e-9, box)  # round the pocket alone
        self.assertEqual(finer(30.0), ())  # a degree of it is wide enough to see

    def test_a_bevel_a_ball_buries_most_of(self) -> None:
        self.assertPasses([
            item("a", "block", length=30.57, width=46.46, height=64.94),
            item("f", "chamfer", size=6, edges=("a", "top")),
            item("b", "sphere", diameter=68.86, portion="whole", at=(12.01, -8.73, 15.91))])  # fmt: skip


if __name__ == "__main__":
    unittest.main()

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

And of the fuzz's ordinary parts (step 4's eighty-fifth part):

- A slot's rim round a rod, rounded: OpenCascade's patch at its corners folds
  on itself, and no mesh of it is near it.
- A tube on the round end of a tab 0.12 mm wide, its angle told too coarsely.
- What stands in a through hole's mouth with less air before it than a file
  strays.
- A file's mesh covered in one, not box by box, and a mesh of the second
  kernel's not made finer where it wouldn't count: each filled the memory.

And once Forge read its STEP files itself (step 4's eighty-ninth part):

- A tube's outer edges rounded, a slot across its rod's end bevelled: no split
  of the round's whole ring was taken, and the ring's loop is written wrong.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from v2_meshes import nearest_within
from v2_occ import needs_occ
from v2_short import SO, THROUGH, THROUGH_ALL, confirmed, item, value


@needs_occ
class FoundInFilesTests(unittest.TestCase):
    def assertPasses(self, items: list[dict[str, object]]) -> None:  # noqa: N802 - unittest's way
        found = v2_fuzz.ends(items, files=True)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_a_round_s_whole_ring_beside_bevels(self) -> None:
        self.assertPasses([
            item("a", "tube", outer_diameter=60, inner_diameter=21.9, length=60),
            item("c", "cylinder", diameter=48, length=68.52, at=(0.0, 0.0, 6.24)),
            item("f", "fillet", radius=2.33, edges=("a", "outer")),
            item("s", "slot", on=("c", "-end"), width=10.14, length=32.37, along="u", ends="round", depth=THROUGH,
                 place={"u": 1.05, "v": -1.54}),
            item("b", "chamfer", size=3.5, edges=("s", "top"))])  # fmt: skip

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
        self.assertAlmostEqual(tolerance, FINEST, delta=0.02 * FINEST)  # a tenth of a degree of it, 0.57 mm out
        self.assertTrue(box.lo[2] < 3.5 < box.hi[2] and box.hi[2] - box.lo[2] <= 2.0 + 1e-9, box)  # round the pocket alone
        self.assertEqual(finer(30.0), ())  # a degree of it is wide enough to see

    def test_a_tube_on_the_round_end_of_a_small_tab(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=2, length=2),
            item("t", "tab", length=0.244, width=0.122, thickness=0.05, thickness_along="u", end="round", on=("a", "+end")),
            item("b", "tube", outer_diameter=0.05, inner_diameter=0.03, length=0.4, on=("t", "+z"), place={})])  # fmt: skip

    def test_a_slots_rim_round_a_rod(self) -> None:
        self.assertPasses([
            item("a", "cylinder", diameter=80, length=26.667),
            item("s", "slot", on=("a", "side"), width=10.667, length=25, along="y", ends="square", depth=16,
                 place={"angle": 45.0, "z": -1}),
            item("f", "fillet", radius=1, edges=("s", "top"))])  # fmt: skip

    def test_a_bevel_a_ball_buries_most_of(self) -> None:
        self.assertPasses([
            item("a", "block", length=30.57, width=46.46, height=64.94),
            item("f", "chamfer", size=6, edges=("a", "top")),
            item("b", "sphere", diameter=68.86, portion="whole", at=(12.01, -8.73, 15.91))])  # fmt: skip


class ThinAirTests(unittest.TestCase):
    def test_what_stands_in_a_mouth_is_the_specs(self) -> None:
        """A line down a through hole meets what stands in its mouth, the spec's own: the air before it is 0.008 mm deep
        there, and a file's points may be 0.02 mm off."""
        import numpy as np
        from forge_checks.kinds import depth
        from forge_checks.view import Crossings, Side

        def classify(points: object) -> object:
            z = np.asarray(points)[:, 2]
            return np.where((z > -0.008) & (z < 0.0), Side.OUT, Side.IN).astype(np.int8)

        probe = SimpleNamespace(part=SimpleNamespace(classify=classify))
        found = Crossings(np.array([0, 1]), np.array([1.0, 3.0]), np.array([True, True]), np.array([False, False]))
        origins, w = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]), np.array([0.0, 0.0, 1.0])
        # The first at the spec's surface; the second 2 mm on, within what is solid: a skin the spec hasn't.
        self.assertEqual(depth._the_specs(found, origins, w, 0.02, probe).tolist(), [True, False])


class CoveredInOneTests(unittest.TestCase):
    def test_needles_across_many_boxes(self) -> None:
        """A rod's side in needles as long as it, as a file has it, under a row of finer boxes along it: every point of it
        within the radius there of one, and far fewer points than box by box."""
        import numpy as np
        from forge_checks.mesh import Mesh, MeshView
        from forge_checks.view import Box, Resolution, ViewProxy, covered

        n, radius, long = 400, 2.0, 60.0
        turn = 2 * np.pi * np.arange(n) / n
        ring = radius * np.column_stack([np.cos(turn), np.sin(turn)])
        ends = [np.column_stack([ring, np.full(n, z)]) for z in (0.0, long)]
        points = np.concatenate([*ends, [[0.0, 0.0, 0.0], [0.0, 0.0, long]]])
        k, on = np.arange(n), (np.arange(n) + 1) % n
        faces = np.concatenate([np.column_stack([k, on, on + n]), np.column_stack([k, on + n, k + n]),
                                np.column_stack([on, k, np.full(n, 2 * n)]),
                                np.column_stack([k + n, on + n, np.full(n, 2 * n + 1)])])  # fmt: skip
        view = MeshView(Mesh(points, faces), source="mesh-file", deflection=0.0)
        self.assertTrue(view.topology().sound)
        finer = tuple((Box((-3.0, -3.0, z), (3.0, 3.0, z + 5.0)), 0.125) for z in np.arange(10.0, 45.0, 1.0).tolist())
        resolution = Resolution(0.5, finer)
        once = covered(ViewProxy(view), resolution)
        by_boxes = sum(len(view.coverage(r, box).points) for box, r in finer)
        self.assertLess(len(once.points), by_boxes / 3)
        rng = np.random.default_rng(5)
        turn, z = rng.uniform(0.0, 2 * np.pi, 20000), rng.uniform(0.0, long, 20000)
        # Points of the triangles themselves: between two corners of the ring, by how far on.
        at = turn / (2 * np.pi) * n
        i, share = at.astype(np.int64) % n, (at % 1.0)[:, None]
        asked = np.column_stack([ring[i] * (1 - share) + ring[(i + 1) % n] * share, z])
        inside = (z >= 10.0) & (z <= 49.0)
        for some, r in ((inside, 0.125), (~inside, 0.5)):
            self.assertTrue(np.isfinite(nearest_within(once.points, asked[some], r * (1 + 1e-9))).all())


@needs_occ
class SecondKernelTests(unittest.TestCase):
    def test_no_finer_mesh_that_would_not_count(self) -> None:
        """A hole 0.1 mm across in a block 30 mm long: the implicit kernel's mesh closes it at 96 cells, and at 256 would
        too. It isn't made again (5.8 GB, a fuzz's tube), and its count isn't held against the part."""
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        planned = plan(confirmed([
            item("t", "block", length=30, width=10, height=5),
            item("h", "hole", on=("t", "+z"), diameter=0.1, depth=THROUGH_ALL, place={"u": 3.0})]))  # fmt: skip
        built = build_plan(planned)
        report = agree(planned.document(built.choice), "part", exact=built.result)
        self.assertTrue(report.holds, report.as_dict())
        self.assertFalse(report.topology["counted"])
        self.assertFalse([note for note in report.notes if "made again" in note], report.notes)


if __name__ == "__main__":
    unittest.main()

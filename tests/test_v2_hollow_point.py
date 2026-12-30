"""V2: a cone that comes to a point, hollowed (docs/definitions/shell.md, "cone"; V2-stage4b-0d1.md, 13): a party hat,
one sealed, one on a plate, one with a hole through its side; its hollow comes to a point too, which no tangent plane
settles, and OpenCascade misreads where it lies."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item, said


def hat(thickness: float = 2.0, opened: tuple[str, ...] = ("-end",), **fields: object) -> list[dict[str, object]]:
    return [item("a", "cone", base_diameter=40, top_diameter=0, length=60, **fields),
            item("s", "shell", of="a", thickness=thickness, open=opened)]  # fmt: skip


class ToldTests(unittest.TestCase):
    """What needs no kernel."""

    def test_its_hollow_is_told_alike_by_the_solver_and_the_judge(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import Side
        from forge_spec.placement import solve

        slant = math.hypot(60.0, 20.0)
        point = 60.0 - 2.0 * slant / 20.0
        for opened, start in ((("-end",), 0.0), ((), 2.0)):
            spec = confirmed(hat(opened=opened)).spec
            lo, hi = solve(spec).cavities["a", 0]
            self.assertAlmostEqual(lo[2], start, places=9)
            self.assertAlmostEqual(hi[2], point, places=9)
            part = Judge.of(spec).part
            sides = part.classify([(0.0, 0.0, point - 1e-3), (0.0, 0.0, point + 1e-3), (0.0, 0.0, 59.9), (0.0, 0.0, 1.0)])
            self.assertEqual(list(sides), [Side.OUT, Side.IN, Side.IN, Side.IN if start else Side.OUT])
            self.assertEqual(sorted(round(float(p[2]), 9) for p in part.apexes), [round(point, 9), 60.0])

    def test_every_program_s_layout_agrees(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for items in (hat(), hat(opened=()), [item("p", "block", length=60, width=60, height=5), *hat(on=("p", "+z"))]):
            spec = confirmed(items).spec
            self.assertEqual(compare_layouts(place(spec), solve(spec)), ())

    def test_what_is_asked(self) -> None:
        floored = hat()
        floored[1] |= {"floor": item("x", "shell", floor=3.0)["floor"]}
        self.assertIn("a comes to a point opposite s's: leave the floor out", said(floored)[0])
        self.assertIn("can leave open ['-end'], not ['+end']", said(hat(opened=("+end",)))[0])
        self.assertIn("25 mm walls leave no hollow inside a", said(hat(25.0))[0])


@needs_occ
class MadeTests(unittest.TestCase):
    def assertPasses(self, items: list[dict[str, object]]) -> None:  # noqa: N802 - unittest's way
        import v2_fuzz

        found = v2_fuzz.ends(items, files=True)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_a_party_hat(self) -> None:
        self.assertPasses(hat())

    def test_a_sealed_one(self) -> None:
        self.assertPasses(hat(opened=()))

    def test_on_a_plate_with_a_hole_through_its_side(self) -> None:
        self.assertPasses([
            item("p", "block", length=60, width=60, height=5), *hat(1.6, (), on=("p", "+z")),
            item("h", "hole", on=("a", "side"), diameter=5, depth=THROUGH, place={"angle": 30.0})])  # fmt: skip

    def test_a_wall_of_another_thickness_is_held(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.backend import OccBackend
        from forge_occ.view import BrepView
        from forge_plan import plan

        shape = OccBackend().build(plan(confirmed(hat())).document({}), "part").shape
        for thickness, passes in ((2.0, True), (2.3, False), (1.7, False)):
            judged = Judge.of(confirmed(hat(thickness)).spec).view(ViewProxy(BrepView(shape)), "B-rep", 1)
            self.assertEqual(judged.passed, passes, thickness)

    def test_where_its_sealed_hollow_lies(self) -> None:
        from forge_occ.backend import OccBackend
        from forge_occ.export import StepPart, read_step, write_step
        from forge_occ.occt import is_valid, shells, solids
        from forge_occ.view import BrepView
        from forge_occ.voids import nested, only_misread
        from forge_plan import plan
        from OCP.BRep import BRep_Builder
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
        from OCP.TopoDS import TopoDS, TopoDS_Solid

        shape = OccBackend().build(plan(confirmed(hat(opened=()))).document({}), "part").shape
        for part in (shape, read_step(write_step([StepPart("part", shape)])).parts["part"]):
            self.assertTrue(is_valid(part))
            self.assertEqual(nested(solids(part)[0])[2:], (1, 0))
            topology = BrepView(part).topology()
            self.assertEqual((topology.sound, topology.voids, topology.misnested), (True, 1, 0))

        def hollowed(inner: object) -> object:
            made = TopoDS_Solid()
            BRep_Builder().MakeSolid(made)
            BRep_Builder().Add(made, shells(BRepPrimAPI_MakeBox(20.0, 20.0, 20.0).Shape())[0])
            BRep_Builder().Add(made, TopoDS.Shell(shells(inner)[0].Reversed()))
            return made

        def cone(x: float) -> object:
            return BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(x, 10, 5), gp_Dir(0, 0, 1)), 4.0, 0.0, 8.0).Shape()

        self.assertTrue(is_valid(hollowed(cone(10.0))))
        self.assertFalse(is_valid(hollowed(cone(40.0))))  # a hollow outside what it is in
        self.assertFalse(only_misread(hollowed(cone(40.0))))


if __name__ == "__main__":
    unittest.main()

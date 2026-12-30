"""V2: loosely held edges followed again by Forge (docs/V2-stage4b-0d1.md, 11): a hole's wall by a pointed cone's tip, a
rod through another at a grazing angle; an edge where two faces only touch, left; and what a mesh of such a part takes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item


def by_the_tip(u: float, v: float) -> list[dict[str, object]]:
    return [item("c", "cone", base_diameter=26.667, top_diameter=0, length=35.0),
            item("h", "hole", on=("c", "-end"), diameter=11, depth=THROUGH, place={"u": u, "v": v})]  # fmt: skip


@needs_occ
class FollowedAgainTests(unittest.TestCase):
    def cut(self, u: float, v: float, taken: float = 1e-4) -> tuple[object, list[bool]]:
        """The cone less the hole as its build makes it, one held as loosely as ``taken`` accepted; and what was mended."""
        from unittest import mock

        from forge_occ import aftercheck, refit
        from forge_occ.backend import OccBackend
        from forge_plan import plan

        said: list[bool] = []

        def mended(shape: object, most: float) -> bool:
            said.append(refit.mended(shape, most))
            return said[-1]

        document = plan(confirmed(by_the_tip(u, v))).document({})
        with mock.patch.object(aftercheck, "TOLERANCE", taken), mock.patch.object(aftercheck, "mended", mended):
            return OccBackend().build(document, "part").shape, said

    def test_a_hole_s_wall_by_a_cone_s_tip(self) -> None:
        from forge_occ.occt import edges, faces, is_valid, loosest_tolerance, volume
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
        from OCP.TopoDS import TopoDS

        for u, v in ((4.593, -3.05), (4.593, -3.0), (4.6, -3.0)):
            loose, _ = self.cut(u, v, taken=1.0)
            self.assertGreater(loosest_tolerance(loose), 1e-4)
            made, said = self.cut(u, v)
            self.assertIn(True, said)
            self.assertTrue(is_valid(made))
            self.assertLess(loosest_tolerance(made), 1e-5)
            self.assertAlmostEqual(volume(made), volume(loose), delta=1e-2)
            # Each edge the two make is on both, everywhere along it.
            checked = 0
            for edge in edges(made):
                mine = [TopoDS.Face(f) for f in faces(made) if any(edge.IsSame(e) for e in edges(f))]
                if len(mine) != 2 or BRep_Tool.Degenerated_s(TopoDS.Edge(edge)):
                    continue
                curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
                for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 211):
                    p = curve.Value(float(t))
                    for face in mine:
                        near = GeomAPI_ProjectPointOnSurf(p, BRep_Tool.Surface_s(face))
                        self.assertLess(near.LowerDistance() if near.NbPoints() else 0.0, 1e-7)
                checked += 1
            self.assertGreaterEqual(checked, 3)

    def test_what_was_remembered_of_it_is_forgotten(self) -> None:
        """Changed where it stands, it isn't what its volume was asked of: a ball with holes all round was said 0.0018
        cubic mm smaller than it is, and a boss joined to it too large (a fuzz's, kept: 401479)."""
        from forge_occ.occt import copy, surface_area, volume
        from forge_occ.refit import mended

        shape, _ = self.cut(4.593, -3.0, taken=1.0)
        before = volume(shape), surface_area(shape)
        self.assertTrue(mended(shape, 1e-4))
        after = volume(shape), surface_area(shape)
        self.assertNotEqual(before, after)
        again = copy(shape)
        self.assertAlmostEqual(after[0], volume(again), delta=1e-9 * after[0])
        self.assertAlmostEqual(after[1], surface_area(again), delta=1e-9 * after[1])

    def test_what_only_touches_is_left(self) -> None:
        from forge_occ.occt import edges, faces, loosest_tolerance
        from forge_occ.refit import NotFollowedError, followed, mended
        from OCP.BRep import BRep_Builder
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.GeomAbs import GeomAbs_Cylinder
        from OCP.TopoDS import TopoDS

        # A rounding's edge, where it runs into the side it is tangent to, held loosely by hand.
        box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
        rounding = BRepFilletAPI_MakeFillet(box)
        rounding.Add(2.0, TopoDS.Edge(edges(box)[0]))
        shape = rounding.Shape()
        rounded = next(f for f in faces(shape) if BRepAdaptor_Surface(TopoDS.Face(f)).GetType() == GeomAbs_Cylinder)
        both = next(e for e in edges(rounded) if _straight(e))
        BRep_Builder().UpdateEdge(TopoDS.Edge(both), 1e-3)
        before = loosest_tolerance(shape)
        with self.assertRaises(NotFollowedError):
            followed(shape)
        self.assertFalse(mended(shape, 1e-4))
        self.assertEqual(loosest_tolerance(shape), before)

    def test_a_part_as_it_says_is_left(self) -> None:
        from forge_occ.refit import followed
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        self.assertEqual(followed(BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape()), 0)

    def test_a_mesh_by_the_tip(self) -> None:
        """OpenCascade's mesh of the cone crosses itself round the tip, and one split once strays farther than it did:
        the faces are cut by Forge, by the same edges."""
        from forge_checks.mesh import MeshShape, MeshView
        from forge_occ.export import (
            ExportTolerance,
            _triangulate,
            face_tolerances,
            mesh_part,
            refine_each,
        )

        shape, _ = self.cut(4.593, -3.05)
        tolerance = ExportTolerance()
        mesh, owner, uv = _triangulate(shape, tolerance.linear, tolerance.angular)
        crossed = MeshShape(mesh).crossed()
        self.assertGreater(len(crossed), 0)
        self.assertEqual({int(k) for k in owner[crossed]}, {0, 1})
        self.assertEqual(len(MeshShape(mesh_part(shape, tolerance).mesh).crossed()), 0)
        allowed = face_tolerances(shape, tolerance)
        near = refine_each(shape, mesh, owner, uv, allowed / 2.0)[3]
        self.assertLess(float(near.max()), tolerance.linear)
        made = mesh_part(shape, tolerance)
        self.assertTrue(MeshView(made.mesh, source="mesh-file", deflection=0.0).topology().sound)
        self.assertLessEqual(made.deviation, tolerance.linear)

    def test_an_outline_that_turns_at_one_place(self) -> None:
        """A cut 0.001 mm from the tip: its edge goes all but half way round the cone there, and nowhere else is its
        band wide."""
        from forge_occ.occt import faces
        from forge_occ.uvclass import FINE, read
        from OCP.TopoDS import TopoDS

        shape, _ = self.cut(5.501, 0.0)
        for face in faces(shape):
            for narrow in ((), (FINE,)):
                outline = read(TopoDS.Face(face), *narrow)
                self.assertIsNotNone(outline)
                assert outline is not None
                self.assertLess(float(outline.band.max(initial=0.0)), 1e-2)

    def test_the_whole_part(self) -> None:
        import v2_fuzz

        for u, v in ((4.593, -3.05), (5.501, 0.0)):
            found = v2_fuzz.ends(by_the_tip(u, v), files=True)
            self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))


def _straight(edge: object) -> bool:
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.GeomAbs import GeomAbs_Line
    from OCP.TopoDS import TopoDS

    return bool(BRepAdaptor_Curve(TopoDS.Edge(edge)).GetType() == GeomAbs_Line)


if __name__ == "__main__":
    unittest.main()

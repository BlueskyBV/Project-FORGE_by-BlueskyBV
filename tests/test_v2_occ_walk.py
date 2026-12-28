"""V2: a point's nearest point of a surface no closed form gives it for, walked to (V2-stage4.md, 13.2;
forge_occ.walk).

OpenCascade makes the fillet of a hole's rim in a ball as a B-spline surface.
The judge asks its built part 47,000 points of the spec's there: each one of
OpenCascade's distances, 5 ms, 250 s for a part of three items.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item


@needs_occ
class WalkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from OCP.GeomAbs import GeomAbs_BSplineSurface

        made = plan(confirmed([
            item("e", "sphere", diameter=20, portion="whole"),
            item("h", "hole", on=("e", "surface"), diameter=6, depth=THROUGH, place={"latitude": 40.0, "angle": 25.0}),
            item("f", "fillet", radius=2, edges=("h", "top")),
        ]))  # fmt: skip
        cls.view = BrepView(build_plan(made).result.shape)
        (cls.face,) = [k for k, s in enumerate(cls.view._surfaces) if s.GetType() == GeomAbs_BSplineSurface]

    def spread(self, off: float) -> tuple[np.ndarray, np.ndarray]:
        """Points of the fillet, each moved off it square to it by up to ``off``, and by how much."""
        from OCP.gp import gp_Pnt, gp_Vec

        surface = self.view._surfaces[self.face]
        rng = np.random.default_rng(7)
        u0, u1, v0, v1 = self.view._walk(self.face).box
        found, by = [], rng.uniform(-off, off, 500)
        for u, v, d in zip(rng.uniform(u0, u1, 500), rng.uniform(v0, v1, 500), by, strict=True):
            p, su, sv = gp_Pnt(), gp_Vec(), gp_Vec()
            surface.D1(float(u), float(v), p, su, sv)
            n = su.Crossed(sv).Normalized()
            found.append((p.X() + d * n.X(), p.Y() + d * n.Y(), p.Z() + d * n.Z()))
        return np.array(found), np.abs(by)

    def test_the_nearest_point(self) -> None:
        points, by = self.spread(0.4)
        walk = self.view._walk(self.face)
        foot, u, v = walk.feet(points)
        self.assertLess(float(np.max(np.abs(np.linalg.norm(points - foot, axis=1) - by))), 1e-9)
        # each foot is the surface's own point at the parameters told
        self.assertLess(float(np.max(np.linalg.norm(walk._at(u, v)[0] - foot, axis=1))), 1e-12)

    def test_past_the_surface_s_end(self) -> None:
        # The point of its end nearest, found along the end (the ball's middle, far from it, has a foot too).
        walk = self.view._walk(self.face)
        for q in (np.array([[0.0, 0.0, 0.0]]), np.array([[30.0, 10.0, 25.0]])):
            foot, _, _ = walk.feet(q)
            self.assertLessEqual(float(np.linalg.norm(q - foot)), float(np.min(np.linalg.norm(q - walk.points, axis=1))))

    def test_asked_of_the_part(self) -> None:
        points, by = self.spread(0.01)
        self.assertEqual((by <= 0.005).tolist(), self.view.near(points, np.full(len(points), 0.005)).tolist())
        measured = self.view._measured(points[:20])
        self.assertLess(float(np.max(np.abs(self.view.distance(points[:20]) - measured))), 1e-7)

    def test_few_are_measured(self) -> None:
        # Points of the face within their tolerances: none is one of OpenCascade's distances.
        from unittest import mock

        points, _ = self.spread(0.001)
        with mock.patch.object(type(self.view), "_measured", side_effect=AssertionError("measured")):
            self.assertTrue(self.view.near(points, np.full(len(points), 0.002)).all())


if __name__ == "__main__":
    unittest.main()

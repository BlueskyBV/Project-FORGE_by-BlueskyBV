"""V2: where rays cross a part's faces, many at once (docs/V2-stage4.md 13.2; forge_occ.rays).

Every ray through every shape of the zoo and a cone, a ball and a slot cut
into each other: the crossings are OpenCascade's own, one ray at a time, where
neither grazes; and each ungrazed ray goes in and out by turns, out at the
last.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import build, needs_occ, zoo


def _rays(view: Any, seed: int, n: int) -> tuple[Any, Any]:
    box = view.bounds()
    lo, hi = np.array(box.lo), np.array(box.hi)
    random = np.random.default_rng(seed)
    points = random.uniform(lo - 1.0, hi + 1.0, (n, 3))
    ways = random.uniform(-1.0, 1.0, (n, 3))
    ways[::6] = np.eye(3)[random.integers(0, 3, len(ways[::6]))]  # along an axis
    return points, ways / np.sqrt((ways * ways).sum(axis=1))[:, None]


def _one_at_a_time(shape: Any, points: Any, ways: Any) -> list[list[float]]:
    from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
    from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector

    hits = IntCurvesFace_ShapeIntersector()
    hits.Load(shape, 1e-9)
    found = []
    for p, d in zip(points.tolist(), ways.tolist(), strict=True):
        hits.Perform(gp_Lin(gp_Pnt(*p), gp_Dir(*d)), 0.0, float("inf"))
        found.append(sorted(float(hits.WParameter(i)) for i in range(1, hits.NbPnt() + 1) if hits.WParameter(i) > 0.0))
    return found


@needs_occ
class RaysTests(unittest.TestCase):
    def _held(self, shape: Any, seed: int, n: int = 240) -> None:
        from forge_occ.view import BrepView

        view = BrepView(shape)
        points, ways = _rays(view, seed, n)
        found, theirs = view.crossings(points, ways), _one_at_a_time(shape, points, ways)
        self.assertLess(int(found.grazed.sum()), n // 8)
        for k in np.flatnonzero(~found.grazed).tolist():
            mine = found.ray == k
            self.assertEqual(int(mine.sum()), len(theirs[k]), (k, points[k], ways[k]))
            np.testing.assert_allclose(found.t[mine], theirs[k], atol=1e-6)
            entering = found.entering[mine]
            self.assertFalse(len(entering) and bool(entering[-1]))
            self.assertTrue(bool(np.all(entering[1:] != entering[:-1])))

    def test_the_zoo(self) -> None:
        for n, (name, document) in enumerate(sorted(zoo().items())):
            with self.subTest(name):
                self._held(build(document).shape, n, 120)

    def test_a_cone_a_ball_and_a_slot(self) -> None:
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
        from OCP.BRepPrimAPI import (
            BRepPrimAPI_MakeBox,
            BRepPrimAPI_MakeCone,
            BRepPrimAPI_MakeSphere,
        )
        from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

        cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(1, 2, 3), gp_Dir(0.3, 0.4, 1.0)), 12.0, 3.0, 20.0).Shape()
        with_ball = BRepAlgoAPI_Fuse(cone, BRepPrimAPI_MakeSphere(gp_Pnt(6, 8, 18), 7.0).Shape()).Shape()
        self._held(BRepAlgoAPI_Cut(with_ball, BRepPrimAPI_MakeBox(gp_Pnt(-20, 1, -5), 40.0, 3.0, 40.0).Shape()).Shape(), 7, 600)


if __name__ == "__main__":
    unittest.main()

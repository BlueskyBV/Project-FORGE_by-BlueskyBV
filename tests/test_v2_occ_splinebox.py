"""V2: a B-spline face's box holds all of it (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-sixth part;
forge_occ.view.BrepView._face_boxes).

A fuzz found a dome 9.83 mm across, its rim rounded 0.99 mm, failed by the
judge: OpenCascade makes the rounding a B-spline, and its optimal box fell
3.6e-3 mm short of it at its seam, so the points of the spec's surface there
were taken for far from all the part (a point in no face's box is far,
exactly). (Forge makes that rounding itself since, the torus it is: here
OpenCascade's own is asked for.) Where a face's surface or an edge of it has no closed form, its
poles' box is added too, which holds a B-spline surely.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A dome, its rim rounded."
SO = {"assumed": "so"}


def _spec(across: float, radius: float) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    b = number_words(_TEXT)
    items = [
        {"id": "d", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", across),
         "portion": {"choose": "upper_half", "from": SO}},
        {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("round", radius),
         "edges": {"of": "d", "which": "bottom"}},
    ]  # fmt: skip
    report = check_draft(b, draft("part", items), strict=False)
    assert not report.problems, report.problems
    return lock(report, b, by="draft", strict=False)


#: The fuzz's dome, and one whose rounding's optimal box held it.
CASES = {"9.83 mm across, rounded 0.99 mm (a fuzz's)": (9.83, 0.99), "10 mm across": (10.0, 0.99)}


@needs_occ
class SplineBoxes(unittest.TestCase):
    def test_each_b_spline_face_is_in_its_box(self) -> None:
        import numpy as np
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_BSplineSurface

        for name, (across, radius) in CASES.items():
            with self.subTest(name):
                with mock.patch("forge_occ.make._by_sections", lambda *args: None):
                    built = build_plan(plan(_spec(across, radius)))
                assert built.result is not None
                view = BrepView(built.result.shape)
                splines = 0
                for face, (lo, hi) in zip(view._faces, view._face_boxes, strict=True):
                    surface = BRepAdaptor_Surface(face, True)
                    if surface.GetType() != GeomAbs_BSplineSurface:
                        continue
                    splines += 1
                    us = np.linspace(surface.FirstUParameter(), surface.LastUParameter(), 181)
                    vs = np.linspace(surface.FirstVParameter(), surface.LastVParameter(), 31)
                    points = np.array([[*surface.Value(float(u), float(v)).Coord()] for u in us for v in vs])
                    self.assertTrue(np.all((points >= lo - 1e-9) & (points <= hi + 1e-9)))
                self.assertGreater(splines, 0)

    def test_built_and_judged(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (across, radius) in CASES.items():
            with self.subTest(name):
                spec = _spec(across, radius)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

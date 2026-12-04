"""V2: a parabolic or hyperbolic edge held by its face's box (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-second
part; forge_occ.boxes.add_open_conics).

The broad fuzz found a slot running round the underside of a cone of 45
degrees standing on a block, 177.3 degrees round it: each wall, square to
the cone's slope, meets the cone in a parabola, and OpenCascade's box of
each wall (its optimal box, and its poles' box) fell 0.01 mm short of the
parabola's vertex. The judge, measuring a spec point by the faces whose
boxes hold it, took OpenCascade's own distance there (0.0034 mm, to the
edge: its classifier's), and failed the part. A parabolic or hyperbolic
edge's box is its B-spline's poles', which hold it surely.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a cone on its side, a slot round the cone."
SO = {"assumed": "so"}


def _part(b: Any, angle: float, top: float = 18.38) -> list[dict[str, Any]]:
    """The fuzz's: a cone 4.6 mm across at its foot and ``top`` at its far end, 6.89 long, on a block's +y face; a
    slot 3.45 by 1.15 mm and 1.15 deep round it, ``angle`` round."""
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 40.21),
         "width": assumed("wide", 45.96), "height": assumed("high", 22.98)},
        {"id": "c", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("across", 4.6),
         "top_diameter": assumed("top", top), "length": assumed("long", 6.89), "on": {"item": "k", "face": "+y"},
         "place": {"u": {"offset": assumed("off", -2.1)}, "v": {"centred": {"assumed": "middle"}}}},
        {"id": "s", "kind": "slot", "words": cite(b, "slot"), "width": assumed("wide", 1.15),
         "length": assumed("long", 3.45), "depth": assumed("deep", 1.15), "ends": {"choose": "round", "from": SO},
         "on": {"item": "c", "face": "side"}, "place": {"angle": assumed("round", angle, "deg")},
         "along": {"choose": "x", "from": SO}},
    ]  # fmt: skip


#: Each part: the slot's angle round the cone, and the cone's far end across.
CASES = {
    "177.3 degrees round a cone of 45 degrees (a fuzz's)": (177.3, 18.38),
    "183 degrees round it": (183.0, 18.38),
    "172 degrees round it": (172.0, 18.38),
    "a cone of 44 degrees": (177.3, 18.0),
}


def _spec(angle: float, top: float) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    b = number_words(_TEXT)
    report = check_draft(b, draft("part", _part(b, angle, top)), strict=False)
    assert not report.problems, report.problems
    return lock(report, number_words(_TEXT), by="draft", strict=False)


@needs_occ
class Boxed(unittest.TestCase):
    def test_a_face_box_holds_its_parabolas(self) -> None:
        import numpy as np
        from forge_occ.occt import edges
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.GeomAbs import GeomAbs_Parabola

        built = build_plan(plan(_spec(177.3, 18.38)))
        assert built.result is not None
        view = BrepView(built.result.shape)
        held = 0
        for face, (lo, hi) in zip(view._faces, view._face_boxes, strict=True):
            for edge in edges(face):
                curve = BRepAdaptor_Curve(edge)
                if curve.GetType() != GeomAbs_Parabola:
                    continue
                t0, t1 = curve.FirstParameter(), curve.LastParameter()
                for k in range(101):
                    p = curve.Value(t0 + (t1 - t0) * k / 100)
                    q = np.array([p.X(), p.Y(), p.Z()])
                    self.assertTrue(np.all(q >= lo - 1e-9) and np.all(q <= hi + 1e-9), (q, lo, hi))
                held += 1
        self.assertGreater(held, 0)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, case in CASES.items():
            with self.subTest(name):
                spec = _spec(*case)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: a cut that keeps something outside the body it cut refused, and the next construction made (V2-stage4b-0c.md 3.5,
revision 28, step 4's seventy-second part; V2-stage3.md 8.2; forge_occ.aftercheck.check_within).

The fuzz of holes, letters and threads found a countersunk hole right
through a dome 32.64 mm across, 0.23 degrees off its pole: OpenCascade's
cut kept the hole's tool's end as a skin 0.06 mm under the dome's flat
face, the part valid and its volume all but unchanged, and only the judge
found it (half a degree off, or the hole narrower, built). What a cut
keeps, or an intersection, lies in what it was made from: a vertex of the
result, or a point along one of its edges, past the box surely holding
that refuses the construction, and the next is made.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A dome with a countersunk hole right through it by its top, its rim bevelled."
SO = {"assumed": "so"}


def _part(b: Any, bevelled: bool, sunk: bool = True) -> list[dict[str, Any]]:
    """The fuzz's: a dome 32.64 mm across, its flat face's rim bevelled 0.97 mm, a hole 4.98 mm across right through
    it 0.23 degrees off its pole, countersunk 10.5 mm across at 100 degrees."""
    hole: dict[str, Any] = {
        "id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 4.98),
        "depth": {"through": True, "from": SO}, "on": {"item": "d", "face": "surface"},
        "place": {"latitude": assumed("lat", 89.77, "deg"), "angle": assumed("round", 250.76, "deg")},
    }  # fmt: skip
    if sunk:
        hole["countersink"] = {"diameter": assumed("across", 10.5), "angle": assumed("sink", 100.0, "deg")}
    return [
        {"id": "d", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 32.64),
         "portion": {"choose": "upper_half", "from": SO}},
        *([{"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.97),
            "edges": {"of": "d", "which": "bottom"}}] if bevelled else []),
        hole,
    ]  # fmt: skip


#: Each part: its rim bevelled, and its hole countersunk.
CASES = {
    "its rim bevelled (a fuzz's)": (True, True),
    "its rim left": (False, True),
    "its hole plain": (False, False),
}


@needs_occ
class Within(unittest.TestCase):
    def test_a_point_past_the_body_is_refused(self) -> None:
        from forge_occ.aftercheck import check_within
        from forge_occ.errors import AfterCheckError
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.gp import gp_Pnt

        body = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 10.0, 10.0).Shape()
        inside = BRepPrimAPI_MakeBox(gp_Pnt(1, 1, 0), 2.0, 2.0, 10.0).Shape()
        check_within(inside, body, "a cut keeps nothing outside the body")
        skin = BRepPrimAPI_MakeBox(gp_Pnt(1, 1, -0.06), 2.0, 2.0, 0.02).Shape()
        with self.assertRaises(AfterCheckError):
            check_within(skin, body, "a cut keeps nothing outside the body")


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.checks import check_draft
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (bevelled, sunk) in CASES.items():
            with self.subTest(name):
                b = number_words(_TEXT)
                report = check_draft(b, draft("part", _part(b, bevelled, sunk)), strict=False)
                self.assertEqual(report.problems, ())
                spec = lock(report, number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

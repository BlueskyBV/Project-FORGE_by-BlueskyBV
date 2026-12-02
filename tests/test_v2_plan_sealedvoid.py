"""V2: a hollow sealed in the part kept through a rounding made after it (V2-stage4b-0c.md 3.5, revision 28, step 4's
fifty-sixth part; forge_occ.make._voids_kept).

What stands on a face over a cut made before it seals the cut (a hollow
sealed under a lid: placement._check_mouth_covered). A broad fuzz of the
solver and the judge found a hole in a tube's bore under a round-ended tab
standing there, its foot carried into the wall over the hole's mouth, and
the bore's rims bevelled after: OpenCascade's chamfer rebuilt the solid from
the shell it rounded and left out the sealed hollow, the hole filled. The
hollows a rounding loses are put back as they were.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a tube, a hole and a tab in its bore, its bore bevelled."
SO = {"assumed": "so"}


def _part(b: Any, bevelled: bool) -> list[dict[str, Any]]:
    """A block; a tube 19.06 across with a 7.62 mm bore, 21.18 long, on its -x face; a hole 1.06 across and 2.12 deep
    in the bore at 173.4 degrees; a round-ended tab 4.24 by 3.18, 1.06 thick, in the bore at 164.2 degrees, over the
    hole's mouth; the bore's rims bevelled 0.4 mm (a fuzz's)."""
    found = [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 42.36),
         "width": assumed("wide", 37.06), "height": assumed("high", 47.65)},
        {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 19.06),
         "inner_diameter": assumed("bore", 7.62), "length": assumed("long", 21.18), "on": {"item": "k", "face": "-x"},
         "place": {"u": {"centred": {"assumed": "middle"}}, "v": {"offset": assumed("off", 0.8)}}},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 1.06),
         "depth": assumed("deep", 2.12), "on": {"item": "t", "face": "bore"},
         "place": {"angle": assumed("round", 173.4, "deg")}},
        {"id": "a", "kind": "tab", "words": cite(b, "tab"), "length": assumed("long", 4.24),
         "width": assumed("wide", 3.18), "thickness": assumed("thick", 1.06), "end": {"choose": "round", "from": SO},
         "on": {"item": "t", "face": "bore"}, "place": {"angle": assumed("round", 164.2, "deg")},
         "thickness_along": {"choose": "x", "from": SO}},
    ]  # fmt: skip
    if bevelled:
        found.append({"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("so", 0.4),
                      "edges": {"of": "t", "which": "bore"}})  # fmt: skip
    return found


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_the_hollow_is_kept(self) -> None:
        from forge_checks.classes import Verdict
        from forge_occ.occt import shells
        from forge_plan import plan
        from forge_spec.checks import check_draft
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        brief = number_words(_TEXT)
        for bevelled in (False, True):
            with self.subTest(bevelled=bevelled):
                report = check_draft(brief, draft("part", _part(brief, bevelled)), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                spec = lock(report, brief, by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(len(shells(built.result.shape)), 2)  # its outside, and the hole sealed in it
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

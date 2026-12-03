"""V2: copies of a cut, or of what stands, just touching (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-fourth part;
forge_spec.placement._check_touching_apart).

A fuzz of what is put on the ends of pegs in a tube's bore found two holes
2.5 across in a row 2.5 apart on each end: just touching, the material
between them is nothing along a line, and the part was built with a wall
there where the spec has none (the judge failed it). Copies of a cut, or of
what stands and may not overlap (a boss), just touching (their round
outlines tangent) are asked about, as copies of a body just touching are
(the fifty-seventh part): apart.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A plate with holes or bosses in a row."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, kind: str, pitch: float, count: int = 2) -> list[dict[str, Any]]:
    plate = {"id": "h", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 30.0),
             "width": assumed("wide", 20.0), "height": assumed("high", 5.0)}  # fmt: skip
    place = {"u": MIDDLE, "v": MIDDLE, "pattern": {"row": {"axis": {"choose": "u", "from": SO},
                                                           "count": {"count": count, "from": SO},
                                                           "pitch": assumed("pitch", pitch)}}}  # fmt: skip
    if kind == "hole":
        row = {"id": "s", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", 2.5),
               "depth": assumed("deep", 0.7), "on": {"item": "h", "face": "+z"}, "place": place}  # fmt: skip
    else:
        row = {"id": "s", "kind": "boss", "words": cite(b, "bosses"), "diameter": assumed("across", 2.5),
               "height": assumed("high", 1.0), "on": {"item": "h", "face": "+z"}, "place": place}  # fmt: skip
    return [plate, row]


_TOUCH = "copies 1 and 2 of s just touch, along a line where the part would meet itself: should they stand apart?"

#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "two holes 2.5 across 2.5 apart (a fuzz's)": (lambda b: _part(b, "hole", 2.5), _TOUCH),
    "2.6 apart": (lambda b: _part(b, "hole", 2.6), None),
    "2.4 apart, overlapping": (lambda b: _part(b, "hole", 2.4), "copies 1 and 2 of s overlap"),
    "two bosses so": (lambda b: _part(b, "boss", 2.5), _TOUCH),
    "1600 holes so": (lambda b: _part(b, "hole", 2.5, 1600), _TOUCH),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(make), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: letters on a face of what is moved, reading up its own way (V2-stage4b-0c.md 3.5, revision 28, step 4's
sixty-seventh part; forge_plan.letters.letters_step).

The fuzz of holes, letters and threads found the word "hi" engraved on the
side of a post standing on a dome 51 degrees from its top, failed by the
judge: the planner read the letters' up as the face's second axis named as
it stands upright, the part's z, not moved with the post. On a face of what
is moved (standing on a ball, on a cone or round a side; turned or leaning),
its letters' up is moved with it, as the oracle makes them, upright then
moved.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A dome or a rod with a post on it, letters on the post's side."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, host: str, face: str, mode: str) -> list[dict[str, Any]]:
    if host == "dome":
        body = {"id": "s", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 30.0),
                "portion": {"choose": "upper_half", "from": SO}}  # fmt: skip
        on, place = "surface", {"latitude": assumed("lat", 50.0, "deg"), "angle": assumed("round", 30.0, "deg")}
    else:
        body = {"id": "s", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 30.0),
                "length": assumed("long", 30.0)}  # fmt: skip
        on, place = "side", {"angle": assumed("round", 40.0, "deg")}
    return [
        body,
        {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 6.0),
         "width": assumed("wide", 4.0), "height": assumed("high", 8.0), "on": {"item": "s", "face": on},
         "place": place},
        {"id": "t", "kind": "text", "words": cite(b, "letters"), "text": {"text": "AB", "from": SO},
         "height": assumed("high", 1.5), "depth": assumed("deep", 0.5), "mode": {"choose": mode, "from": SO},
         "on": {"item": "p", "face": face}, "place": {"u": MIDDLE, "v": MIDDLE}},
    ]  # fmt: skip


#: Each part: what the post stands on, the face of it the letters are on, and how they are made.
CASES = {
    "engraved on a post's side, the post on a dome (a fuzz's)": ("dome", "+y", "engrave"),
    "embossed on its other side": ("dome", "+x", "emboss"),
    "engraved on a post round a rod's side": ("rod", "+y", "engrave"),
}


def _report(host: str, face: str, mode: str) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    b = number_words(_TEXT)
    report = check_draft(b, draft("part", _part(b, host, face, mode)), strict=False)
    assert not report.problems, report.problems
    return report


def _spec(host: str, face: str, mode: str) -> Any:
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    return lock(_report(host, face, mode), number_words(_TEXT), by="draft", strict=False)


class Placed(unittest.TestCase):
    def test_the_letters_are_on_a_moved_face(self) -> None:
        for name, case in CASES.items():
            with self.subTest(name):
                (copy,) = _report(*case).layout.instances["t"]
                self.assertIsNotNone(copy.frame)
                self.assertLess(abs(copy.normal[2]), 0.999)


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

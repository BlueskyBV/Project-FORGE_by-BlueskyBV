"""V2: a cut's rim rounded to leave a sliver of its face, and copies side by side, their far edges rounded
(V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-third part; forge_spec.items.checks._common.rim_reached_into,
copies_joined).

A fuzz of what is put on the ends of pegs round a rod found a rectangular
pocket on each end, its corner 0.22 mm from the end's rim, its own rim
rounded 0.19 mm: OpenCascade made an invalid solid every way; rounded 0.15
mm it built. A rounding of a cut's rim within its size of the face's edge
runs off it (asked, the fifty-fifth part); within that and twice
``SLIVER`` more it leaves a sliver of the face between them, as a rounding
as big as fits leaves one beside its edges: asked too. And two posts on
each end in a row as far apart as they are wide, their top edges rounded:
OpenCascade's edge ran on past one onto the other. Side by side, a side of
each along the other's, their far faces are one, as copies that overlap
have: UNABLE, as theirs is (V2-gaps.md).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A rod with pegs round it, with pockets or posts on their ends, rounded."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _rod(b: Any, across: float, pegs: float, long: float, count: int, angle: float) -> list[dict[str, Any]]:
    return [
        {"id": "h", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", across),
         "length": assumed("long", 30.0)},
        {"id": "p", "kind": "cylinder", "words": cite(b, "pegs"), "diameter": assumed("across", pegs),
         "length": assumed("long", long), "on": {"item": "h", "face": "side"},
         "place": {"angle": assumed("so", angle, "deg"),
                   "pattern": {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}}},
    ]  # fmt: skip


def _rounded(b: Any, size: float) -> dict[str, Any]:
    return {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", size),
            "edges": {"of": "s", "which": "top"}}  # fmt: skip


def _pocket(b: Any, size: float) -> list[dict[str, Any]]:
    """Six pegs 8.3 across round a rod 22.6 across from 314.5 degrees, on each end a pocket 4.7 by 2.3, 1 along its u
    and -0.9 along its v, its corner 0.223 mm from the end's rim (a fuzz's), its rim rounded ``size``."""
    pocket = {"id": "s", "kind": "pocket", "words": cite(b, "pockets"), "shape": {"choose": "rectangle", "from": SO},
              "length": assumed("long", 4.7), "width": assumed("wide", 2.3), "depth": assumed("deep", 0.5),
              "on": {"item": "p", "face": "+end"},
              "place": {"u": {"offset": assumed("off", 1.0)}, "v": {"offset": assumed("off", -0.9)}}}  # fmt: skip
    return [*_rod(b, 22.6, 8.3, 4.5, 6, 314.5), pocket, _rounded(b, size)]


def _posts(b: Any, pitch: float) -> list[dict[str, Any]]:
    """Four pegs 6.4 across round a rod 14.8 across, on each end two posts 2.6 by 1.7 in a row along its v ``pitch``
    apart (a fuzz's: 1.7, as far apart as they are wide), their top edges rounded 0.09 mm."""
    posts = {"id": "s", "kind": "post", "words": cite(b, "posts"), "length": assumed("long", 2.6),
             "width": assumed("wide", 1.7), "height": assumed("high", 1.4), "on": {"item": "p", "face": "+end"},
             "place": {"u": MIDDLE, "v": MIDDLE, "pattern": {"row": {"axis": {"choose": "v", "from": SO},
                                                                      "count": {"count": 2, "from": SO},
                                                                      "pitch": assumed("pitch", pitch)}}}}  # fmt: skip
    return [*_rod(b, 14.8, 6.4, 6.4, 4, 0.0), posts, _rounded(b, 0.09)]


#: Each part, and what is said of it (its kind, a question resting on assumed values a fault, and a part of its
#: message), or None where it is built and judged.
CASES: dict[str, tuple[Any, tuple[str, str] | None]] = {
    "a pocket's rim rounded 0.19 mm, 0.223 mm from the end's rim (a fuzz's)": (
        lambda b: _pocket(b, 0.19), ("fault", "is 0.223 mm from the face's edge: the rounding would leave a sliver "
                                              "of the face, less than 0.1 mm across, between them")),
    "rounded 0.25 mm, past it": (lambda b: _pocket(b, 0.25), ("fault", "the rounding would run off it")),
    "rounded 0.1 mm": (lambda b: _pocket(b, 0.1), None),
    "two posts side by side, their top edges rounded (a fuzz's)": (
        lambda b: _posts(b, 1.7), ("unable", "copies that stand side by side, as s's copies 1 and 2 do")),
    "apart": (lambda b: _posts(b, 2.2), None),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [(p.kind, p.message) for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    kind, words = said
                    self.assertTrue(any(k == kind and words in m for k, m in found), found)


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

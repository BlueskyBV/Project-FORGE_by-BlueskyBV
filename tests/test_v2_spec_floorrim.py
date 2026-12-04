"""V2: what is on a pocket's floor within a rounding of its floor's rim, asked about (V2-stage4b-0c.md 3.5, revision 28,
step 4's sixty-eighth part; forge_spec.items.checks._common.floor_reached_into).

The fuzz of holes, letters and threads found a round pocket 2.86 mm across
in a rod's end, its floor's rim bevelled 0.61 mm, and a hole 1.01 mm across
on its floor 0.67 mm off its middle: the bevel fills the corner round the
floor, out over it by its size, after the hole, and OpenCascade made no
bevel. What is on a pocket's floor within a rounding (a bevel) of its
floor's rim is asked about, as round a body's edges: further in, or a
smaller rounding.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a pocket, its floor's rim rounded or bevelled, a hole in its floor."
_ROD = "A rod with a pocket in its end, its floor's rim bevelled, a hole in its floor."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(b: Any, shape: str, bevel: bool, off: float) -> list[dict[str, Any]]:
    sizes = ({"length": assumed("long", 8.0), "width": assumed("wide", 8.0)} if shape == "rectangle"
             else {"diameter": assumed("across", 8.0)})  # fmt: skip
    rounding = {"size": assumed("bevel", 1.0)} if bevel else {"radius": assumed("round", 1.0)}
    return [
        {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 30.0),
         "width": assumed("wide", 30.0), "height": assumed("high", 10.0)},
        {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": shape, "from": SO}, **sizes,
         "depth": assumed("deep", 3.0), "on": {"item": "k", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 1.0),
         "depth": assumed("deep", 2.0), "on": {"item": "p", "face": "bottom"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", off)}}},
        {"id": "r", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
         **rounding, "edges": {"of": "p", "which": "bottom"}},
    ]  # fmt: skip


def _rod(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: a round pocket 2.86 mm across in a rod's end, its floor's rim bevelled 0.61 mm, a hole 1.01 mm
    across 0.67 mm off its middle."""
    return [
        {"id": "k", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 12.7),
         "length": assumed("long", 30.95)},
        {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "circle", "from": SO},
         "diameter": assumed("across", 2.86), "depth": assumed("deep", 1.06), "on": {"item": "k", "face": "+end"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", -2.98)}}},
        {"id": "r", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.61),
         "edges": {"of": "p", "which": "bottom"}},
        {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 1.01),
         "depth": assumed("deep", 1.76), "on": {"item": "p", "face": "bottom"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", -0.67)}}},
    ]  # fmt: skip


def _asked(verb: str) -> str:
    return f"h copy 1 on p's bottom face is within 1 mm of an edge that r {verb}"


#: Each part's brief and items, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[str, Any, str | None]] = {
    "by a square pocket's wall, its floor bevelled": (_TEXT, lambda b: _part(b, "rectangle", True, 3.0),
                                                      _asked("bevels")),
    "by a round pocket's wall, its floor rounded": (_TEXT, lambda b: _part(b, "circle", False, 3.0),
                                                    _asked("rounds")),
    "in the middle of the square one": (_TEXT, lambda b: _part(b, "rectangle", True, 1.0), None),
    "in the middle of the round one": (_TEXT, lambda b: _part(b, "circle", False, 1.0), None),
    "the fuzz's, in a rod's end": (_ROD, _rod, "h copy 1 on p's bottom face is within 0.61 mm of an edge that r"),
}  # fmt: skip


def _report(text: str, make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(text), draft("part", make(number_words(text))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (text, make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(text, make).problems]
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

        for name, (text, make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(text, make), number_words(text), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

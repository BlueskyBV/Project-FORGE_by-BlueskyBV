"""V2: a round cut all within another's, wherever each is, and one whose wall just touches a box's side, asked about
(V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-fifth part; forge_spec.placement._check_swallowed,
_check_wall_touching).

The broad fuzz found a hole 1.04 mm across on a round pocket's floor in a
rod's side, where a hole 4.16 mm across through everything came out of the
rod across the pocket: the first hole lay all within the second, removed
nothing, and OpenCascade's cut was refused. A round cut whose whole tool lies
within another round cut's is nowhere on the part, as one within another's
mouth on the same face is: asked about. And a hole 2.2 mm across through
everything, its wall just touching the underside of a post 1.48 mm thick it
went through: the part meets itself along a line there, and the judge
couldn't hold its end. A round cut's wall just touching a box's side along
it is asked about, as copies just touching are.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_ROD = "A rod with a hole through it, a pocket in its side and a hole in the pocket's floor."
_BLOCK = "A block with a post on a side and a hole through everything from the side across."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _rod(pocket_at: float) -> Any:
    """The fuzz's: a rod 41.64 mm across and long; a hole 4.16 mm across through everything, 198.4 degrees round; a
    round pocket 4.16 mm across and deep, ``pocket_at`` round; on its floor a hole 1.04 mm across, 2.08 deep, 1.5 mm
    off its middle."""
    def make(b: Any) -> list[dict[str, Any]]:
        return [
            {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 41.64),
             "length": assumed("long", 41.64)},
            {"id": "g", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 4.16),
             "depth": {"through_all": True, "from": SO}, "on": {"item": "r", "face": "side"},
             "place": {"angle": assumed("round", 198.4, "deg")}},
            {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "circle", "from": SO},
             "diameter": assumed("across", 4.16), "depth": assumed("deep", 4.16), "on": {"item": "r", "face": "side"},
             "place": {"angle": assumed("round", pocket_at, "deg")}},
            {"id": "h", "kind": "hole", "words": cite(b, "hole", 2), "diameter": assumed("across", 1.04),
             "depth": assumed("deep", 2.08), "on": {"item": "p", "face": "bottom"},
             "place": {"u": {"offset": assumed("off", 1.5)}, "v": MIDDLE}},
        ]  # fmt: skip

    return make


def _block(off: float) -> Any:
    """The fuzz's: a block 29.66 by 28.5 by 18.56 mm; a post 2.92 by 1.48 by 2.78 on its +y side, 2.16 mm up off its
    middle; a hole 2.2 mm across through everything from its -y side, ``off`` up off its middle."""
    def make(b: Any) -> list[dict[str, Any]]:
        return [
            {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 29.66),
             "width": assumed("wide", 28.5), "height": assumed("high", 18.56)},
            {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 2.92),
             "width": assumed("wide", 1.48), "height": assumed("high", 2.78), "on": {"item": "k", "face": "+y"},
             "place": {"u": MIDDLE, "v": {"offset": assumed("off", 2.16)}}},
            {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 2.2),
             "depth": {"through_all": True, "from": SO}, "on": {"item": "k", "face": "-y"},
             "place": {"u": MIDDLE, "v": {"offset": assumed("off", off)}}},
        ]  # fmt: skip

    return make


_WITHIN = "h copy 1 lies wholly within g copy 1, all of its cut g's: it is nowhere on the part"
_TOUCHES = "h copy 1's wall just touches the -z side of p copy 1 along a line"

#: Each part's brief and items, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[str, Any, str | None]] = {
    "a hole on a pocket's floor within a hole through the rod (a fuzz's)": (_ROD, _rod(15.7), _WITHIN),
    "the pocket a quarter turn round": (_ROD, _rod(105.0), None),
    "a hole through everything touching a post's underside (a fuzz's)": (_BLOCK, _block(2.52), _TOUCHES),
    "0.2 mm higher, cutting into it": (_BLOCK, _block(2.72), None),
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

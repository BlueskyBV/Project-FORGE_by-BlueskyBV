"""V2: a box's foot hanging off its face at a corner, rounded where the face's edge runs through the corner's rounding,
asked about (V2-stage4b-0c.md 3.5, revision 28, step 4's seventieth part; forge_spec.items.checks._common.rim_runs_off).

The fuzz of holes, letters and threads found a block 9.89 by 8.47 mm on a
dome's flat end 11.09 mm across, its corners just off it, its edges all
rounded 0.64 mm: OpenCascade made no fillet. Past the face, a foot's rim is
an edge, its rounding running in over the foot by its size; at a corner
off the face, the rounding of both its edges meets, and where the face's
edge runs through that, OpenCascade makes none (a block hanging 0.5 mm off
a plate's edge, rounded 0.6 mm, too; 0.7 mm off, it builds). What hangs off
a face at a corner within its rounding's size of the face's edge is asked
about: further onto the face or off it, or a smaller rounding. An edge
running off the face partway, the face's edge crossing it away from its
corners, is rounded.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A plate, a rod, a tube or a dome with a block on it, the block's foot rounded."
SO = {"assumed": "so"}


def _host(b: Any, kind: str) -> tuple[dict[str, Any], str]:
    """What the block stands on, and its face: a plate 20 mm square, a rod's or a tube's end, a dome's flat end."""
    if kind == "plate":
        return {"id": "k", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 20.0),
                "width": assumed("wide", 20.0), "height": assumed("high", 6.0)}, "+z"  # fmt: skip
    if kind == "rod":
        return {"id": "k", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 12.0),
                "length": assumed("long", 10.0)}, "+end"  # fmt: skip
    if kind == "tube":
        return {"id": "k", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 20.0),
                "inner_diameter": assumed("bore", 10.0), "length": assumed("long", 10.0)}, "+end"  # fmt: skip
    return {"id": "k", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 11.09),
            "portion": {"choose": "upper_half", "from": SO}}, "-end"  # fmt: skip


def _part(kind: str, long: float, wide: float, off: float, which: str = "bottom", size: float = 0.6) -> Any:
    """A block ``long`` by ``wide`` and 3 high on ``kind``'s face, ``off`` its middle along its first axis, its
    ``which`` edges rounded ``size``."""
    def make(b: Any) -> list[dict[str, Any]]:
        host, face = _host(b, kind)
        return [
            host,
            {"id": "p", "kind": "block", "words": cite(b, "block"), "length": assumed("long", long),
             "width": assumed("wide", wide), "height": assumed("high", 3.0), "on": {"item": "k", "face": face},
             "place": {"u": {"offset": assumed("off", off)}, "v": {"centred": {"assumed": "middle"}}}},
            {"id": "r", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("round", size),
             "edges": {"of": "p", "which": which}},
        ]  # fmt: skip

    return make


_ASKED = "a corner of p copy 1's foot hangs off k's {} face, the face's edge within {} mm of it"

#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "on a dome's flat end, its corners just off it, rounded all over (a fuzz's)": (
        _part("dome", 9.89, 8.47, -0.26, "all", 0.64), _ASKED.format("-end", 0.64)),
    "hanging 0.5 mm off a plate's edge": (_part("plate", 8.0, 6.0, 6.5), _ASKED.format("+z", 0.6)),
    "on a rod's end, its corners just off it": (_part("rod", 10.0, 9.0, 0.0), _ASKED.format("+end", 0.6)),
    "a corner just on a tube's bore's rim, its side over the bore": (_part("tube", 8.0, 8.0, 7.0),
                                                                     _ASKED.format("+end", 0.6)),
    "hanging 0.7 mm off the plate's edge": (_part("plate", 8.0, 6.0, 6.7), None),
    "flush with it, rounded all over": (_part("plate", 8.0, 6.0, 6.0, "all"), None),
    "on the rod's end, its edges running off it partway": (_part("rod", 8.0, 6.0, 3.0), None),
    "its corners just off it, rounded 0.2 mm": (_part("rod", 10.0, 9.0, 0.0, size=0.2), None),
    "over the tube's bore, its corners on its end": (_part("tube", 8.0, 8.0, 7.2), None),
}  # fmt: skip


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

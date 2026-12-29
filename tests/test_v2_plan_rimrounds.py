"""V2: a hollowed body's rim, rounded after its hollow, running on round an edge rounded before it (V2-stage4b-0c.md
3.5, revision 28, step 4's fifty-third part; frame.md, "The order"; edges.md; solve._common._rim_runs_on).

A broad fuzz of the solver and the judge found a block, its bottom edges
rounded, hollowed open at a side, accepted and not built: made after the
hollow, the round of the rim's bottom edge runs on smoothly round the end of
its side's bottom edge's round, made before, and up the rim's side, which the
spec doesn't round (OpenCascade asked to round edges no query names). Asked
now: round that edge too, or leave one of them. Where another rounding rounds
it, the first made would round both: UNABLE, for now (V2-gaps.md, 4). A
rounding of every edge, or of the top edges with the vertical ones, open at
the top, runs on round the rim as it should, and is built; a bevel made before
ends in a corner the round stops at. Copies of a box overlapping on one face,
their far faces' edges rounded, or their joint where they stand side by side,
a side of each on one line with the other's, run on into each other: UNABLE,
for now (V2-gaps.md, 5); rods overlapping so keep each their own joint.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block, hollowed, its edges rounded and bevelled."
SO = {"assumed": "so"}


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 20.0),
            "width": assumed("wide", 16.0), "height": assumed("high", 12.0)}  # fmt: skip


def _round(b: Any, which: str, name: str = "f", bevel: bool = False) -> dict[str, Any]:
    return {"id": name, "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
            ("size" if bevel else "radius"): assumed("so", 0.3), "edges": {"of": "b", "which": which}}  # fmt: skip


def _shell(b: Any, face: str = "+x") -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": cite(b, "hollowed"), "of": "b", "thickness": assumed("wall", 1.0),
            "open": {"faces": [face], "from": SO}}  # fmt: skip


#: Each part, and what is said of it (a piece of the issue), or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "its bottom edges rounded, open at a side": (
        lambda b: [_block(b), _round(b, "bottom"), _shell(b)],
        "f rounds b's -z-+x edge, which borders its open +x side, and its -z-+y edge, which ends there"),
    "the shell drafted first": (lambda b: [_block(b), _shell(b), _round(b, "bottom")], "up the rim's +x-+y edge"),
    "its bottom and its vertical edges by two": (
        lambda b: [_block(b), _round(b, "bottom"), _round(b, "vertical", "g"), _shell(b)],
        "Forge doesn't yet round, after a hollow, a rim's edges that run on smoothly into each other by two roundings"),
    # Step 4's eighty-third part: two of the open side's own edges, the first's round taking the rim's inside corner.
    "its vertical edges rounded, then its bottom ones bevelled, open at a side": (
        lambda b: [_block(b), _round(b, "vertical"), _round(b, "bottom", "g", True), _shell(b)],
        "Forge doesn't yet round, after a hollow, two edges of one open side by two roundings, the first a fillet"),
    "open at the top": (
        lambda b: [_block(b), _round(b, "vertical"), _round(b, "bottom", "g", True), _shell(b, "+z")], None),
    "every edge rounded, open at a side": (lambda b: [_block(b), _round(b, "all"), _shell(b)], None),
    "its vertical and its top edges, open at the top": (
        lambda b: [_block(b), _round(b, "vertical"), _round(b, "top", "g"), _shell(b, "+z")], None),
    "its bottom edges bevelled, open at a side": (lambda b: [_block(b), _round(b, "bottom", bevel=True), _shell(b)],
                                                  None),
    # Revision 28, step 4's fifty-fourth part: a dome hollowed open at its flat face, its rim rounded or bevelled
    # round its outside as well as its inside (only its inside was).
    "a dome hollowed open at its flat face, its rim rounded": (lambda b: _dome_rim(b, False), None),
    "bevelled": (lambda b: _dome_rim(b, True), None),
    # And copies on one face overlapping, their far faces one.
    "blocks in a small circle, their top edges rounded": (
        lambda b: [{**_block(b), "id": "a"}, {
            **_block(b), "length": assumed("long", 8.0), "width": assumed("wide", 6.0), "height": assumed("high", 3.0),
            "on": {"item": "a", "face": "-y"}, "place": {"u": {"centred": {"assumed": "middle"}},
                                                         "v": {"centred": {"assumed": "middle"}}, "pattern": {
                "circle": {"count": {"count": 6, "from": {"assumed": "evenly"}},
                           "diameter": assumed("across", 3.0)}}}}, _round(b, "top")],
        "Forge doesn't yet round or bevel the edges round the far face of copies that overlap, as b's copies 1 and 2 "
        "do"),
    # Revision 28, step 4's fifty-fifth part: their joint, side by side, a side of each on one line (a fuzz's).
    "two blocks 1.8 mm apart on its side, their joint bevelled": (
        lambda b: _side_by_side(b, True),
        "Forge doesn't yet round or bevel the joint of copies that overlap side by side, as c's copies 1 and 2 do"),
    "two rods overlapping there, their joint rounded": (lambda b: _side_by_side(b, False), None),
}


def _side_by_side(b: Any, boxes: bool) -> list[dict[str, Any]]:
    """Two blocks 8.05 by 9.83 (or rods 6 across) 1.8 mm (3 mm) apart on the block's +x side, their joint bevelled
    0.4 mm (rounded 0.4 mm)."""
    middle = {"centred": {"assumed": "middle"}}
    row = {"row": {"count": {"count": 2, "from": SO}, "axis": {"choose": "u", "from": SO},
                   "pitch": assumed("apart", 1.8 if boxes else 3.0)}}  # fmt: skip
    sizes = ({"length": assumed("long", 8.05), "width": assumed("wide", 9.83), "height": assumed("high", 3.58)} if boxes
             else {"diameter": assumed("across", 6.0), "length": assumed("long", 3.58)})  # fmt: skip
    copies = {"id": "c", "kind": "block" if boxes else "cylinder", "words": cite(b, "block"), **sizes,
              "on": {"item": "b", "face": "+x"}, "place": {"u": middle, "v": middle, "pattern": row}}  # fmt: skip
    joint = {"id": "f", "kind": "chamfer" if boxes else "fillet", "words": cite(b, "bevelled" if boxes else "rounded"),
             ("size" if boxes else "radius"): assumed("so", 0.4), "edges": {"of": "c", "which": "joint", "where_meets": "b"}}  # fmt: skip
    return [_block(b), copies, joint]


def _dome_rim(b: Any, bevel: bool) -> list[dict[str, Any]]:
    """A dome 10 across, hollowed 1 mm open at its flat face, its rim (``bottom``) rounded or bevelled 0.3 mm."""
    dome = {"id": "b", "kind": "sphere", "words": cite(b, "block"), "diameter": assumed("across", 10.0),
            "portion": {"choose": "upper_half", "from": SO}}  # fmt: skip
    shell = {**_shell(b, "-end"), "thickness": assumed("wall", 1.0)}
    return [dome, _round(b, "bottom", bevel=bevel), shell]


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

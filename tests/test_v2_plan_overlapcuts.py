"""V2: cuts that overlap, and bodies that fill another's bore (V2-stage4b-0c.md 3.5, revision 28, step 4's
fifty-second part; frame.md; compiler._surfaces_of).

A broad fuzz of the solver and the judge built parts whose faces the judge
measured a size by weren't there, and failed them: a slot's side in a round
pocket as deep, a pocket's end in a round pocket it crosses, a keyway's end
in another as wide in a tube's bore, the bore of a tube filled by the copy
beside it in a row. The spec has the part so (what is cut is cut, what
stands joins), and the face is nowhere on its surface: the judge gives the
size no check of its own there, face accounting holding the surface, as it
does for a box's side inside another. And a cut wholly within another's mouth
on the same face, no deeper, is nowhere on the part: it is asked about now
(a fuzz's hole within a deeper round pocket was refused, removing nothing);
as is what stands on a turned pocket's floor past its edge, into its walls,
as on an unturned one's.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block or a tube with pockets, slots, holes, keyways and tubes, and a rod."
MIDDLE = {"centred": {"assumed": "middle"}}
SO = {"assumed": "so"}


def _at(u: float | None = None, v: float | None = None, **more: Any) -> dict[str, Any]:
    return {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE,
            "v": {"offset": assumed("off", v)} if v is not None else MIDDLE, **more}  # fmt: skip


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 40.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip


def _round(b: Any, name: str, d: float, deep: float, u: float | None = None) -> dict[str, Any]:
    return {"id": name, "kind": "pocket", "words": cite(b, "pockets"), "shape": {"choose": "circle", "from": SO},
            "diameter": assumed("across", d), "depth": assumed("deep", deep), "on": {"item": "b", "face": "+z"},
            "place": _at(u)}  # fmt: skip


def _rect(b: Any, name: str, long: float, wide: float, deep: float, u: float | None = None,
          face: str = "+z", turn: float | None = None) -> dict[str, Any]:  # fmt: skip
    place = _at(u) if turn is None else _at(u, turn=assumed("turned", turn, "deg"))
    return {"id": name, "kind": "pocket", "words": cite(b, "pockets"), "shape": {"choose": "rectangle", "from": SO},
            "length": assumed("long", long), "width": assumed("wide", wide), "depth": assumed("deep", deep),
            "on": {"item": "b", "face": face}, "place": place}  # fmt: skip


def _slot(b: Any, wide: float, long: float, deep: float, v: float | None = None) -> dict[str, Any]:
    return {"id": "s", "kind": "slot", "words": cite(b, "slots"), "width": assumed("wide", wide),
            "length": assumed("long", long), "depth": assumed("deep", deep), "ends": {"choose": "round", "from": SO},
            "along": {"choose": "u", "from": SO}, "on": {"item": "b", "face": "+z"}, "place": _at(None, v)}  # fmt: skip


def _hole(b: Any, d: float, deep: float, u: float | None = None) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", d),
            "depth": assumed("deep", deep), "on": {"item": "b", "face": "+z"}, "place": _at(u)}  # fmt: skip


def _bore_keyways(b: Any) -> list[dict[str, Any]]:
    """A tube 34.5 across outside and 20.7 inside, two keyways 1.38 wide running round its bore, 20.3 degrees apart:
    the first's end in the second, deeper."""
    tube = {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 34.5),
            "inner_diameter": assumed("across", 20.7), "length": assumed("long", 27.6)}  # fmt: skip

    def keyway(name: str, angle: float, long: float, deep: float) -> dict[str, Any]:
        return {"id": name, "kind": "slot", "words": cite(b, "keyways"), "width": assumed("wide", 1.38),
                "length": assumed("long", long), "depth": assumed("deep", deep),
                "ends": {"choose": "round", "from": SO}, "on": {"item": "t", "face": "bore"},
                "place": {"angle": assumed("round", angle, "deg")}, "along": {"choose": "x", "from": SO}}  # fmt: skip

    return [tube, keyway("k", 295.8, 6.9, 1.38), keyway("j", 316.1, 4.14, 4.14)]


def _tubes_in_a_row(b: Any) -> list[dict[str, Any]]:
    """Three tubes 8.4 across outside and 5.04 inside on the block, 1.4 apart: each one's bore filled by the next."""
    return [_block(b), {"id": "t", "kind": "tube", "words": cite(b, "tubes"), "outer_diameter": assumed("across", 8.4),
                        "inner_diameter": assumed("across", 5.04), "length": assumed("long", 5.88),
                        "on": {"item": "b", "face": "+z"},
                        "place": {**_at(), "pattern": {"row": {"axis": {"choose": "u", "from": SO},
                                                               "count": {"count": 3, "from": SO},
                                                               "pitch": assumed("pitch", 1.4)}}}}]  # fmt: skip


def _on_a_turned_floor(b: Any, d: float, u: float | None = None) -> list[dict[str, Any]]:
    rod = {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", d),
           "length": assumed("long", 5.0), "on": {"item": "p", "face": "bottom"}, "place": _at(u)}  # fmt: skip
    return [_block(b), _rect(b, "p", 8.0, 8.0, 2.0, face="-z", turn=29.5), rod]


#: Each part, and what is asked about it (a piece of the question), or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "a slot's side in a round pocket as deep": (
        lambda b: [_block(b), _round(b, "p", 5.6, 3.73), _slot(b, 1.87, 3.73, 3.73, v=-1.9)], None),
    "a pocket's end in a round pocket it crosses": (
        lambda b: [_block(b), _round(b, "p", 8.0, 3.0), _rect(b, "q", 12.0, 4.0, 3.0, u=5.0)], None),
    "a keyway's end in another in a tube's bore": (_bore_keyways, None),
    "tubes in a row, each one's bore filled by the next": (_tubes_in_a_row, None),
    "a hole half in a deeper round pocket": (lambda b: [_block(b), _round(b, "p", 10.0, 5.0), _hole(b, 4.0, 3.0, u=5.0)],
                                             None),
    "a hole within a deeper round pocket": (
        lambda b: [_block(b), _round(b, "p", 10.0, 5.0), _hole(b, 4.0, 3.0)],
        "h copy 1 lies wholly within the mouth of p copy 1, on the same face and no deeper"),
    "a round pocket within a rectangular one as deep, made after it": (
        lambda b: [_block(b), _rect(b, "q", 12.0, 8.0, 3.0), _round(b, "p", 4.0, 3.0)],
        "p copy 1 lies wholly within the mouth of q copy 1"),
    "made before it": (
        lambda b: [_block(b), _round(b, "p", 4.0, 3.0), _rect(b, "q", 12.0, 8.0, 3.0)],
        "p copy 1 lies wholly within the mouth of q copy 1"),
    "a hole within a round pocket, deeper than it": (
        lambda b: [_block(b), _round(b, "p", 10.0, 3.0), _hole(b, 4.0, 6.0)], None),
    "a rod on a turned pocket's floor, past its edge": (
        lambda b: _on_a_turned_floor(b, 3.0, 3.0), "r copy 1 runs past the edge of face bottom, into the wall round it"),
    "one within it": (lambda b: _on_a_turned_floor(b, 3.0), None),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Asked(unittest.TestCase):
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

    def test_a_face_nowhere_on_the_part_is_held_by_face_accounting(self) -> None:
        from forge_checks.judge import Judge
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        spec = lock(_report(CASES["a slot's side in a round pocket as deep"][0]), number_words(_TEXT), by="draft",
                    strict=False)  # fmt: skip
        unchecked = {(u.item, u.field): u for u in Judge.of(spec.spec).suite.unchecked}
        self.assertEqual(unchecked[("s", "width")].held_by, "face accounting")


if __name__ == "__main__":
    unittest.main()

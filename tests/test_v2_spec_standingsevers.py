"""V2: a cut right across a side of what stands on a face, square to the way it stands, and through it
(V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part; placement._severs_standing).

A cut right across a body's face and through it cuts the part in two
(placement._check_severs), settled for a body standing on nothing with
nothing on it. A broad fuzz of the solver and the judge found a slot right
across a post's side and through it, accepted, and built in two solids (the
post's far end held by nothing): what stands on a face, cut right across a
side square to the way it stands and through it, is in two where nothing
else stands on it but what stands on its far end, at its foot too (cut off
what it stands on): CAN'T. At its far end it takes that end away, leaving it
only shorter, and is asked about, as at a body's end. Up its height, each
side still stands on its foot: built.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a post or a block on it, a boss on that, and a slot across it."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 30.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip


def _post(b: Any, kind: str = "post") -> dict[str, Any]:
    """3.21 by 2.14, 5.36 high, on the block's top (a fuzz's)."""
    return {"id": "p", "kind": kind, "words": cite(b, kind), "length": assumed("long", 3.21),
            "width": assumed("wide", 2.14), "height": assumed("high", 5.36), "on": {"item": "b", "face": "+z"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _slot(b: Any, face: str = "+y", along: str = "u", v: float | None = None, length: float = 3.21,
          depth: float = 2.14) -> dict[str, Any]:  # fmt: skip
    """1.07 wide, square-ended, ``depth`` deep, on the post's ``face``."""
    return {"id": "s", "kind": "slot", "words": cite(b, "slot"), "width": assumed("wide", 1.07),
            "length": assumed("long", length), "depth": assumed("deep", depth),
            "ends": {"choose": "square", "from": SO}, "on": {"item": "p", "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE if v is None else {"offset": assumed("off", v)}},
            "along": {"choose": along, "from": SO}}  # fmt: skip


def _boss(b: Any) -> dict[str, Any]:
    return {"id": "t", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 1.0),
            "height": assumed("high", 1.0), "on": {"item": "p", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


#: Each part, and what is said of it (CAN'T, or a fault where it rests on assumed values; a question at its far end),
#: or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "right across a post's side and through it, halfway up (a fuzz's)": (
        lambda b: [_block(b), _post(b), _slot(b)],
        "s copy 1 goes right across face +y of p, square to the way it stands, and through it: it would cut the part "
        "in two"),
    "at its foot": (lambda b: [_block(b), _post(b), _slot(b, v=-2.145)],
                    "s copy 1 goes right across face +y of p, at its foot, and through it"),
    "at its far end": (lambda b: [_block(b), _post(b), _slot(b, v=2.145)],
                       "s copy 1 goes right across face +y of p at its far end, and through it: it would take that "
                       "end of p away"),
    "across its other side": (lambda b: [_block(b), _post(b), _slot(b, face="-x", length=2.14, depth=3.21)],
                              "s copy 1 goes right across face -x of p, square to the way it stands"),
    "a boss on its far end": (lambda b: [_block(b), _post(b), _boss(b), _slot(b)], "would cut the part in two"),
    "a block on the block": (lambda b: [_block(b), _post(b, "block"), _slot(b)], "would cut the part in two"),
    "not through": (lambda b: [_block(b), _post(b), _slot(b, depth=1.0)], None),
    "not all across": (lambda b: [_block(b), _post(b), _slot(b, length=2.5)], None),
    "up its height, a slit": (lambda b: [_block(b), _post(b), _slot(b, along="v", length=5.36)], None),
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

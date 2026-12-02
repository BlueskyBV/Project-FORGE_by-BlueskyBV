"""V2: what is lost in other material, or fills a cut (placement._check_buried, _check_sunk_fills;
checks._common.joint_buried; V2-stage4b-0c.md 3.5, revision 28, step 4's fiftieth part).

A broad fuzz of the solver and the judge found three parts accepted that
weren't what was drafted: a whole ball, half sunk into the face it stands
on, over a slot cut there before it, filling the slot's walls where the
judge measured its width; a ball on the face of a block's copy lying inside
the copy beside it, nowhere on the part; and a post's joint with the boss
it stood on, rounded, both under a dome, which OpenCascade's queries found
no edge of. Each is asked about now:

- **Sunk:** what sinks into the face it stands on, over a cut made there
  before it, where its foot meets the cut's mouth; beside it, or the cut
  made after it (cutting it too), it is built.
- **Buried:** what is on a face where the face lies inside another body (a
  copy of the same, standing beside it): cut there, its mouth closed; all
  of it standing within that body, lost. What stands there and comes out
  of it is a union, and isn't asked about.
- **A joint buried:** one whose foot lies wholly inside another body.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a slot, a hole, a ball, a boss, a post and a dome, a rounded joint."
MIDDLE = {"centred": {"assumed": "middle"}}
SO = {"assumed": "so"}


def _at(u: float | None = None, v: float | None = None) -> dict[str, Any]:
    return {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE,
            "v": {"offset": assumed("off", v)} if v is not None else MIDDLE}  # fmt: skip


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 40.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip


def _ball(b: Any, d: float, on: str = "b", face: str = "+z", u: float | None = None, whole: bool = True,
          name: str = "p") -> dict[str, Any]:  # fmt: skip
    return {"id": name, "kind": "sphere", "words": cite(b, "ball" if whole else "dome"), "diameter": assumed("across", d),
            "portion": {"choose": "whole" if whole else "upper_half", "from": SO}, "on": {"item": on, "face": face},
            "place": _at(u)}  # fmt: skip


def _hole(b: Any, u: float, on: str = "b", face: str = "+z") -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 3.0),
            "depth": assumed("deep", 3.0), "on": {"item": on, "face": face}, "place": _at(u)}  # fmt: skip


def _slot(b: Any) -> dict[str, Any]:
    return {"id": "s", "kind": "slot", "words": cite(b, "slot"), "width": assumed("wide", 2.0),
            "length": assumed("long", 8.0), "depth": assumed("deep", 3.0), "ends": {"choose": "round", "from": SO},
            "along": {"choose": "u", "from": SO}, "on": {"item": "b", "face": "+z"}, "place": _at(-2.0)}  # fmt: skip


def _pair(b: Any) -> dict[str, Any]:
    """Two blocks 10 by 8 by 6 on the block, 3 apart along x: each one's x faces facing the other inside it."""
    return {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 10.0),
            "width": assumed("wide", 8.0), "height": assumed("high", 6.0), "on": {"item": "b", "face": "+z"},
            "place": {**_at(), "pattern": {"row": {"axis": {"choose": "u", "from": SO},
                                                   "count": {"count": 2, "from": SO},
                                                   "pitch": assumed("pitch", 3.0)}}}}  # fmt: skip


def _turned(b: Any) -> dict[str, Any]:
    """A block 10 by 8 by 6 on the block, turned 30 degrees."""
    return {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 10.0),
            "width": assumed("wide", 8.0), "height": assumed("high", 6.0), "on": {"item": "b", "face": "+z"},
            "place": {**_at(), "turn": assumed("turned", 30.0, "deg")}}  # fmt: skip


def _small(b: Any) -> dict[str, Any]:
    """A block 6 by 6 by 4 beside it, 6 along x: its -x face's middle (3, 0) inside the turned block, its +x face's
    (9, 0) out of it."""
    return {"id": "j", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 6.0),
            "width": assumed("wide", 6.0), "height": assumed("high", 4.0), "on": {"item": "b", "face": "+z"},
            "place": _at(6.0)}  # fmt: skip


def _post(b: Any, on: str, face: str, high: float) -> dict[str, Any]:
    return {"id": "q", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 2.0),
            "width": assumed("wide", 2.0), "height": assumed("high", high), "on": {"item": on, "face": face},
            "place": _at()}  # fmt: skip


def _boss(b: Any) -> dict[str, Any]:
    return {"id": "c", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 8.0),
            "height": assumed("high", 3.0), "on": {"item": "b", "face": "+z"}, "place": _at()}  # fmt: skip


def _joint(b: Any) -> dict[str, Any]:
    return {"id": "f", "kind": "fillet", "words": cite(b, "rounded joint"), "radius": assumed("so", 0.5),
            "edges": {"of": "q", "which": "joint", "where_meets": "c"}}  # fmt: skip


#: Each part, and what is asked about it (a piece of the question), or None where nothing is.
CASES: dict[str, tuple[Any, str | None]] = {
    "a ball sunk over a slot": (
        lambda b: [_block(b), _slot(b), _ball(b, 10.0, u=0.5)],
        "p copy 1, sunk into the face it stands on, fills some of s copy 1, cut there before it"),
    "over a hole": (
        lambda b: [_block(b), _hole(b, 3.0), _ball(b, 8.0)], "fills some of h copy 1"),
    "beside a hole": (lambda b: [_block(b), _hole(b, 7.0), _ball(b, 8.0)], None),
    "the hole made after it": (lambda b: [_block(b), _ball(b, 8.0), _hole(b, 3.0)], None),
    "a hole on a block's face inside the block beside it": (
        lambda b: [_block(b), _pair(b), _hole(b, 0.0, on="k", face="+x")],
        "h copy 1 is on k copy 1's +x face where that face lies inside k copy 2: its mouth would be closed by it"),
    "a ball there": (
        lambda b: [_block(b), _pair(b), _ball(b, 3.0, on="k", face="+x")],
        "p copy 1 is on k copy 1's +x face where that face lies inside k copy 2: it would be within it"),
    "a post there, coming out of it": (lambda b: [_block(b), _pair(b), _post(b, "k", "+x", 8.0)], None),
    "a hole on a block's face inside a block turned 30 degrees over it": (
        lambda b: [_block(b), _turned(b), _small(b), _hole(b, 0.0, on="j", face="-x")],
        "h copy 1 is on j copy 1's -x face where that face lies inside k copy 1"),
    "one on its face out of the turned block": (
        lambda b: [_block(b), _turned(b), _small(b), _hole(b, 0.0, on="j", face="+x")], None),
    "a post's joint with a boss, rounded, under a dome": (
        lambda b: [_block(b), _boss(b), _post(b, "c", "+end", 2.0), _ball(b, 20.0, whole=False, name="d"),
                   _joint(b)],
        "where q copy 1 meets c, the joint f rounds lies wholly inside d copy 1"),
    "the dome smaller, the joint out of it": (
        lambda b: [_block(b), _boss(b), _post(b, "c", "+end", 2.0), _ball(b, 4.0, whole=False, name="d", u=12.0),
                   _joint(b)], None),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Asked(unittest.TestCase):
    def test_what_is_lost_or_fills_a_cut(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_what_isnt_asked_about_is_built(self) -> None:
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

"""V2: where a cut made into another face comes out on this one, near a rounding (V2-stage4b-0c.md 3.5, revision 28,
step 4's fifty-third part; edges.md; checks._common.coming_out).

A broad fuzz of the solver and the judge found a dome's joint with a block,
bevelled 1 mm, accepted and not built: a hole right through the block from its
far face came out within 1 mm of the dome's foot (OpenCascade couldn't make
the bevel). What comes out on a face (a cut square to its face, its way in
crossing this one's plane within its length; a hole's bore, not its
counterbore) is asked about as what is cut into it is: near a joint's rounding,
a body's rounded edge, or a cut's rounded rim. One coming out within a mouth
comes out into it, not at its rim.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a dome, a boss, holes and a pocket, rounded and bevelled."
MIDDLE = {"centred": {"assumed": "middle"}}
SO = {"assumed": "so"}


def _at(u: float | None, v: float | None) -> dict[str, Any]:
    return {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE,
            "v": {"offset": assumed("off", v)} if v is not None else MIDDLE}  # fmt: skip


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 43.2),
            "width": assumed("wide", 54.0), "height": assumed("high", 37.8)}  # fmt: skip


def _dome(b: Any, kind: str = "sphere") -> dict[str, Any]:
    found = {"id": "d", "kind": kind, "words": cite(b, "dome" if kind == "sphere" else "boss"),
             "diameter": assumed("across", 8.64), "on": {"item": "b", "face": "+x"}, "place": _at(2.9, 2.4)}  # fmt: skip
    if kind == "sphere":
        return {**found, "portion": {"choose": "upper_half", "from": SO}}
    return {**found, "height": assumed("high", 3.0)}


def _through(b: Any, v: float) -> dict[str, Any]:
    """A hole 2.16 across right through the block from its -x face, at its middle along z."""
    return {"id": "h", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", 2.16),
            "depth": {"through_all": True, "from": SO}, "on": {"item": "b", "face": "-x"}, "place": _at(v, None)}  # fmt: skip


def _joint(b: Any, bevel: bool) -> dict[str, Any]:
    return {"id": "c", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
            ("size" if bevel else "radius"): assumed("so", 1.0), "edges": {"of": "d", "which": "joint", "where_meets": "b"}}  # fmt: skip


def _into_x(b: Any, kind: str, u: float, d: float) -> dict[str, Any]:
    found = {"id": "k", "kind": kind, "words": cite(b, "holes" if kind == "hole" else "pocket"),
             "diameter": assumed("across", d), "depth": assumed("deep", 3.0), "on": {"item": "b", "face": "+x"},
             "place": _at(u, 0.0)}  # fmt: skip
    return found if kind == "hole" else {**found, "shape": {"choose": "circle", "from": SO}}


def _rim(b: Any) -> dict[str, Any]:
    return {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", 1.0),
            "edges": {"of": "k", "which": "top"}}  # fmt: skip


def _edges(b: Any) -> dict[str, Any]:
    return {"id": "e", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", 1.0),
            "edges": {"of": "b", "which": "vertical"}}  # fmt: skip


#: Each part, and what is asked about it (a piece of the question), or None where nothing is.
CASES: dict[str, tuple[Any, str | None]] = {
    "a hole right through coming out near a dome's bevelled joint": (
        lambda b: [_block(b), _dome(b), _through(b, -2.2), _joint(b, True)],
        "h copy 1 coming out on b's +x face is within 1 mm of the foot of d, whose joint c bevels"),
    "near a boss's rounded joint": (lambda b: [_block(b), _dome(b, "boss"), _through(b, -2.2), _joint(b, False)],
                                    "whose joint c rounds"),
    "further from it": (lambda b: [_block(b), _dome(b), _through(b, -8.2), _joint(b, True)], None),
    "near a hole's rounded rim": (lambda b: [_block(b), _through(b, -2.2), _into_x(b, "hole", 0.5, 3.0), _rim(b)],
                                  "h copy 1 coming out on b's +x face is within 1 mm of the rim of k copy 1"),
    "within a pocket's rounded rim, clear of it": (
        lambda b: [_block(b), _through(b, -2.2), _into_x(b, "pocket", -2.2, 12.0), _rim(b)], None),
    "near a rounded vertical edge": (lambda b: [_block(b), _through(b, 25.5), _edges(b)],
                                     "h copy 1 coming out on b's +x face is within 1 mm of an edge that e rounds"),
    "further in": (lambda b: [_block(b), _through(b, 20.0), _edges(b)], None),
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

        for name in ("further from it", "within a pocket's rounded rim, clear of it", "further in"):
            with self.subTest(name):
                spec = lock(_report(CASES[name][0]), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

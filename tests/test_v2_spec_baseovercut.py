"""V2: a body's base open over what is cut under its foot, its edges rounded with the rest (V2-stage4b-0c.md 3.5,
revision 28, step 4's sixty-sixth part; forge_spec.items.checks._common.base_over_cut).

A fuzz found a rod 12 mm across standing on a block's face where letters were
engraved under its foot, its ends bevelled 0.62 mm (``both``): standing on
the face, its base has no outside edges (edges.md), and ``both`` bevels the
rest; but over the letters its base is open, with edges round it, which
``both`` bevels too, and OpenCascade could make no bevel there, nor over a
pocket, nor a rounding. A pocket made after the rod is cut into the face
under it alone, and its bevel was made there, not as the spec has it.
Asked: stand apart, or leave its base out.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A plate with a rod or a box on it, a pocket or letters cut in under it, its edges bevelled or rounded."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _plate(b: Any) -> dict[str, Any]:
    return {"id": "k", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 30.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip


def _rod(b: Any) -> dict[str, Any]:
    return {"id": "c", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 12.0),
            "length": assumed("long", 10.0), "on": {"item": "k", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _box(b: Any) -> dict[str, Any]:
    return {"id": "c", "kind": "block", "words": cite(b, "box"), "length": assumed("long", 12.0),
            "width": assumed("wide", 8.0), "height": assumed("high", 6.0), "on": {"item": "k", "face": "+z"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _pocket(b: Any, aside: float | None = None) -> dict[str, Any]:
    """A pocket 10 by 3 mm, 5 mm off the middle along u; ``aside`` that off it along v."""
    v = MIDDLE if aside is None else {"offset": assumed("aside", aside)}
    return {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "rectangle", "from": SO},
            "length": assumed("long", 10.0), "width": assumed("wide", 3.0), "depth": assumed("deep", 1.0),
            "on": {"item": "k", "face": "+z"}, "place": {"u": {"offset": assumed("off", -5.0)}, "v": v}}  # fmt: skip


def _letters(b: Any) -> dict[str, Any]:
    """The fuzz's: XY-2, 6.83 mm high, engraved 1.53 mm, 2.07 mm off the middle."""
    return {"id": "p", "kind": "text", "words": cite(b, "letters"), "text": {"text": "XY-2", "from": SO},
            "height": assumed("high", 6.83), "depth": assumed("deep", 1.53), "mode": {"choose": "engrave", "from": SO},
            "on": {"item": "k", "face": "+z"}, "place": {"u": {"offset": assumed("off", -2.07)}, "v": MIDDLE}}  # fmt: skip


def _round(b: Any, which: str, bevel: bool = True) -> dict[str, Any]:
    size = {"size": assumed("bevel", 0.6)} if bevel else {"radius": assumed("round", 0.6)}
    return {"id": "r", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
            **size, "edges": {"of": "c", "which": which}}  # fmt: skip


def _asked(which: str, bevel: bool = True) -> str:
    return (f"p copy 1 cut into k's +z face runs under the foot of c: c's base is open over it, and r would "
            f"{'bevel' if bevel else 'round'} its edges there with the rest ({which} edges), which can't be made")  # fmt: skip


#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "letters under the rod's foot, its ends bevelled (a fuzz's)": (
        lambda b: [_plate(b), _letters(b), _rod(b), _round(b, "both")], _asked("both")),
    "a pocket under it, its ends rounded": (
        lambda b: [_plate(b), _pocket(b), _rod(b), _round(b, "both", False)], _asked("both", False)),
    "the pocket made after it": (lambda b: [_plate(b), _rod(b), _pocket(b), _round(b, "both")], _asked("both")),
    "a box over a pocket, all its edges": (lambda b: [_plate(b), _pocket(b), _box(b), _round(b, "all")], _asked("all")),
    "its top alone": (lambda b: [_plate(b), _pocket(b), _rod(b), _round(b, "top")], None),
    "the box's top alone": (lambda b: [_plate(b), _pocket(b), _box(b), _round(b, "top")], None),
    "the pocket clear of its foot": (lambda b: [_plate(b), _pocket(b, 9.0), _rod(b), _round(b, "both")], None),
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

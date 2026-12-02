"""V2: a dome on a ball standing in a tube's bore (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part;
forge_plan.items.plan.sphere.Sphere.round_side_prism; placement._foot_sag).

A ball standing round a side, or in a tube's bore, is made with its poles
along its way out (forge_plan.seams). A broad fuzz of the solver and the
judge found a dome on such a ball, off its pole, accepted and not built: its
foot was cut by a ball made about z, and its union with the part made no
solid. What stands on it is cut by its ball turned alike now. Looking round
it, a dome there 30 degrees round, its foot's rim (following the ball's
curve back past its point) in the bore's wall, was accepted by the solver
and refused by the judge's placement: the solver counts the foot so too.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A tube with a ball in its bore and a dome on the ball."
SO = {"assumed": "so"}


def _part(b: Any, at: float, round_it: float) -> list[dict[str, Any]]:
    """A tube 44.64 across with a 22.32 mm bore, 39.06 long; a ball 15.62 across in its bore at ``at`` degrees; a dome
    8.93 across on the ball at latitude 55.8, ``round_it`` degrees round (a fuzz's: 291.4 and 18.2)."""
    tube = {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 44.64),
            "inner_diameter": assumed("bore", 22.32), "length": assumed("long", 39.06)}  # fmt: skip
    ball = {"id": "b", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 15.62),
            "portion": {"choose": "whole", "from": SO}, "on": {"item": "t", "face": "bore"},
            "place": {"angle": assumed("round", at, "deg")}}  # fmt: skip
    dome = {"id": "d", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 8.93),
            "portion": {"choose": "upper_half", "from": SO}, "on": {"item": "b", "face": "surface"},
            "place": {"latitude": assumed("up", 55.8, "deg"), "angle": assumed("round", round_it, "deg")}}  # fmt: skip
    return [tube, ball, dome]


#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "a dome on a ball in a tube's bore (a fuzz's)": (lambda b: _part(b, 291.4, 18.2), None),
    "the ball at 270 degrees": (lambda b: _part(b, 270.0, 18.2), None),
    "the dome 30 degrees round, its foot's rim in the bore's wall": (
        lambda b: _part(b, 291.4, 30.0), "d, on b in t's bore (Ø22.32 mm), runs into its wall"),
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

    def test_the_judge_places_where_the_solver_does(self) -> None:
        """Where the solver says the foot runs into the bore's wall, the judge's placement refuses it; elsewhere it
        places it."""
        from forge_checks.place import PlaceError, place

        for name, (make, said) in CASES.items():
            with self.subTest(name):
                spec = _report(make).spec
                if said is None:
                    place(spec)
                else:
                    with self.assertRaises(PlaceError):
                        place(spec)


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

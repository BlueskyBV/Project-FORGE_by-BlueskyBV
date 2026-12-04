"""V2: a ball made as OpenCascade makes it where its turn clear of what is on it is how a later item was refused, and what
is on a ball or a cone reaching round it by the roundings of its rim or joint (V2-stage4b-0c.md 3.5, revision 28, step
4's seventy-fourth part; forge_plan.planner._unturned, forge_plan.seams._on).

The broad fuzz found two slots and a boss on a ball 10.12 mm across, the
slots' rims bevelled 0.9 mm: the ball, turned as clear of its seam and its
poles as what is on it lets it (5.8), had its seam through the bevels,
and OpenCascade's bevel was invalid every way (made unturned, as
OpenCascade makes a ball, it builds). What is on a ball or a cone reaches
round it by its outline and on by the largest rounding of its rim or its
joint, which runs out over the surface; and a ball its definition turns
has a last construction made unturned, which a later item's refusal
reaches back to.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A ball with a boss and slots on it, the slots' rims bevelled."
SO = {"assumed": "so"}


def _part(b: Any, deep: float) -> list[dict[str, Any]]:
    """The fuzz's: a ball 10.12 mm across; a boss 3.24 across at latitude 42; two slots 1.62 by 0.81 mm, ``deep``,
    at latitude 68.1, half a turn apart; their rims bevelled 0.9 mm."""
    def on(lat: float, angle: float) -> dict[str, Any]:
        return {"latitude": assumed("lat", lat, "deg"), "angle": assumed("round", angle, "deg")}

    return [
        {"id": "s", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 10.12),
         "portion": {"choose": "whole", "from": SO}},
        {"id": "o", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 3.24),
         "height": assumed("high", 4.05), "on": {"item": "s", "face": "surface"}, "place": on(42.0, 100.1)},
        {"id": "t", "kind": "slot", "words": cite(b, "slots"), "width": assumed("wide", 0.81),
         "length": assumed("long", 1.62), "depth": assumed("deep", deep), "ends": {"choose": "round", "from": SO},
         "on": {"item": "s", "face": "surface"},
         "place": {**on(68.1, 180.2), "pattern": {"circle": {"count": {"count": 2, "from": {"assumed": "evenly"}}}}},
         "along": {"choose": "x", "from": SO}},
        {"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.9),
         "edges": {"of": "t", "which": "top"}},
    ]  # fmt: skip


#: Each part: its slots' depth.
CASES = {"2.43 mm deep (a fuzz's)": 2.43, "1.5 mm deep": 1.5}


def _spec(deep: float) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    b = number_words(_TEXT)
    report = check_draft(b, draft("part", _part(b, deep)), strict=False)
    assert not report.problems, report.problems
    return lock(report, number_words(_TEXT), by="draft", strict=False)


class Reach(unittest.TestCase):
    def test_a_rounding_of_its_rim_reaches_on(self) -> None:
        from forge_plan.seams import _on
        from forge_plan.tools import Context

        spec = _spec(2.43)
        ctx = Context(spec.spec, spec.layout)
        found = {copy.item: wide for _, wide, copy in _on(ctx, ("s", 0, "surface"))}
        self.assertAlmostEqual(found["t"], 0.81 + 0.9, places=6)  # its half length, and its rim's bevel
        self.assertAlmostEqual(found["o"], 1.62, places=6)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, deep in CASES.items():
            with self.subTest(name):
                spec = _spec(deep)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: a cut's rim or floor rounded on a flat face of what is moved, or a joint there (V2-stage4b-0c.md 3.5, revision 28,
step 4's fifty-fourth and fifty-fifth parts; forge_checks.items.oracle._shapes.flat_cut_chains;
forge_plan.edges._joint).

What stands round a side at an angle that isn't a frame axis's is placed as at
the frame axis below it, then turned with the side (place.md, "On a round
side"), and what is on its faces with it. A broad fuzz of the solver and the
judge found a pocket on the end of a boss so, its floor bevelled, accepted and
built, and the judge's oracle unable to make it: it looked for the floor's
edges where the pocket would be unmoved, and found none on the part. They are
found as the pocket is cut upright, then moved with it, as on a ball's or a
cone's surface; a pocket's rim and a slot's so too. And a post on a pocket's
floor on a ball's surface, its joint rounded, was refused by the planner, its
way out no frame axis: the joint is found as the post stands upright, then
moved, as its own edges are.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A rod with a boss at an angle, a pocket or a slot in it, its floor or its rim bevelled or rounded, hollowed."
_JOINT = "A rod with a boss at an angle, or a ball with a pocket, and a post on it, its joint rounded."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _rod(b: Any) -> dict[str, Any]:
    return {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 40.01),
            "length": assumed("long", 45.72)}  # fmt: skip


def _boss(b: Any, angle: float, count: int | None = None) -> dict[str, Any]:
    place: dict[str, Any] = {"angle": assumed("round", angle, "deg")}
    if count is not None:
        place["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return {"id": "o", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 11.43),
            "height": assumed("high", 9.14), "on": {"item": "r", "face": "side"}, "place": place}  # fmt: skip


def _pocket(b: Any) -> dict[str, Any]:
    return {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "rectangle", "from": SO},
            "length": assumed("long", 2.29), "width": assumed("wide", 2.29), "depth": assumed("deep", 2.29),
            "on": {"item": "o", "face": "+end"},
            "place": {"u": {"offset": assumed("off", 0.4)}, "v": {"offset": assumed("off", -0.2)}}}  # fmt: skip


def _slot(b: Any) -> dict[str, Any]:
    return {"id": "p", "kind": "slot", "words": cite(b, "slot"), "width": assumed("wide", 2.0),
            "length": assumed("long", 5.0), "depth": assumed("deep", 2.0), "ends": {"choose": "round", "from": SO},
            "along": {"choose": "u", "from": SO}, "on": {"item": "o", "face": "+end"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _edges(b: Any, which: str, bevel: bool) -> dict[str, Any]:
    return {"id": "c", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
            ("size" if bevel else "radius"): assumed("so", 0.6 if which == "bottom" else 0.5),
            "edges": {"of": "p", "which": which}}  # fmt: skip


def _hollowed(b: Any) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": cite(b, "hollowed"), "of": "r", "thickness": assumed("wall", 1.0),
            "open": {"faces": [], "from": SO}}  # fmt: skip


#: Each part, built and judged, and its brief.
CASES: dict[str, tuple[Any, str]] = {
    "a pocket's floor bevelled on a boss at 30.6 degrees round a rod": (lambda b: [
        _rod(b), _boss(b, 30.6), _pocket(b), _edges(b, "bottom", True)], _TEXT),
    "three bosses round it from 270.6 degrees, the rod hollowed (a fuzz's)": (lambda b: [
        _rod(b), _boss(b, 270.6, 3), _pocket(b), _edges(b, "bottom", True), _hollowed(b)], _TEXT),
    "its rim rounded": (lambda b: [_rod(b), _boss(b, 30.6), _pocket(b), _edges(b, "top", False)], _TEXT),
    "a slot's rim bevelled there": (lambda b: [_rod(b), _boss(b, 30.6), _slot(b), _edges(b, "top", True)], _TEXT),
    "a post on its end, its joint rounded": (
        lambda b: [_rod(b), _boss(b, 30.6), _post(b, "o", "+end"), _joint(b, "o")], _JOINT),
    "a post on a pocket's floor on a ball, its joint rounded (a fuzz's)": (lambda b: [
        {"id": "r", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 47.64),
         "portion": {"choose": "whole", "from": SO}},
        {"id": "p", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "circle", "from": SO},
         "diameter": assumed("across", 7.15), "depth": assumed("deep", 7.15), "on": {"item": "r", "face": "surface"},
         "place": {"latitude": assumed("up", 29.8, "deg"), "angle": assumed("round", 94.7, "deg")}},
        _post(b, "p", "bottom"), _joint(b, "p")], _JOINT),
}


def _post(b: Any, on: str, face: str) -> dict[str, Any]:
    return {"id": "q", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 1.19),
            "width": assumed("wide", 2.38), "height": assumed("high", 5.96), "on": {"item": on, "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _joint(b: Any, meets: str) -> dict[str, Any]:
    return {"id": "c", "kind": "fillet", "words": cite(b, "joint rounded"), "radius": assumed("so", 0.4),
            "edges": {"of": "q", "which": "joint", "where_meets": meets}}  # fmt: skip


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.checks import check_draft
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, text) in CASES.items():
            with self.subTest(name):
                brief = number_words(text)
                report = check_draft(brief, draft("part", make(brief)), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                spec = lock(report, brief, by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: a hollowed box on a ball, round a side or on a cone, its own edges rounded, ordered by the judge as it stands
upright (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-second part; forge_checks.place._order).

The broad fuzz found a block hollowed on a ball near its pole, its vertical
edges rounded: the judge, putting the roundings of a hollowed body's own
edges before its hollow, named them by the way the block stands, which on a
ball isn't a frame axis, and stopped on an assertion. A moved copy's edges
are named as it stands upright and unturned, then moved (edges.md, "A
turned item's edges"), as the oracle names them.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A ball, a rod or a cone with a hollow block on it, the block's edges rounded."
SO = {"assumed": "so"}


def _part(host: str, which: str, opened: tuple[str, ...] = ()) -> Any:
    """A block 13.66 by 14.9 by 12.42 mm hollowed 1 mm (its ``opened`` faces open) on ``host``: a ball 31.05 mm across
    near its pole (the fuzz's), a rod's side or a cone's; its ``which`` edges rounded 0.9 mm."""
    def make(b: Any) -> list[dict[str, Any]]:
        if host == "ball":
            body = {"id": "s", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 31.05),
                    "portion": {"choose": "whole", "from": SO}}  # fmt: skip
            on, place = "surface", {"latitude": assumed("lat", 87.1, "deg"), "angle": assumed("round", 157.8, "deg")}
        elif host == "rod":
            body = {"id": "s", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 30.0),
                    "length": assumed("long", 30.0)}  # fmt: skip
            on, place = "side", {"angle": assumed("round", 40.0, "deg")}
        else:
            body = {"id": "s", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("across", 40.0),
                    "top_diameter": assumed("top", 30.0), "length": assumed("long", 20.0)}  # fmt: skip
            on, place = "side", {"angle": assumed("round", 30.0, "deg"), "z": {"centred": {"assumed": "middle"}}}
        return [
            body,
            {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 13.66),
             "width": assumed("wide", 14.9), "height": assumed("high", 12.42), "on": {"item": "s", "face": on},
             "place": place},
            {"id": "r", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("round", 0.9),
             "edges": {"of": "k", "which": which}},
            {"id": "w", "kind": "shell", "words": cite(b, "hollow"), "of": "k", "thickness": assumed("thick", 1.0),
             "open": {"faces": list(opened), "from": SO}},
        ]  # fmt: skip

    return make


#: Each part: built and judged where True, placed alone otherwise.
CASES: dict[str, tuple[Any, bool]] = {
    "sealed on a ball near its pole, its vertical edges rounded (a fuzz's)": (_part("ball", "vertical"), True),
    "its top edges": (_part("ball", "top"), False),
    "open at its far end": (_part("ball", "vertical", ("+z",)), False),
    "round a rod's side": (_part("rod", "vertical"), True),
    "on a cone's side": (_part("cone", "vertical"), True),
}


def _spec(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    report = check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)
    assert not report.problems, report.problems
    return lock(report, number_words(_TEXT), by="draft", strict=False)


class Ordered(unittest.TestCase):
    def test_its_roundings_come_before_its_hollow(self) -> None:
        from forge_checks.place import place

        for name, (make, _) in CASES.items():
            with self.subTest(name):
                made = [step.item for step in place(_spec(make).spec).order]
                self.assertLess(made.index("r"), made.index("w"))


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (make, build) in CASES.items():
            if not build:
                continue
            with self.subTest(name):
                spec = _spec(make)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: on a turned item's faces, an item concentric with another, and what stands there hollowed (V2-stage4b-0c.md
3.5, revision 26, item 4; place.md, "A turned item's faces").

A block turned 30 degrees on a plate: a boss on its +x side with a hole into its far end concentric with it; and a box
on that side hollowed, open at its far face or sealed, a hole into its inside floor. Each is placed as on that face
upright (the partner's axis seen so too), then moved with the block.

- **Placed:** the solver and the judge each put them where the other does.
- **Built and judged:** each passes its own spec's judge and the second
  kernel.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_roles.spec_writer import read_answer
from forge_spec import number_words
from forge_spec.checks import check_draft
from v2_drafts import assumed, draft
from v2_occ import needs_occ

BRIEF = number_words("A plate with a block turned on it, a boss or a box on its side, a hole in it, the box hollowed.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    plate = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
    block = {"id": "blk", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(20),
             "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30.0, "deg")}}  # fmt: skip
    found = draft("p", [plate, block, *items])
    found["schema_version"] = "1.16"
    return found


BOSS = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(10), "height": _a(6), "on": {"item": "blk", "face": "+x"},
        "place": {"u": {"offset": _a(4)}, "v": MIDDLE}}  # fmt: skip
CONCENTRIC = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(4), "depth": _a(8),
              "on": {"item": "b", "face": "+end"}, "place": {"concentric": {"item": "b", "from": {"assumed": "so"}}}}  # fmt: skip
BOX = {"id": "bx", "kind": "block", "words": [0], "length": _a(12), "width": _a(10), "height": _a(8),
       "on": {"item": "blk", "face": "+x"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
INSIDE = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": _a(1),
          "on": {"item": "bx", "face": "inner -x"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _shell(opened: tuple[str, ...]) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": "bx", "thickness": _a(1.5),
            "open": {"faces": list(opened), "from": {"assumed": "so"}}}  # fmt: skip


CASES: dict[str, dict[str, Any]] = {
    "a hole concentric with a boss": _part(BOSS, CONCENTRIC),
    "a box hollowed, open": _part(BOX, _shell(("+x",))),
    "a box hollowed, sealed": _part(BOX, _shell(())),
    "a hole into its inside floor": _part(BOX, _shell(("+x",)), INSIDE),
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import place

        for name, d in CASES.items():
            with self.subTest(name):
                report = check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.layout is not None and report.spec is not None
                placed = place(report.spec)
                for item in ("h", "bx"):
                    for solved, judged in zip(report.layout.instances.get(item, []), placed.copies.get(item, ()),
                                              strict=True):  # fmt: skip
                        for got, want in zip(solved.origin, judged.point, strict=True):
                            self.assertAlmostEqual(got, want, places=9)
                if ("bx", 0) in report.layout.cavities:
                    lo, hi = report.layout.cavities[("bx", 0)]
                    hollow = placed.hollows[("bx", 0)]
                    for got, want in zip((*lo, *hi), (*hollow.lo, *hollow.hi), strict=True):
                        self.assertAlmostEqual(got, want, places=9)

    def test_the_concentric_hole_on_the_boss_s_axis(self) -> None:
        report = check_draft(BRIEF, read_answer(copy.deepcopy(CASES["a hole concentric with a boss"])), strict=False)
        assert report.layout is not None
        (boss,) = report.layout.instances["b"]
        (hole,) = report.layout.instances["h"]
        for k in range(3):  # on its far end, 6 mm along its axis from its foot
            self.assertAlmostEqual(hole.origin[k], boss.origin[k] + 6.0 * boss.normal[k], places=9)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from forge_spec.lock import lock
        from test_v2_plan_build import judged_plan

        for name, d in CASES.items():
            with self.subTest(name):
                confirmed = lock(check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False), BRIEF, by="draft",
                                 strict=False)  # fmt: skip
                planned = plan(confirmed)
                built, accounting, failed = judged_plan(confirmed.spec, planned)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

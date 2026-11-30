"""V2: up to a face round the side of what stands on a turned or leaning item's face, or on a ball there, and up to a
turned item's own face (V2-stage4b-0c.md 3.5, revision 26, item 7; sizes.md, "Up to a face").

A block 40 by 30 and 30 tall turned 30 degrees on a plate 8 thick: a boss 16 across and 8 tall on its +x side, a hole
round it from its top, at 90 degrees, down to the plate's top less 10 (from 31 mm up to 18: 13 mm); a dome 16 across
on that side, a hole from its pole to the block's -x side less 41 (8 mm of dome and 40 of block, less 41: 7 mm); from
the block's +y side up to its -y side less 10 (20 mm). A cylinder 20 across leaning 20 degrees towards +x, a hole round
its side at 90 degrees, 4 mm up from its middle, to the plate's -y side less 25 (from 10 mm off its axis to 5 past it:
15 mm). Each where it is moved to.

- **Placed:** each as deep; the solver and the judge each put it there
  (the judge read a turned item's face it is cut up to as upright: it
  reads it where it is now).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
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

BRIEF = number_words("A plate with a block turned on it, a boss or a dome on its side, a cylinder leaning on it, a hole up "
                     "to a face round each.")  # fmt: skip
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(30),
          "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
BOSS = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(16), "height": _a(8), "on": {"item": "k", "face": "+x"},
        "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
DOME = {"id": "b", "kind": "sphere", "words": [0], "diameter": _a(16),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}, "on": {"item": "k", "face": "+x"},
        "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
LEANING = {"id": "b", "kind": "cylinder", "words": [0], "diameter": _a(20), "length": _a(30),
           "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, "tilt": _a(20, "deg"),
           "tilt_towards": {"choose": "+x", "from": {"assumed": "that way"}}}  # fmt: skip


def _hole(face: str, place: dict[str, Any], item: str, target: str, offset: float, on: str = "b") -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "on": {"item": on, "face": face}, "place": place,
            "depth": {"up_to": {"item": item, "face": target}, "offset": _a(offset), "from": {"assumed": "to it"}}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", copy.deepcopy(list(items)))
    found["schema_version"] = "1.16"
    return found


#: Each part, and how deep its hole goes (mm).
CASES: dict[str, tuple[dict[str, Any], float]] = {
    "round a boss on a turned block's side, down to the plate": (
        _part(PLATE, TURNED, BOSS, _hole("side", {"angle": _a(90, "deg")}, "plate", "+z", 10.0)), 13.0),
    "from a dome's pole on a turned block's side, to the block's far side": (
        _part(PLATE, TURNED, DOME, _hole("surface", {"latitude": _a(90, "deg"), "angle": _a(0, "deg")}, "k", "-x", 41.0)),
        7.0),
    "from a turned block's side to its far side": (
        _part(PLATE, TURNED, _hole("+y", {"u": MIDDLE, "v": MIDDLE}, "k", "-y", 10.0, on="k")), 20.0),
    "round a leaning cylinder, to the plate's side": (
        _part(PLATE, LEANING, _hole("side", {"angle": _a(90, "deg"), "z": {"offset": _a(4)}}, "plate", "-y", 25.0)), 15.0),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_as_deep_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (d, deep) in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.layout is not None and report.spec is not None
                (hole,) = report.layout.instances["h"]
                self.assertAlmostEqual(hole.depth, deep, places=6)
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(_report(d), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (d, _) in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(d)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        planned = plan(_confirmed(CASES["round a leaning cylinder, to the plate's side"][0]))
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

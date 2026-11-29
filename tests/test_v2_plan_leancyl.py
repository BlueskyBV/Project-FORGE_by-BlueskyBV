"""V2: a leaning cylinder hollowed (V2-stage4b-0c.md 3.5, revision 26, item 3; shell.md; place.md, "Leaning on the
face").

A cylinder 24 mm across and 30 long leans 20 degrees towards +x on a plate 8 mm thick, hollowed with 2 mm walls:
hollowed as it stands upright, its floor (its near end) raised clear of the face it leans on by as much as that face
rises under its hollow's far side along its lean, its inner radius 10 times tan 20 (3.64 mm), then leaned; its inside
floor, its far end (sealed) and its inside side take things, leaned with it.

- **Placed:** the solver and the judge each raise its floor so, and put
  what is on its inside faces where the other does.
- **Built and judged:** open or sealed, a hole into its inside side and a
  boss on its inside floor, each passes its own spec's judge and the
  second kernel; a floor not raised (an upright cylinder's hollow leaned)
  fails it.
"""

from __future__ import annotations

import copy
import math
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

BRIEF = number_words("A plate with a leaning cylinder on it, hollowed, open at its top or sealed, with a hole or a boss.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


#: A hole 3 mm across, 1.5 mm into its 2 mm wall from inside, a quarter turn round; a boss on its inside floor.
HOLE = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": _a(1.5),
        "on": {"item": "c", "face": "inner side"}, "place": {"angle": _a(90, "deg"), "z": MIDDLE}}  # fmt: skip
BOSS = {"id": "h", "kind": "boss", "words": [0], "diameter": _a(6), "height": _a(4),
        "on": {"item": "c", "face": "inner -end"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _part(*extra: dict[str, Any], opened: tuple[str, ...] = ("+end",)) -> dict[str, Any]:
    plate = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
    cylinder = {"id": "c", "kind": "cylinder", "words": [0], "diameter": _a(24), "length": _a(30),
                "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, "tilt": _a(20.0, "deg"),
                "tilt_towards": {"choose": "+x", "from": {"assumed": "that way"}}}  # fmt: skip
    shell = {"id": "s", "kind": "shell", "words": [0], "of": "c", "thickness": _a(2),
             "open": {"faces": list(opened), "from": {"assumed": "so"}}}  # fmt: skip
    found = draft("p", [plate, cylinder, shell, *extra])
    found["schema_version"] = "1.16"
    return found


#: Its hollow's floor along its axis, upright: the plate's top, its 2 mm wall, and 10 tan 20 more.
FLOOR = 8.0 + 2.0 + 10.0 * math.tan(math.radians(20.0))


class Placed(unittest.TestCase):
    def test_its_floor_raised_and_what_is_inside_where_each_has_it(self) -> None:
        from forge_checks.place import place

        for opened, top in ((("+end",), 38.0), ((), 36.0)):
            with self.subTest(opened=opened):
                report = check_draft(BRIEF, read_answer(_part(opened=opened)), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.layout is not None and report.spec is not None
                lo, hi = report.layout.cavities[("c", 0)]
                self.assertAlmostEqual(lo[2], FLOOR, places=9)
                self.assertAlmostEqual(hi[2], top, places=9)
                hollow = place(report.spec).hollows[("c", 0)]
                self.assertAlmostEqual(hollow.lo[2], FLOOR, places=9)
                self.assertAlmostEqual(hollow.hi[2], top, places=9)
        for extra in (HOLE, BOSS):
            with self.subTest(extra["kind"]):
                report = check_draft(BRIEF, read_answer(_part(extra)), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.layout is not None and report.spec is not None
                (solved,) = report.layout.instances["h"]
                (judged,) = place(report.spec).copies["h"]
                for got, want in zip(solved.origin, judged.point, strict=True):
                    self.assertAlmostEqual(got, want, places=9)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, d in (("open", _part()), ("sealed", _part(opened=())), ("a hole inside", _part(HOLE)),
                        ("a boss on its inside floor", _part(BOSS))):  # fmt: skip
            with self.subTest(name):
                confirmed = _confirmed(d)
                planned = plan(confirmed)
                built, accounting, failed = judged_plan(confirmed.spec, planned)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_floor_not_raised_fails(self) -> None:
        from unittest import mock

        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from forge_plan.items.plan import cylinder

        confirmed = _confirmed(_part())
        original = cylinder._cylinder

        def unraised(chain: Any, shell: Any, body: Any, copy_: Any, cavity: Any) -> str:
            assert cavity is not None
            lo, hi = cavity
            low = (lo[0], lo[1], 10.0)  # its floor where an upright one's is
            return original(chain, shell, body, copy_, (low, hi))

        with mock.patch.object(cylinder, "_cylinder", unraised):
            built = build_plan(plan(confirmed))
        assert built.result is not None
        self.assertIsNotNone(Judge.of(confirmed.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


if __name__ == "__main__":
    unittest.main()

"""V2: what goes on the far face and the sides of a boss or a post standing on a cone's side (V2-stage4b-0c.md 3.5,
revision 28, steps 2 and 3; place.md, "On a cone's side").

A cone 50 across its base, 20 across its top and 40 long; a boss 8 across and 6 tall on its side halfway along it,
at 0 or 40 degrees round it, or a post 8 by 6 and 6 tall at 200 degrees: a hole 3 across 4 or 5 mm into its far face,
or 2 into the boss's round side or the post's +y side. Placed on as at the frame axis at or below its angle, standing
out along the radius there, then leaned with the slope and turned round the axis; the material under its far face
held as its own height alone (what of the cone is under it, a later step's).

- **Placed:** the solver and the judge each put each copy where the other
  does (its faces took nothing).
- **Said:** deeper than its height is asked about; right through it off
  its axis is a later step, and the judge refuses it too (on its axis:
  test_v2_plan_curvedfar.py).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** generated parts 99 and 261 put a hole in the
  far face of a boss and a post on a cone's side, where the solver places
  them.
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

BRIEF = number_words("A cone with a boss or a post on its side, a hole in its end or its side.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


CONE = {"id": "c", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}


def _standing(angle: float, kind: str = "boss") -> dict[str, Any]:
    sizes = {"diameter": _a(8), "height": _a(6)} if kind == "boss" else {"length": _a(8), "width": _a(6), "height": _a(6)}
    return {"id": "b", "kind": kind, "words": [0], **sizes, "on": {"item": "c", "face": "side"},
            "place": {"angle": _a(angle, "deg"), "z": MIDDLE}}  # fmt: skip


def _hole(depth: dict[str, Any], face: str = "+end", place: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": depth, "on": {"item": "b", "face": face},
            "place": place or {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(CONE), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


#: Round the boss's side, 30 degrees round and 1 mm out from its middle (its axis x, as at 0 degrees round the cone).
ROUND = {"angle": _a(30, "deg"), "x": {"offset": _a(1)}}
#: At 200 degrees round, the post stands as at 180, out along the cone's -x: its far face is its -x.
CASES: dict[str, dict[str, Any]] = {
    "a boss at 0, a hole 4 deep in its end": _part(_standing(0), _hole(_a(4))),
    "a boss at 40, a hole 5 deep": _part(_standing(40), _hole(_a(5))),
    "a post at 200, a hole in its end": _part(_standing(200, "post"), _hole(_a(4), "-x")),
    "a boss at 40, a hole into its side": _part(_standing(40), _hole(_a(2), "side", ROUND)),
    "a post at 200, a hole into its +y side": _part(_standing(200, "post"), _hole(_a(2), "+y")),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, d in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())


class Said(unittest.TestCase):
    def test_deeper_than_its_height_is_asked(self) -> None:
        said = [p.message for p in _report(_part(_standing(40), _hole(_a(8)))).problems]
        self.assertTrue(any("8 mm deep in 6 mm of material" in m for m in said), said)

    def test_right_through_off_its_axis_is_a_later_step_and_refused(self) -> None:
        from forge_checks.place import PlaceError, place

        off = {"u": {"offset": _a(1.5)}, "v": MIDDLE}
        report = _report(_part(_standing(40), _hole({"through": True, "from": {"assumed": "through"}}, place=off)))
        self.assertTrue(any(p.kind == "unable" and "off its axis" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "off its axis"):
            place(report.spec)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(_report(d), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, d in CASES.items():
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

        planned = plan(_confirmed(CASES["a post at 200, a hole in its end"]))
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import generate
        from test_v2_plan_leanround import solved_like_drawn

        # Generated part 99 puts a hole in the far face of a boss on a cone's side, 261 one in a post's there.
        for seed, items in ((99, ("i1", "i3")), (261, ("i1", "i3"))):
            case = generate(seed)
            found = {f.id: f for f in case.plan}
            for f in items:
                with self.subTest(seed=seed, item=f):
                    solved_like_drawn(self, case, found[f])


if __name__ == "__main__":
    unittest.main()

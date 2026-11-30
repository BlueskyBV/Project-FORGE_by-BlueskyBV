"""V2: what stands round a leaning boss's or cylinder's side (V2-stage4b-0c.md 3.5, revision 26, item 5; place.md, "A
leaning item's sides").

A cylinder 20 mm across and 30 long leans 20 degrees towards +x on a plate (and a boss 25 tall, 25 degrees towards
-y): a boss, a post, a tab, a rib or a circle of bosses stands round its side, 4 mm up from its middle, as round its
side upright, then leaned with it; a hole goes into the boss's far end. A keyway round it, and round a shaft standing
on a turned block's side, as round any side.

- **Placed:** the solver and the judge each put each copy, and its faces,
  where the other does.
- **Said:** one reaching down to the plate is asked about; a tilt round a
  side is a fault, and the judge refuses it too.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; leaned a degree more, it fails it.
- **The generator draws it:** a boss or a post round a leaning item's
  side, where the solver places it.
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
from test_v2_plan_roundangle import _round
from v2_drafts import assumed, draft
from v2_occ import needs_occ

BRIEF = number_words("A plate with a cylinder or a boss leaning on it, a boss, a post, a tab or a rib round its side.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _lean(tilt: float, way: str) -> dict[str, Any]:
    return {"tilt": _a(tilt, "deg"), "tilt_towards": {"choose": way, "from": {"assumed": "that way"}}}


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
CYLINDER = {"id": "c", "kind": "cylinder", "words": [0], "diameter": _a(20), "length": _a(30),
            "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, **_lean(20, "+x")}  # fmt: skip
BOSS = {**CYLINDER, "kind": "boss", "height": _a(25), **_lean(25, "-y")}
del BOSS["length"]
HOLE = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": _a(3), "on": {"item": "s", "face": "+end"},
        "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _standing(angle: float, kind: str = "boss", count: int | None = None, up: float = 4.0) -> dict[str, Any]:
    found = _round(BRIEF, angle, kind, item="s", on="c", count=count)
    found["place"]["z"] = {"offset": _a(up)}
    return found


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(PLATE), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


def _keyway(on: str, along: str, angle: float, **place: Any) -> dict[str, Any]:
    return {"id": "s", "kind": "slot", "words": [0], "width": _a(4), "length": _a(10), "depth": _a(2),
            "along": {"choose": along, "from": {"assumed": "along it"}}, "ends": {"choose": "round", "from": {"assumed": "so"}},
            "on": {"item": on, "face": "side"}, "place": {"angle": _a(angle, "deg"), **place}}  # fmt: skip


#: A block turned 30 degrees on the plate, a shaft standing on its +x side: a keyway round the shaft, whose side is
#: moved with the block (the oracle read its axis moved twice: revision 26, item 5).
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(30),
          "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
SHAFT = {"id": "c", "kind": "cylinder", "words": [0], "diameter": _a(16), "length": _a(30), "on": {"item": "k", "face": "+x"},
         "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip

CASES: dict[str, dict[str, Any]] = {
    "a keyway round its side": _part(CYLINDER, _keyway("c", "z", 0.0, z={"offset": _a(4)})),
    "a keyway round a shaft on a turned block's side": _part(TURNED, SHAFT, _keyway("c", "x", 90.0)),
    "a boss at 30 degrees, a hole in its far end": _part(CYLINDER, _standing(30.0), HOLE),
    "a post at 200 degrees": _part(CYLINDER, _standing(200.0, "post")),
    "a tab at 45 degrees": _part(CYLINDER, _standing(45.0, "tab")),
    "a rib at 120 degrees": _part(CYLINDER, _standing(120.0, "rib")),
    "a circle of three bosses": _part(CYLINDER, _standing(10.0, count=3)),
    "a post round a leaning boss": _part(BOSS, _standing(90.0, "post")),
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
    def test_reaching_down_to_the_plate_is_asked(self) -> None:
        # At 0 degrees, along the lean, 10 mm down from its middle: the boss's box comes down past the plate's top.
        report = _report(_part(CYLINDER, _standing(0.0, up=-10.0)))
        self.assertTrue(any("reaches down to the face c leans on" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip

    def test_a_tilt_round_a_side_is_a_fault_and_refused(self) -> None:
        from forge_checks.place import PlaceError, place

        report = _report(_part(CYLINDER, {**_standing(90.0), **_lean(10, "+z")}))
        self.assertTrue(any(p.kind == "fault" and "round a side, it stands along the radius" in p.message
                            for p in report.problems), [p.message for p in report.problems])  # fmt: skip
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "a tilt leans an item from square to a flat face"):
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

        for name in ("a post at 200 degrees", "a post round a leaning boss"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_leaned_a_degree_more_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        d = CASES["a post at 200 degrees"]
        more = copy.deepcopy(d)
        more["items"][1]["tilt"] = _a(21, "deg")
        built = build_plan(plan(_confirmed(more)))
        assert built.result is not None
        self.assertIsNotNone(Judge.of(_confirmed(d).spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


def drawn(seed: int, before: str, make: Any) -> tuple[Any, Any]:
    """Generated part ``seed`` up to item ``before``, and what ``make`` draws in its place there from the part the
    generator has made so far (``make(index, plan, part)``), rendered: (the case, what was drawn)."""
    from forge_eval.generator import _build, generate, render

    plan = list(generate(seed).plan)
    k = next(i for i, f in enumerate(plan) if f.id == before)
    found = make(k, plan[k], _build(tuple(plan[:k]), True))
    return render((*plan[:k], found)), found


def solved_like_drawn(test: unittest.TestCase, case: Any, f: Any) -> None:
    """The solver places each copy of ``f`` where the generator drew it."""
    from forge_eval.generator import draft_of
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve
    from v2_exit4 import resolved

    spec, problems = read_draft(resolved(draft_of(case.items)))
    assert spec is not None and case.truth is not None, problems
    layout = solve(spec)
    test.assertEqual([i.message for i in layout.issues], [])
    for solved, truth in zip(layout.instances[f.id], case.truth.copies[f.id], strict=True):
        for got, want in zip(solved.origin, truth.point, strict=True):
            test.assertAlmostEqual(got, want, places=6)


@needs_occ
class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        import random

        from forge_eval.generator import _side_standing

        # Generated part 384 has a hole round a leaning boss's side: a post stands there instead, round the side
        # upright, leaned with the boss.
        def post(k: int, f: Any, part: Any) -> Any:
            return _side_standing(random.Random(0), k, f.on[0], part.rounds[(f.on[0], 0, "side")])

        case, found = drawn(384, "i5", post)
        self.assertEqual((found.kind, found.on), ("post", ("i2", "side")))
        solved_like_drawn(self, case, found)


if __name__ == "__main__":
    unittest.main()

"""V2: what leans on a leaning box's side (V2-stage4b-0c.md 3.5, revision 26, item 5; place.md, "A leaning item's
sides").

A post 24 by 16 mm and 20 tall leans 20 degrees towards +x on a plate: a hole or a boss leans on its +y side (across
its lean) or its -x side (against it), placed as on that side upright, 3 mm along its v from its middle, then leaned
with the post; a hole right through comes out on the side across.

- **Placed:** the solver and the judge each put each copy where the other
  does.
- **Said:** one reaching down to the plate is asked about.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; its own lean 2 degrees more fails it.
- **The generator draws it** where the solver places it.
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

BRIEF = number_words("A plate with a post leaning on it, a hole or a boss leaning on its side.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _lean(tilt: float, way: str) -> dict[str, Any]:
    return {"tilt": _a(tilt, "deg"), "tilt_towards": {"choose": way, "from": {"assumed": "that way"}}}


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
POST = {"id": "p", "kind": "post", "words": [0], "length": _a(24), "width": _a(16), "height": _a(20),
        "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, **_lean(20, "+x")}  # fmt: skip


def _on(kind: str, face: str, tilt: float, way: str, v: float = 3.0, **fields: Any) -> dict[str, Any]:
    sizes = {"hole": {"diameter": _a(3)}, "boss": {"diameter": _a(4), "height": _a(4)}}[kind]
    return {"id": "h", "kind": kind, "words": [0], **sizes, "on": {"item": "p", "face": face},
            "place": {"u": MIDDLE, "v": {"offset": _a(v)}}, **_lean(tilt, way), **fields}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(PLATE), copy.deepcopy(POST), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


THROUGH = {"through": True, "from": {"assumed": "through"}}
CASES: dict[str, dict[str, Any]] = {
    "a hole leaning into its +y side": _part(_on("hole", "+y", 15, "+u", depth=_a(5))),
    "a hole leaning right through it": _part(_on("hole", "+y", 15, "+v", depth=THROUGH)),
    "a hole leaning into its -x side": _part(_on("hole", "-x", 20, "-u", depth=_a(5))),
    "a boss leaning on its +y side": _part(_on("boss", "+y", 15, "+v")),
    "a boss leaning on its -x side": _part(_on("boss", "-x", 20, "+u")),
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
        # On its +x side, which faces down towards the plate, 4 mm down its v, a boss 8 mm tall leaning further down.
        report = _report(_part({**_on("boss", "+x", 30, "-v", v=-4.0), "height": _a(8)}))
        self.assertTrue(any("reaches down to the face p leans on" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip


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

        for name in ("a hole leaning right through it", "a boss leaning on its -x side"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_its_own_lean_more_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        d = CASES["a boss leaning on its +y side"]
        more = copy.deepcopy(d)
        more["items"][2]["tilt"] = _a(17, "deg")
        built = build_plan(plan(_confirmed(more)))
        assert built.result is not None
        self.assertIsNotNone(Judge.of(_confirmed(d).spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


@needs_occ
class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import Feature, Position
        from test_v2_plan_leanround import drawn, solved_like_drawn

        # Generated part 307 has a hole in a leaning post's -y side: a boss leans there instead, 15 degrees towards
        # its first axis.
        def boss(k: int, f: Any, part: Any) -> Any:
            axes = part.flats[(f.on[0], 0, f.on[1])].axes
            return Feature(f"i{k}", "boss", {"diameter": 1.6, "height": 1.2}, f.on, None, {}, None,
                           {axis: Position("centred") for axis in axes}, tilt=(15.0, "+" + axes[0]), own_axes=axes)  # fmt: skip

        case, found = drawn(307, "i4", boss)
        solved_like_drawn(self, case, found)


if __name__ == "__main__":
    unittest.main()

"""V2: what goes on the far face and the sides of a boss or a post standing on a ball's or a dome's surface
(V2-stage4b-0c.md 3.5, revision 28, steps 1 and 3; place.md, "On a ball's surface").

A dome 50 across (half a ball, flat side down) with a boss 10 across and 5 tall at latitude 50 degrees, 30 round its
pole, or at its pole; a free ball 40 across with a post 10 by 6 and 5 tall at latitude -20, 100 round. A hole 3 across
into the far face of each (8, 20 or 12 deep, or through everything), or a boss on it; one into the boss's round side
(or right through it) or the post's +x side. Placed on as at the ball's pole,
then moved down to its latitude and round its pole; the material under it the least along its axis over all of it:
the boss's 5 and the dome's down to its flat plane, 25 less the 5 mm of its radius times cot 50 degrees.

- **Placed:** the solver and the judge each put each copy where the other
  does (its faces took nothing); under it, 25.80 mm at latitude 50, 30 at
  the pole, the post's 5, the ball's 20 and its far side's 19.36 past its
  centre.
- **Said:** deeper than that is asked about; right through a flat face of
  it off its axis, or of what stands on it, is a later step, and the judge
  refuses it too (on its axis: test_v2_plan_curvedfar.py).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** generated parts 31 and 148 put a pocket and a
  hole on a post's and a boss's far face on a ball, where the solver
  places them.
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

BRIEF = number_words("A dome or a ball with a boss or a post on it, a hole in its end, a boss on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
BALL = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(40), "portion": {"choose": "whole", "from": {"assumed": "so"}}}


def _standing(latitude: float, angle: float, kind: str = "boss") -> dict[str, Any]:
    sizes = {"diameter": _a(10), "height": _a(5)} if kind == "boss" else {"length": _a(10), "width": _a(6), "height": _a(5)}
    return {"id": "b", "kind": kind, "words": [0], **sizes, "on": {"item": "d", "face": "surface"},
            "place": {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}}  # fmt: skip


def _hole(depth: dict[str, Any], face: str = "+end") -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": depth, "on": {"item": "b", "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", copy.deepcopy(list(items)))
    found["schema_version"] = "1.16"
    return found


EVERYTHING = {"through_all": True, "from": {"assumed": "through"}}
ON_IT = {"id": "h", "kind": "boss", "words": [0], "diameter": _a(4), "height": _a(3), "on": {"item": "b", "face": "+end"},
         "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
#: Round the boss's side, 60 degrees round and 1 mm up from its middle; on the post's +x side, 1 mm up its v: each from
#: its point out, clear of the ball where its foot follows the curve below it (revision 28, step 3).
SIDE = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": _a(3), "on": {"item": "b", "face": "side"},
        "place": {"angle": _a(60, "deg"), "z": {"offset": _a(1)}}}  # fmt: skip
POST_SIDE = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": _a(3), "on": {"item": "b", "face": "+x"},
             "place": {"u": MIDDLE, "v": {"offset": _a(1)}}}  # fmt: skip
CASES: dict[str, dict[str, Any]] = {
    "a boss at latitude 50 on a dome, a hole 8 deep": _part(DOME, _standing(50, 30), _hole(_a(8))),
    "so, through everything": _part(DOME, _standing(50, 30), _hole(EVERYTHING)),
    "so, a boss on it": _part(DOME, _standing(50, 30), ON_IT),
    "a boss at the dome's pole, a hole 20 deep": _part(DOME, _standing(90, 0), _hole(_a(20))),
    "a post at latitude -20 on a ball, a hole 12 deep": _part(BALL, _standing(-20, 100, "post"), _hole(_a(12), "+z")),
    "so on the ball, through everything": _part(BALL, _standing(-20, 100, "post"), _hole(EVERYTHING, "+z")),
    "a hole into the boss's side at latitude 50": _part(DOME, _standing(50, 30), SIDE),
    "so, right through its side": _part(DOME, _standing(50, 30), {**SIDE, "depth": {"through": True, "from": {"assumed": "so"}}}),
    "a hole into the post's +x side on the ball": _part(BALL, _standing(-20, 100, "post"), POST_SIDE),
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

    def test_the_least_under_it(self) -> None:
        cot = math.cos(math.radians(50)) / math.sin(math.radians(50))
        for d, far, want in ((_part(DOME, _standing(50, 30)), "+end", 5 + 25 - 5 * cot),
                             (_part(DOME, _standing(90, 0)), "+end", 5 + 25.0),
                             (_part(BALL, _standing(-20, 100, "post")), "+z", 5 + 20 + math.sqrt(400 - 34))):  # fmt: skip
            with self.subTest(want=want):
                report = _report(d)
                self.assertAlmostEqual(report.layout.faces[("b", 0)][far].depth_below, want, places=9)


class Said(unittest.TestCase):
    def test_deeper_is_asked(self) -> None:
        said = [p.message for p in _report(_part(DOME, _standing(50, 30), _hole(_a(30)))).problems]
        self.assertTrue(any("30 mm deep in 25.8045 mm of material" in m for m in said), said)

    def test_right_through_off_its_axis_or_what_stands_on_it_is_a_later_step_and_refused(self) -> None:
        from forge_checks.place import PlaceError, place

        through = {"through": True, "from": {"assumed": "through"}}
        off = {**_hole(through), "place": {"u": {"offset": _a(2)}, "v": MIDDLE}}
        for d, words in ((_part(DOME, _standing(50, 30), off), "off its axis"),
                         (_part(DOME, _standing(50, 30), ON_IT,
                                {**_hole(through), "id": "g", "on": {"item": "h", "face": "+end"}}),
                          "stands on what stands on a ball's surface")):  # fmt: skip
            with self.subTest(words):
                report = _report(d)
                self.assertTrue(any(p.kind == "unable" and words in p.message for p in report.problems),
                                [p.message for p in report.problems])  # fmt: skip
                assert report.spec is not None
                with self.assertRaisesRegex(PlaceError, "off its axis" if "off" in words else "what stands on what"):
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

        planned = plan(_confirmed(CASES["a boss at the dome's pole, a hole 20 deep"]))
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import generate
        from test_v2_plan_leanround import solved_like_drawn

        for seed, items in ((31, ("i1", "i2", "i4")), (148, ("i1", "i2"))):
            case = generate(seed)
            found = {f.id: f for f in case.plan}
            for f in items:
                with self.subTest(seed=seed, item=f):
                    solved_like_drawn(self, case, found[f])


if __name__ == "__main__":
    unittest.main()

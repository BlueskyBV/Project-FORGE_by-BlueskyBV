"""V2: what is on an item turned in its face and leaning (V2-stage4b-0c.md 3.5, revision 27, item 9; place.md, "A
leaning item's far face", "A leaning item's sides").

A post 30 by 20 and 15 tall on a plate 8 thick, turned 30 degrees and leaning 20 towards its own +x (or turned 150, or
-70 and leaning towards its -y): a hole into its top 4 mm along its u, right through it and the plate off its middle,
into its +y or -x side; a block standing on its top, a hole right down through both. A block turned 250 degrees and
leaning 15 towards its -y, hollowed open at its top, a boss on its floor inside, or one on its +x side. Each is placed
as on it upright and unturned, then turned with it, then leaned along its turned axis (one motion: leaning along its
own turned axis after the turn is turning after leaning along it unturned).

- **Placed:** the solver and the judge each put each copy where the other
  does (its faces took nothing: an item turned and leaning was a later
  step); its top's centre is its point and its height along its axis, its
  first axis its own turned one, leaned.
- **Said:** a boss on its side reaching down to the plate is asked about.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; turned a degree more, or leaned a degree more, it fails
  it.
- **The generator draws it:** generated part 130 leans a post turned 60
  degrees and puts things on it, where the solver places them (68 did, until
  revision 28's step 4 drew a pocket there instead of a keyway).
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

BRIEF = number_words("A plate with a post turned and leaning on it, a hole in its top or its side, a block on it, or a "
                     "block turned and leaning, hollowed, a boss in it or on it.")  # fmt: skip
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _leaning(kind: str, turn: float, tilt: float, way: str, height: float = 15.0) -> dict[str, Any]:
    return {"id": "k", "kind": kind, "words": [0], "length": _a(30), "width": _a(20), "height": _a(height),
            "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(turn, "deg")},
            "tilt": _a(tilt, "deg"), "tilt_towards": {"choose": way, "from": {"assumed": "that way"}}}  # fmt: skip


def _on(kind: str, face: str, place: dict[str, Any], on: str = "k", depth: dict[str, Any] | None = None,
        **sizes: Any) -> dict[str, Any]:  # fmt: skip
    found = {"id": "h", "kind": kind, "words": [0], **sizes, "on": {"item": on, "face": face}, "place": place}
    if kind == "hole":
        found.update(diameter=_a(3), depth=depth or _a(4))
    return found


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    plate = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
    found = draft("p", [plate, *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


POST = _leaning("post", 30.0, 20.0, "+x")
TURNED_ON = _leaning("post", 150.0, 20.0, "+x")
LEFT = _leaning("post", -70.0, 20.0, "-y")
BLOCK = _leaning("block", 250.0, 15.0, "-y")
ALONG = {"u": {"offset": _a(4)}, "v": MIDDLE}
OFF = {"u": {"offset": _a(4)}, "v": {"offset": _a(-3)}}
UP_SIDE = {"u": MIDDLE, "v": {"offset": _a(2)}}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "k", "thickness": _a(2),
         "open": {"faces": ["+z"], "from": {"assumed": "open"}}}  # fmt: skip
ON_TOP = {"id": "b", "kind": "block", "words": [0], "length": _a(8), "width": _a(6), "height": _a(4),
          "on": {"item": "k", "face": "+z"}, "place": {"u": {"offset": _a(3)}, "v": {"offset": _a(2)}}}  # fmt: skip

CASES: dict[str, dict[str, Any]] = {
    "a hole in its top": _part(POST, _on("hole", "+z", ALONG)),
    "a hole right through its top off its middle": _part(POST, _on("hole", "+z", OFF, depth=THROUGH)),
    "a hole in its +y side": _part(POST, _on("hole", "+y", UP_SIDE)),
    "turned 150 degrees, a hole in its top": _part(TURNED_ON, _on("hole", "+z", ALONG)),
    "so, a hole in its -x side": _part(TURNED_ON, _on("hole", "-x", UP_SIDE)),
    "turned -70 leaning -y, right through its top": _part(LEFT, _on("hole", "+z", OFF, depth=THROUGH)),
    "so, a block on its top, a hole down through both": _part(LEFT, ON_TOP, _on("hole", "+z", {"u": MIDDLE, "v": MIDDLE}, "b", THROUGH)),
    "a block turned 250 degrees hollowed, a boss on its floor": _part(
        BLOCK, SHELL, _on("boss", "inner -z", {"u": {"offset": _a(3)}, "v": MIDDLE}, diameter=_a(3), height=_a(3))),
    "so unhollowed, a boss on its +x side": _part(BLOCK, _on("boss", "+x", UP_SIDE, diameter=_a(4), height=_a(3))),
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

    def test_its_top_turned_then_leaned(self) -> None:
        # Its direction: +z leaned 20 degrees towards its own +x, turned 30 degrees from x; its top's centre 15 mm along
        # it from its point; its top's first axis its own turned x, leaned up out of the plate by 20 degrees.
        report = _report(CASES["a hole in its top"])
        top = report.layout.faces[("k", 0)]["+z"]
        c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
        ct, st = math.cos(math.radians(30)), math.sin(math.radians(30))
        u = (s * ct, s * st, c)
        for got, want in zip(top.frame.origin, (15 * u[0], 15 * u[1], 8 + 15 * u[2]), strict=True):
            self.assertAlmostEqual(got, want, places=9)
        for got, want in zip(top.frame.u, (c * ct, c * st, -s), strict=True):
            self.assertAlmostEqual(got, want, places=9)


class Said(unittest.TestCase):
    def test_reaching_down_to_the_plate_is_asked(self) -> None:
        # On its +x side, which faces down towards the plate, 4 mm down its v, a boss 8 mm tall.
        report = _report(_part(POST, _on("boss", "+x", {"u": MIDDLE, "v": {"offset": _a(-4)}}, diameter=_a(4),
                                         height=_a(8))))  # fmt: skip
        self.assertTrue(any("reaches down to the face k leans on" in p.message for p in report.problems),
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

        for name in ("a hole in its +y side", "so, a block on its top, a hole down through both"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_turned_or_leaned_a_degree_more_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        d = CASES["a hole in its +y side"]
        for what in ("turn", "tilt"):
            with self.subTest(what):
                more = copy.deepcopy(d)
                post = next(i for i in more["items"] if i["id"] == "k")
                (post["place"] if what == "turn" else post)[what]["value"] += 1
                built = build_plan(plan(_confirmed(more)))
                assert built.result is not None
                judge = Judge.of(_confirmed(d).spec)
                self.assertIsNotNone(judge.first_failure(ViewProxy(BrepView(built.result.shape)), 1))


class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import generate
        from test_v2_plan_leanround import solved_like_drawn

        case = generate(130)
        found = {f.id: f for f in case.plan}
        self.assertIsNotNone(found["i1"].turn)
        self.assertIsNotNone(found["i1"].tilt)
        for f in ("i1", "i2", "i3", "i5"):
            with self.subTest(item=f):
                solved_like_drawn(self, case, found[f])


if __name__ == "__main__":
    unittest.main()

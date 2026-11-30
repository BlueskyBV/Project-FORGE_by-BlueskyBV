"""V2: a turned pocket's floor on a face without the same material under all of it, and a turned item's far face on a
leaning item's (V2-stage4b-0c.md 3.5, revision 26, item 6; frame.md; place.md, "A turned item's far face").

A block 40 by 30 and 10 tall stands on a plate 60 by 40 and 8 thick, 25 mm off its middle along x, so its top is over
the plate as far as 5 mm along x from its middle and over the air past that: a pocket 16 by 8 and 4 deep turned 20
(or 60) degrees in its top has under its floor 6 mm of the block and, over the plate, the plate's 8 more. A hole goes
into the floor, read in the floor's own turned axes; so on a dome's flat face. And a block turned 30 degrees on a
leaning post's far face, a hole into it or right through.

- **Placed:** the solver and the judge each put each copy where the other
  does, as deep.
- **Read in its own turned axes:** read as if unturned, a blind hole 7.5
  mm along a pocket turned 60 degrees would be over the overhang's 6 mm,
  not the plate's 14, and asked about.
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

BRIEF = number_words("A plate with a block overhanging it, a pocket turned in its top, a hole in its floor, or a dome, or a "
                     "post leaning, a block turned on it.")  # fmt: skip
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(60), "width": _a(40), "height": _a(8)}
BLOCK = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(10),
         "on": {"item": "plate", "face": "+z"}, "place": {"x": {"offset": _a(25)}, "y": MIDDLE}}  # fmt: skip


def _pocket(turn: float, on: str = "k", face: str = "+z", x: float = 0.0) -> dict[str, Any]:
    return {"id": "p", "kind": "pocket", "words": [0], "shape": {"choose": "rectangle", "from": {"assumed": "so"}},
            "length": _a(16), "width": _a(8), "depth": _a(4), "on": {"item": on, "face": face},
            "place": {"x": {"offset": _a(x)}, "y": MIDDLE, "turn": _a(turn, "deg")}}  # fmt: skip


def _hole(u: float, depth: dict[str, Any], on: str = "p", face: str = "bottom") -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": depth, "on": {"item": on, "face": face},
            "place": {"u": {"offset": _a(u)}, "v": MIDDLE}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", copy.deepcopy(list(items)))
    found["schema_version"] = "1.16"
    return found


DOME = {"id": "plate", "kind": "sphere", "words": [0], "diameter": _a(60),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
POST = {"id": "q", "kind": "post", "words": [0], "length": _a(30), "width": _a(24), "height": _a(12),
        "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, "tilt": _a(20, "deg"),
        "tilt_towards": {"choose": "+x", "from": {"assumed": "that way"}}}  # fmt: skip
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(12), "width": _a(8), "height": _a(6),
          "on": {"item": "q", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
BIG = {**PLATE, "length": _a(100), "width": _a(60)}

#: Each part, and how deep its hole goes (None: as deep as asked).
CASES: dict[str, tuple[dict[str, Any], float | None]] = {
    "over the plate, a hole right through": (_part(PLATE, BLOCK, _pocket(20.0), _hole(-5.0, THROUGH)), None),
    "over the overhang and the plate, right through": (_part(PLATE, BLOCK, _pocket(20.0), _hole(6.0, THROUGH)), None),
    "over the plate, a blind hole into it": (_part(PLATE, BLOCK, _pocket(20.0), _hole(-5.0, _a(8))), None),
    "turned 60 degrees, over the plate, right through": (
        _part(PLATE, BLOCK, {**_pocket(60.0), "length": _a(20)}, _hole(7.5, THROUGH)), None),
    "a dome's flat face": (_part(DOME, {**_pocket(25.0, "plate", "-end", 4.0)}, _hole(-3.0, _a(10))), None),
    "a block turned on a leaning post, a hole into it": (_part(BIG, POST, TURNED, _hole(3.0, _a(4), "k", "+z")), None),
    "so, a hole right through": (_part(BIG, POST, TURNED, _hole(3.0, THROUGH, "k", "+z")), None),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (d, _) in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_its_floor_is_what_is_under_it_there(self) -> None:
        # Turned 60 degrees, 7.5 mm along its own u is 3.75 mm along x from the block's middle, over the plate: 6 mm of
        # the block under the floor and 8 of the plate. Read as if unturned, 7.5 mm along x, over the overhang: 6.
        from forge_spec.geometry import disc

        report = _report(CASES["turned 60 degrees, over the plate, right through"][0])
        floor = report.layout.faces[("p", 0)]["bottom"]
        self.assertAlmostEqual(floor.most_material_under((disc(1.0),), (7.5, 0.0)), 14.0, places=9)
        self.assertAlmostEqual(floor.material_under((disc(1.0),), (7.5, 0.0)), 14.0, places=9)

    def test_read_unturned_a_blind_hole_there_would_be_asked_about(self) -> None:
        # A blind hole 10 mm deep there fits in its 14; read as if unturned, over the overhang's 6, it wouldn't.
        from unittest import mock

        from forge_spec import geometry

        d = _part(PLATE, BLOCK, {**_pocket(60.0), "length": _a(20)}, _hole(7.5, _a(10)))
        self.assertEqual([p.message for p in _report(d).problems], [])

        def unturned(footprint: Any, p1: float, p2: float, turn: float) -> list[tuple[Any, float, float]]:
            return [(footprint, p1, p2)]

        with mock.patch.object(geometry, "_into_host", unturned):
            said = [p.message for p in _report(d).problems]
        self.assertTrue(any("deep" in m and "6 mm of material" in m for m in said), said)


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

        for name in ("over the overhang and the plate, right through", "so, a hole right through"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

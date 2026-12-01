"""V2: a pocket's floor round a side takes things (V2-stage4b-0c.md 3.5, revision 28, step 4; pocket.md, "Round a
side").

A shaft 20 across, or a tube 30 across with a 20 mm bore, 60 long: a pocket 8 round its side and 12 along it, 10 mm up
from its middle; into its floor a hole 3 across: right through the shaft from a pocket 2 deep at 90 degrees round (out
of its far side, 8 + 10 in), 5 deep from one at 30; right through the tube's wall into its bore from one 1.5 deep at 45
(``13.5 - sqrt(10^2 - 1.5^2)``); out through the wall from a pocket 6 round and 10 along out of the bore, 1.5 deep at
200, a hole 2 across (``15 - 11.5``); a boss 4 across standing on the floor of one 10 round and 14 along at 60, and a
pocket 4 by 6 cut into the floor of one at 120. The floor's material is read along each line square to it through the
side's section (``R - d + sqrt(R^2 - s^2)``, ``s`` round the side from its middle; over a tube's bore ``R - d -
sqrt(r^2 - s^2)``), the floor made at the side's frame's first axis's angle and turned with the side to its own. A
cylinder 30 across and 60 long hollowed 4 thick all round (its hollow 22 across, from 4 to 56 along it): a hole 3
across right through the floor of a pocket 2 deep at 30 into the hollow (``13 - sqrt(11^2 - 1.5^2)``), or 1.5 deep
(revision 28, step 4's twentieth part).

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it took nothing); deeper than the material under it
  asked about. A thick tube's floor (30 across, a 12 mm bore; a pocket 16
  round it, 4 deep) over its bore and past it round the side, or a
  hollowed cylinder's over its hollow and past its end, takes things
  (revision 28, step 4's twenty-eighth part): a hole 2 deep at its middle
  or over the bore's edge, right through into the bore at its middle
  (``11 - sqrt(6^2 - 1.5^2)``) or, 1.5 across, out of the tube's far side 7
  round from it (``11 + sqrt(15^2 - 6.25^2)``); right through over the bore
  and past it waits.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short of through, it fails it.
- **The generator draws it:** a hole into a pocket's floor round a rod's
  side or a tube's, blind or right through, over the bore and past it too,
  as its own shape, where the solver places it.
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

BRIEF = number_words("A shaft or a tube with a pocket in its side and a hole in the pocket's floor.")
THROUGH = {"through": True, "from": {"assumed": "through"}}
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _shaft(kind: str = "cylinder") -> dict[str, Any]:
    found = {"id": "shaft", "kind": kind, "words": [0], "length": _a(60)}
    if kind == "tube":
        found.update(outer_diameter=_a(30), inner_diameter=_a(20))
    else:
        found["diameter"] = _a(20)
    return found


def _pocket(angle: float, depth: float = 2.0, face: str = "side", length: float = 8.0, width: float = 12.0
            ) -> dict[str, Any]:  # fmt: skip
    return {"id": "p", "kind": "pocket", "words": [0], "on": {"item": "shaft", "face": face},
            "shape": {"choose": "rectangle", "from": {"assumed": "so"}}, "length": _a(length), "width": _a(width),
            "depth": _a(depth), "place": {"angle": _a(angle, "deg"), "z": {"offset": _a(10)}}}  # fmt: skip


#: A thick tube, 30 across with a 12 mm bore, and a pocket 16 round it and 12 along it, 4 deep at 70 degrees: its floor
#: 11 from the axis and 8 round from its middle, past the bore's 6 (revision 28, step 4's twenty-eighth part).
THICK = {"id": "shaft", "kind": "tube", "words": [0], "length": _a(60), "outer_diameter": _a(30), "inner_diameter": _a(12)}
WIDE = _pocket(70.0, 4.0, length=16.0, width=12.0)
#: The hollowed cylinder's pocket near its end, 4 along it from 1 to 5 there: over its end's wall, 4 thick, and its
#: hollow.
NEAR_END = {**_pocket(30.0, width=4.0), "place": {"angle": _a(30, "deg"), "z": {"offset": _a(-27)}}}
HOLLOWED = [{"id": "shaft", "kind": "cylinder", "words": [0], "length": _a(60), "diameter": _a(30)},
            {"id": "hollow", "kind": "shell", "words": [0], "of": "shaft", "thickness": _a(4),
             "open": {"faces": [], "from": {"assumed": "sealed"}}}]  # fmt: skip


def _on_floor(kind: str, depth: dict[str, Any] | None = None, u: float = 0.0, **sizes: float) -> dict[str, Any]:
    found: dict[str, Any] = {"id": "h", "kind": kind, "words": [0], "on": {"item": "p", "face": "bottom"},
                             "place": {"u": {"offset": _a(u)} if u else MIDDLE, "v": MIDDLE},
                             **{k: _a(v) for k, v in sizes.items()}}  # fmt: skip
    if depth is not None:
        found["depth"] = depth
    if kind == "pocket":
        found["shape"] = {"choose": "rectangle", "from": {"assumed": "so"}}
    return found


#: Each part, and how deep the hole in the floor goes from its point (None: it isn't a hole).
CASES: dict[str, tuple[list[dict[str, Any]], float | None]] = {
    "right through the shaft at 90": ([_shaft(), _pocket(90.0), _on_floor("hole", THROUGH, diameter=3)], 18.0),
    "5 deep at 30": ([_shaft(), _pocket(30.0), _on_floor("hole", _a(5), diameter=3)], 5.0),
    "into the tube's bore at 45": ([_shaft("tube"), _pocket(45.0, 1.5), _on_floor("hole", THROUGH, diameter=3)],
                                   13.5 - math.sqrt(100.0 - 2.25)),
    "out of the bore at 200": ([_shaft("tube"), _pocket(200.0, 1.5, "bore", 6.0, 10.0),
                                _on_floor("hole", THROUGH, diameter=2)], 3.5),
    "a boss on the floor at 60": ([_shaft(), _pocket(60.0, 2.5, length=10.0, width=14.0),
                                   _on_floor("boss", diameter=4, height=1.5)], None),
    "a pocket in the floor at 120": ([_shaft(), _pocket(120.0, length=10.0, width=14.0),
                                      _on_floor("pocket", _a(1.5), length=4, width=6)], None),
    "into a hollowed cylinder's hollow at 30": ([*HOLLOWED, _pocket(30.0), _on_floor("hole", THROUGH, diameter=3)],
                                                13.0 - math.sqrt(121.0 - 2.25)),
    "1.5 deep in a hollowed cylinder's wall": ([*HOLLOWED, _pocket(30.0), _on_floor("hole", _a(1.5), diameter=3)], 1.5),
    # Over a tube's bore and past it, round the side or along it (revision 28, step 4's twenty-eighth part).
    "2 deep, its floor over the bore and past it": ([THICK, WIDE, _on_floor("hole", _a(2), diameter=3)], 2.0),
    "2 deep over the bore's edge": ([THICK, WIDE, _on_floor("hole", _a(2), 6.0, diameter=2)], 2.0),
    "into the bore from there": ([THICK, WIDE, _on_floor("hole", THROUGH, diameter=3)], 11.0 - math.sqrt(36.0 - 2.25)),
    "out of the tube's far side from past the bore": ([THICK, WIDE, _on_floor("hole", THROUGH, 7.0, diameter=1.5)],
                                                      11.0 + math.sqrt(225.0 - 6.25 * 6.25)),
    "1 deep over a hollowed cylinder's end wall and its hollow": ([*HOLLOWED, NEAR_END,
                                                                   _on_floor("hole", _a(1), diameter=3)], 1.0),
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())
                if deep is not None:
                    (span,) = [c.span for c in judged.copies["h"]]
                    assert span is not None
                    self.assertAlmostEqual(span[1], deep, places=9)

    def test_the_floor_where_it_is(self) -> None:
        # At 90 degrees round the shaft along z, 2 deep: 8 from the axis at +y, 10 up from its middle at 30, facing +y.
        report = _report(CASES["right through the shaft at 90"][0])
        floor = report.layout.faces[("p", 0)]["bottom"]
        self.assertEqual(floor.centre, (0.0, 8.0, 40.0))
        assert floor.local is not None
        self.assertEqual(tuple(round(x, 12) + 0.0 for x in floor.local.vector((1.0, 0.0, 0.0))), (0.0, 1.0, 0.0))

    def test_deeper_than_the_material_is_asked(self) -> None:
        # 8 from the axis at its middle, 1.5 round from it at the hole's edge: 8 + sqrt(100 - 2.25) under it.
        under = 8.0 + math.sqrt(100.0 - 2.25)
        report = _report([_shaft(), _pocket(30.0), _on_floor("hole", _a(18), diameter=3)])
        self.assertTrue(any(f"18 mm deep in {under:g} mm of material" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip

    def test_right_through_over_a_bore_and_past_it_waits(self) -> None:
        # Its floor over the thick tube's bore and past it round the side takes things (revision 28, step 4's
        # twenty-eighth part), but a hole right through it 6 round from its middle, 3 across, over the bore's edge,
        # would come out into the bore and go on through the wall at once; so one in the hollowed cylinder's floor over
        # its end's wall and its hollow.
        from forge_checks.place import PlaceError, place

        for items in ([THICK, WIDE, _on_floor("hole", THROUGH, 6.0, diameter=3)],
                      [*HOLLOWED, NEAR_END, _on_floor("hole", THROUGH, diameter=3)]):  # fmt: skip
            with self.subTest(items[0]["kind"]):
                report = _report(items)
                self.assertTrue(any(p.kind == "unable" and "some of it is over the bore under it and some past it"
                                    in p.message for p in report.problems), [p.message for p in report.problems])  # fmt: skip
                if report.spec is not None:  # the judge, reading the same spec, refuses it too
                    with self.assertRaises(PlaceError):
                        place(report.spec)


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (items, _) in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("right through the shaft at 90", "into the tube's bore at 45", "a boss on the floor at 60"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_millimetre_short_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.hole as plan_hole
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        real = plan_hole._cut_depth

        def short(*args: Any) -> float:  # built a millimetre short of where it should end
            return float(real(*args)) - 1.0

        for name in ("right through the shaft at 90", "5 deep at 30", "into the tube's bore at 45"):
            with self.subTest(name), mock.patch.object(plan_hole, "_cut_depth", short):
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        rod = Feature("body", "cylinder", {"diameter": 24.0, "length": 50.0})
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 20.0, "length": 50.0})

        def pocket(angle: float, depth: float = 2.5, shape: str = "rectangle", length: float = 8.0) -> Any:
            sizes = {"length": length, "width": 12.0} if shape == "rectangle" else {"diameter": 9.0}
            return Feature("i0", "pocket", sizes, ("body", "side"), depth, {"shape": shape}, None,
                           {"z": Position("offset", 6.0)}, angle)  # fmt: skip

        def hole(depth: float | None, u: float = 0.0, v: float = 0.0) -> Any:
            place = {"y": Position("offset", u) if u else Position("centred"),
                     "z": Position("offset", v) if v else Position("none")}  # fmt: skip
            return Feature("i1", "hole", {"diameter": 3.0}, ("i0", "bottom"), depth, place=place, own_axes=("y", "z"))

        hollowed = Feature("body", "cylinder", {"diameter": 30.0, "length": 50.0})
        shell = Feature("i9", "shell", {"thickness": 3.0}, of="body", faces=())
        thick = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 12.0, "length": 50.0})
        return [(rod, pocket(40.0), hole(None)), (rod, pocket(200.0), hole(4.0, 1.0, 2.0)),
                (tube, pocket(120.0, 2.0), hole(None, 0.5, -1.0)), (rod, pocket(0.0, 2.0, "circle"), hole(5.0)),
                (hollowed, shell, pocket(40.0, 2.0), hole(None)),
                # Its floor over the bore and past it round the side (revision 28, step 4's twenty-eighth part).
                (thick, pocket(70.0, 4.0, length=14.0), hole(2.0, 4.75)), (thick, pocket(70.0, 4.0, length=14.0), hole(None))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[-2].angle, hollowed=len(plan)):
                solved_like_drawn(self, render(plan), plan[-1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[-2].angle, hollowed=len(plan)):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

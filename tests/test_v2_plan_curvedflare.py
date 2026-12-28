"""V2: the far end of a cone wider at its top than its base, or of a revolution wider at its +end than its -end,
standing round a side, on a ball's or a dome's surface and on a cone's side, takes things (V2-stage4b-0c.md 3.5,
revision 28, step 4's forty-first part; cone.md; revolution.md; place.md).

A rod 30 across and 60 long, a dome 50 across, or a cone 50 across its base, 20 at its top and 40 long: a cone 4 across
its base, 8 at its top and 7 long, or a knob (a stem 2 off its axis 3 up, a disc 4 off it from there to 6), round the
rod halfway along, 30 degrees round, on the dome at latitude 50 and on the cone. Its far end took nothing there (its rim
over its own flare, not over what it stands on): the material under it now is as on a flat face, its own falling
away past its foot's radius (a cone's) or line by line through its outline (a revolution's), and what it stands on's
under it within its foot alone.

- **Placed:** the solver and the judge each put each copy where the other
  does; a hole into its far end at its middle, into it or on into what it
  stands on, one through everything, one off its middle into the cone's
  flare or the knob's overhang.
- **The material under it:** each program's, the ways worked out by hand:
  the cone's own 7 and the rod's 30 within its base, past it 1.75 under a
  hole's rim 3.5 off its axis; the knob's 6 and the rod's over its stem,
  its disc's 3 under its overhang.
- **Said:** a hole off its middle deeper than its flare or its overhang
  there.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a hole into a flared cone's top round a rod,
  on a dome and on a cone, as its own shape (``_Flat.flare``: past its
  base its own alone).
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

BRIEF = number_words("A rod, a dome or a cone with a flared cone or a knob on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50), "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
KNOB = {"start": [0, 0], "segments": [{"line_to": p} for p in ([2, 0], [2, 3], [4, 3], [4, 6], [0, 6], [0, 0])],
        "from": {"assumed": "so"}}  # fmt: skip


def _place(on: str, angle: float) -> dict[str, Any]:
    return {"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface" else {"angle": _a(angle, "deg"), "z": MIDDLE}


def _flared(on: str = "side", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "cone", "words": [0], "base_diameter": _a(4), "top_diameter": _a(8), "length": _a(7),
            "on": {"item": "d", "face": on}, "place": _place(on, angle)}  # fmt: skip


def _knob(on: str = "side", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "revolution", "words": [0], "profile": KNOB, "on": {"item": "d", "face": on},
            "place": _place(on, angle)}  # fmt: skip


def _hole(depth: float | None, off: float | None = None) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1),
            "depth": _a(depth) if depth is not None else {"through_all": True, "from": {"assumed": "so"}},
            "on": {"item": "r", "face": "+end"},
            "place": {"u": MIDDLE if off is None else {"offset": _a(off)}, "v": MIDDLE}}  # fmt: skip


CASES: dict[str, list[dict[str, Any]]] = {
    "a hole into a flared cone's top round a rod": [ROD, _flared(), _hole(3.0)],
    "a hole on through it into the rod": [ROD, _flared(), _hole(9.0)],
    "a hole through everything from it": [ROD, _flared(), _hole(None)],
    "a hole off its middle, into its flare": [ROD, _flared(), _hole(1.5, 3.0)],
    "a hole on through a flared cone on a dome into the dome": [DOME, _flared("surface"), _hole(9.0)],
    "a hole into a flared cone's top on a cone": [CONE, _flared(angle=200.0), _hole(3.0)],
    "a hole into a knob's top round a rod": [ROD, _knob(), _hole(2.0)],
    "a hole on through a knob into the rod": [ROD, _knob(), _hole(8.0)],
    "a hole off a knob's middle, into its overhang": [ROD, _knob(), _hole(2.0, 3.0)],
    "a hole on through a knob on a dome into the dome": [DOME, _knob("surface"), _hole(8.0)],
    "a hole off a knob's middle on a cone": [CONE, _knob(angle=200.0), _hole(2.0, 3.0)],
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_the_material_under_it(self) -> None:
        # Round the rod, the flared cone's top: its own 7 and the rod's within its base (2 off its axis), under a hole 1
        # across along its axis to where the rod's far side is nearest it (its rim's lines); a hole 1 across 3 off its
        # axis, its rim 3.5 off it, 7 * (4 - 3.5) / (4 - 2) = 1.75 under it (its own alone). The knob's: 6 and the rod's
        # over its stem (2 off its axis), its disc's 3 under its overhang.
        from forge_checks.place import Across, Over, Taper, Turned, place
        from forge_spec.geometry import Taper as SolvedTaper
        from forge_spec.geometry import Turned as SolvedTurned
        from forge_spec.geometry import material_at
        from forge_spec.placement import solve

        rods = 15.0 + math.sqrt(225.0 - 0.25)
        for maker, inside, overhang in ((_flared, 7.0 + rods, 1.75), (_knob, 6.0 + rods, 3.0)):
            with self.subTest(maker.__name__):
                report = _report([ROD, maker()])
                far = solve(report.spec).faces[("r", 0)]["+end"]
                self.assertIsInstance(far.depth_model, SolvedTaper if maker is _flared else SolvedTurned)
                self.assertAlmostEqual(material_at(far, 0.0, 0.0, 0.5), inside, places=6)
                self.assertAlmostEqual(material_at(far, 3.0, 0.0, 0.5), overhang, places=6)
                judged = place(report.spec).faces[("r", 0)]["+end"].material
                self.assertIsInstance(judged, Over)  # its own, and the rod's along its axis from where its rim is
                self.assertIsInstance(judged.own, Taper if maker is _flared else Turned)
                self.assertIsInstance(judged.host, Across)
                self.assertEqual((judged.host.outer, judged.host.inner), (15.0, 0.0))

    def test_what_is_said(self) -> None:
        for items, words in (
            ([ROD, _flared(), _hole(2.0, 3.0)], "2 mm deep in 1.75 mm of material"),
            ([ROD, _knob(), _hole(4.0, 3.0)], "4 mm deep in 3 mm of material"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in ("fault", "question") and words in m for k, m in said), said)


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

        for name, items in CASES.items():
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

        for name in ("a hole on through it into the rod", "a hole off a knob's middle, into its overhang"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position, _build

        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})
        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        flared = {"base_diameter": 3.0, "top_diameter": 6.0, "length": 5.0}
        found = []
        for host, face, latitude in ((rod, "side", None), (dome, "surface", 50.0), (cone, "side", None)):
            place = {} if face == "surface" else {"z": Position("centred")}
            standing = Feature("i0", "cone", flared, ("body", face), None, {}, None, place, 30.0, latitude=latitude)
            top = _build((host, standing), False).flats[("i0", 0, "+end")]
            hole = Feature("i1", "hole", {"diameter": 1.0}, ("i0", "+end"), 2.0, {}, None,
                           {top.axes[0]: Position("centred"), top.axes[1]: Position("centred")}, own_axes=top.axes)  # fmt: skip
            found.append((host, standing, hole))
        return found

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                solved_like_drawn(self, render(plan), plan[1])

    def test_its_flare(self) -> None:
        # Its top's material past its base's radius (1.5) its own alone, falling to nothing at its top's rim (3): a
        # hole 1 across at 2 off its axis, the corner of the box round it sqrt(2.5^2 + 0.5^2) off it (the generator's
        # bound), 5 * (3 - 2.55) / (3 - 1.5) = 1.50 under it.
        from forge_eval.generator import _build, _Foot

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                top = _build(plan[:2], False).flats[("i0", 0, "+end")]
                self.assertEqual(top.flare, (1.5, 5.0))
                cu, cv = top.coords()
                widest = math.hypot(2.5, 0.5)
                self.assertAlmostEqual(top.material_under(_Foot((cu + 2.0, cv), (0.5, 0.5), 0.5)),
                                       5.0 * (3.0 - widest) / 1.5, places=9)  # fmt: skip

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

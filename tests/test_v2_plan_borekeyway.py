"""V2: a keyway or a pocket out of a bore: an inside keyway (V2-stage4b-0c.md 3.5, revision 28, step 4; slot.md,
pocket.md, "Round a side").

A hub 40 across with a 20 mm bore, 40 long: a keyway 4 wide and 16 long along its bore 5 mm up from its middle,
square ended, 2.5 deep from the bore's surface at 90 degrees round it (a keyseat), or round ended and 2 deep at 30,
or right through the wall, or through the next face at 200; a pocket 4 round and 16 along, 1.5 deep at 0; a cup (a
cylinder 40 across hollowed 5 thick, open at its top) with a keyway out of its hollow's side. Its outline lies on the
plane touching the bore along the line through its point; it is cut out square to that plane from the bore's axis,
through its air, as a hole from inside is: its depth from the bore's surface, no deeper than the least of the wall
under it (at its outline's edges round the bore, ``sqrt(R^2 - (w/2)^2) - r``).

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE); deeper than the wall under it is asked
  about.
- **Built and judged:** each passes its own spec's judge, every field
  checked, the second kernel agreeing; turned five degrees round the bore,
  or half a millimetre shallower, it fails it.
- **The generator draws it:** a keyway or a pocket out of a tube's bore,
  blind or out through the wall, a circle of them, as its own shape, where
  the solver places it.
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

BRIEF = number_words("A hub with a keyway or a pocket out of its bore.")
THROUGH = {"through": True, "from": {"assumed": "out"}}
NEXT = {"through_next": True, "from": {"assumed": "out"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


HUB = {"id": "hub", "kind": "tube", "words": [0], "length": _a(40), "outer_diameter": _a(40), "inner_diameter": _a(20)}
CUP = {"id": "hub", "kind": "cylinder", "words": [0], "length": _a(40), "diameter": _a(40)}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "hub", "thickness": _a(5),
         "open": {"faces": ["+end"], "from": {"assumed": "open"}}}  # fmt: skip


def _key(depth: dict[str, Any], angle: float = 90.0, ends: str = "square", face: str = "bore") -> dict[str, Any]:
    return {"id": "key", "kind": "slot", "words": [0], "on": {"item": "hub", "face": face}, "width": _a(4),
            "length": _a(16), "along": {"choose": "z", "from": {"assumed": "along"}},
            "ends": {"choose": ends, "from": {"assumed": "milled"}}, "depth": depth,
            "place": {"angle": _a(angle, "deg"), "z": {"offset": _a(5)}}}  # fmt: skip


def _pocket(depth: dict[str, Any], angle: float = 0.0) -> dict[str, Any]:
    return {"id": "key", "kind": "pocket", "words": [0], "on": {"item": "hub", "face": "bore"},
            "shape": {"choose": "rectangle", "from": {"assumed": "so"}}, "length": _a(4), "width": _a(16),
            "depth": depth, "place": {"angle": _a(angle, "deg"), "z": {"offset": _a(-5)}}}  # fmt: skip


#: Each part, and how deep its cut goes from the bore's surface.
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "a keyseat": ([HUB, _key(_a(2.5))], 2.5),
    "round ended at 30": ([HUB, _key(_a(2.0), 30.0, "round")], 2.0),
    "out through the wall": ([HUB, _key(THROUGH)], 10.0),
    "through the next face at 200": ([HUB, _key(NEXT, 200.0)], 10.0),
    "a pocket": ([HUB, _pocket(_a(1.5))], 1.5),
    "out of a cup's hollow": ([CUP, SHELL, _key(_a(2.0), 45.0, face="inner side")], 2.0),
}


def _draft(items: list[dict[str, Any]]) -> dict[str, Any]:
    from forge_occ.resolve import resolve_draft

    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    resolved = resolve_draft(read_answer(found))  # through the next face: how deep, as the preview finds it
    assert resolved.notes == () and resolved.asked == (), (resolved.notes, resolved.asked)
    return resolved.draft


def _report(items: list[dict[str, Any]]) -> Any:
    return check_draft(BRIEF, _draft(items), strict=False)


class Placed(unittest.TestCase):
    @needs_occ
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                judged = place(report.spec)
                (span,) = [c.span for c in judged.copies["key"]]
                assert span is not None
                self.assertAlmostEqual(span[1], deep, places=6)
                self.assertLess(span[0], 0.0)  # from the bore's axis, through its air
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_deeper_than_the_wall_under_it_is_asked(self) -> None:
        found = draft("hub", [copy.deepcopy(HUB), _key(_a(9.95))])
        found["schema_version"] = "1.16"
        said = [p.message for p in check_draft(BRIEF, read_answer(found), strict=False).problems]
        least = math.sqrt(20.0**2 - 2.0**2) - 10.0
        self.assertTrue(any(f"9.95 mm deep in {least:g} mm of material" in m for m in said), said)


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_checks.compiler import compile_checks
        from forge_checks.oracle import oracle
        from forge_checks.place import place
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (items, _) in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                placed = place(confirmed.spec)
                suite = compile_checks(confirmed.spec, placed, oracle(confirmed.spec, placed))
                found = {c.id.split("/")[1] for c in suite.checks if c.id.startswith("key/")}
                self.assertLessEqual({"width", "length", "depth", "place.angle", "place.z"}, found)
                self.assertEqual([u.field for u in suite.unchecked if u.item == "key" and u.held_by is None], [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a keyseat", "out through the wall"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_turned_or_shallower_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.slot as plan_slot
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.frames import Rigid
        from test_v2_plan_build import judged_plan

        real_frame, real_extrude = plan_slot.keyway_frame, plan_slot.__dict__["_extrude_along"]

        def turned(face: Any, copy_: Any) -> Any:
            out, w, turn = real_frame(face, copy_)
            more = Rigid.turn_about(face.frame.origin, face.frame.n, math.cos(math.radians(5)),
                                    math.sin(math.radians(5)))  # fmt: skip
            rows = tuple(tuple(sum(more.rows[i][k] * turn.rows[k][j] for k in range(3)) for j in range(3))
                         for i in range(3))  # fmt: skip
            return out, w, Rigid(rows, more.point(turn.shift))  # type: ignore[arg-type]

        def shallower(chain: Any, item: Any, k: int, normal: str, axes: Any, w: Any, depth: float, *rest: Any) -> Any:
            return real_extrude(chain, item, k, normal, axes, w, depth - 0.5, *rest)

        for what, patch in (("turned 5 degrees", mock.patch.object(plan_slot, "keyway_frame", turned)),
                            ("0.5 mm shallower", mock.patch.object(plan_slot, "_extrude_along", shallower))):  # fmt: skip
            for name in ("a keyseat", "a pocket"):
                with self.subTest(what, case=name), patch:
                    confirmed = _confirmed(CASES[name][0])
                    built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                    self.assertIsNone(built.gap)
                    self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        tube = Feature("body", "tube", {"outer_diameter": 40.0, "inner_diameter": 20.0, "length": 50.0})

        def key(depth: float | None, angle: float = 90.0, ends: str = "square", pattern: Any = None) -> Any:
            return Feature("i0", "slot", {"length": 14.0, "width": 4.0}, ("body", "bore"), depth,
                           {"along": "z", "ends": ends}, None, {"z": Position("offset", 5.0)}, angle, pattern)  # fmt: skip

        def pocket(depth: float | None, angle: float) -> Any:
            return Feature("i0", "pocket", {"length": 4.0, "width": 10.0, "corner_radius": 1.0}, ("body", "bore"),
                           depth, {"shape": "rectangle"}, None, {"z": Position("offset", -5.0)}, angle)  # fmt: skip

        return [(tube, key(2.5)), (tube, key(None, 30.0, "round")),
                (tube, key(2.0, 0.0, pattern=Pattern("circle", {}, {"count": 3}))), (tube, pocket(1.5, 200.0)),
                (tube, pocket(None, 45.0))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(kind=plan[1].kind, angle=plan[1].angle):
                solved_like_drawn(self, render(plan), plan[1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(kind=plan[1].kind, angle=plan[1].angle):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

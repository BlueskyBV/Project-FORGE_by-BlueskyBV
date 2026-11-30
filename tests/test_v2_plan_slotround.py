"""V2: a slot running round a side (V2-stage4b-0c.md 3.5, revision 28, step 4; slot.md, "Round a side").

A shaft 20 across, or a tube 30 across with a 20 mm bore, 60 long: a slot along an axis square to the side's, its
length round the side and its width along its axis, 10 mm up from the middle: 6 wide and 14 long, round ended, 4 deep
at 90 degrees round; square ended, 3.5 deep at 30, along y; 4 wide and 10 long right through the shaft at 0; through
the tube's wall at 45; through the next face at 200; a circle of three, 2 deep. Its outline lies on the plane touching
the side along the line through its point, as a rectangular pocket's there does; from outside, no deeper than the side
falls away under its edges round it (``R - sqrt(R^2 - h^2)``, ``h`` half its length) its walls facing round it would be
in the air, a flat narrower than it says: asked, as of a keyway or a pocket so shallow (whose own checks failed, the
part as made).

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE); too shallow asked about, a keyway and a
  pocket too.
- **Built and judged:** each passes its own spec's judge, every field
  checked, the second kernel agreeing; turned five degrees round the side,
  or half a millimetre shallower, it fails it.
- **The generator draws it:** a slot running round a rod's side, blind or
  right through, a circle of them, as its own shape, where the solver places
  it.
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

BRIEF = number_words("A shaft or a tube with a slot running round its side.")
THROUGH = {"through": True, "from": {"assumed": "out"}}
NEXT = {"through_next": True, "from": {"assumed": "out"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _shaft(kind: str = "cylinder") -> dict[str, Any]:
    found = {"id": "shaft", "kind": kind, "words": [0], "length": _a(60)}
    if kind == "tube":
        found.update(outer_diameter=_a(30), inner_diameter=_a(20))
    else:
        found["diameter"] = _a(20)
    return found


def _slot(depth: dict[str, Any], angle: float = 90.0, ends: str = "round", along: str = "x", width: float = 6.0,
          length: float = 14.0, count: int | None = None, kind: str = "slot") -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "key", "kind": kind, "words": [0], "on": {"item": "shaft", "face": "side"},
                             "width": _a(width), "length": _a(length), "depth": depth,
                             "place": {"angle": _a(angle, "deg"), "z": {"offset": _a(10)}}}  # fmt: skip
    if kind == "slot":
        found["along"] = {"choose": along, "from": {"assumed": "along"}}
        found["ends"] = {"choose": ends, "from": {"assumed": "milled"}}
    else:
        found["shape"] = {"choose": "rectangle", "from": {"assumed": "so"}}
    if count is not None:
        many = {"count": count, "from": {"assumed": "evenly"}}
        found["place"]["pattern"] = {"circle": {"count": many}}
        found["count"] = many
    return found


#: Each part, and how deep its slot goes from its point.
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "round ended, 4 deep at 90": ([_shaft(), _slot(_a(4.0))], 4.0),
    "square ended, 3.5 deep at 30, along y": ([_shaft(), _slot(_a(3.5), 30.0, "square", "y")], 3.5),
    "right through the shaft": ([_shaft(), _slot(THROUGH, 0.0, "square", "y", 4.0, 10.0)], 20.0),
    "through the tube's wall": ([_shaft("tube"), _slot(THROUGH, 45.0, width=4.0, length=12.0)], 15.0 - 8.0),
    "through the next face, the tube": ([_shaft("tube"), _slot(NEXT, 200.0, width=4.0, length=12.0)], 15.0 - 8.0),
    "a circle of three": ([_shaft(), _slot(_a(2.0), 0.0, width=4.0, length=10.0, count=3)], 2.0),
}


def _draft(items: list[dict[str, Any]]) -> dict[str, Any]:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    if not any(item.get("depth") is NEXT for item in items):
        answer: dict[str, Any] = read_answer(found)
        return answer
    from forge_occ.resolve import resolve_draft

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
                judged = place(report.spec)
                for c in judged.copies["key"]:
                    assert c.span is not None
                    self.assertAlmostEqual(c.span[1], deep, places=6)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_too_shallow_is_asked(self) -> None:
        # Its edges round the side 7 (a pocket's 6, a keyway's 3) from its point: the side falls away under them.
        for kind, length, width, depth in (("slot", 14.0, 6.0, 2.5), ("pocket", 12.0, 8.0, 1.5),
                                           ("keyway", 20.0, 6.0, 0.3)):  # fmt: skip
            with self.subTest(kind):
                item = _slot(_a(depth), 30.0, "square", "y", width, length, kind="pocket" if kind == "pocket" else "slot")
                if kind == "keyway":
                    item["along"]["choose"] = "z"
                    half = width / 2
                else:
                    half = length / 2
                said = [p.message for p in _report([_shaft(), item]).problems]
                sag = 10.0 - math.sqrt(100.0 - half * half)
                self.assertTrue(any(f"is no deeper than shaft's side falls away under its edges round it ({sag:.3g} mm)"
                                    in m for m in said), said)  # fmt: skip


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

        for name in ("square ended, 3.5 deep at 30, along y", "through the tube's wall"):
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
            for name in ("round ended, 4 deep at 90", "square ended, 3.5 deep at 30, along y"):
                with self.subTest(what, case=name), patch:
                    confirmed = _confirmed(CASES[name][0])
                    built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                    self.assertIsNone(built.gap)
                    self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        rod = Feature("body", "cylinder", {"diameter": 24.0, "length": 50.0})

        def slot(depth: float | None, angle: float, along: str, ends: str, pattern: Any = None) -> Any:
            return Feature("i0", "slot", {"length": 10.0, "width": 4.0}, ("body", "side"), depth,
                           {"along": along, "ends": ends}, None, {"z": Position("offset", 6.0)}, angle, pattern)  # fmt: skip

        return [(rod, slot(4.0, 90.0, "x", "round")), (rod, slot(None, 30.0, "y", "square")),
                (rod, slot(3.0, 0.0, "x", "round", Pattern("circle", {}, {"count": 3})))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle):
                solved_like_drawn(self, render(plan), plan[1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

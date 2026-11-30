"""V2: a pocket round a side (V2-stage4b-0c.md 3.5, revision 28, step 4; pocket.md, "Round a side").

A shaft 20 across, or a tube 30 across with a 20 mm bore, 60 long: a pocket 8 round its side and 12 along it, 2 mm
deep, 10 mm up from its middle, at 90 degrees round it, or at 30 its corners rounded to 2; one 6 round and 12 along,
or 10 round and 6 along, its corners rounded all across one way (a stadium); a round one 6 across, 1.5 deep at 45
degrees; a window 10 round and 16 along right through the tube's wall, through the next face, through everything; a
round one right through the shaft; one into a boss on a block turned 30 degrees. Its outline lies on the plane
touching the side along the line through its point, its length round the side and its width along its axis, and it
goes in square to that plane, its floor flat, as a keyway does.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (a pocket went into flat faces only); a hexagonal one or
  one of its own outline there is a later step, and the judge refuses it
  too; its floor there takes nothing, for now; deeper than the material
  under it is asked about.
- **Built and judged:** each passes its own spec's judge, its sizes, its
  corners, its depth and where it is each checked, the second kernel
  agreeing; turned five degrees round the side, or half a millimetre
  shallower, it fails it.
- **The generator draws it:** a rectangular or a round pocket into a
  rod's side, blind, right through a tube's wall or through everything,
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

BRIEF = number_words("A shaft or a tube with a pocket in its side.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "out"}}
NEXT = {"through_next": True, "from": {"assumed": "out"}}
EVERYTHING = {"through_all": True, "from": {"assumed": "out"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _shaft(kind: str = "cylinder") -> dict[str, Any]:
    found = {"id": "shaft", "kind": kind, "words": [0], "length": _a(60)}
    if kind == "tube":
        found.update(outer_diameter=_a(30), inner_diameter=_a(20))
    else:
        found["diameter"] = _a(20)
    return found


def _pocket(depth: dict[str, Any], *, on: str = "shaft", angle: float = 90.0, shape: str = "rectangle",
            length: float = 8.0, width: float = 12.0, corner: float | None = None, diameter: float = 6.0,
            at: float | None = 10.0) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "p", "kind": "pocket", "words": [0], "on": {"item": on, "face": "side"},
                             "shape": {"choose": shape, "from": {"assumed": "so"}}, "depth": depth,
                             "place": {"angle": _a(angle, "deg")}}  # fmt: skip
    if shape == "circle":
        found["diameter"] = _a(diameter)
    elif shape == "rectangle":
        found.update(length=_a(length), width=_a(width))
        if corner is not None:
            found["corner_radius"] = _a(corner)
    else:
        found["across_flats"] = _a(6)
    if at is not None:
        found["place"]["z"] = {"offset": _a(at)}
    return found


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(10),
          "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
BOSS = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(16), "height": _a(12), "on": {"item": "k", "face": "+z"},
        "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
#: Through a tube's wall, until it is in the bore all across its 10 round it: 15 - sqrt(100 - 25).
WINDOW = 15.0 - math.sqrt(75.0)

#: Each part, and how deep its pocket goes from the plane touching the side.
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "a pocket": ([_shaft(), _pocket(_a(2.0))], 2.0),
    "at 30 degrees, its corners rounded": ([_shaft(), _pocket(_a(3.0), angle=30.0, corner=2.0)], 3.0),
    "rounded all across round the side": ([_shaft(), _pocket(_a(2.0), angle=0.0, length=6.0, corner=3.0)], 2.0),
    "rounded all across along it": ([_shaft(), _pocket(_a(2.0), angle=0.0, length=10.0, width=6.0, corner=3.0)], 2.0),
    "a round one": ([_shaft(), _pocket(_a(1.5), shape="circle", angle=45.0)], 1.5),
    "a window right through a tube's wall": ([_shaft("tube"), _pocket(THROUGH, length=10.0, width=16.0, corner=1.0)],
                                             WINDOW),
    "through the next face, a tube": ([_shaft("tube"), _pocket(NEXT, length=10.0, width=16.0)], WINDOW),
    "through everything, a shaft": ([_shaft(), _pocket(EVERYTHING)], 21.0),
    "a round one right through a shaft": ([_shaft(), _pocket(THROUGH, shape="circle", diameter=8.0)], 20.0),
    "into a boss on a turned block": ([PLATE, TURNED, BOSS, _pocket(_a(1.5), on="b", angle=45.0, length=4.0, width=5.0,
                                                                    at=None)], 1.5),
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


def _plain(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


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
                (span,) = [c.span for c in judged.copies["p"]]
                assert span is not None
                if "everything" not in name:  # through everything, each as far past all as it takes
                    self.assertAlmostEqual(span[1], deep, places=6)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_where_it_is(self) -> None:
        # At 90 degrees round the shaft along z, its point on the side at +y, 10 mm up from its middle at 30.
        (copy_,) = _plain(CASES["a pocket"][0]).layout.instances["p"]
        self.assertEqual((copy_.origin, copy_.normal), ((0.0, 10.0, 40.0), (0.0, 1.0, 0.0)))

    def test_its_own_outline_waits_and_its_floor_takes_nothing(self) -> None:
        from forge_checks.place import PlaceError, place

        report = _plain([_shaft(), _pocket(_a(2.0), shape="hexagon")])
        self.assertTrue(any(p.kind == "unable" and "rectangular or round pocket" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "rectangular or round"):
            place(report.spec)
        hole = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": _a(1), "on": {"item": "p", "face": "bottom"},
                "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
        report = _plain([_shaft(), _pocket(_a(2.0)), hole])
        self.assertTrue(any(p.kind == "unable" and "takes nothing, for now" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip

    def test_deeper_than_the_material_is_asked(self) -> None:
        # Into the tube's 5 mm wall from the plane touching it, 8 round it: the bore comes first at its middle.
        report = _plain([_shaft("tube"), _pocket(_a(6.0))])
        self.assertTrue(any("6 mm deep in 5 mm of material" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip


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

    def test_its_checks(self) -> None:
        from forge_checks.compiler import compile_checks
        from forge_checks.oracle import oracle
        from forge_checks.place import place

        for name, want in (("at 30 degrees, its corners rounded", {"length", "width", "corner_radius", "depth"}),
                           ("rounded all across along it", {"length", "width", "corner_radius", "depth"}),
                           ("a round one", {"diameter", "depth"})):  # fmt: skip
            with self.subTest(name):
                confirmed = _confirmed(CASES[name][0])
                placed = place(confirmed.spec)
                suite = compile_checks(confirmed.spec, placed, oracle(confirmed.spec, placed))
                found = {c.id.split("/")[1] for c in suite.checks if c.id.startswith("p/")}
                self.assertLessEqual({*want, "place.angle", "place.z"}, found)
                self.assertEqual([u.field for u in suite.unchecked if u.item == "p" and u.held_by is None], [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("at 30 degrees, its corners rounded", "a window right through a tube's wall"):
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

        def turned(face: Any, copy: Any) -> Any:
            out, w, turn = real_frame(face, copy)
            more = Rigid.turn_about(face.frame.origin, face.frame.n, math.cos(math.radians(5)),
                                    math.sin(math.radians(5)))  # fmt: skip
            rows = tuple(tuple(sum(more.rows[i][k] * turn.rows[k][j] for k in range(3)) for j in range(3))
                         for i in range(3))  # fmt: skip
            return out, w, Rigid(rows, more.point(turn.shift))  # type: ignore[arg-type]

        def shallower(chain: Any, item: Any, k: int, normal: str, axes: Any, w: Any, depth: float, *rest: Any) -> Any:
            return real_extrude(chain, item, k, normal, axes, w, depth - 0.5, *rest)

        for what, patch in (("turned 5 degrees", mock.patch.object(plan_slot, "keyway_frame", turned)),
                            ("0.5 mm shallower", mock.patch.object(plan_slot, "_extrude_along", shallower))):  # fmt: skip
            for name in ("a pocket", "a round one"):
                with self.subTest(what, case=name), patch:
                    confirmed = _confirmed(CASES[name][0])
                    built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                    self.assertIsNone(built.gap)
                    self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import End, Feature, Pattern, Position

        rod = Feature("body", "cylinder", {"diameter": 20.0, "length": 50.0})
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 20.0, "length": 50.0})

        def pocket(sizes: dict[str, float], shape: str, depth: float | None, angle: float = 90.0, end: Any = None,
                   pattern: Any = None) -> Any:  # fmt: skip
            return Feature("i0", "pocket", sizes, ("body", "side"), depth, {"shape": shape}, None,
                           {"z": Position("offset", 6.0)}, angle, pattern, end=end)  # fmt: skip

        return [(rod, pocket({"length": 6.0, "width": 10.0, "corner_radius": 1.5}, "rectangle", 2.0, 30.0)),
                (rod, pocket({"diameter": 5.0}, "circle", 1.0, 0.0, pattern=Pattern("circle", {}, {"count": 3}))),
                (tube, pocket({"length": 8.0, "width": 12.0, "corner_radius": 1.0}, "rectangle", None)),
                (rod, pocket({"length": 6.0, "width": 10.0}, "rectangle", None, 45.0, End()))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle, depth=plan[1].depth):
                solved_like_drawn(self, render(plan), plan[1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle, depth=plan[1].depth):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

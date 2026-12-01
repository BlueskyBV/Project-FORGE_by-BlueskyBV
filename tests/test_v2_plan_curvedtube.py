"""V2: a tube standing round a side, on a ball's or a dome's surface and on a cone's side, and a cone on a ball's
(V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-second part; tube.md, cone.md; place.md, "Round a side", "On a
ball's surface", "On a cone's side").

A dome 50 across, a cone 50 across its base, 20 at its top and 40 long, or a rod 30 across and 60 long: a tube 8
across with a 4 mm bore and 7 long, or a cone 8 across its base, 4 at its top (or come to a point, or 10: wider at its
top) and 7 long; on the dome at latitude 50, 30 degrees round, on the cone and round the rod halfway along. Each stands
as a cylinder there does, its axis out along the radius, its foot carried into what it stands on and following its
curve: a tube's bore open down to it (what it stands on shows there), a cone's foot as wide as its base.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE); a hole into a tube's ring and into a cone's top,
  three tubes round a cone, a tube on a hollowed dome, a tube round a tube,
  a cone on a dome its joint rounded.
- **It stands where it says:** built, the part is material in a tube's
  wall 2 out of the dome and air in its bore; a cone's within its taper
  there and air past it, the ways worked out by hand.
- **Said:** a cone wider at its top than its base stands there, its far end
  taking nothing (its rim over its flare, not over what it stands on);
  hollowed, its foot left open (it has none there); round a side and on a cone, its rim touching them,
  it waits; its joint rounded past its foot's side, over the crease onto
  its own, waits (the thirty-third part), up it it is made.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a tube on a dome, on a cone and round a rod,
  a cone on a dome, one come to a point, as its own shape, where the
  solver places it.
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

BRIEF = number_words("A dome, a cone or a rod with a tube or a cone on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
WIDE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(20), "length": _a(40)}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3),
         "open": {"faces": [], "from": {"assumed": "so"}}}  # fmt: skip


def _place(on: str, angle: float, count: int | None) -> dict[str, Any]:
    found: dict[str, Any] = ({"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface"
                             else {"angle": _a(angle, "deg"), "z": MIDDLE})  # fmt: skip
    if count is not None:
        found["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return found


def _tube(on: str = "surface", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "tube", "words": [0], "outer_diameter": _a(8), "inner_diameter": _a(4), "length": _a(7),
            "on": {"item": "d", "face": on}, "place": _place(on, angle, None)}  # fmt: skip


def _cone(on: str = "surface", angle: float = 30.0, count: int | None = None, top: float = 4.0) -> dict[str, Any]:
    return {"id": "r", "kind": "cone", "words": [0], "base_diameter": _a(8), "top_diameter": _a(top), "length": _a(7),
            "on": {"item": "d", "face": on}, "place": _place(on, angle, count)}  # fmt: skip


def _joint(radius: float) -> dict[str, Any]:
    return {"id": "f", "kind": "fillet", "words": [0], "radius": _a(radius),
            "edges": {"of": "r", "which": "joint", "where_meets": "d"}}  # fmt: skip


def _hole(place: dict[str, Any]) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(2), "on": {"item": "r", "face": "+end"},
            "place": place}  # fmt: skip


CASES: dict[str, list[dict[str, Any]]] = {
    "a tube on a dome": [DOME, _tube()],
    "a cone on a dome": [DOME, _cone()],
    "a cone come to a point on a dome": [DOME, _cone(top=0.0)],
    "a cone wider at its top on a dome": [DOME, _cone(top=10.0)],
    "a tube on a cone": [CONE, _tube("side", 200.0)],
    "three tubes round a cone": [CONE, {**_tube("side", 10.0), "place": _place("side", 10.0, 3)}],
    "a tube round a rod": [ROD, _tube("side")],
    "a hole into a tube's ring on a dome": [DOME, _tube(), _hole({"u": {"offset": _a(3)}, "v": MIDDLE})],
    "a hole into a cone's top on a dome": [DOME, _cone(), _hole({"u": MIDDLE, "v": MIDDLE})],
    "a tube on a hollowed dome": [DOME, _tube(), SHELL],
    "a tube round a tube": [WIDE, _tube("side", 45.0)],
    "a cone on a dome, its joint rounded up its foot's side": [DOME, _cone(), _joint(0.2)],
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

    def test_what_is_said(self) -> None:
        for items, kind, words in (
            ([DOME, _cone(top=10.0), _hole({"u": MIDDLE, "v": MIDDLE})], "unable", "its faces take nothing, for now"),
            ([DOME, _cone(), {**SHELL, "of": "r", "open": {"faces": ["-end"], "from": {"assumed": "so"}}}], "fault",
             "its foot carried into it: it has no -end to leave open"),
            # Round a side and on a cone's side, straight along their axis, its foot's rim would touch them there.
            ([ROD, _cone("side", 0.0)], "unable", "r would stand round a side, along its axis, its foot's rim touching"),
            ([CONE, _cone("side", 10.0)], "unable", "r would stand on a cone's side, up its slope, its foot's rim"),
            # Its joint rounded past its foot's side, 0.322 mm high (25 - sqrt(25^2 - 4^2)), over the crease onto its
            # own (the thirty-third part).
            ([DOME, _cone(), _joint(1.0)], "unable", "carried down to the ball and 0.322 mm high at the least, over "
             "the crease onto its own side, which Forge doesn't make yet (less than 0.272 mm keeps to it)"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k == kind and words in m for k, m in said), said)


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


def _on_the_dome() -> tuple[list[float], list[float], list[float]]:
    """Its point on the dome at latitude 50, 30 degrees round, its way out and its way round, by hand."""
    c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
    out = [c50 * c30, c50 * s30, s50]
    return [25.0 * x for x in out], out, [-s30, c30, 0.0]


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

    def test_it_stands_where_it_says(self) -> None:
        # 2 out of the dome: a tube 8 across with a 4 mm bore, its wall from 2 to 4 off its axis; a cone 8 across its
        # base and 4 at its top, 7 long, 3.43 across there.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        point, out, round_ = _on_the_dome()
        for name, inside, outside in (("a tube on a dome", (3.0,), (0.0, 1.5, 4.5)),
                                      ("a cone on a dome", (0.0, 3.2), (3.7,))):  # fmt: skip
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name])))
                assert made.result is not None
                view = ViewProxy(BrepView(made.result.shape))
                probes = [[point[i] + reach * round_[i] + 2.0 * out[i] for i in range(3)] for reach in (*inside, *outside)]
                found = list(view.classify(np.array(probes)))
                self.assertEqual(found, [Side.IN] * len(inside) + [Side.OUT] * len(outside))

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a tube on a dome", "three tubes round a cone", "a tube round a rod"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})
        tube = {"outer_diameter": 6.0, "inner_diameter": 3.0, "length": 5.0}
        tapered = {"base_diameter": 6.0, "top_diameter": 3.0, "length": 5.0}
        pointed = {"base_diameter": 6.0, "top_diameter": 0.0, "length": 5.0}

        def on(kind: str, sizes: dict[str, float], face: str, angle: float, pattern: Any = None) -> Any:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", kind, sizes, ("body", face), None, {}, None, place, angle, pattern, latitude=latitude)

        return [(dome, on("tube", tube, "surface", 30.0)), (dome, on("cone", tapered, "surface", 200.0)),
                (dome, on("cone", pointed, "surface", 100.0)), (cone, on("tube", tube, "side", 30.0)),
                (cone, on("tube", tube, "side", 10.0, Pattern("circle", {}, {"count": 3}))),
                (rod, on("tube", tube, "side", 30.0)), (rod, on("tube", tube, "side", 90.0))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                solved_like_drawn(self, render(plan), plan[-1])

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

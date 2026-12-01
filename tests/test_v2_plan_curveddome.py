"""V2: a dome standing round a side and on a cone's side, its foot following its curve (V2-stage4b-0c.md 3.5, revision
28, step 4's thirty-eighth part; sphere.md; place.md, "Round a side", "On a cone's side").

A rod 30 across and 60 long, a tube 30 across with a 16 mm bore, a rod 16 across, or a cone 50 across its base, 20 at
its top and 40 long: a dome 8 across (6 round the tube, 4 in its bore, 12 or 14 on the rods), round the rod halfway
along, 30 degrees round, and on the cone. It stands as a ball there does, centred on its point, the ball it is half
of: its flat face's disc on the plane touching the side there, carried down as a boss's foot is, would have its rim
touch the side along its axis, where it has no height (it was UNABLE); below that plane its foot follows its own
curve, what of the ball is outside the side joined to it. On a ball its foot is its flat face's disc carried down still
(test_v2_plan_curvedball.py).

- **Placed:** the solver and the judge each put each copy where the other
  does; at 90 degrees, round a tube and in its bore, on a cone, three round
  a cone, a big one round the rod and round a thin rod, on a hollowed rod,
  its joint rounded.
- **Its foot where it says:** built, the big one round the rod is material
  just below the plane, out of the rod and within the ball, and air past
  the ball there, where a foot as wide as its flat face would be material;
  its top 6 out.
- **Said:** its bottom edges are none there (a fault: its joint is meant);
  hollowed, and anything into its surface in a tube's bore, wait (from
  outside a side, its surface takes things: test_v2_plan_curvedsurface.py); its foot's rim touching
  the side is not said of a dome any more.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** round a rod at 30 and 90 degrees, round a
  tube, on a cone and three round one, as its own shape, where the solver
  places it.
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

BRIEF = number_words("A rod, a tube or a cone with a dome on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
THIN = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(16), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(16), "length": _a(40)}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
THREE = {"circle": {"count": {"count": 3, "from": {"assumed": "evenly"}}}}


def _dome(on: str = "side", angle: float = 30.0, across: float = 8.0, pattern: dict[str, Any] | None = None
          ) -> dict[str, Any]:  # fmt: skip
    place: dict[str, Any] = {"angle": _a(angle, "deg"), "z": MIDDLE}
    if pattern is not None:
        place["pattern"] = pattern
    return {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(across),
            "portion": {"choose": "upper_half", "from": {"assumed": "so"}}, "on": {"item": "d", "face": on},
            "place": place}  # fmt: skip


def _shell(of: str, thickness: float) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": of, "thickness": _a(thickness),
            "open": {"faces": [], "from": {"assumed": "so"}}}  # fmt: skip


def _rounded(radius: float, which: str) -> dict[str, Any]:
    edges: dict[str, Any] = {"of": "r", "which": which, **({"where_meets": "d"} if which == "joint" else {})}
    return {"id": "f", "kind": "fillet", "words": [0], "radius": _a(radius), "edges": edges}


CASES: dict[str, list[dict[str, Any]]] = {
    "a dome round a rod": [ROD, _dome()],
    "a dome round a rod at 90 degrees": [ROD, _dome(angle=90.0)],
    "a big dome round a rod": [ROD, _dome(across=12.0)],
    "a dome round a thin rod": [THIN, _dome(across=14.0)],
    "a dome round a tube": [TUBE, _dome(angle=45.0, across=6.0)],
    "a dome in a tube's bore": [TUBE, _dome("bore", 180.0, 4.0)],
    "a dome on a cone": [CONE, _dome(angle=200.0)],
    "three domes round a cone": [CONE, _dome(angle=10.0, pattern=THREE)],
    "a dome round a hollowed rod": [ROD, _dome(), _shell("d", 3.0)],
    "a dome round a rod, its joint rounded": [ROD, _dome(), _rounded(0.5, "joint")],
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
        hole = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(1),
                "on": {"item": "r", "face": "surface"}, "place": {"latitude": _a(60, "deg"), "angle": _a(0, "deg")}}  # fmt: skip
        for items, kinds, words in (
            ([ROD, _dome(), _rounded(0.5, "bottom")], ("question", "fault"),
             "r stands on d's side, its foot carried into it, so its base has no edges"),
            ([ROD, _dome(), _shell("r", 1.0)], ("unable",),
             "its hollow would reach below the plane touching what it stands on"),
            # From outside a round side, its surface takes things (test_v2_plan_curvedsurface.py); in a bore, not yet.
            ([TUBE, _dome("bore", 180.0, 4.0), hole], ("unable",),
             "r stands round a side: only its far face and its flat sides"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)
        for name in ("a dome round a rod", "a dome on a cone"):
            with self.subTest(name):
                said = [p.message for p in _report(CASES[name]).problems]
                self.assertFalse(any("its foot's rim touching" in m for m in said), said)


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

    def test_its_foot_where_it_says(self) -> None:
        # The big one, 12 across, round the rod at 30 degrees, halfway along (z 30): up its axis out along the radius
        # there, h from the plane touching the rod at its point and t round the rod. 1.1 below that plane the ball is
        # sqrt(6^2 - 1.1^2) = 5.898 off its axis: 5.8 round it is material, out of the rod ((15 - 1.1)^2 + 5.8^2 is
        # past 15^2); 5.95 round, air, where a foot as wide as its flat face (6) would be material. 5.9 up its axis,
        # material; 6.1 up, air.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        out, round_ = (c30, s30, 0.0), (-s30, c30, 0.0)
        point = (15.0 * c30, 15.0 * s30, 30.0)
        made = build_plan(plan(_confirmed(CASES["a big dome round a rod"])))
        assert made.result is not None
        view = ViewProxy(BrepView(made.result.shape))
        asked = (((-1.1, 5.8), Side.IN), ((-1.1, -5.8), Side.IN), ((-1.1, 5.95), Side.OUT),
                 ((-1.1, -5.95), Side.OUT), ((5.9, 0.0), Side.IN), ((6.1, 0.0), Side.OUT))  # fmt: skip
        probes = [[point[i] + h * out[i] + t * round_[i] for i in range(3)] for (h, t), _ in asked]
        self.assertEqual(list(view.classify(np.array(probes))), [side for _, side in asked])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a dome round a rod", "a big dome round a rod", "a dome on a cone"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 14.0, "length": 40.0})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})

        def on(angle: float, across: float = 6.0, pattern: Any = None) -> Any:
            return Feature("i0", "sphere", {"diameter": across}, ("body", "side"), None, {"portion": "upper_half"},
                           None, {"z": Position("centred")}, angle, pattern)  # fmt: skip

        return [(rod, on(30.0)), (rod, on(90.0)), (rod, on(30.0, 10.0)), (tube, on(45.0, 5.0)), (cone, on(30.0)),
                (cone, on(10.0, pattern=Pattern("circle", {}, {"count": 3})))]  # fmt: skip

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

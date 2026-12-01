"""V2: a cone standing round a side and on a cone's side, its foot following its taper (V2-stage4b-0c.md 3.5, revision
28, step 4's thirty-seventh part; cone.md; place.md, "Round a side", "On a cone's side").

A rod 30 across and 60 long, a tube 30 across with a 16 mm bore, or a cone 50 across its base, 20 at its top and 40
long: a cone 8 across its base, 4 at its top (or come to a point, or 4 at its base and 8 at its top: flared) and 7
long, round the rod halfway along, 30 degrees round, and on the cone. It stands as a cylinder there does, its axis out
along the radius, heights from the plane touching what it stands on at its point; its foot, a foot as wide as its base
would have its rim touch the side along its axis there, where it has no height (it was UNABLE), follows its taper:
one cone with it, carried down until it meets the side all round. On a ball its foot is as wide as its base still
(test_v2_plan_curvedtube.py).

- **Placed:** the solver and the judge each put each copy where the other
  does; at 90 degrees, come to a point, flared, steep, round a tube (steep
  too) and in its
  bore, on a cone, three round a cone, a row along a rod, on a hollowed
  rod, hollowed (open or not), its joint and its top rounded, a hole into
  its top and one through everything from it.
- **Its foot where it says:** each program's meeting depth the side's
  where its taper reaches it, the first, the way worked out by hand, none
  where it outgrows it or all but runs along it; the planner's and the
  judge's carried 0.05 mm past it, short of where a steep one's would come
  out again;
  built, a cone come to a point round the rod is material past its base's
  rim where its taper runs on down, short of the rod, and air past that, a
  steep one's foot not hanging out past the rod's sides.
- **Said:** a steep one on a thin rod, or on a cone's side where it is
  narrowest, its foot outgrowing the side before meeting it all round,
  waits; its foot's rim touching it is not said of a cone any more.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** round a rod at 30 and 90 degrees, come to a
  point, flared, steep, round a tube (steep too), on a cone and three round
  one, four round another (a fuzz's, the exact model's union leaving one
  out till it turned its seam), as its own shape, where the solver places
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

BRIEF = number_words("A rod, a tube or a cone with a cone on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
THIN = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(16), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(16), "length": _a(40)}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
EVENLY = {"from": {"assumed": "evenly"}}


def _cone(on: str = "side", angle: float = 30.0, base: float = 8.0, top: float = 4.0, long: float = 7.0,
          pattern: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip
    place: dict[str, Any] = {"angle": _a(angle, "deg"), "z": MIDDLE}
    if pattern is not None:
        place["pattern"] = pattern
    return {"id": "r", "kind": "cone", "words": [0], "base_diameter": _a(base), "top_diameter": _a(top),
            "length": _a(long), "on": {"item": "d", "face": on}, "place": place}  # fmt: skip


def _shell(of: str, thickness: float, *opened: str) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": of, "thickness": _a(thickness),
            "open": {"faces": list(opened), "from": {"assumed": "so"}}}  # fmt: skip


def _rounded(radius: float, which: str) -> dict[str, Any]:
    edges: dict[str, Any] = {"of": "r", "which": which, **({"where_meets": "d"} if which == "joint" else {})}
    return {"id": "f", "kind": "fillet", "words": [0], "radius": _a(radius), "edges": edges}


def _into(depth: dict[str, Any]) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": depth, "on": {"item": "r", "face": "+end"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


THREE = {"circle": {"count": {"count": 3, **EVENLY}}}
ROW = {"row": {"axis": {"choose": "z", "from": {"assumed": "so"}}, "count": {"count": 3, **EVENLY}, "pitch": _a(12)}}

CASES: dict[str, list[dict[str, Any]]] = {
    "a cone round a rod": [ROD, _cone()],
    "a cone round a rod at 90 degrees": [ROD, _cone(angle=90.0)],
    "a cone come to a point round a rod": [ROD, _cone(top=0.0)],
    "a flared cone round a rod": [ROD, _cone(base=4.0, top=8.0)],
    "a steep cone round a rod": [ROD, _cone(base=7.3, top=1.7, long=2.2)],
    "a steep cone round a tube": [TUBE, _cone(angle=10.0, base=7.3, top=1.7, long=2.2)],
    "a cone round a tube": [TUBE, _cone(angle=45.0)],
    "a cone in a tube's bore": [TUBE, _cone("bore", 180.0, 4.0, 2.0, 4.0)],
    "a flared cone in a tube's bore": [TUBE, _cone("bore", 180.0, 2.0, 4.0, 4.0)],
    "a cone on a cone": [CONE, _cone(angle=200.0)],
    "three cones round a cone": [CONE, _cone(angle=10.0, pattern=THREE)],
    "a row of cones along a rod": [ROD, _cone(pattern=ROW)],
    "a cone round a hollowed rod": [ROD, _cone(), _shell("d", 3.0)],
    "a hollowed cone round a rod": [ROD, _cone(base=10.0, top=6.0), _shell("r", 1.0)],
    "a hollowed cone round a rod, open": [ROD, _cone(base=10.0, top=6.0), _shell("r", 1.0, "+end")],
    "a hollowed cone on a cone": [CONE, _cone(angle=200.0, base=10.0, top=6.0), _shell("r", 1.0)],
    "a cone come to a point round a rod, its joint rounded": [ROD, _cone(top=0.0), _rounded(1.5, "joint")],
    "a cone round a rod, its top rounded": [ROD, _cone(), _rounded(0.5, "top")],
    "a hole into a cone's top round a rod": [ROD, _cone(), _into(_a(3))],
    "a hole through everything from a cone's top round a rod": [ROD, _cone(),
                                                                 _into({"through_all": True, "from": {"assumed": "so"}})],
}  # fmt: skip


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

    def test_where_its_foot_meets_the_side(self) -> None:
        # A cone 8 across its base, come to a point 7 along (its taper 4/7) round a rod 15 in radius: d below its
        # point its foot is 4 + 4d/7 off its axis and the rod 15 - d off its own there, round it; they meet where
        # (15 - d)^2 + (4 + 4d/7)^2 = 15^2, the first (0.65 mm down; the second, 18.5, past the rod's middle). Flared,
        # 4 across its base and 8 at its top, its foot narrows: (15 - d)^2 + (2 - 2d/7)^2 = 15^2 (0.13 mm down).
        from forge_checks.place import taper_meets as judged
        from forge_eval.generator import _taper_meets as drawn
        from forge_spec.items.solve._common import taper_meets as solved

        for (base, top, long), spread in (((4.0, 0.0, 7.0), 4.0 / 7.0), ((2.0, 4.0, 7.0), -2.0 / 7.0)):
            with self.subTest(base=base, top=top):
                found = [f(base, top, long, 15.0) for f in (solved, judged, drawn)]
                assert found[0] is not None
                self.assertEqual(found, [found[0]] * 3)
                d = found[0]
                self.assertAlmostEqual((15.0 - d) ** 2 + (base + spread * d) ** 2, 225.0, places=9)
                self.assertLess(d, 1.0)
        # Steep on a thin rod, 5 in radius at its base and 2.5 at its top 2 along, on one 8 in radius: its foot
        # outgrows the rod (it runs 5 + 1.25d off its axis, past 8 by 2.4 down) before meeting it. On one 14.2545 in
        # radius it all but runs along it, coming out again 0.076 mm after it meets it (the roots of 2.5625 d^2 -
        # 2 (14.2545 - 6.25) d + 25); 14.3, 0.671 mm after.
        for radius, meets in ((8.0, False), (14.2545, False), (14.3, True)):
            with self.subTest(radius=radius):
                self.assertEqual([f(5.0, 2.5, 2.0, radius) is not None for f in (solved, judged, drawn)], [meets] * 3)

    def test_how_deep_its_foot_is_carried(self) -> None:
        # 0.05 mm past where it meets the rod all round (0.651 mm down, as above; it would come out again 18.5 down),
        # the planner's and the judge's; a steep one, 3.65 in radius at its base and 0.85 at its top 2.2 along, its
        # taper k = 2.8/2.2, 0.05 past the smaller root of (1 + k^2) d^2 - 2 (15 - 3.65 k) d + 3.65^2, 0.706 mm down
        # (the larger 7.20: carried to the rod's axis, it hung out past the rod's sides, a fuzz's, round a tube).
        from forge_checks.place import taper_carried
        from forge_plan.items.plan import PLAN

        for name, (base, top, long), deep in (("a cone come to a point round a rod", (4.0, 0.0, 7.0), 0.7013),
                                              ("a steep cone round a rod", (3.65, 0.85, 2.2), 0.7565)):  # fmt: skip
            with self.subTest(name):
                item = _report(CASES[name]).spec.item("r")
                self.assertAlmostEqual(PLAN["cone"].taper_reach(item, 15.0), deep, places=4)
                self.assertAlmostEqual(taper_carried(base, top, long, 15.0), deep, places=4)

    def test_what_is_said(self) -> None:
        for items, words in (
            ([THIN, _cone(base=10.0, top=5.0, long=2.0)], "r's foot, following its taper, would run out past the round "
             "side before meeting it all round, or all but along it (a steep one on a thin one)"),
            ([CONE, _cone(angle=10.0, base=10.0, top=2.0, long=3.0)], "r's foot, following its taper, would run out "
             "past the cone's side, where it is narrowest, before meeting it all round, or all but along it"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k == "unable" and words in m for k, m in said), said)
        for name in ("a cone round a rod", "a cone on a cone"):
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
        # Come to a point round the rod at 30 degrees, halfway along (z 30): up its axis out along the radius there,
        # h from the plane touching the rod at its point and t round the rod. 0.55 below that plane, its foot is
        # 4 + 0.55 * 4/7 = 4.31 off its axis: 4.25 round it is material, short of the rod ((15 - 0.55)^2 + 4.25^2 is
        # past 15^2), where a foot as wide as its base (4) would leave air; 0.2 below, 4.11 off its axis, air. 3.5 up
        # it is 2 across: 2.2 off its axis, air.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        out, round_ = (c30, s30, 0.0), (-s30, c30, 0.0)
        point = (15.0 * c30, 15.0 * s30, 30.0)
        made = build_plan(plan(_confirmed(CASES["a cone come to a point round a rod"])))
        assert made.result is not None
        view = ViewProxy(BrepView(made.result.shape))
        asked = (((-0.55, 4.25), Side.IN), ((-0.55, -4.25), Side.IN), ((-0.2, 4.25), Side.OUT),
                 ((-0.2, -4.25), Side.OUT), ((3.5, 0.0), Side.IN), ((3.5, 2.2), Side.OUT))  # fmt: skip
        probes = [[point[i] + h * out[i] + t * round_[i] for i in range(3)] for (h, t), _ in asked]
        self.assertEqual(list(view.classify(np.array(probes))), [side for _, side in asked])
        # A steep one: 12 below the plane, 14.9 round, out of the rod ((15 - 12)^2 + 14.9^2 is past 15^2), its taper
        # carried so far 3.65 + 12 * 2.8/2.2 = 18.9 off its axis: air (it had hung out past the rod's sides there).
        made = build_plan(plan(_confirmed(CASES["a steep cone round a rod"])))
        assert made.result is not None
        steep = ViewProxy(BrepView(made.result.shape))
        hung = [[point[i] - 12.0 * out[i] + t * round_[i] for i in range(3)] for t in (14.9, -14.9)]
        self.assertEqual(list(steep.classify(np.array(hung))), [Side.OUT, Side.OUT])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a cone round a rod", "a cone come to a point round a rod", "a cone on a cone"):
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
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 16.0, "length": 40.0})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        tapered = {"base_diameter": 6.0, "top_diameter": 3.0, "length": 5.0}
        pointed = {"base_diameter": 6.0, "top_diameter": 0.0, "length": 5.0}
        flared = {"base_diameter": 3.0, "top_diameter": 6.0, "length": 5.0}
        steep = {"base_diameter": 7.0, "top_diameter": 1.6, "length": 2.2}

        def on(sizes: dict[str, float], angle: float, pattern: Any = None) -> Any:
            return Feature("i0", "cone", sizes, ("body", "side"), None, {}, None, {"z": Position("centred")}, angle,
                           pattern)  # fmt: skip

        # A fuzz's: four round a cone, the exact model's union leaving one out (14 mm3 short) till it turned its seam
        # (tests/v2_truth_occ.py).
        wide = Feature("body", "cone", {"base_diameter": 36.0, "top_diameter": 29.0, "length": 44.0})
        four = Feature("i0", "cone", {"base_diameter": 5.0, "top_diameter": 1.0, "length": 6.8}, ("body", "side"), None,
                       {}, None, {"z": Position("offset", 6.5)}, 129.0, Pattern("circle", {}, {"count": 4}))  # fmt: skip
        return [(wide, four), (rod, on(tapered, 30.0)), (rod, on(tapered, 90.0)), (rod, on(pointed, 30.0)), (rod, on(flared, 30.0)),
                (rod, on(steep, 30.0)), (tube, on(tapered, 45.0)), (tube, on(steep, 10.0)), (cone, on(tapered, 30.0)),
                (cone, on(tapered, 10.0, Pattern("circle", {}, {"count": 3})))]  # fmt: skip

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

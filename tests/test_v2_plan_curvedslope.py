"""V2: a revolution whose side leaves its -end's rim sloping, standing round a side and on a cone's side, its foot
following its side (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-ninth part; revolution.md; place.md, "Round a
side", "On a cone's side").

A rod 30 across and 60 long, a rod 16 across, a tube 30 across with a 16 mm bore, or a cone 50 across its base, 20 at
its top and 40 long: a revolution 8 across its -end whose side leaves its rim sloping: a cone's outline (narrowing to
2 off its axis 5 up), a spire (narrowing to 2 off its axis 3 up, on up as a stem to 6), a cap (an arc about a point 1
below its -end's centre, up to its axis), one flaring (2 off its axis at its -end, 4 at 3 up), a ring (a 2 mm bore);
round the rod halfway along, 30 degrees round, and on the cone. It stands as a cylinder there does, but for its foot:
a rod as wide as its -end would have its rim touch the side along its axis, where it has no height (it was UNABLE);
its foot follows its side from its outer rim instead, the cone along its tangent there, as a cone's follows its taper
(the thirty-seventh part). On a ball its foot is a rod as wide as its -end still (test_v2_plan_curvedrevolution.py).

- **Placed:** the solver and the judge each put each copy where the other
  does; at 90 degrees, round a tube and in its bore, on a cone, three round
  a cone, a hole into a spire's top.
- **How its side leaves its rim:** each program's slope, a line's and an
  arc's along its tangent, the ways worked out by hand, none where it
  leaves it square.
- **Its foot where it says:** built, the spire round the rod is material
  past its -end's rim down its slope, short of the rod, and air past that;
  its slope and its stem up its axis.
- **Said:** a ring whose bore leaves its inner rim sloping, and a steep one
  on a thin rod, wait.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a spire round a rod at 30 and 90 degrees,
  round a tube, on a cone and three round one, and on a dome, as its own
  shape, where the solver places it.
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

BRIEF = number_words("A rod, a tube or a cone with a revolution on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _lines(*points: tuple[float, float], arcs: dict[int, tuple[tuple[float, float], bool]] | None = None
           ) -> dict[str, Any]:  # fmt: skip
    segments = [{"arc_to": list(p), "centre": list(arcs[k][0]), "clockwise": arcs[k][1]} if arcs and k in arcs
                else {"line_to": list(p)} for k, p in enumerate(points[1:], 1)]  # fmt: skip
    return {"start": list(points[0]), "segments": segments, "from": {"assumed": "so"}}


SLOPED = _lines((0, 0), (4, 0), (2, 5), (0, 5), (0, 0))
SPIRE = _lines((0, 0), (4, 0), (2, 3), (2, 6), (0, 6), (0, 0))
CAP = _lines((0, 0), (4, 0), (0, math.sqrt(17.0) - 1.0), (0, 0), arcs={2: ((0.0, -1.0), False)})
FLARE = _lines((0, 0), (2, 0), (4, 3), (0, 3), (0, 0))
RING = _lines((1, 0), (4, 0), (2, 5), (1, 5), (1, 0))
#: A ring whose bore leaves its -end's inner rim sloping (from 1 off its axis to 2, 5 up).
INNER = _lines((1, 0), (4, 0), (3, 5), (2, 5), (1, 0))
#: 10 across its -end, narrowing to 2 off its axis 1 up.
STEEP = _lines((0, 0), (5, 0), (1, 1), (0, 1), (0, 0))
SQUARE = _lines((0, 0), (4, 0), (4, 2), (2, 2), (2, 6), (0, 6), (0, 0))

ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
THIN = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(16), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(16), "length": _a(40)}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
THREE = {"circle": {"count": {"count": 3, "from": {"assumed": "evenly"}}}}


def _turned(profile: dict[str, Any], on: str = "side", angle: float = 30.0, pattern: dict[str, Any] | None = None
            ) -> dict[str, Any]:  # fmt: skip
    place: dict[str, Any] = {"angle": _a(angle, "deg"), "z": MIDDLE}
    if pattern is not None:
        place["pattern"] = pattern
    return {"id": "r", "kind": "revolution", "words": [0], "profile": profile, "on": {"item": "d", "face": on},
            "place": place}  # fmt: skip


INTO_TOP = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(2), "on": {"item": "r", "face": "+end"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip

CASES: dict[str, list[dict[str, Any]]] = {
    "a cone's outline round a rod": [ROD, _turned(SLOPED)],
    "a cone's outline round a rod at 90 degrees": [ROD, _turned(SLOPED, angle=90.0)],
    "a spire round a rod": [ROD, _turned(SPIRE)],
    "a cap round a rod": [ROD, _turned(CAP)],
    "a flaring one round a rod": [ROD, _turned(FLARE)],
    "a ring round a rod": [ROD, _turned(RING)],
    "a cone's outline round a tube": [TUBE, _turned(SLOPED, angle=45.0)],
    "a cone's outline in a tube's bore": [TUBE, _turned(SLOPED, "bore", 180.0)],
    "a cone's outline on a cone": [CONE, _turned(SLOPED, angle=200.0)],
    "a spire on a cone": [CONE, _turned(SPIRE, angle=200.0)],
    "a cap on a cone": [CONE, _turned(CAP, angle=200.0)],
    "three spires round a cone": [CONE, _turned(SPIRE, angle=10.0, pattern=THREE)],
    "a hole into a spire's top round a rod": [ROD, _turned(SPIRE), INTO_TOP],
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

    def test_how_its_side_leaves_its_rim(self) -> None:
        # Leaving its -end's outer rim, 4 off its axis: a cone's outline 2 in over 5 up (0.4 for each mm); a spire's,
        # 2 in over 3 (2/3); a cap's arc about (0, -1), along its tangent square to (4, 1), 1 in over 4 (1/4); a flaring
        # one's 2 out over 3 (-2/3); square, none. The generator's, its spire's (3 off its axis, 1.5 in over 3).
        from forge_checks.place import section_of
        from forge_checks.place import turned_rim_slopes as judged
        from forge_eval.generator import outline_of
        from forge_eval.items.draw.revolution import _rim_slope
        from forge_spec.items.solve._common import _profile_shape
        from forge_spec.outline import turned_rim_slopes as solved

        for profile, slope in ((SLOPED, 0.4), (SPIRE, 2 / 3), (CAP, 0.25), (FLARE, -2 / 3), (SQUARE, 0.0)):
            with self.subTest(slope=slope):
                item = _report([ROD, _turned(profile)]).spec.item("r")
                shape = _profile_shape(item)
                assert shape is not None
                for found in (solved(shape), judged(section_of(item))):
                    assert found is not None
                    self.assertAlmostEqual(found[0][1], slope, places=9)
        drawn = outline_of("spire", {"R": 3.0, "rt": 1.5, "h1": 3.0, "h": 4.5})
        self.assertAlmostEqual(_rim_slope(drawn, 3.0), 0.5, places=9)
        self.assertEqual(_rim_slope(outline_of("flange", {"rb": 0.0, "R": 3.0, "t": 1.0, "rh": 1.5, "h": 4.0}), 3.0),
                         0.0)  # fmt: skip

    def test_what_is_said(self) -> None:
        for items, words in (
            ([ROD, _turned(INNER)], "r would stand round a side, along its axis, its foot's rim touching the side "
             "where its foot has no height"),
            ([THIN, _turned(STEEP)], "r's foot, following its taper, would run out past the round side before meeting "
             "it all round"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k == "unable" and words in m for k, m in said), said)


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
        # The spire round the rod at 30 degrees, halfway along (z 30): up its axis out along the radius there, h from
        # the plane touching the rod at its point and t round the rod. 0.5 below that plane its foot is 4 + 0.5 * 2/3
        # = 4.33 off its axis: 4.2 round it is material, short of the rod ((15 - 0.5)^2 + 4.2^2 is past 15^2), where a
        # foot as wide as its -end (4) would leave air; 0.2 below, 4.13 off its axis, air. 2 up it is 4 - 2 * 2/3 =
        # 2.67 off its axis: 2.5 material, 2.85 air; 4.5 up, its stem, 2: 1.8 material, 2.2 air.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        out, round_ = (c30, s30, 0.0), (-s30, c30, 0.0)
        point = (15.0 * c30, 15.0 * s30, 30.0)
        made = build_plan(plan(_confirmed(CASES["a spire round a rod"])))
        assert made.result is not None
        view = ViewProxy(BrepView(made.result.shape))
        asked = (((-0.5, 4.2), Side.IN), ((-0.5, -4.2), Side.IN), ((-0.2, 4.2), Side.OUT), ((2.0, 2.5), Side.IN),
                 ((2.0, 2.85), Side.OUT), ((4.5, 1.8), Side.IN), ((4.5, 2.2), Side.OUT))  # fmt: skip
        probes = [[point[i] + h * out[i] + t * round_[i] for i in range(3)] for (h, t), _ in asked]
        self.assertEqual(list(view.classify(np.array(probes))), [side for _, side in asked])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a spire round a rod", "a cap round a rod", "a cone's outline on a cone"):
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
        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        spire = ("spire", (("R", 3.0), ("rt", 1.5), ("h1", 3.0), ("h", 4.5)))

        def on(angle: float, face: str = "side", pattern: Any = None) -> Any:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", "revolution", {}, ("body", face), None, {}, None, place, angle, pattern,
                           outline=spire, latitude=latitude)  # fmt: skip

        return [(rod, on(30.0)), (rod, on(90.0)), (tube, on(45.0)), (cone, on(30.0)),
                (cone, on(10.0, pattern=Pattern("circle", {}, {"count": 3}))), (dome, on(30.0, "surface"))]  # fmt: skip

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

    def test_what_it_makes_a_boss(self) -> None:
        from forge_eval.generator import Feature, _as_revolution

        boss = Feature("i0", "boss", {"diameter": 6.0, "height": 4.5}, ("body", "side"))
        made = [_as_revolution(boss, pick) for pick in (0.5, 0.7, 0.95)]
        self.assertIsNone(made[0])
        self.assertEqual([(f.kind, f.outline[0]) for f in made[1:] if f is not None and f.outline is not None],
                         [("revolution", "flange"), ("revolution", "spire")])
        assert made[2] is not None
        self.assertEqual(made[2].outline, ("spire", (("R", 3.0), ("rt", 1.5), ("h1", 3.0), ("h", 4.5))))


if __name__ == "__main__":
    unittest.main()

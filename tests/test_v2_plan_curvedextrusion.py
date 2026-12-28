"""V2: an extrusion standing round a side, on a ball's or a dome's surface and on a cone's side (V2-stage4b-0c.md 3.5,
revision 28, step 4's thirty-fourth part; extrusion.md; place.md, "Round a side", "On a ball's surface", "On a cone's
side").

A dome 50 across, a cone 50 across its base, 20 at its top and 40 long, a rod 30 across and 60 long (along z, or
along x on a block's side), or a tube 30 across with a 16 mm bore: an extrusion 5 long, its outline a D (a rectangle
4 by 5 from 3 behind its point, a half disc 2.5 in radius ahead of it) or an L (6 by 5, its legs 2 thick, from its
point); on the dome at latitude 50, 30 degrees round, on the cone and round the rod halfway along. It stands as a block
there does, its outline on the plane touching what it stands on at its point, along the axes a flat face facing its
way out there has (as it stands on such a face, then moved), carried into what it stands on and following its curve.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE); round a rod along x at 100 degrees too, three round
  a cone, on a hollowed dome, a hole into its far end on the dome and the
  cone, and on through it into the dome and the rod. Under its far end its
  length, and the dome's or the rod's, the ways worked out by hand.
- **It stands where it says:** built, the part is material within the D's
  outline 2 out of the dome and air past it, the ways worked out by hand.
- **Edges:** its edges along it rounded, carried down to what it stands
  on; all of them (but its base's: it has none there), its far end's
  bevelled.
- **Said:** its base has no edges (nor a joint to round instead, for
  now); hollowed, not hollowable yet; one as wide as the rod is a fault; text there
  waits.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; an L round a tube facing -y, off its middle (a fuzz's),
  its place along the tube its point's, as on a flat face.
- **The generator draws it:** a stadium on a dome (three of them), on a
  cone at 30 and 100 degrees, round a rod at 30 and 120, round a tube, as
  its own shape, where the solver places it. A post drawn there is one now
  and then (``_as_extrusion``). Its far end takes things (revision 28, step
  4's forty-third part): its outline there over its own length, and the
  dome's least too, worked out by hand; a hole into it at its middle, off
  it, right through on its axis on the dome and the cone, where the solver
  places it and as its own shape.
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

BRIEF = number_words("A dome, a cone, a rod or a tube with an extrusion on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _outline(start: list[float], *segments: dict[str, Any]) -> dict[str, Any]:
    return {"start": start, "segments": list(segments), "from": {"assumed": "so"}}


D = _outline([-3.0, -2.5], {"line_to": [1.0, -2.5]}, {"arc_to": [1.0, 2.5], "centre": [1.0, 0.0], "clockwise": False},
             {"line_to": [-3.0, 2.5]}, {"line_to": [-3.0, -2.5]})  # fmt: skip
L = _outline([0.0, 0.0], {"line_to": [6.0, 0.0]}, {"line_to": [6.0, 2.0]}, {"line_to": [2.0, 2.0]},
             {"line_to": [2.0, 5.0]}, {"line_to": [0.0, 5.0]}, {"line_to": [0.0, 0.0]})  # fmt: skip
WIDE = _outline([-20.0, -2.5], {"line_to": [20.0, -2.5]}, {"line_to": [20.0, 2.5]}, {"line_to": [-20.0, 2.5]},
                {"line_to": [-20.0, -2.5]})  # fmt: skip
DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50), "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(16), "length": _a(40)}
BLOCK = {"id": "p", "kind": "block", "words": [0], "length": _a(60), "width": _a(60), "height": _a(60)}
LYING = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(40),
         "on": {"item": "p", "face": "+x"}, "place": {"y": MIDDLE, "z": MIDDLE}}  # fmt: skip
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3), "open": {"faces": [], "from": {"assumed": "so"}}}


def _place(on: str, angle: float, count: int | None, along: str = "z") -> dict[str, Any]:
    found: dict[str, Any] = ({"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface"
                             else {"angle": _a(angle, "deg"), along: MIDDLE})  # fmt: skip
    if count is not None:
        found["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return found


def _pushed(on: str = "surface", angle: float = 30.0, count: int | None = None, profile: dict[str, Any] = D,
            along: str = "z") -> dict[str, Any]:  # fmt: skip
    return {"id": "r", "kind": "extrusion", "words": [0], "profile": profile, "length": _a(5),
            "on": {"item": "d", "face": on}, "place": _place(on, angle, count, along)}  # fmt: skip


def _round(kind: str, which: str, size: float) -> dict[str, Any]:
    return {"id": "f", "kind": kind, "words": [0], "radius" if kind == "fillet" else "size": _a(size),
            "edges": {"of": "r", "which": which}}  # fmt: skip


TOP = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(2), "on": {"item": "r", "face": "+end"},
       "place": {"u": {"offset": _a(-1.0)}, "v": MIDDLE}}  # fmt: skip
#: Into its far end 7 deep: 2 past its foot, on into what it stands on.
DEEP = {**TOP, "depth": _a(7)}

#: The fuzz's: an L facing -y, along a frame axis, so its place along the tube is fitted (not where it is turned off
#: one, held by face accounting); its outline's box's middle 2.5 above its point along z.
OFF_MIDDLE = {**_pushed("side", 270.0, profile=L), "place": {"angle": _a(270, "deg"), "z": {"offset": _a(-5.5)}}}

CASES: dict[str, list[dict[str, Any]]] = {
    "a D on a dome": [DOME, _pushed()],
    "an L on a dome": [DOME, _pushed(profile=L)],
    "a D round a rod": [ROD, _pushed("side")],
    "an L round a rod": [ROD, _pushed("side", profile=L)],
    "an L round a rod along x, at 100 degrees": [BLOCK, LYING, _pushed("side", 100.0, profile=L, along="x")],
    "a D on a cone": [CONE, _pushed("side", 200.0)],
    "three Ds round a cone": [CONE, _pushed("side", 10.0, 3)],
    "a D round a tube": [TUBE, _pushed("side", 45.0)],
    "an L round a tube at 270 degrees, 5.5 below its middle": [TUBE, OFF_MIDDLE],
    "a D on a hollowed dome": [DOME, _pushed(), SHELL],
    "a hole into a D's far end on a dome": [DOME, _pushed(), TOP],
    # Its length under its far end on a cone too, where the solver held none of it (revision 28, step 4's forty-third
    # part: it rises by its length, not a height), and asked whether a hole 2 deep there should go through.
    "a hole into a D's far end on a cone": [CONE, _pushed("side", 200.0), TOP],
    "a hole on through a D's far end on a dome, into the dome": [DOME, _pushed(), DEEP],
    "a hole on through a D's far end round a rod, into the rod": [ROD, _pushed("side"), DEEP],
    "an L's edges along it rounded, on a dome": [DOME, _pushed(profile=L), _round("fillet", "vertical", 0.5)],
    "a D's every edge rounded, on a dome": [DOME, _pushed(), _round("fillet", "all", 0.4)],
    "a D's far end bevelled, on a dome": [DOME, _pushed(), _round("chamfer", "top", 0.4)],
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

    def test_the_material_under_its_far_end(self) -> None:
        # Its length 5 and, on the dome, the dome's least under it along its axis, 25 - rho cot(50 degrees): the
        # solver's rho the farthest its outline's box reaches from its point (3.5 ahead, 2.5 aside), the judge's its
        # outline's own farthest point (its corners 3 behind, 2.5 aside); on the cone its own alone; round the rod the
        # rod's 30 too.
        from forge_checks.place import Over, Solid, material_at, place
        from forge_spec.geometry import material_at as solved_at
        from forge_spec.placement import solve

        cot = 1.0 / math.tan(math.radians(50.0))
        for host, on, angle, solved, judged in (
            (DOME, "surface", 30.0, 30.0 - math.hypot(3.5, 2.5) * cot, 30.0 - math.hypot(3.0, 2.5) * cot),
            (CONE, "side", 200.0, 5.0, 5.0),
            (ROD, "side", 30.0, 35.0, 35.0),
        ):  # fmt: skip
            with self.subTest(host["kind"]):
                spec = _report([host, _pushed(on, angle)]).spec
                far, material = solve(spec).faces[("r", 0)]["+end"], place(spec).faces[("r", 0)]["+end"].material
                if host is ROD:  # as much as the rod has there: least by its outline's edges, all of it over the axis
                    assert isinstance(material, Over)
                    self.assertEqual((far.depth_below, material.own), (5.0, Solid(5.0)))
                    self.assertAlmostEqual(solved_at(far, -0.25, 0.0, 0.0), solved, places=9)
                    self.assertAlmostEqual(material_at(material, (0.0, 30.0)), judged, places=9)
                    continue
                self.assertAlmostEqual(far.depth_below, solved, places=9)
                assert isinstance(material, Solid)
                self.assertAlmostEqual(material.depth, judged, places=9)

    def test_what_is_said(self) -> None:
        lettered = {"id": "r", "kind": "text", "words": [0], "text": {"text": "AB", "from": {"assumed": "so"}},
                    "height": _a(3), "depth": _a(0.5), "mode": {"choose": "engrave", "from": {"assumed": "so"}},
                    "on": {"item": "d", "face": "surface"}, "place": _place("surface", 30.0, None)}  # fmt: skip
        for items, kinds, words in (
            ([DOME, _pushed(), _round("fillet", "bottom", 0.4)], ("fault",),
             "r stands on d's surface, its foot carried into it, so its base has no edges"),
            ([DOME, _pushed(), {**SHELL, "of": "r", "thickness": _a(0.5)}], ("unable",),
             "Forge hollows blocks, cylinders, cones and balls for now, not an extrusion"),
            ([ROD, _pushed("side", profile=WIDE)], ("fault",), "r (40 mm across) is as wide as the round side it is on"),
            ([DOME, lettered], ("unable",), "cones, balls, extrusions and revolutions; not a text"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)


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

    def test_it_stands_where_it_says(self) -> None:
        # On the dome at latitude 50, 30 degrees round: its outline along x and y as at the pole (a flat face facing
        # +z has those), moved down there with the dome's turn (x south, y east there). 2 out of the dome: within the
        # D 2.5 behind its point along x and 3 ahead of it (its half disc's tip 3.5), not 4 ahead nor 3.5 behind.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
        out = [c50 * c30, c50 * s30, s50]
        south = [s50 * c30, s50 * s30, -c50]
        point = [25.0 * x for x in out]
        made = build_plan(plan(_confirmed(CASES["a D on a dome"])))
        assert made.result is not None
        view = ViewProxy(BrepView(made.result.shape))
        inside, outside = (-2.5, 0.0, 3.0), (-3.5, 4.0)
        probes = [[point[i] + 2.0 * out[i] + x * south[i] for i in range(3)] for x in (*inside, *outside)]
        self.assertEqual(list(view.classify(np.array(probes))), [Side.IN] * len(inside) + [Side.OUT] * len(outside))

    def test_its_place_along_a_side_from_its_point(self) -> None:
        """Its place along the side is its point's, as on a flat face: the middle of its outline's box less how far
        that is from its point (the judge's ``_shift``), where the judge had measured its box's middle (a fuzz's L,
        1.55 mm off, failed)."""
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        confirmed = _confirmed(CASES["an L round a tube at 270 degrees, 5.5 below its middle"])
        made = build_plan(plan(confirmed))
        assert made.result is not None
        checks = Judge.of(confirmed.spec).view(ViewProxy(BrepView(made.result.shape)), "B-rep", 0).as_dict()["checks"]
        found = {c["check"]: c for c in checks}
        self.assertEqual(found["r/place.z/0"]["verdict"], "pass")
        self.assertAlmostEqual(sum(found["r/place.z/0"]["measured"]) / 2, -5.5, places=4)

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a D on a dome", "an L round a rod", "a D on a cone"):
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
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 14.0, "length": 40.0})
        stadium = ("stadium", (("l", 7.0), ("w", 3.0)))

        def on(face: str, angle: float, pattern: Any = None) -> Any:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", "extrusion", {"length": 4.0}, ("body", face), None, {}, None, place, angle, pattern,
                           outline=stadium, latitude=latitude)  # fmt: skip

        three = Pattern("circle", {}, {"count": 3})
        return [(dome, on("surface", 30.0)), (dome, on("surface", 10.0, three)), (cone, on("side", 30.0)),
                (cone, on("side", 100.0)), (rod, on("side", 30.0)), (rod, on("side", 120.0)),
                (tube, on("side", 45.0))]  # fmt: skip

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

    def test_its_far_end_takes_things(self) -> None:
        # Its far end its outline (a stadium 7 by 3) over its own length 4 (revision 28, step 4's forty-third part:
        # it took nothing the generator drew there), and on the dome the dome's least too, 25 - rho cot(50 degrees),
        # rho the farthest its box reaches from its point (3.5 along it, 1.5 across).
        from forge_eval.generator import _build

        on_dome = 4.0 + 25.0 - math.hypot(3.5, 1.5) / math.tan(math.radians(50.0))
        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                tops = {key: v for key, v in _build(plan, False).flats.items() if key[0] == "i0"}
                self.assertEqual(sorted(tops), [("i0", j, "+end") for j in range(3 if plan[-1].pattern else 1)])
                for top in tops.values():
                    self.assertEqual(top.shape, "profile")
                    self.assertEqual([round(h, 9) for h in top.half], [3.5, 1.5])
                    self.assertAlmostEqual(top.material, on_dome if plan[0].kind == "sphere" else 4.0, places=9)
                    assert top.outline is not None
                    (l1, l2), (h1, h2) = top.outline.box()
                    cu, cv = top.coords()
                    self.assertAlmostEqual((l1 + h1) / 2, cu, places=9)
                    self.assertAlmostEqual((l2 + h2) / 2, cv, places=9)

    def _holed(self) -> list[Any]:
        # A hole 1 across into each one's far end at its middle 2 deep, 1.5 along it from there 1 deep, and right
        # through on its axis on the dome and the cone, on through what it stands on.
        from forge_eval.generator import Feature, Position, _build

        found = []
        for k, plan in enumerate(self._plans()):
            top = _build(plan, False).flats[("i0", 0, "+end")]
            for off, depth in ((0.0, 2.0), (1.5, 1.0), (0.0, None)):
                if depth is None and (k not in (0, 2)):
                    continue
                first = Position("offset", off) if off else Position("centred")
                found.append((*plan, Feature("i1", "hole", {"diameter": 1.0}, ("i0", "+end"), depth, {}, None,
                                             {top.axes[0]: first, top.axes[1]: Position("centred")},
                                             own_axes=top.axes)))  # fmt: skip
        return found

    def test_into_its_far_end_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for k, plan in enumerate(self._holed()):
            with self.subTest(k):
                case = render(plan)
                solved_like_drawn(self, case, plan[-2])
                solved_like_drawn(self, case, plan[-1])

    @needs_occ
    def test_into_its_far_end_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for k, plan in enumerate(self._holed()):
            with self.subTest(k):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])

    def test_a_post_now_and_then(self) -> None:
        from forge_eval.generator import Feature, _as_extrusion

        post = Feature("i0", "post", {"length": 6.0, "width": 3.0, "height": 4.0}, ("body", "side"))
        made = _as_extrusion(post)
        assert made is not None
        self.assertEqual((made.kind, made.sizes, made.outline), ("extrusion", {"length": 4.0},
                                                                   ("stadium", (("l", 6.0), ("w", 3.0)))))  # fmt: skip
        square = Feature("i0", "post", {"length": 3.0, "width": 3.0, "height": 4.0}, ("body", "side"))
        boss = Feature("i0", "boss", {"diameter": 6.0, "height": 4.0}, ("body", "side"))
        self.assertEqual([_as_extrusion(square), _as_extrusion(boss)], [None, None])


if __name__ == "__main__":
    unittest.main()

"""V2: a hole right through a cone's side (V2-stage4b-0c.md 3.5, revision 28, step 4; place.md, "On a cone's side").

A cone 30 across at its foot, 10 at its top and 30 long, the first body: a hole 3 across right through it at its
middle 30 degrees round, or 10 mm under its middle (out of its far side and its free foot too), or a circle of three; a
cone widening upwards; one standing on a plate, a hole near its top; one hanging under it, pointing down. Right
through, a hole goes in along the cone's normal until it is out of the cone all across: in the plane through its
point and the axis its lines go furthest, each leaving by the far side or an end (a straight function of where up the
slope it starts), the most of those. Out through the end the cone stands on, it goes on through what it stands on, as
a leaning cut right through that goes from where its axis meets it (revision 28, step 4's eighteenth part): a cone 24
across at its foot, 8 at its top and 25 long on a plate 8 thick, a hole 3 across at 160 degrees round 8 mm under its
middle, ``4.5 / |sin| + (8 + 1.5 cos) / |sin|`` in (``sin`` its half angle's), or at 30 degrees 10 under it; one
hanging under the plate, at 200 degrees 5 mm towards it. Some of it out of the far side and some on through that end
is UNABLE (through the next face or through everything is how); out of a free end under what stands there, or out of
the plate's underside under what stands there, is asked about.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as the most of its lines' (each
  found by the cone's own exit, a thousand across the hole); on through
  the end it stands on and the plate, as deep as worked out by hand; some
  of it out of the far side and some on through that end, said and
  refused; out of its free end under a boss there asked about, beside it
  not; out of the plate's underside under a boss, so.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short of through, it fails it.
- **The generator draws it:** right through the side of a cone that is the
  first body, out of its far side, and of its foot too; on through the foot
  of one standing on a block and the block, out of its underside (not where
  some of it would come out of its far side); as its own shape, where the
  solver places it.
"""

from __future__ import annotations

import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_coneside import _cone, _judged, _on, _planned, _plate, _report
from v2_drafts import assumed
from v2_occ import needs_occ

THROUGH = {"through": True, "from": {"assumed": "through"}}


def _hole(b: Any, angle: float, along: float | None = None, count: int | None = None, axis: str = "z") -> dict[str, Any]:
    return {**_on(b, "hole", angle, along, count=count, axis=axis), "depth": THROUGH}


def _boss_on_foot(b: Any, x: float, y: float) -> dict[str, Any]:
    return {"id": "boss", "kind": "boss", "words": [0], "diameter": assumed("across", 6.0), "height": assumed("tall", 3.0),
            "on": {"item": "cone", "face": "-end"},
            "place": {"x": {"offset": assumed("o", x)}, "y": {"offset": assumed("o", y)}}}  # fmt: skip


CASES: dict[str, Any] = {
    "at its middle": lambda b: [_cone(b), _hole(b, 30.0)],
    "under its middle, out of its free foot too": lambda b: [_cone(b), _hole(b, 30.0, -10.0)],
    "a circle of three": lambda b: [_cone(b), _hole(b, 10.0, count=3)],
    "on a cone widening upwards": lambda b: [_cone(b, 10.0, 30.0), _hole(b, 150.0)],
    "near the top of a cone standing on the plate": lambda b: [_plate(b), _cone(b, 24.0, 8.0, 25.0, on="plate"),
                                                               _hole(b, 160.0, 6.0)],
    "on a cone pointing down": lambda b: [_plate(b), _cone(b, 20.0, 8.0, 15.0, on="plate", face="-z"),
                                          _hole(b, 200.0, -4.0)],
}
#: On through the end it stands on and the plate (revision 28, step 4's eighteenth part), and how deep.
ON_THROUGH: dict[str, Any] = {
    "on through the end it stands on, at 160": (lambda b: [_plate(b), _cone(b, 24.0, 8.0, 25.0, on="plate"),
                                                           _hole(b, 160.0, -8.0)], 45.70126483877089),
    "so, at 30": (lambda b: [_plate(b), _cone(b, 24.0, 8.0, 25.0, on="plate"), _hole(b, 30.0, -10.0)], None),
    "so, hanging under the plate": (lambda b: [_plate(b), _cone(b, 20.0, 8.0, 15.0, on="plate", face="-z"),
                                               _hole(b, 200.0, 5.0)], None),
}


def _by_hand(along: float) -> float:
    """On through the foot of the cone 24 across, 8 at its top and 25 long, and the plate 8 thick under it: to where
    its axis meets the foot, then through the plate as a leaning cut, its circle 1.5 round."""
    k = (4.0 - 12.0) / 25.0
    q = math.sqrt(1.0 + k * k)
    c, s = 1.0 / q, abs(k) / q
    return (12.5 + along) / s + (8.0 + 1.5 * c) / s


def _most_of_its_lines(layout: Any) -> float:
    """How far the most of a thousand lines of the hole across it, up the slope through its point, is in the cone."""
    (copy, *_) = layout.instances["hole"]
    face = layout.faces[("cone", 0)]["side"].upright()
    point, inward = copy.origin, tuple(-n for n in copy.normal)
    axis = face.frame.n
    height = sum((point[j] - face.frame.origin[j]) * axis[j] for j in range(3))
    radial = tuple(point[k] - face.frame.origin[k] - axis[k] * height for k in range(3))
    size = sum(x * x for x in radial) ** 0.5
    radial = tuple(x / size for x in radial)
    c, s = face.lean
    up = tuple(axis[k] * c + radial[k] * s for k in range(3))
    r = layout.diameters["hole"] / 2
    return float(max(face.exit(tuple(point[k] + up[k] * w for k in range(3)), inward)
                     for w in (-r + 2 * r * i / 1000 for i in range(1001))))  # fmt: skip


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, make in CASES.items():
            with self.subTest(name):
                _, report = _report(make)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                deep = _most_of_its_lines(report.layout)
                for copy_, judged_copy in zip(report.layout.instances["hole"], judged.copies["hole"], strict=True):
                    assert copy_.depth is not None and judged_copy.span is not None
                    self.assertAlmostEqual(judged_copy.span[1], copy_.depth, places=9)
                    self.assertAlmostEqual(copy_.depth, deep, delta=1e-3)
                    self.assertGreaterEqual(copy_.depth, deep - 1e-9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_on_through_the_end_it_stands_on(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        self.assertAlmostEqual(_by_hand(-8.0), ON_THROUGH["on through the end it stands on, at 160"][1], places=9)
        for name, (make, deep) in ON_THROUGH.items():
            with self.subTest(name):
                _, report = _report(make)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                (copy_,), (judged_copy,) = report.layout.instances["hole"], judged.copies["hole"]
                assert copy_.depth is not None and judged_copy.span is not None
                self.assertAlmostEqual(judged_copy.span[1], copy_.depth, places=9)
                if deep is not None:
                    self.assertAlmostEqual(copy_.depth, deep, places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_some_out_of_its_far_side_and_some_on_through_waits(self) -> None:
        # 6 under its middle at 160: its axis meets the foot's plane 10.4 past the axis, its circle 4.9 along its lean.
        from forge_checks.place import PlaceError, place

        _, report = _report(lambda b: [_plate(b), _cone(b, 24.0, 8.0, 25.0, on="plate"), _hole(b, 160.0, -6.0)])
        self.assertTrue(any(p.kind == "unable" and "come out of its far side and go on through the end it stands on"
                            in p.message for p in report.problems), [p.message for p in report.problems])  # fmt: skip
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "some of it would come out of its far side"):
            place(report.spec)

    def test_out_of_the_plates_underside_under_what_stands_there_is_asked(self) -> None:
        # At 160 degrees round, 8 under its middle, its axis meets the foot's plane 3.5 past the axis (towards 340),
        # the plate's underside 8 / tan further on.
        k = -8.0 / 25.0
        q = math.sqrt(1.0 + k * k)
        c, s = 1.0 / q, -k / q
        past = (4.5 + 8.0) * c / s - (12.0 - 0.32 * 4.5)
        x, y = past * math.cos(math.radians(160.0 + 180.0)), past * math.sin(math.radians(160.0 + 180.0))
        for (bx, by), asked in (((x, y), True), ((35.0, 20.0), False)):
            boss = {"id": "boss", "kind": "boss", "words": [0], "diameter": assumed("across", 6.0),
                    "height": assumed("tall", 3.0), "on": {"item": "plate", "face": "-z"},
                    "place": {"x": {"offset": assumed("o", bx)}, "y": {"offset": assumed("o", by)}}}  # fmt: skip
            with self.subTest(x=bx, y=by):
                _, report = _report(lambda b, boss=boss: [_plate(b), _cone(b, 24.0, 8.0, 25.0, on="plate"),
                                                          _hole(b, 160.0, -8.0), boss])  # fmt: skip
                said = [p.message for p in report.problems]
                self.assertEqual(any("and comes out under boss copy 1 on -z" in m for m in said), asked, said)

    def test_out_of_its_free_end_under_what_stands_there_is_asked(self) -> None:
        # At 30 degrees round, 10 mm under its middle, it comes out of the foot across the axis, towards -x and -y.
        for (x, y), asked in (((-6.0, -4.0), True), ((6.0, 4.0), False)):
            with self.subTest(x=x, y=y):
                _, report = _report(lambda b, x=x, y=y: [_cone(b), _hole(b, 30.0, -10.0), _boss_on_foot(b, x, y)])
                said = [p.message for p in report.problems]
                self.assertEqual(any("comes out of its -end under boss copy 1" in m for m in said), asked, said)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict

        for name, make in {**CASES, **{n: m for n, (m, _) in ON_THROUGH.items()}}.items():
            with self.subTest(name):
                built, accounting, failed = _judged(make)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan

        both = {**CASES, **{n: m for n, (m, _) in ON_THROUGH.items()}}
        for name in ("under its middle, out of its free foot too", "near the top of a cone standing on the plate",
                     "on through the end it stands on, at 160"):  # fmt: skip
            with self.subTest(name):
                _, planned = _planned(both[name])
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_millimetre_short_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.hole as plan_hole
        from forge_checks.classes import Verdict

        def short(item: Any, copy_: Any, layout: Any) -> float | None:  # built a millimetre short of through
            return None if copy_.depth is None else copy_.depth - 1.0

        both = {**CASES, **{n: m for n, (m, _) in ON_THROUGH.items()}}
        for name in ("at its middle", "near the top of a cone standing on the plate", "so, hanging under the plate"):
            with self.subTest(name), mock.patch.object(plan_hole, "cut_depth", short):
                built, accounting, failed = _judged(both[name])
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Position

        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})

        def hole(angle: float, along: float) -> Any:
            return Feature("i0", "hole", {"diameter": 4.0}, ("body", "side"), None, {}, None,
                           {"z": Position("offset", along)}, angle)  # fmt: skip

        # On a block, a cone standing on it: on through its foot and the block, out of the block's underside.
        block = Feature("body", "block", {"length": 100.0, "width": 80.0, "height": 12.0})
        standing = Feature("c", "cone", {"base_diameter": 36.0, "top_diameter": 12.0, "length": 36.0}, ("body", "+z"))

        def on_it(angle: float, along: float) -> Any:
            return Feature("i0", "hole", {"diameter": 4.0}, ("c", "side"), None, {}, None,
                           {"z": Position("offset", along)}, angle)  # fmt: skip

        return [(cone, hole(30.0, 4.0)), (cone, hole(200.0, 10.0)), (cone, hole(120.0, -12.0)),
                (block, standing, on_it(30.0, -10.0)), (block, standing, on_it(200.0, -12.0))]  # fmt: skip

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[-1].angle, standing=len(plan)):
                solved_like_drawn(self, render(plan), plan[-1])

    def test_not_some_out_of_its_far_side_and_some_through_its_foot(self) -> None:
        from forge_eval.generator import DoesNotFitError, Position, render

        block, standing, hole = self._plans()[3]
        with self.assertRaises(DoesNotFitError):
            render((block, standing, replace(hole, place={"z": Position("offset", -6.0)}, angle=100.0)))

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[-1].angle, standing=len(plan)):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

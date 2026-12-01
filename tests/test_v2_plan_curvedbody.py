"""V2: a block or a cylinder standing round a side, on a ball's or a dome's surface and on a cone's side
(V2-stage4b-0c.md 3.5, revision 28, step 4's thirtieth part; block.md, cylinder.md; place.md, "Round a side", "On a
ball's surface", "On a cone's side").

A dome 50 across, a cone 50 across its base, 20 at its top and 40 long, a rod 30 across and 60 long, or a tube 30
across with a 20 mm bore: a block 8 long, 5 wide and 6 tall, or a cylinder 6 across and 7 long; on the dome at latitude
50, 30 degrees round, on the cone and round the rod halfway along. Each stands as a post (a boss) there does: placed as
at the ball's pole (the cone's frame axis at or below its angle; round the side, out along the radius), its foot
carried into what it stands on and following its curve, then moved; a block's length round the pole (the cone, the
side) and its width along the meridian (up the slope, along the side's axis).

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE); a hole into a cylinder's far end, a block's far
  face, a block's side and a cylinder's round side from its point out;
  on a hollowed dome, cone and rod.
- **It stands where it says:** built, the part is material 3.5 round from
  a block's point and 2 out, and air 3.5 along the other way; a cylinder's
  material 2.5 from its axis and air 3.5, the ways worked out by hand.
- **Its joint rounded:** a block's and a post's joint with a dome
  rounded, where OpenCascade's own fillet was too loosely held
  (forge_occ.make._CLOSER).
- **Said:** hollowed, its foot left open (it has none there: hollowed it
  stands since step 4's thirty-sixth part); a second direction, a start off
  its face, a tilt and an axis not out along the radius are faults.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a block and a cylinder on a dome, on a cone
  and round a rod, as its own shape, where the solver places it.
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

BRIEF = number_words("A dome, a cone or a rod with a block or a cylinder on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(20), "length": _a(40)}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3),
         "open": {"faces": [], "from": {"assumed": "so"}}}  # fmt: skip


def _place(on: str, angle: float, count: int | None) -> dict[str, Any]:
    found: dict[str, Any] = ({"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface"
                             else {"angle": _a(angle, "deg"), "z": MIDDLE})  # fmt: skip
    if count is not None:
        found["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return found


def _block(on: str = "surface", angle: float = 30.0, **more: Any) -> dict[str, Any]:
    return {"id": "r", "kind": "block", "words": [0], "length": _a(8), "width": _a(5), "height": _a(6),
            "on": {"item": "d", "face": on}, "place": _place(on, angle, None), **more}  # fmt: skip


def _cylinder(on: str = "surface", angle: float = 30.0, count: int | None = None, **more: Any) -> dict[str, Any]:
    return {"id": "r", "kind": "cylinder", "words": [0], "diameter": _a(6), "length": _a(7),
            "on": {"item": "d", "face": on}, "place": _place(on, angle, count), **more}  # fmt: skip


def _hole(face: str, place: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1.5), "depth": _a(2), "on": {"item": "r", "face": face},
            "place": place or {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _rounding(kind: str, of: dict[str, Any]) -> list[dict[str, Any]]:
    """What stands on the dome (a block, or a post as big), its joint with it rounded 0.8."""
    standing = {**of, "kind": kind}
    return [DOME, standing, {"id": "f", "kind": "fillet", "words": [0], "radius": _a(0.8),
                             "edges": {"of": "r", "which": "joint", "where_meets": "d"}}]  # fmt: skip


CASES: dict[str, list[dict[str, Any]]] = {
    "a block on a dome": [DOME, _block()],
    "a cylinder on a dome": [DOME, _cylinder()],
    "a hole into a cylinder's far end on a dome": [DOME, _cylinder(), _hole("+end")],
    "a hole into a block's side on a dome": [DOME, _block(height=_a(10)), _hole("+x")],
    "a block on a cone": [CONE, _block("side", 200.0)],
    "three cylinders round a cone": [CONE, _cylinder("side", 10.0, 3)],
    "a hole into a block's far face on a cone": [CONE, _block("side", 200.0), _hole("-x")],
    "a block round a rod": [ROD, _block("side")],
    "a cylinder round a rod": [ROD, _cylinder("side", 0.0)],
    "a hole into a cylinder's far end round a rod": [ROD, _cylinder("side", 0.0), _hole("+end")],
    "a hole into a cylinder's side round a rod": [ROD, _cylinder("side", 0.0, length=_a(12)),
                                                  _hole("side", {"angle": _a(90, "deg"), "x": MIDDLE})],
    "a block round a tube": [TUBE, _block("side", 45.0)],
    "a block on a hollowed dome": [DOME, _block(), SHELL],
    "a cylinder on a hollowed cone": [CONE, _cylinder("side", 100.0), SHELL],
    "a block round a hollowed rod": [ROD, _block("side"), SHELL],
    "a block's joint with a dome rounded": _rounding("block", _block()),
    "a post's joint with a dome rounded": _rounding("post", _block()),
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
        hollowed = {**SHELL, "id": "t", "of": "r"}
        for items, kind, words in (
            # Hollowed, as it stands on a flat face (revision 28, step 4's thirty-sixth part): its -end isn't there to
            # leave open.
            ([DOME, _block(), {**hollowed, "open": {"faces": ["-z"], "from": {"assumed": "so"}}}], "fault",
             "its foot carried into it: it has no -z to leave open"),
            ([DOME, _cylinder(second=_a(3))], "fault", "not round a side, on a ball or on a cone"),
            ([ROD, _cylinder("side", 0.0, start={"offset": _a(1)})], "fault", "not round a side, on a ball or on a cone"),
            ([DOME, _block(tilt=_a(10, "deg"), tilt_towards={"choose": "+x", "from": {"assumed": "so"}})], "fault",
             "on a ball's surface, it stands along its radius"),
            ([DOME, _cylinder(axis={"choose": "x", "from": {"assumed": "so"}})], "fault", "its axis is z"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k == kind and words in m for k, m in said), said)


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


def _ways(name: str) -> tuple[list[float], list[float], list[float], list[float]]:
    """Its point, its way out, the way round (the pole, the cone, the side) and the way along (the meridian, the slope,
    the side's axis), by hand: on the dome at latitude 50, 30 degrees round; on the cone halfway along it, 200 degrees
    round, its normal leaning towards the top by its half angle; round the rod halfway along it, 30 degrees round."""
    if "dome" in name:
        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
        out = [c50 * c30, c50 * s30, s50]
        return [25.0 * x for x in out], out, [-s30, c30, 0.0], [-s50 * c30, -s50 * s30, c50]
    if "rod" in name:
        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        return [15.0 * c30, 15.0 * s30, 30.0], [c30, s30, 0.0], [-s30, c30, 0.0], [0.0, 0.0, 1.0]
    c200, s200 = math.cos(math.radians(200.0)), math.sin(math.radians(200.0))
    radial = [c200, s200, 0.0]
    k = -15.0 / 40.0
    q = math.sqrt(1.0 + k * k)
    normal = [radial[0] / q, radial[1] / q, -k / q]
    up = [k * radial[0] / q, k * radial[1] / q, 1.0 / q]
    return [17.5 * radial[0], 17.5 * radial[1], 20.0], normal, [-radial[1], radial[0], 0.0], up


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
        # A block 8 long round it and 5 wide along it: material 3.5 round, air 3.5 along, 2 out of the surface. A
        # cylinder 6 across: material 2.5 from its axis each way, air 3.5.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        for name in ("a block on a dome", "a block on a cone", "a block round a rod"):
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name])))
                assert made.result is not None
                view = ViewProxy(BrepView(made.result.shape))
                point, out, round_, along = _ways(name)
                probes = [[point[i] + 3.5 * round_[i] + 2.0 * out[i] for i in range(3)],
                          [point[i] + 3.5 * along[i] + 2.0 * out[i] for i in range(3)]]  # fmt: skip
                self.assertEqual(list(view.classify(np.array(probes))), [Side.IN, Side.OUT])
        with self.subTest("a cylinder on a dome"):
            made = build_plan(plan(_confirmed(CASES["a cylinder on a dome"])))
            assert made.result is not None
            view = ViewProxy(BrepView(made.result.shape))
            point, out, round_, along = _ways("dome")
            probes = [[point[i] + reach * way[i] + 2.0 * out[i] for i in range(3)]
                      for reach in (2.5, 3.5) for way in (round_, along)]  # fmt: skip
            self.assertEqual(list(view.classify(np.array(probes))), [Side.IN, Side.IN, Side.OUT, Side.OUT])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a block on a dome", "three cylinders round a cone", "a block round a rod"):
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
        block = {"length": 6.0, "width": 4.0, "height": 5.0}
        cylinder = {"diameter": 5.0, "length": 6.0}

        def on(kind: str, sizes: dict[str, float], face: str, angle: float, pattern: Any = None) -> Any:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", kind, sizes, ("body", face), None, {}, None, place, angle, pattern, latitude=latitude)

        return [(dome, on("block", block, "surface", 30.0)), (dome, on("cylinder", cylinder, "surface", 200.0)),
                (cone, on("block", block, "side", 30.0)),
                (cone, on("cylinder", cylinder, "side", 10.0, Pattern("circle", {}, {"count": 3}))),
                (rod, on("block", block, "side", 30.0)), (rod, on("cylinder", cylinder, "side", 90.0))]  # fmt: skip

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

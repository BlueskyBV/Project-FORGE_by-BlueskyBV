"""V2: a cone's side and a tube's bore, standing round a side, on a ball's or a dome's surface and on a cone's side,
take things (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-fifth part; cone.md; tube.md; place.md, "Round a
side", "On a ball's surface", "On a cone's side").

A rod 30 across and 60 long, a dome 50 across, or a cone 50 across its base, 20 at its top and 40 long (those of
test_v2_plan_curvedball.py): on it a cone 8 across its base, 4 at its top and 8 long (or flared, 4 and 8), or a tube 8
across with a 4 mm bore and 8 long (7 on the dome), round the rod at 0 or 30 degrees halfway along, on the dome at
latitude 50, 30 degrees round, on the cone at 200 degrees. Into the cone's side a hole 1 across and 1 deep 60 degrees
round its axis, 1 on from its middle, or a boss 1.5 across and 1.5 high; out of the tube's bore a hole 1 across, 1
deep or out through its wall: placed as on a cone or a tube standing on a face, as with it standing upright, then moved
with it.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE): a hole and a boss on a cone round a rod, on a dome
  and on a cone, a hole into a flared one and right through one (out of
  its far side); a hole out of a tube's bore round a rod, on a dome and on
  a cone, out through its wall, near its foot, through everything.
- **Where:** the hole's point on the cone round the rod at 0 degrees, and
  its way out there, leaning with the cone's half angle, worked out by
  hand.
- **Said:** right through a cone's side on through its foot (into the
  rod: not yet), a cut out of a bore below its foot, and a cone's side in a
  tube's bore (not yet).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a hole and a boss on cones round a rod (at 0
  and 30 degrees, a flared one at 90), on a dome and on a cone, and a hole
  out of the bore of a tube round a rod and round a tube, where the solver
  places them and as their own shape; their side and bore kept as they
  stand.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_curvedball import (
    CONE,
    DOME,
    MIDDLE,
    ROD,
    WIDE,
    _a,
    _confirmed,
    _report,
)
from v2_occ import needs_occ


def _place(on: str, angle: float) -> dict[str, Any]:
    return {"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface" else {"angle": _a(angle, "deg"), "z": MIDDLE}


def _cone(on: str = "side", angle: float = 30.0, base: float = 8.0, top: float = 4.0) -> dict[str, Any]:
    return {"id": "r", "kind": "cone", "words": [0], "base_diameter": _a(base), "top_diameter": _a(top),
            "length": _a(8), "on": {"item": "d", "face": on}, "place": _place(on, angle)}  # fmt: skip


def _tube(on: str = "side", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "tube", "words": [0], "outer_diameter": _a(8), "inner_diameter": _a(4), "length": _a(8),
            "on": {"item": "d", "face": on}, "place": _place(on, angle)}  # fmt: skip


def _into(face: str, axis: str, off: float = 1.0, depth: float | str | None = 1.0) -> dict[str, Any]:
    # On a cone round the rod or the cone, its axis named as at the frame axis at or below its angle (x); on the dome,
    # as at its pole (z).
    found = {"through": True, "from": {"assumed": "so"}} if depth is None else (
        {"through_all": True, "from": {"assumed": "so"}} if depth == "all" else _a(float(depth)))
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": found, "on": {"item": "r", "face": face},
            "place": {"angle": _a(60, "deg"), axis: {"offset": _a(off)}}}  # fmt: skip


def _boss(axis: str) -> dict[str, Any]:
    return {"id": "h", "kind": "boss", "words": [0], "diameter": _a(1.5), "height": _a(1.5),
            "on": {"item": "r", "face": "side"}, "place": {"angle": _a(100, "deg"), axis: {"offset": _a(0.5)}}}  # fmt: skip


CASES: dict[str, list[dict[str, Any]]] = {
    "a hole into a cone's side round a rod": [ROD, _cone(), _into("side", "x")],
    "a hole into it at 0 degrees": [ROD, _cone(angle=0.0), _into("side", "x")],
    "a boss on a cone's side round a rod": [ROD, _cone(), _boss("x")],
    "a hole into a cone's side on a dome": [DOME, _cone("surface"), _into("side", "z")],
    "a boss on a cone's side on a dome": [DOME, _cone("surface"), _boss("z")],
    "a hole into a cone's side on a cone": [CONE, _cone(angle=200.0), _into("side", "x")],
    "a hole into a flared cone's side round a rod": [ROD, _cone(base=4.0, top=8.0), _into("side", "x")],
    "a hole right through a cone's side round a rod": [ROD, _cone(), _into("side", "x", depth=None)],
    "a hole out of a tube's bore round a rod": [ROD, _tube(), _into("bore", "x")],
    "a hole out of a tube's bore on a dome": [DOME, _tube("surface"), _into("bore", "z")],
    "a hole out of a tube's bore on a cone": [CONE, _tube(angle=200.0), _into("bore", "x")],
    "a hole out through its wall round a rod": [ROD, _tube(), _into("bore", "x", depth=None)],
    "a hole out through its wall near its foot": [ROD, _tube(), _into("bore", "x", -3.3, None)],
    "a hole out of it through everything": [ROD, _tube(), _into("bore", "x", -1.0, "all")],
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_where_it_goes(self) -> None:
        # The cone round the rod at 0 degrees, halfway along: its base on the rod's side at (15, 0, 30), its axis +x,
        # its zero meridian +y and a quarter round it +z (as standing on a face facing +x). The hole 1 on from its
        # middle, 5 from its base, where its radius is 4 - 2 * 5 / 8 = 2.75, 60 degrees round; its way out there the
        # radius leaned towards its narrower end by its half angle, atan(2 / 8).
        from forge_spec.placement import solve

        found = solve(_report(CASES["a hole into it at 0 degrees"]).spec).instances["h"][0]
        c60, s60 = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
        for got, want in zip(found.origin, (20.0, 2.75 * c60, 30.0 + 2.75 * s60), strict=True):
            self.assertAlmostEqual(got, want, places=9)
        q = math.hypot(1.0, 0.25)
        for got, want in zip(found.normal, (0.25 / q, c60 / q, s60 / q), strict=True):
            self.assertAlmostEqual(got, want, places=9)

    def test_what_is_said(self) -> None:
        in_bore = {**_cone("bore", 180.0, 3.0, 2.0), "length": _a(3)}
        for items, kinds, words in (
            ([ROD, _cone(), _into("side", "x", -3.0, None)], ("unable",),
             "h would go on through the end it stands on, into a face that isn't flat"),
            ([ROD, _tube(), _into("bore", "x", -3.6, None)], ("fault",), "h runs past the end of r"),
            ([WIDE, in_bore, _into("side", "x")], ("unable",),
             "r stands round a side: only its far face and its flat sides"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)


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

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a boss on a cone's side round a rod", "a hole out of a tube's bore on a dome"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        # A cone 8 across its base, 4 at its top and 8 long (a flared one, 4 and 8) round a rod 30 across at 0, 30 and
        # 90 degrees, on a dome 50 across at latitude 50, on a cone at 200 degrees; a tube 8 across with a 4 mm bore
        # round a rod at 90 degrees and round a tube at 0. Into each cone's side a hole 1 across, 1 deep, 1 on from its
        # middle at 60 degrees, or a boss 1 across and 1 high; out of each bore a hole 1 across, out through its wall.
        from forge_eval.generator import Feature, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        rod = Feature("body", "cylinder", {"diameter": 30.0, "length": 60.0})
        tube = Feature("body", "tube", {"outer_diameter": 30.0, "inner_diameter": 14.0, "length": 40.0})

        def standing(kind: str, sizes: dict[str, float], host: Feature, face: str, angle: float) -> Feature:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", kind, sizes, ("body", face), None, {}, None, place, angle, latitude=latitude)

        tapered = {"base_diameter": 8.0, "top_diameter": 4.0, "length": 8.0}
        flared = {"base_diameter": 4.0, "top_diameter": 8.0, "length": 8.0}
        bored = {"outer_diameter": 8.0, "inner_diameter": 4.0, "length": 8.0}
        found = []
        for host, face, angle, sizes, axis in ((rod, "side", 0.0, tapered, "x"), (rod, "side", 30.0, tapered, "x"),
                                               (rod, "side", 90.0, flared, "y"), (dome, "surface", 30.0, tapered, "z"),
                                               (cone, "side", 200.0, tapered, "x")):  # fmt: skip
            base = (host, standing("cone", sizes, host, face, angle))
            found.append((*base, Feature("i1", "hole", {"diameter": 1.0}, ("i0", "side"), 1.0, {}, None,
                                         {axis: Position("offset", 1.0)}, 60.0)))  # fmt: skip
            found.append((*base, Feature("i1", "boss", {"diameter": 1.0, "height": 1.0}, ("i0", "side"), None, {}, None,
                                         {axis: Position("offset", 0.5)}, 150.0)))  # fmt: skip
        for host, angle, axis in ((rod, 90.0, "y"), (tube, 0.0, "x")):
            found.append((host, standing("tube", bored, host, "side", angle),
                          Feature("i1", "hole", {"diameter": 1.0}, ("i0", "bore"), None, {}, None,
                                  {axis: Position("offset", 1.0)}, 60.0)))  # fmt: skip
        return found

    def test_its_side_and_bore_kept(self) -> None:
        # Each cone's side as it stands: its axis its way out at its point; each tube's bore its own round.
        from forge_eval.generator import _build

        for k, plan in enumerate(self._plans()):
            with self.subTest(k):
                part = _build(plan[:2], False)
                copy = part.copies["i0"][0]
                if plan[1].kind == "cone":
                    cone = part.cones[("i0", 0, "side")]
                    for got, want in zip(cone.frame.n, copy.direction, strict=True):
                        self.assertAlmostEqual(abs(got), abs(want), places=12)
                    self.assertEqual((cone.standing, cone.host), (True, None))
                else:
                    bore = part.bores[("i0", 0, "bore")]
                    self.assertEqual((bore.radius, bore.bore, bore.length), (4.0, 2.0, 8.0))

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

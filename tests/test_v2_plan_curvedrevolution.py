"""V2: a revolution standing round a side, on a ball's or a dome's surface and on a cone's side (V2-stage4b-0c.md 3.5,
revision 28, step 4's thirty-fifth part; revolution.md; place.md, "Round a side", "On a ball's surface", "On a cone's
side").

A dome 50 across, a cone 50 across its base, 20 at its top and 40 long, a rod 30 across and 60 long, or a tube 30
across with a 16 mm bore: a revolution on it, its half outline a flange (a disc 4 in radius and 2 thick, a hub 2 in
radius rising to 6), a ring (the same, a bore 1 in radius right down it), a knob (a stem 2 in radius to 3, a disc 4 in
radius from 3 to 6) or a cone's (its side sloping from 4 at its foot to 2 at 5); on the dome at latitude 50, 30 degrees
round, on the cone and round the rod halfway along. It stands as a cylinder there does: its axis out along the radius,
its -end's disc or ring carried into what it stands on, a rod or a tube as wide, following its curve.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE); round a rod at 90 degrees too, three round a cone,
  round a tube at 180 degrees (told from one in its bore) and in its bore,
  on a hollowed dome, a hole into a flange's far end and a ring's hub
  deeper than it is tall, on into the dome; under the hub its own height
  all over it, each program's way (the line just inside its edge was asked
  as on the disc's top too).
- **It stands where it says:** built, the part is material within the
  flange's disc and its hub, 1 and 4 out of the dome, and air past them,
  the ways worked out by hand.
- **Edges:** its far end's rim rounded on a dome, a ring's bevelled round
  a rod.
- **Said:** a lip curling out from its foot round a rod (its rim would
  touch it: a foot follows a sloping side or bore, test_v2_plan_curvedslope.py), its
  base's edges (it has none there, nor a joint to round instead, for now),
  hollowed (not hollowable yet), one as wide as the rod; a knob's far end, wider than its foot,
  takes nothing there; text there waits.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a flange, a ring and a pulley on a dome
  (three flanges too), on a cone, round a rod (four too) and a tube, as its
  own shape, where the solver places it. A boss drawn there is one now and
  then (``_as_revolution``).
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

BRIEF = number_words("A dome, a cone, a rod or a tube with a revolution on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _lines(*points: tuple[float, float]) -> dict[str, Any]:
    return {"start": list(points[0]), "segments": [{"line_to": list(p)} for p in points[1:]],
            "from": {"assumed": "so"}}  # fmt: skip


FLANGE = _lines((0, 0), (4, 0), (4, 2), (2, 2), (2, 6), (0, 6), (0, 0))
RING = _lines((1, 0), (4, 0), (4, 2), (2, 2), (2, 6), (1, 6), (1, 0))
KNOB = _lines((0, 0), (2, 0), (2, 3), (4, 3), (4, 6), (0, 6), (0, 0))
SLOPED = _lines((0, 0), (4, 0), (2, 5), (0, 5), (0, 0))
#: A lip curling out from its -end's rim, along it there (an arc about (4, 1) out to (5, 1)).
LIP = {"start": [0, 0], "segments": [{"line_to": [4, 0]}, {"arc_to": [5, 1], "centre": [4, 1], "clockwise": False},
                                     {"line_to": [0, 1]}, {"line_to": [0, 0]}], "from": {"assumed": "so"}}  # fmt: skip
WIDE = _lines((0, 0), (15, 0), (15, 2), (0, 2), (0, 0))
#: A flange half as big, to stand in the tube's bore.
SMALL = _lines((0, 0), (2, 0), (2, 1), (1, 1), (1, 3), (0, 3), (0, 0))
DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50), "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(30), "inner_diameter": _a(16), "length": _a(40)}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3), "open": {"faces": [], "from": {"assumed": "so"}}}


def _place(on: str, angle: float, count: int | None) -> dict[str, Any]:
    found: dict[str, Any] = ({"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface"
                             else {"angle": _a(angle, "deg"), "z": MIDDLE})  # fmt: skip
    if count is not None:
        found["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return found


def _turned(on: str = "surface", angle: float = 30.0, count: int | None = None,
            profile: dict[str, Any] = FLANGE) -> dict[str, Any]:  # fmt: skip
    return {"id": "r", "kind": "revolution", "words": [0], "profile": profile, "on": {"item": "d", "face": on},
            "place": _place(on, angle, count)}  # fmt: skip


def _round(kind: str, which: str, size: float) -> dict[str, Any]:
    return {"id": "f", "kind": kind, "words": [0], "radius" if kind == "fillet" else "size": _a(size),
            "edges": {"of": "r", "which": which}}  # fmt: skip


#: Into the flange's far end, 8 deep: 2 past its foot, into the dome.
DEEP = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(8), "on": {"item": "r", "face": "+end"},
        "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
#: Into a ring's far end, its hub 1 to 2 off its axis, 1.5 off it, 8 deep: so too.
HUB = {**DEEP, "diameter": _a(0.5), "place": {"u": {"offset": _a(1.5)}, "v": MIDDLE}}

CASES: dict[str, list[dict[str, Any]]] = {
    "a flange on a dome": [DOME, _turned()],
    "a ring on a dome": [DOME, _turned(profile=RING)],
    "a knob on a dome": [DOME, _turned(profile=KNOB)],
    "a cone's on a dome": [DOME, _turned(profile=SLOPED)],
    "a flange round a rod": [ROD, _turned("side")],
    "a flange round a rod at 90 degrees": [ROD, _turned("side", 90.0)],
    "a ring round a rod": [ROD, _turned("side", profile=RING)],
    "a flange round a tube": [TUBE, _turned("side", 45.0)],
    # Facing along a frame axis, the judge asks whether the part tells it from one in the tube's bore (generated
    # part 369: the oracle's foot there was a prism of no length).
    "a flange round a tube at 180 degrees": [TUBE, _turned("side", 180.0)],
    "a small flange in a tube's bore": [TUBE, _turned("bore", 180.0, profile=SMALL)],
    "a flange on a cone": [CONE, _turned("side", 200.0)],
    "three flanges round a cone": [CONE, _turned("side", 10.0, 3)],
    "a ring on a cone": [CONE, _turned("side", 90.0, profile=RING)],
    "a flange on a hollowed dome": [DOME, _turned(), SHELL],
    "a hole into a flange's far end on a dome, on into the dome": [DOME, _turned(), DEEP],
    "a hole into a ring's far end on a dome, on into the dome": [DOME, _turned(profile=RING), HUB],
    "a flange's far end rounded, on a dome": [DOME, _turned(), _round("fillet", "top", 0.5)],
    "a ring's far end bevelled, round a rod": [ROD, _turned("side", profile=RING), _round("chamfer", "top", 0.3)],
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
        """Under a ring's hub, 1 to 2 off its axis, its own 6 all over it, each program's way: the line just inside
        the hub's edge was asked as on the disc's top too, within the outline's tolerance, and held 4."""
        from forge_checks.outlines import Outline, turned_range
        from forge_spec.items.solve._common import _profile_shape
        from forge_spec.outline import turned_depth

        report = _report([DOME, _turned(profile=RING)])
        shape = _profile_shape(report.spec.item("r"))
        assert shape is not None
        self.assertEqual(turned_depth(shape, True, 1.0, 2.0), (6.0, 6.0))
        self.assertEqual(turned_depth(shape, True, 1.0, 2.0, 10.0), (16.0, 16.0))
        from forge_checks.place import section_of

        section: Outline = section_of(report.spec.item("r"))
        self.assertEqual(turned_range(section, 6.0, True, 1.0, 2.0, 0.0), (6.0, 6.0))

    def test_what_is_said(self) -> None:
        lettered = {"id": "r", "kind": "text", "words": [0], "text": {"text": "AB", "from": {"assumed": "so"}},
                    "height": _a(3), "depth": _a(0.5), "mode": {"choose": "engrave", "from": {"assumed": "so"}},
                    "on": {"item": "d", "face": "surface"}, "place": _place("surface", 30.0, None)}  # fmt: skip
        into_knob = {**DEEP, "depth": _a(1)}
        for items, kinds, words in (
            ([ROD, _turned("side", profile=LIP)], ("unable",),
             "its foot's rim touching the side where its foot has no height"),
            ([DOME, _turned(), _round("fillet", "bottom", 0.4)], ("fault",),
             "r stands on d's surface, its foot carried into it, so its base has no edges"),
            ([DOME, _turned(), {**SHELL, "of": "r", "thickness": _a(0.5)}], ("unable",),
             "Forge hollows blocks, cylinders, cones and balls for now, not a revolution"),
            ([ROD, _turned("side", profile=WIDE)], ("fault",), "r (30 mm across) is as wide as the round side it is on"),
            ([DOME, _turned(profile=KNOB), into_knob], ("unable",), "its faces take nothing"),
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
        # On the dome at latitude 50, 30 degrees round, its axis out along the radius there. 1 out of the dome: within
        # its disc, 4 in radius, not 4.5 off its axis; 4 out: within its hub, 2 in radius, not 3 off it. Off its axis
        # southward (any way would do).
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
        made = build_plan(plan(_confirmed(CASES["a flange on a dome"])))
        assert made.result is not None
        view = ViewProxy(BrepView(made.result.shape))
        asked = ((1.0, (-3.5, 0.0, 3.5), (-4.5, 4.5)), (4.0, (-1.5, 1.5), (-3.0, 3.0)))
        for up, inside, outside in asked:
            with self.subTest(up):
                probes = [[point[i] + up * out[i] + x * south[i] for i in range(3)] for x in (*inside, *outside)]
                self.assertEqual(list(view.classify(np.array(probes))), [Side.IN] * len(inside) + [Side.OUT] * len(outside))

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a flange on a dome", "a ring round a rod", "a flange on a cone"):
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
        flange = ("flange", (("rb", 0.0), ("R", 4.0), ("t", 1.5), ("rh", 2.0), ("h", 5.0)))
        ring = ("flange", (("rb", 1.0), ("R", 4.0), ("t", 1.5), ("rh", 2.5), ("h", 5.0)))
        pulley = ("pulley", (("rb", 1.0), ("R", 4.0), ("g", 0.8), ("h", 5.0)))

        def on(face: str, angle: float, outline: Any = flange, pattern: Any = None) -> Any:
            place, latitude = ({}, 50.0) if face == "surface" else ({"z": Position("centred")}, None)
            return Feature("i0", "revolution", {}, ("body", face), None, {}, None, place, angle, pattern,
                           outline=outline, latitude=latitude)  # fmt: skip

        return [(dome, on("surface", 30.0)), (dome, on("surface", 30.0, ring)), (dome, on("surface", 200.0, pulley)),
                (dome, on("surface", 10.0, pattern=Pattern("circle", {}, {"count": 3}))), (cone, on("side", 30.0)),
                (cone, on("side", 100.0, ring)), (rod, on("side", 30.0)), (rod, on("side", 120.0, ring)),
                (rod, on("side", 0.0, pattern=Pattern("circle", {}, {"count": 4}))), (tube, on("side", 45.0))]  # fmt: skip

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

    def test_a_boss_now_and_then(self) -> None:
        from forge_eval.generator import Feature, _as_revolution

        boss = Feature("i0", "boss", {"diameter": 10.0, "height": 6.0}, ("body", "side"))
        flange = _as_revolution(boss, 0.7)
        ring = _as_revolution(boss, 0.9)
        assert flange is not None and ring is not None
        self.assertEqual((flange.kind, flange.sizes, flange.outline),
                         ("revolution", {}, ("flange", (("rb", 0.0), ("R", 5.0), ("t", 2.0), ("rh", 2.5), ("h", 6.0)))))
        self.assertEqual(dict(ring.outline[1])["rb"] if ring.outline else None, 1.25)
        small = Feature("i0", "boss", {"diameter": 6.0, "height": 6.0}, ("body", "side"))  # no room for a bore
        ringless = _as_revolution(small, 0.9)
        self.assertEqual(dict(ringless.outline[1])["rb"] if ringless and ringless.outline else None, 0.0)
        post = Feature("i0", "post", {"length": 6.0, "width": 3.0, "height": 4.0}, ("body", "side"))
        self.assertEqual([_as_revolution(boss, 0.5), _as_revolution(post, 0.9)], [None, None])


if __name__ == "__main__":
    unittest.main()

"""V2: a rib or a tab on a ball's or a dome's surface and on a cone's side (V2-stage4b-0c.md 3.5, revision 28, step 4's
twenty-ninth part; rib.md, tab.md; place.md, "On a ball's surface", "On a cone's side").

A dome 50 across, or a cone 50 across its base, 20 at its top and 40 long: a rib 10 long, 2 thick and 4 tall ``along``
the dome's pole's axis, z (along its meridian), or x (round its pole); a tab 8 wide, 2 thick and 6 long, its
``thickness_along`` z or y, its end square or round; on the dome at latitude 50, 30 degrees round, on the cone halfway
along it: a fin up its slope, a rib round it, four fins round it, a tab, a round-ended tab. Each stands as a post there
does, placed as at the ball's pole (the cone's frame axis at or below its angle), its foot carried into the ball (the
cone) and following its curve, then moved; what it runs along named by its copy's own axes there.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE); a hole into a rib's far face too.
- **It runs where it says:** built, the part is material 4.5 along the way
  a rib runs from its point and 2 out, and air as far the other way; a
  tab's is air 1.5 along its thickness and material along its width, the
  ways worked out by hand.
- **Said:** ``u`` names a flat face's own axis, not a ball's.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a rib along a dome's meridian or round it, a
  tab on a dome, a fin up a cone's slope and a tab round it: as its own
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

BRIEF = number_words("A dome or a cone with a rib or a tab on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}


def _place(on: str, angle: float, count: int | None) -> dict[str, Any]:
    found: dict[str, Any] = ({"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface"
                             else {"angle": _a(angle, "deg"), "z": MIDDLE})  # fmt: skip
    if count is not None:
        found["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    return found


def _rib(along: str, on: str = "surface", angle: float = 30.0, count: int | None = None) -> dict[str, Any]:
    found = {"id": "r", "kind": "rib", "words": [0], "length": _a(10), "thickness": _a(2), "height": _a(4),
             "along": {"choose": along, "from": {"assumed": "so"}}, "on": {"item": "d", "face": on},
             "place": _place(on, angle, count)}  # fmt: skip
    if count is not None:
        found["count"] = {"count": count, "from": {"assumed": "evenly"}}
    return found


def _tab(thin: str, end: str = "square", on: str = "surface", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "tab", "words": [0], "width": _a(8), "thickness": _a(2), "length": _a(6),
            "thickness_along": {"choose": thin, "from": {"assumed": "so"}}, "end": {"choose": end, "from": {"assumed": "so"}},
            "on": {"item": "d", "face": on}, "place": _place(on, angle, None)}  # fmt: skip


INTO_FAR = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1.5), "depth": _a(2), "on": {"item": "r", "face": "+z"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip

CASES: dict[str, list[dict[str, Any]]] = {
    "a rib along a dome's meridian": [DOME, _rib("z")],
    "a rib round its pole": [DOME, _rib("x")],
    "a tab, its thickness along its meridian": [DOME, _tab("z")],
    "a tab, its thickness round its pole": [DOME, _tab("y")],
    "a round-ended tab on the dome": [DOME, _tab("z", "round")],
    "a hole into a rib's far face": [DOME, _rib("z"), INTO_FAR],
    "a fin up a cone's slope": [CONE, _rib("z", "side")],
    "a rib round a cone": [CONE, _rib("x", "side", 130.0)],
    "four fins round a cone": [CONE, _rib("z", "side", 10.0, 4)],
    "a tab on a cone": [CONE, _tab("x", on="side", angle=200.0)],
    "a round-ended tab on a cone": [CONE, _tab("z", "round", "side", 300.0)],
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
        said = [(p.kind, p.message) for p in _report([DOME, _rib("u")]).problems]
        self.assertTrue(any(k == "fault" and "u and v name a flat face's own axes" in m for k, m in said), said)


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    report = _report(items)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


def _ways(name: str) -> tuple[list[float], list[float], list[float], list[float]]:
    """Its point, its way out, and the ways it runs and across it, by hand: on the dome at latitude 50, 30 degrees round
    (east and north there); on the cone halfway along it, its normal leaning towards the top by its half angle (round it
    and up its slope)."""
    c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    if "cone" not in name:
        c50, s50 = math.cos(math.radians(50.0)), math.sin(math.radians(50.0))
        out = [c50 * c30, c50 * s30, s50]
        east, north = [-s30, c30, 0.0], [-s50 * c30, -s50 * s30, c50]
        return [25.0 * x for x in out], out, *((north, east) if "meridian" in name else (east, north))
    c130, s130 = math.cos(math.radians(130.0)), math.sin(math.radians(130.0))
    radial = [c130, s130, 0.0] if "round" in name else [c30, s30, 0.0]
    k = -15.0 / 40.0
    q = math.sqrt(1.0 + k * k)
    normal = [radial[0] / q, radial[1] / q, -k / q]
    up = [k * radial[0] / q, k * radial[1] / q, 1.0 / q]
    round_ = [-radial[1], radial[0], 0.0]
    point = [17.5 * radial[0], 17.5 * radial[1], 20.0]
    return point, normal, *((round_, up) if "round" in name else (up, round_))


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

    def test_it_runs_where_it_says(self) -> None:
        # A rib 10 long and 2 thick: material 4.5 along its run, air 4.5 across it, 2 out of the surface. A tab 8 wide
        # and 2 thick: air 1.5 along its thickness, material 3.5 along its width.
        import numpy as np
        from forge_checks.view import Side, ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        for name, (along, across) in (("a rib along a dome's meridian", (4.5, 4.5)), ("a rib round its pole", (4.5, 4.5)),
                                      ("a fin up a cone's slope", (4.5, 4.5)), ("a rib round a cone", (4.5, 4.5))):  # fmt: skip
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name])))
                assert made.result is not None
                view = ViewProxy(BrepView(made.result.shape))
                point, out, runs, other = _ways(name)
                probes = [[point[i] + along * runs[i] + 2.0 * out[i] for i in range(3)],
                          [point[i] + across * other[i] + 2.0 * out[i] for i in range(3)]]  # fmt: skip
                self.assertEqual(list(view.classify(np.array(probes))), [Side.IN, Side.OUT])
        for name in ("a tab, its thickness along its meridian", "a tab, its thickness round its pole"):
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name])))
                assert made.result is not None
                view = ViewProxy(BrepView(made.result.shape))
                point, out, thin, wide = _ways(name.replace("round its pole", "round"))
                probes = [[point[i] + 1.5 * thin[i] + 2.0 * out[i] for i in range(3)],
                          [point[i] + 3.5 * wide[i] + 2.0 * out[i] for i in range(3)]]  # fmt: skip
                self.assertEqual(list(view.classify(np.array(probes))), [Side.OUT, Side.IN])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a rib round its pole", "four fins round a cone", "a round-ended tab on the dome"):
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

        def rib(along: str, on: str = "surface", pattern: Any = None) -> Any:
            place, latitude = ({}, 50.0) if on == "surface" else ({"z": Position("offset", 2.0)}, None)
            return Feature("i0", "rib", {"length": 8.0, "thickness": 2.0, "height": 4.0}, ("body", on), None,
                           {"along": along}, None, place, 30.0, pattern, latitude=latitude)  # fmt: skip

        def tab(thin: str, on: str = "surface") -> Any:
            place, latitude = ({}, 50.0) if on == "surface" else ({"z": Position("offset", 2.0)}, None)
            return Feature("i0", "tab", {"width": 6.0, "thickness": 2.0, "length": 5.0}, ("body", on), None,
                           {"thickness_along": thin, "end": "square"}, None, place, 200.0, latitude=latitude)  # fmt: skip

        return [(dome, rib("z")), (dome, rib("x")), (dome, tab("y")), (cone, rib("z", "side")),
                (cone, rib("z", "side", Pattern("circle", {}, {"count": 4}))), (cone, tab("x", "side"))]  # fmt: skip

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

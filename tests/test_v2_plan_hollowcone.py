"""V2: on a hollowed cone's side (V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-fifth part; place.md, "On a
cone's side"; shell.md, "cone").

A cone 50 across its base, 20 at its top and 40 long, hollowed 3 thick (its ends closed, or both open): its wall is the
material under what is cut into its side, which goes only where all of it is over the hollow. A hole 4 across right
through halfway along it, 30 degrees round, goes into the hollow all across: its lines in the plane through its point
and the axis meet the hollow's side 3 in (it is parallel to the cone's), off it a little more, the most on its rim
(found here by hand, by halving along each of a thousand lines round it). A hole 2 deep stays in the wall; a pocket 8
by 6 right through, or 2 deep; a circle of three holes; a boss 10 across and 5 tall, a hole 3 across right through its
far face on its axis, its height and on into the hollow.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as worked out by hand.
- **Said:** near an end, where it would meet that end's wall before the
  hollow, it waits; deeper than the wall is asked about.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; a millimetre short of through, it fails it.
- **Its end touching the hollow:** a hole 1.6 across right through a
  boss's far face on a hollowed cone (a fuzz's part 136), cut to just
  where it is in the hollow all across, its end touching it at its rim:
  OpenCascade's cut so removed nothing, which is refused, and its tool is
  carried past its end into the hollow's air, where that stretch is in it.
- **The generator draws it:** on a hollowed cone, closed or open at its
  top, a hole or a pocket blind or right through, a circle of holes, a
  boss and a hole right through its far face, as its own shape, where the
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

BRIEF = number_words("A hollow cone with holes in its side.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}


def _shell(*opened: str) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3),
            "open": {"faces": list(opened), "from": {"assumed": "so"}}}  # fmt: skip


def _hole(depth: Any, angle: float = 30.0, along: float | None = None, diameter: float = 4.0,
          count: int | None = None) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(diameter), "depth": depth,
                             "on": {"item": "d", "face": "side"},
                             "place": {"angle": _a(angle, "deg"),
                                       "z": MIDDLE if along is None else {"offset": _a(along)}}}  # fmt: skip
    if count is not None:
        many = {"count": count, "from": {"assumed": "evenly"}}
        found["place"]["pattern"] = {"circle": {"count": many}}
        found["count"] = many
    return found


def _pocket(depth: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "pocket", "words": [0], "shape": {"choose": "rectangle", "from": {"assumed": "so"}},
            "length": _a(8), "width": _a(6), "corner_radius": _a(1), "depth": depth, "on": {"item": "d", "face": "side"},
            "place": {"angle": _a(30, "deg"), "z": MIDDLE}}  # fmt: skip


BOSS = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(10), "height": _a(5), "on": {"item": "d", "face": "side"},
        "place": {"angle": _a(40, "deg"), "z": MIDDLE}}  # fmt: skip
FAR = {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": THROUGH, "on": {"item": "b", "face": "+end"},
       "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _by_hand(radius: float) -> float:
    """How far a cut ``radius`` round along the normal halfway along the cone goes into its hollow all across: along
    each of a thousand lines round its rim, where it first comes into the hollow (a cone of its own 3 in, square to the
    side, from the +end's wall to the -end's), found by halving; the most of those."""
    k = (10.0 - 25.0) / 40.0
    q = math.sqrt(1.0 + k * k)
    c, s = 1.0 / q, k / q
    z0, r0 = 20.0, 25.0 + k * 20.0  # its point, at 0 degrees round, in the cone's own axes (x out, z up)
    point, inward, round_, up = (r0, 0.0, z0), (-c, 0.0, s), (0.0, 1.0, 0.0), (s, 0.0, c)

    def hollow(p: list[float]) -> bool:
        return 3.0 <= p[2] <= 37.0 and math.hypot(p[0], p[1]) <= 25.0 + k * p[2] - 3.0 * q

    most = 0.0
    for n in range(1000):
        a = 2.0 * math.pi * n / 1000
        on = [point[i] + radius * (math.cos(a) * round_[i] + math.sin(a) * up[i]) for i in range(3)]
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if hollow([on[i] + mid * inward[i] for i in range(3)]) else (mid, hi)
        most = max(most, hi)
    return most


#: Each part, and how deep its hole or pocket goes (None: right through into the hollow, worked out by hand below).
CASES: dict[str, tuple[list[dict[str, Any]], float | None]] = {
    "right through at 30": ([CONE, _shell(), _hole(THROUGH)], None),
    "right through at 200, its ends open": ([CONE, _shell("+end", "-end"), _hole(THROUGH, 200.0)], None),
    "2 deep": ([CONE, _shell(), _hole(_a(2))], 2.0),
    "three, 2 deep": ([CONE, _shell(), _hole(_a(2), 0.0, None, 3.0, 3)], 2.0),
    "a pocket right through": ([CONE, _shell(), _pocket(THROUGH)], None),
    "a pocket 2 deep": ([CONE, _shell(), _pocket(_a(2))], 2.0),
    "right through a boss's far face": ([CONE, _shell(), BOSS, FAR], None),
}
#: How far each right through goes from the side (the boss's far face: its height more), by hand.
REACHES = {"right through at 30": 2.0, "right through at 200, its ends open": 2.0,
           "a pocket right through": 1.0 + math.sqrt(13.0), "right through a boss's far face": 1.5}  # fmt: skip


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        hand = {name: _by_hand(r) + (5.0 if "boss" in name else 0.0) for name, r in REACHES.items()}
        self.assertAlmostEqual(_by_hand(0.0), 3.0, places=9)  # on its axis, the wall
        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                expected = deep if deep is not None else hand[name]
                for copy_, judged_copy in zip(report.layout.instances["h"], judged.copies["h"], strict=True):
                    assert judged_copy.span is not None
                    self.assertAlmostEqual(judged_copy.span[1], expected, places=5)
                    if copy_.depth is not None:
                        self.assertAlmostEqual(copy_.depth, judged_copy.span[1], places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_what_is_said(self) -> None:
        for items, kinds, words in (
            ([CONE, _shell(), _hole(THROUGH, along=17.0)], ("unable",), "would meet an end's wall before its hollow"),
            ([CONE, _shell(), _hole(_a(3.5))], ("question", "fault"), "3.5 mm deep in 3 mm of material"),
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

        for name, (items, _) in CASES.items():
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

        for name in ("right through at 30", "right through a boss's far face"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_millimetre_short_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.hole as plan_hole
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        real = plan_hole._cut_depth

        def short(*args: Any) -> float:  # built a millimetre short of through: on the boss's far face
            return float(real(*args)) - 1.0

        def short_here(item: Any, copy_: Any, layout: Any) -> float | None:  # on the cone's side
            return None if copy_.depth is None else copy_.depth - 1.0

        for name in ("right through at 30", "right through a boss's far face"):
            with self.subTest(name), mock.patch.object(plan_hole, "_cut_depth", short), \
                    mock.patch.object(plan_hole, "cut_depth", short_here):  # fmt: skip
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


#: A fuzz of revision 28 step 4's newest parts, its part 136: a cone 68 across its base, 17 at its top and 26 long,
#: hollowed 3.5 thick, its base open; a boss 7.2 across and 2.3 tall at 250 degrees round, 7.5 below its middle; a hole
#: 1.6 across right through its far face, on into the hollow, to just where it is in it all across.
TOUCHING = [
    {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(68), "top_diameter": _a(17), "length": _a(26)},
    {**_shell("-end"), "thickness": _a(3.5)},
    {"id": "b", "kind": "boss", "words": [0], "diameter": _a(7.2), "height": _a(2.3), "on": {"item": "d", "face": "side"},
     "place": {"angle": _a(250, "deg"), "z": {"offset": _a(-7.5)}}},
    {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1.6), "depth": THROUGH, "on": {"item": "b", "face": "+end"},
     "place": {"u": MIDDLE, "v": MIDDLE}},
]  # fmt: skip


class ItsEndTouchingTheHollow(unittest.TestCase):
    """Cut to just where it is in the hollow all across, a hole's end touches the hollow at its rim: OpenCascade's cut
    of fuzzed part 136 so removed nothing. Its tool is carried past its end into the hollow's air (5.2) where that
    stretch is in the hollow (``in_hollow_past``), and a planned cut that removes nothing is refused."""

    def test_its_stretch_past_is_in_the_hollow(self) -> None:
        from forge_plan.items.plan._tools import CARRY
        from forge_spec.geometry import in_hollow_past

        report = _report(TOUCHING)
        self.assertEqual([p.message for p in report.problems], [])
        hole, boss = report.layout.instances["h"][0], report.layout.instances["b"][0]
        assert boss.host is not None and hole.depth is not None
        face = report.layout.faces[(boss.host[0], boss.host[1])][boss.host[2]]
        inward = (-hole.normal[0], -hole.normal[1], -hole.normal[2])
        self.assertTrue(in_hollow_past(face, hole.origin, inward, 0.8, hole.depth, CARRY))
        self.assertFalse(in_hollow_past(face, hole.origin, inward, 0.8, hole.depth - 0.05, 0.0))  # still in the wall
        self.assertFalse(in_hollow_past(face, hole.origin, inward, 0.8, hole.depth, 60.0))  # out past its far side

    @needs_occ
    def test_a_cut_that_removes_nothing_is_refused(self) -> None:
        from types import SimpleNamespace

        from forge_occ.errors import AfterCheckError
        from forge_occ.planned import _cuts_removed
        from forge_occ.products import SolidProduct

        missed = SolidProduct(None, None, notes=("removed nothing: the tools don't meet the body",))  # type: ignore[arg-type]
        result = SimpleNamespace(products={"h.cut": missed, "s.cut": SolidProduct(None, None)})  # type: ignore[arg-type]
        _cuts_removed(result, ["s.cut"], {"s.cut": "s"})  # type: ignore[arg-type]
        _cuts_removed(result, ["h.cut"], {})  # type: ignore[arg-type]  # a step no item owns: the plan's own
        with self.assertRaises(AfterCheckError) as caught:
            _cuts_removed(result, ["s.cut", "h.cut"], {"s.cut": "s", "h.cut": "h"})  # type: ignore[arg-type]
        self.assertEqual(caught.exception.detail.get("step"), "h.cut")

    @needs_occ
    def test_built_and_judged(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        confirmed = _confirmed(TOUCHING)
        built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
        self.assertIsNone(built.gap, built.refusals)
        self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
        self.assertEqual(failed, [])
        assert built.result is not None
        cut = next(t for t in built.result.traces if t.step == "h.cut")
        self.assertFalse(any(n.startswith("removed nothing") for n in cut.notes), cut.notes)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})

        def shell(*opened: str) -> Any:
            return Feature("i9", "shell", {"thickness": 3.0}, of="body", faces=opened)

        def hole(depth: float | None, angle: float = 30.0, diameter: float = 4.0, pattern: Any = None) -> Any:
            return Feature("i0", "hole", {"diameter": diameter}, ("body", "side"), depth, {}, None,
                           {"z": Position("offset", 2.0)}, angle, pattern)  # fmt: skip

        def pocket(depth: float | None) -> Any:
            return Feature("i0", "pocket", {"length": 8.0, "width": 6.0, "corner_radius": 1.0}, ("body", "side"), depth,
                           {"shape": "rectangle"}, None, {"z": Position("offset", 2.0)}, 30.0)  # fmt: skip

        boss = Feature("i0", "boss", {"diameter": 8.0, "height": 4.0}, ("body", "side"), None, {}, None,
                       {"z": Position("offset", 2.0)}, 40.0)  # fmt: skip
        far = Feature("i1", "hole", {"diameter": 3.0}, ("i0", "+end"), None, {}, None,
                      {"y": Position("centred"), "z": Position("centred")}, own_axes=("y", "z"))  # fmt: skip
        return [(cone, shell(), hole(None)), (cone, shell("+end"), hole(2.0, 200.0)), (cone, shell(), pocket(None)),
                (cone, shell(), pocket(2.0)), (cone, shell(), boss, far),
                (cone, shell(), hole(2.0, 0.0, 3.0, Pattern("circle", {}, {"count": 3})))]  # fmt: skip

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

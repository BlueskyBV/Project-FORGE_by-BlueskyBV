"""V2: a pocket on a ball's or a dome's surface (V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-third part;
pocket.md, "On a ball's surface"; place.md, "On a ball's surface").

A dome 50 across, a ball 40 across (free, or standing on a block 30 thick), or the dome hollowed 3 thick: a pocket 10
by 6, its corners rounded 1 (its outline reaching ``rho = 1 + sqrt(4^2 + 2^2)`` from its point), at latitude 50, 30
degrees round, 3 deep; a round one 8 across 3 deep at the dome's pole; a hexagonal one 8 across its flats 2 deep at
60. Right through: out of the dome's flat face, ``25 + rho cot 50``; across the free ball, 40; on through the block,
``20 + (30 + rho cos 50) / sin 50``; into the hollow, ``25 - sqrt(22^2 - rho^2)``. A hole 3 across into the floor of the
pocket 3 deep, 2 deep, or right through it and on out of the dome's flat face, ``-3 + 25 + 1.5 cot 50``.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as worked out by hand, its
  floor where it ends on a ball off the block's middle too; through the
  next face, as the preview finds it.
- **Said:** no deeper than the ball falls away under its corners is asked
  about; deeper than the material under it too; an extrusion there still
  waits.
- **Built and judged:** each passes its own spec's judge, its rim or its
  floor's edge rounded too, the second kernel agreeing; a millimetre
  short, it fails it.
- **The generator draws it:** a rectangular or round pocket on a dome, a
  ball standing on a block or a hollowed dome, blind or right through, one
  or a circle of three, a hole into its floor or right through it, a boss
  on it, as its own shape, where the solver places it; what stands on its
  floor shares the floor's axes, the part's for its way.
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

BRIEF = number_words("A ball or a dome with a pocket in it.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
BALL = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(40), "portion": {"choose": "whole", "from": {"assumed": "so"}}}
BLOCK = {"id": "k", "kind": "block", "words": [0], "length": _a(80), "width": _a(80), "height": _a(30)}
SEATED = {**BALL, "on": {"item": "k", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}
SHELL = {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3), "open": {"faces": [], "from": {"assumed": "so"}}}


def _pocket(latitude: float, depth: Any, shape: str = "rectangle", angle: float = 30.0, kind: str = "pocket",
            **sizes: Any) -> dict[str, Any]:  # fmt: skip
    if not sizes:
        sizes = ({"length": _a(10), "width": _a(6), "corner_radius": _a(1)} if shape == "rectangle"
                 else {"diameter": _a(8)} if shape == "circle" else {"across_flats": _a(8)})  # fmt: skip
    return {"id": "p", "kind": kind, "words": [0], "shape": {"choose": shape, "from": {"assumed": "so"}}, **sizes,
            "depth": depth, "on": {"item": "d", "face": "surface"},
            "place": {"latitude": _a(latitude, "deg"), "angle": _a(angle, "deg")}}  # fmt: skip


def _into(depth: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": depth, "on": {"item": "p", "face": "bottom"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


RHO = 1.0 + math.sqrt(20.0)  # how far the pocket 10 by 6, its corners rounded 1, reaches from its point
COT50 = math.cos(math.radians(50.0)) / math.sin(math.radians(50.0))

#: Each part, the item its last is, and how deep that goes (from the surface, or from the pocket's floor).
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "3 deep in a dome at 50": ([DOME, _pocket(50.0, _a(3))], 3.0),
    "round, 3 deep at the dome's pole": ([DOME, _pocket(90.0, _a(3), "circle", 0.0)], 3.0),
    "hexagonal, 2 deep at 60": ([DOME, _pocket(60.0, _a(2), "hexagon", 0.0)], 2.0),
    "right through a dome at 50": ([DOME, _pocket(50.0, THROUGH)], 25.0 + RHO * COT50),
    "right through a free ball at -30": ([BALL, _pocket(-30.0, THROUGH)], 40.0),
    "4 deep in a free ball at -30": ([BALL, _pocket(-30.0, _a(4), angle=200.0)], 4.0),
    "right through a ball standing on a block": (
        [BLOCK, SEATED, _pocket(50.0, THROUGH)],
        20.0 + (30.0 + RHO * math.cos(math.radians(50.0))) / math.sin(math.radians(50.0))),
    "right through a hollowed dome": ([DOME, SHELL, _pocket(50.0, THROUGH)], 25.0 - math.sqrt(22.0 * 22.0 - RHO * RHO)),
    "2 deep in a hollowed dome": ([DOME, SHELL, _pocket(50.0, _a(2))], 2.0),
    "a hole 2 into its floor": ([DOME, _pocket(50.0, _a(3)), _into(_a(2))], 2.0),
    "a hole 2 into a hexagonal one's floor": ([DOME, _pocket(60.0, _a(2), "hexagon", 0.0), _into(_a(1))], 1.0),
    "a hole 2 into its floor, on a ball off the block's middle": (
        [BLOCK, {**SEATED, "place": {"x": {"offset": _a(15)}, "y": {"offset": _a(-10)}}}, _pocket(50.0, _a(3)),
         _into(_a(2))], 2.0),
    "a hole right through its floor": ([DOME, _pocket(50.0, _a(3)), _into(THROUGH)], -3.0 + 25.0 + 1.5 * COT50),
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                last = items[-1]["id"]
                for copy_, judged_copy in zip(report.layout.instances[last], judged.copies[last], strict=True):
                    assert judged_copy.span is not None
                    self.assertAlmostEqual(judged_copy.span[1], deep, places=9)
                    if copy_.depth is not None:
                        self.assertAlmostEqual(copy_.depth, deep, places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_its_floor_is_where_it_ends(self) -> None:
        # The hole into its floor starts 3 in from the plane touching the dome at the pocket's point, on its axis.
        report = _report(CASES["a hole 2 into its floor"][0])
        (pocket,), (hole,) = report.layout.instances["p"], report.layout.instances["h"]
        self.assertAlmostEqual(math.dist(pocket.origin, hole.origin), 3.0, places=9)
        self.assertAlmostEqual(sum(a * b for a, b in zip(pocket.normal, hole.normal, strict=True)), 1.0, places=9)

    def test_what_stands_on_its_floor(self) -> None:
        # Its floor is named along the part's axes for its way (+z: x, then y), as every face facing that way is, so
        # what stands on it shares them: the pocket's length round the pole, east at the pole (y), its second.
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        boss = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(3), "height": _a(2),
                "on": {"item": "p", "face": "bottom"}, "place": {"x": MIDDLE, "y": MIDDLE}}  # fmt: skip
        report = _report([DOME, _pocket(90.0, _a(3), angle=0.0), boss])
        self.assertEqual([p.message for p in report.problems], [])
        floor = report.layout.faces[("p", 0)]["bottom"]
        self.assertEqual((floor.axes, floor.half), (("x", "y"), (3.0, 5.0)))
        self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_what_is_said(self) -> None:
        square = [{"line_to": [2.0, -2.0]}, {"line_to": [2.0, 2.0]}, {"line_to": [-2.0, 2.0]}, {"line_to": [-2.0, -2.0]}]
        pushed = {"id": "b", "kind": "extrusion", "words": [0], "length": _a(3),
                  "profile": {"start": [-2.0, -2.0], "segments": square, "from": {"assumed": "so"}},
                  "on": {"item": "d", "face": "surface"}, "place": {"latitude": _a(50, "deg"), "angle": _a(30, "deg")}}  # fmt: skip
        # Asked (resting on an assumed value, the writer's to choose: a fault), or waiting.
        for items, kinds, words in (
            ([DOME, _pocket(50.0, _a(0.5))], ("question", "fault"), "is no deeper than d's surface falls away"),
            ([DOME, _pocket(50.0, _a(25))], ("question", "fault"), "25 mm deep in 20.4083 mm of material"),
            ([DOME, pushed], ("unable",), "blocks, cylinders, tubes, cones and balls; not an extrusion"),
        ):  # fmt: skip
            with self.subTest(words):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k in kinds and words in m for k, m in said), said)


@needs_occ
class ThroughTheNextFace(unittest.TestCase):
    def test_as_the_preview_finds_it(self) -> None:
        # Out of the dome's flat face as its outline goes, its width along its meridian: ``25 + 3 cot 50``, short of a
        # disc of its reach; into a hollowed one's hollow as right through.
        from forge_checks.place import compare_layouts, place
        from forge_occ.resolve import resolve_draft
        from forge_spec.placement import solve

        nxt = {"through_next": True, "from": {"assumed": "through to the next face"}}
        for items, deep in (([DOME, _pocket(50.0, nxt)], 25.0 + 3.0 * COT50),
                            ([DOME, SHELL, _pocket(50.0, nxt)], 25.0 - math.sqrt(22.0 * 22.0 - RHO * RHO))):  # fmt: skip
            with self.subTest(len(items)):
                found = draft("d", copy.deepcopy(items))
                found["schema_version"] = "1.16"
                resolved = resolve_draft(found).draft
                self.assertAlmostEqual(resolved["items"][-1]["depth"]["reaches"], deep, places=5)
                report = check_draft(BRIEF, read_answer(resolved), strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                (judged,) = place(report.spec).copies["p"]
                assert judged.span is not None
                self.assertAlmostEqual(judged.span[1], deep, places=5)
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())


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

    def test_its_edges_rounded(self) -> None:
        # Its rim, a curve on the ball, held to the band round it; its floor's edge round its outline on its flat
        # floor, found as at the pole and moved with it (edges.md).
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        def edge(which: str, kind: str = "fillet", size: float = 0.5) -> dict[str, Any]:
            return {"id": "e", "kind": kind, "words": [0], ("radius" if kind == "fillet" else "size"): _a(size),
                    "edges": {"of": "p", "which": which}}  # fmt: skip

        for which, kind, size in (("top", "fillet", 0.5), ("bottom", "fillet", 0.5), ("top", "chamfer", 0.4)):
            with self.subTest(which=which, kind=kind):
                confirmed = _confirmed([DOME, _pocket(50.0, _a(3)), edge(which, kind, size)])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("3 deep in a dome at 50", "right through a hollowed dome"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_millimetre_short_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan._tools as tools
        import forge_plan.items.plan.pocket as plan_pocket
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        real = tools._cut_depth

        def short(*args: Any) -> float:  # built a millimetre short
            return float(real(*args)) - 1.0

        # Right through a dome, it goes on until its outline's farthest reach is out of the flat face all round its
        # axis: its narrower width along its meridian is out a little before, so a millimetre short is the same.
        for name in ("3 deep in a dome at 50", "round, 3 deep at the dome's pole", "right through a hollowed dome"):
            with self.subTest(name), mock.patch.object(tools, "_cut_depth", short), \
                    mock.patch.object(plan_pocket, "_cut_depth", short):  # fmt: skip
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        dome = Feature("body", "sphere", {"diameter": 50.0}, choices={"portion": "upper_half"})
        block = Feature("body", "block", {"length": 80.0, "width": 80.0, "height": 30.0})
        seated = Feature("s", "sphere", {"diameter": 40.0}, ("body", "+z"), choices={"portion": "whole"})
        shell = Feature("i9", "shell", {"thickness": 3.0}, of="body", faces=())

        def pocket(latitude: float, depth: float | None, host: str = "body", shape: str = "rectangle",
                   pattern: Any = None) -> Any:  # fmt: skip
            sizes = {"length": 10.0, "width": 6.0, "corner_radius": 1.0} if shape == "rectangle" else {"diameter": 8.0}
            return Feature("i0", "pocket", sizes, (host, "surface"), depth, {"shape": shape}, None, {}, 30.0, pattern,
                           latitude=latitude)  # fmt: skip

        def on_floor(kind: str, depth: float | None = None) -> Any:  # on its floor, named along the part's axes there
            sizes = {"diameter": 2.0} if kind == "hole" else {"diameter": 3.0, "height": 2.0}
            return Feature("i1", kind, sizes, ("i0", "bottom"), depth, {}, None,
                           {"x": Position("centred"), "y": Position("centred")}, own_axes=("x", "y"))  # fmt: skip

        return [(dome, pocket(50.0, 3.0)), (dome, pocket(90.0, 3.0, shape="circle")), (dome, pocket(50.0, None)),
                (block, seated, pocket(50.0, None, "s")), (dome, shell, pocket(50.0, None)),
                (dome, shell, pocket(60.0, 2.0)), (dome, pocket(60.0, 2.5, pattern=Pattern("circle", {}, {"count": 3}))),
                (dome, pocket(50.0, 3.0), on_floor("hole", 2.0)), (dome, pocket(50.0, 3.0), on_floor("hole")),
                (dome, pocket(50.0, 3.0), on_floor("boss"))]  # fmt: skip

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

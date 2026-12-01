"""V2: a pocket on a cone's side (V2-stage4b-0c.md 3.5, revision 28, step 4's twenty-fourth part; pocket.md, "On a
cone's side"; place.md, "On a cone's side").

A cone 50 across its base, 20 at its top and 40 long (or 36, 12 and 36, standing on a block 12 thick): a pocket 8 by 6,
its corners rounded 1 (its outline reaching ``rho = 1 + sqrt(3^2 + 2^2)`` from its point), halfway along it, 30 degrees
round, 3 deep; at 0 and 135 degrees; a round one 6 across at 200; a hexagonal one 6 across its flats at 60; a circle of
three round ones. Right through: as a hole ``rho`` round goes (``ConeFace.through``); on the standing cone, on through
its foot and the block. A hole 3 across into the floor of the pocket 3 deep, 2 deep, or right through it and on through
the cone, ``-3`` and as a hole 1.5 round there goes.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (it was UNABLE), as deep as worked out by hand; through
  the next face, as the preview finds it.
- **Said:** no deeper than the side falls away under its edges round it
  is asked about; deeper than the material under it too; an extrusion
  there still waits.
- **Built and judged:** each passes its own spec's judge, its rim or its
  floor's edge rounded too, the second kernel agreeing; a millimetre
  short, it fails it.
- **The generator draws it:** a rectangular or round pocket on a cone, or
  one standing on a block, blind or right through, one or a circle of
  three, a hole into its floor or right through it, a boss on it, as its
  own shape, where the solver places it.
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

BRIEF = number_words("A cone with a pocket in its side.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}
NEXT = {"through_next": True, "from": {"assumed": "through to the next face"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
BLOCK = {"id": "k", "kind": "block", "words": [0], "length": _a(100), "width": _a(80), "height": _a(12)}
STANDING = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(36), "top_diameter": _a(12), "length": _a(36),
            "on": {"item": "k", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}  # fmt: skip


def _pocket(depth: Any, angle: float = 30.0, shape: str = "rectangle", along: float | None = None,
            **sizes: Any) -> dict[str, Any]:  # fmt: skip
    if not sizes:
        sizes = ({"length": _a(8), "width": _a(6), "corner_radius": _a(1)} if shape == "rectangle"
                 else {"diameter": _a(6)} if shape == "circle" else {"across_flats": _a(6)})  # fmt: skip
    place: dict[str, Any] = {"angle": _a(angle, "deg"), "z": MIDDLE if along is None else {"offset": _a(along)}}
    return {"id": "p", "kind": "pocket", "words": [0], "shape": {"choose": shape, "from": {"assumed": "so"}}, **sizes,
            "depth": depth, "on": {"item": "d", "face": "side"}, "place": place}  # fmt: skip


def _into(depth: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(3), "depth": depth, "on": {"item": "p", "face": "bottom"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _three() -> dict[str, Any]:
    many = {"count": 3, "from": {"assumed": "evenly"}}
    found = _pocket(_a(3), 0.0, "circle")
    found["place"]["pattern"] = {"circle": {"count": many}}
    found["count"] = many
    return found


RHO = 1.0 + math.sqrt(13.0)  # how far the pocket 8 by 6, its corners rounded 1, reaches from its point


def _through(radius: float) -> float:
    """Right through the cone 50 / 20 / 40 halfway along it, ``radius`` round (``ConeFace.through``)."""
    from forge_spec.geometry import ConeFace

    return ConeFace("side", "z", (0.0, 0.0, 0.0), 40.0, 25.0, 10.0).through(0.0, radius)[0]


#: Each part, and how deep its last item goes (from the side, or from the pocket's floor; None: as the judge finds).
CASES: dict[str, tuple[list[dict[str, Any]], float | None]] = {
    "3 deep at 30": ([CONE, _pocket(_a(3))], 3.0),
    "3 deep at 0": ([CONE, _pocket(_a(3), 0.0)], 3.0),
    "3 deep at 135": ([CONE, _pocket(_a(3), 135.0)], 3.0),
    "round, 3 deep at 200": ([CONE, _pocket(_a(3), 200.0, "circle")], 3.0),
    "hexagonal, 2 deep at 60": ([CONE, _pocket(_a(2), 60.0, "hexagon")], 2.0),
    "three round ones": ([CONE, _three()], 3.0),
    "right through at 30": ([CONE, _pocket(THROUGH)], None),
    "right through a cone standing on a block": (
        [BLOCK, STANDING, _pocket(THROUGH, along=-12.0, length=_a(6), width=_a(4), corner_radius=_a(1))], None),
    "a hole 2 into its floor": ([CONE, _pocket(_a(3)), _into(_a(2))], 2.0),
    "a hole right through its floor": ([CONE, _pocket(_a(3)), _into(THROUGH)], None),
}


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        self.assertAlmostEqual(RHO, 4.605551275463989, places=12)
        by_hand = {"right through at 30": _through(RHO), "a hole right through its floor": -3.0 + _through(1.5)}
        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                judged = place(report.spec)
                last = items[-1]["id"]
                expected = deep if deep is not None else by_hand.get(name)
                for copy_, judged_copy in zip(report.layout.instances[last], judged.copies[last], strict=True):
                    assert judged_copy.span is not None
                    if expected is not None:
                        self.assertAlmostEqual(judged_copy.span[1], expected, places=9)
                    if copy_.depth is not None:
                        self.assertAlmostEqual(copy_.depth, judged_copy.span[1], places=9)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    def test_its_floor_is_where_it_ends(self) -> None:
        # The hole into its floor starts 3 in from the plane touching the cone along its slope at the pocket's point.
        report = _report(CASES["a hole 2 into its floor"][0])
        (pocket,), (hole,) = report.layout.instances["p"], report.layout.instances["h"]
        self.assertAlmostEqual(math.dist(pocket.origin, hole.origin), 3.0, places=9)
        self.assertAlmostEqual(sum(a * b for a, b in zip(pocket.normal, hole.normal, strict=True)), 1.0, places=9)

    def test_what_is_said(self) -> None:
        square = [{"line_to": [2.0, -2.0]}, {"line_to": [2.0, 2.0]}, {"line_to": [-2.0, 2.0]}, {"line_to": [-2.0, -2.0]}]
        pushed = {"id": "b", "kind": "extrusion", "words": [0], "length": _a(3),
                  "profile": {"start": [-2.0, -2.0], "segments": square, "from": {"assumed": "so"}},
                  "on": {"item": "d", "face": "side"}, "place": {"angle": _a(30, "deg"), "z": MIDDLE}}  # fmt: skip
        # Asked (resting on an assumed value, the writer's to choose: a fault), or waiting.
        for items, kinds, words in (
            ([CONE, _pocket(_a(0.3))], ("question", "fault"), "is no deeper than d's side falls away under its edges"),
            ([CONE, _pocket(_a(40))], ("question", "fault"), "40 mm deep in 39.4774 mm of material"),
            ([CONE, pushed], ("unable",), "blocks, cylinders, tubes, cones and balls; not an extrusion"),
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
class ThroughTheNextFace(unittest.TestCase):
    def test_as_the_preview_finds_it(self) -> None:
        # Out of the cone as its outline goes, along its own axes moved with it: the preview and the judge alike.
        from forge_checks.place import compare_layouts, place
        from forge_occ.resolve import resolve_draft
        from forge_spec.placement import solve

        found = draft("d", copy.deepcopy([CONE, _pocket(NEXT)]))
        found["schema_version"] = "1.16"
        resolved = resolve_draft(found).draft
        reaches = resolved["items"][-1]["depth"]["reaches"]
        report = check_draft(BRIEF, read_answer(resolved), strict=False)
        self.assertEqual([p.message for p in report.problems], [])
        (judged,) = place(report.spec).copies["p"]
        assert judged.span is not None
        self.assertAlmostEqual(judged.span[1], reaches, places=5)
        self.assertLessEqual(reaches, _through(RHO) + 1e-6)  # its outline is out before a disc of its reach is
        self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())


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
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        def edge(which: str, kind: str = "fillet", size: float = 0.5) -> dict[str, Any]:
            return {"id": "e", "kind": kind, "words": [0], ("radius" if kind == "fillet" else "size"): _a(size),
                    "edges": {"of": "p", "which": which}}  # fmt: skip

        for which, kind, size in (("top", "fillet", 0.5), ("bottom", "fillet", 0.5), ("top", "chamfer", 0.4)):
            with self.subTest(which=which, kind=kind):
                confirmed = _confirmed([CONE, _pocket(_a(3)), edge(which, kind, size)])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("3 deep at 30", "right through at 30"):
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

        for name in ("3 deep at 30", "round, 3 deep at 200"):
            with self.subTest(name), mock.patch.object(tools, "_cut_depth", short), \
                    mock.patch.object(plan_pocket, "_cut_depth", short):  # fmt: skip
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import Feature, Pattern, Position

        cone = Feature("body", "cone", {"base_diameter": 40.0, "top_diameter": 16.0, "length": 40.0})
        block = Feature("body", "block", {"length": 100.0, "width": 80.0, "height": 12.0})
        standing = Feature("s", "cone", {"base_diameter": 36.0, "top_diameter": 12.0, "length": 36.0}, ("body", "+z"))

        def pocket(depth: float | None, host: str = "body", shape: str = "rectangle", angle: float = 30.0,
                   along: float = 2.0, pattern: Any = None, **sizes: float) -> Any:  # fmt: skip
            sizes = sizes or ({"length": 8.0, "width": 6.0, "corner_radius": 1.0} if shape == "rectangle"
                              else {"diameter": 6.0})  # fmt: skip
            return Feature("i0", "pocket", sizes, (host, "side"), depth, {"shape": shape}, None,
                           {"z": Position("offset", along)}, angle, pattern)  # fmt: skip

        def on_floor(kind: str, depth: float | None = None) -> Any:  # on its floor, named along the part's axes there
            sizes = {"diameter": 2.0} if kind == "hole" else {"diameter": 3.0, "height": 2.0}
            return Feature("i1", kind, sizes, ("i0", "bottom"), depth, {}, None,
                           {"y": Position("centred"), "z": Position("centred")}, own_axes=("y", "z"))  # fmt: skip

        return [(cone, pocket(3.0)), (cone, pocket(3.0, shape="circle", angle=200.0)), (cone, pocket(None)),
                (block, standing, pocket(None, "s", along=-12.0, length=6.0, width=4.0, corner_radius=1.0)),
                (cone, pocket(2.5, angle=0.0, pattern=Pattern("circle", {}, {"count": 3}))),
                (cone, pocket(2.5, length=10.0, width=5.0)), (cone, pocket(3.0), on_floor("hole", 2.0)),
                (cone, pocket(3.0), on_floor("hole")), (cone, pocket(3.0), on_floor("boss"))]  # fmt: skip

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

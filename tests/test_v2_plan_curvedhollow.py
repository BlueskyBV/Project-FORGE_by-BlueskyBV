"""V2: a hollowed body standing round a side, on a ball's or a dome's surface and on a cone's side (V2-stage4b-0c.md
3.5, revision 28, step 4's thirty-sixth part; shell.md; place.md).

A dome 50 across, a cone 50 across its base, 20 at its top and 40 long, a rod 30 across and 60 long, or a tube 40
across with a 30 mm bore: a cylinder 8 across and 7 long, a block 8 by 6 by 6 or a cone 10 across its base, 6 at its
top and 7 long standing on it (on the dome at latitude 50, 30 degrees round, on the cone and round the rod halfway
along), hollowed 1 thick. It is hollowed as it stands on a flat face, its hollow's floor its wall above the plane
touching what it stands on at its point: what it stands on is under that plane all round, and its foot, carried below,
is solid.

- **Placed:** the solver and the judge each put each copy and its hollow
  where the other does (it was UNABLE); its far end open, round a rod at 90
  degrees, a block round a rod open at a side, in a tube's bore; its far
  face's material its wall alone, over the hollow.
- **Its hollow where it says:** built, the cup on the dome is air 4 out of
  the dome on its axis and material in its wall and its floor, the ways
  worked out by hand; a hole right through its far end comes out into its
  hollow (it had gone on through its floor and the dome), one through
  everything on through them.
- **Said:** its foot left open (it has none there); a ball or a dome
  hollowed there, its hollow below its foot's plane, waits; a hole into its
  far end deeper than its wall is asked about; nothing right through its
  floor (its inside takes things: test_v2_plan_curvedinside.py).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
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

BRIEF = number_words("A rod, a dome or a cone with a cup on it.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


DOME = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(50), "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}
CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(50), "top_diameter": _a(20), "length": _a(40)}
ROD = {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(30), "length": _a(60)}
TUBE = {"id": "d", "kind": "tube", "words": [0], "outer_diameter": _a(40), "inner_diameter": _a(30), "length": _a(40)}


def _place(on: str, angle: float) -> dict[str, Any]:
    return {"latitude": _a(50, "deg"), "angle": _a(angle, "deg")} if on == "surface" else {"angle": _a(angle, "deg"), "z": MIDDLE}


def _cup(on: str = "surface", angle: float = 30.0, d: float = 8.0, long: float = 7.0) -> dict[str, Any]:
    return {"id": "r", "kind": "cylinder", "words": [0], "diameter": _a(d), "length": _a(long),
            "on": {"item": "d", "face": on}, "place": _place(on, angle)}  # fmt: skip


def _box(on: str = "surface", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "block", "words": [0], "length": _a(8), "width": _a(6), "height": _a(6),
            "on": {"item": "d", "face": on}, "place": _place(on, angle)}  # fmt: skip


def _funnel(on: str = "surface", angle: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "cone", "words": [0], "base_diameter": _a(10), "top_diameter": _a(6), "length": _a(7),
            "on": {"item": "d", "face": on}, "place": _place(on, angle)}  # fmt: skip


def _shell(*opened: str) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": "r", "thickness": _a(1),
            "open": {"faces": list(opened), "from": {"assumed": "so"}}}  # fmt: skip


def _into(depth: float, face: str = "+end") -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(1), "depth": _a(depth), "on": {"item": "r", "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


THROUGH = {**_into(1.0), "depth": {"through": True, "from": {"assumed": "so"}}}
EVERYTHING = {**_into(1.0), "depth": {"through_all": True, "from": {"assumed": "so"}}}

CASES: dict[str, list[dict[str, Any]]] = {
    "a cup on a dome": [DOME, _cup(), _shell()],
    "a cup on a dome, open": [DOME, _cup(), _shell("+end")],
    "a cup round a rod": [ROD, _cup("side"), _shell()],
    "a cup round a rod at 90 degrees, open": [ROD, _cup("side", 90.0), _shell("+end")],
    "a cup on a cone": [CONE, _cup("side", 200.0), _shell()],
    "a box on a dome": [DOME, _box(), _shell()],
    "a box round a rod at 90 degrees, open at a side": [ROD, _box("side", 90.0), _shell("+z")],
    "a funnel on a dome": [DOME, _funnel(), _shell()],
    "a cup in a tube's bore": [TUBE, _cup("bore", 180.0, 4.0, 4.0), _shell()],
    "a hole into a cup's far end on a dome, into its wall": [DOME, _cup(), _shell(), _into(0.5)],
    "a hole right through a cup's far end on a dome, into its hollow": [DOME, _cup(), _shell(), THROUGH],
    "a hole through everything from a cup's far end on a dome": [DOME, _cup(), _shell(), EVERYTHING],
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

    def test_its_far_face_over_the_hollow(self) -> None:
        from forge_spec.placement import FlatFace, solve

        for name in ("a cup on a dome", "a cup round a rod", "a cup on a cone", "a box on a dome"):
            with self.subTest(name):
                faces = solve(_report(CASES[name]).spec).faces[("r", 0)]
                far = faces["+end"] if "+end" in faces else faces["+z"]
                assert isinstance(far, FlatFace)
                self.assertEqual(far.depth_below, 1.0)
                # Its inside takes things (revision 28, step 4's forty-sixth part: test_v2_plan_curvedinside.py).
                self.assertTrue(any(n.startswith("inner ") for n in faces))

    def test_what_is_said(self) -> None:
        ball = {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(8), "on": {"item": "d", "face": "surface"},
                "portion": {"choose": "whole", "from": {"assumed": "so"}}, "place": _place("surface", 30.0)}  # fmt: skip
        for items, kinds, words in (
            ([DOME, _cup(), _shell("-end")], ("fault",), "its foot carried into it: it has no -end to leave open"),
            ([DOME, _box(), _shell("-z")], ("fault",), "its foot carried into it: it has no -z to leave open"),
            ([DOME, ball, _shell()], ("unable",), "its hollow would reach below the plane touching what it stands on"),
            ([DOME, _cup(), _shell(), _into(3.0)], ("question", "fault"), "3 mm deep in 1 mm of material"),
            # Its inside takes things (test_v2_plan_curvedinside.py), but nothing right through its floor.
            ([DOME, _cup(), _shell(), {**_into(0.5, "inner -end"), "depth": {"through": True, "from": {"assumed": "so"}}}],
             ("unable",), "goes right through the floor of r"),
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

    def test_its_hollow_where_it_says(self) -> None:
        # On the dome at latitude 50, 30 degrees round, its axis out along the radius there: on its axis, 4 out of the
        # dome its hollow (from 1 to 6), 0.5 out its floor, 6.5 out its far end's wall; 3.5 off its axis 4 out, its
        # wall; 4.5 off it, air.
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
        made = build_plan(plan(_confirmed(CASES["a cup on a dome"])))
        assert made.result is not None
        view = ViewProxy(BrepView(made.result.shape))
        asked = (((4.0, 0.0), Side.OUT), ((0.5, 0.0), Side.IN), ((6.5, 0.0), Side.IN), ((4.0, 3.5), Side.IN),
                 ((4.0, 4.5), Side.OUT))  # fmt: skip
        probes = [[point[i] + up * out[i] + x * south[i] for i in range(3)] for (up, x), _ in asked]
        self.assertEqual(list(view.classify(np.array(probes))), [side for _, side in asked])
        # Right through its far end, into its hollow, as on a flat face (where it had gone on through its floor and
        # the dome, as through an unhollowed one's); through everything, on through them.
        on_axis = [[point[i] + up * out[i] for i in range(3)] for up in (6.5, 0.5, -2.0)]
        for name, sides in (("a hole right through a cup's far end on a dome, into its hollow", [Side.OUT, Side.IN, Side.IN]),
                            ("a hole through everything from a cup's far end on a dome", [Side.OUT] * 3)):  # fmt: skip
            with self.subTest(name):
                made = build_plan(plan(_confirmed(CASES[name])))
                assert made.result is not None
                found = ViewProxy(BrepView(made.result.shape)).classify(np.array(on_axis))
                self.assertEqual(list(found), sides)

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a cup on a dome", "a box on a dome", "a cup on a cone"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

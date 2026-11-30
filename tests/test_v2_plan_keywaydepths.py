"""V2: a keyway through the next face, through everything or up to a face (V2-stage4b-0c.md 3.5, revision 28, step 4;
slot.md, "Round a side").

A shaft 20 across, or a tube 30 across with a 20 mm bore, 60 long, a keyway 6 wide (4 into the solid shaft) and 20
long along its side 10 mm up from its middle: through the next face (into the tube's bore, until it is in it all
across: 15 - sqrt(100 - 9) in; across the shaft, 20), or through everything (on through the tube's far wall, 31 in);
a rod 12 across lying along x across a block 40 by 30 and 20 high, its axis 4 mm over the block's top, a keyway 4
wide and 16 long into its top down to 2 mm over the block's top (8 deep); a boss 16 across on a block turned 30
degrees, a keyway 3 wide into its side 45 degrees round it, through the next face. Each found where it is, as a
hole's round a side is: through the next face as the preview finds it on what is made before it.

- **Placed:** the solver and the judge each put each copy, as deep, where
  the other does (each was UNABLE); through the next face as wide as the
  bore, it comes out of the far wall, not asked; up to a face deeper than
  the material under it is asked about.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; built half a millimetre shallower, it fails it.
- **The generator draws it:** a keyway through everything from a solid
  rod's side, as its own shape, where the solver places it.
"""

from __future__ import annotations

import copy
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

BRIEF = number_words("A shaft or a tube with a keyway along its side, through the next face, through everything or up "
                     "to a face.")  # fmt: skip
MIDDLE = {"centred": {"assumed": "middle"}}
NEXT = {"through_next": True, "from": {"assumed": "out"}}
EVERYTHING = {"through_all": True, "from": {"assumed": "out"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _shaft(kind: str = "cylinder") -> dict[str, Any]:
    found = {"id": "shaft", "kind": kind, "words": [0], "length": _a(60)}
    if kind == "tube":
        found.update(outer_diameter=_a(30), inner_diameter=_a(20))
    else:
        found["diameter"] = _a(20)
    return found


def _keyway(depth: dict[str, Any], on: str = "shaft", angle: float = 90.0, width: float = 6.0, length: float = 20.0,
            ends: str = "round", along: str = "z", at: float | None = 10.0) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": "key", "kind": "slot", "words": [0], "on": {"item": on, "face": "side"}, "width": _a(width),
             "length": _a(length), "along": {"choose": along, "from": {"assumed": "along"}},
             "ends": {"choose": ends, "from": {"assumed": "milled"}}, "depth": depth,
             "place": {"angle": _a(angle, "deg")}}  # fmt: skip
    if at is not None:
        found["place"][along] = {"offset": _a(at)}
    return found


BLOCK = {"id": "base", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(20)}
#: Lying along x across the block, at its own place: from x = -30, its axis 24 mm up, 4 over the block's top.
ROD = {"id": "rod", "kind": "cylinder", "words": [0], "diameter": _a(12), "length": _a(60), "at": {"x": _a(-30), "z": _a(24)},
       "axis": {"choose": "x", "from": {"assumed": "lying"}}}  # fmt: skip
UP_TO = {"up_to": {"item": "base", "face": "+z"}, "offset": _a(2.0), "from": {"assumed": "to it"}}
PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(10),
          "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
BOSS = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(16), "height": _a(12), "on": {"item": "k", "face": "+z"},
        "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip

#: Each part, and how deep its keyway goes from its point.
CASES: dict[str, tuple[list[dict[str, Any]], float]] = {
    "through the next face, into a tube's bore": ([_shaft("tube"), _keyway(NEXT)], 15.0 - (100.0 - 9.0) ** 0.5),
    "through the next face, across a shaft": ([_shaft(), _keyway(NEXT, width=4.0)], 20.0),
    "through everything, a tube": ([_shaft("tube"), _keyway(EVERYTHING)], 31.0),
    "through everything, a shaft at 30 degrees, square ended": (
        [_shaft(), _keyway(EVERYTHING, angle=30.0, width=4.0, ends="square")], 10.0 + 10.0 * 3**0.5 / 2 + 10.0 / 2 + 1.0),
    "up to a face, a rod lying across a block": (
        [BLOCK, ROD, _keyway(UP_TO, on="rod", width=4.0, length=16.0, along="x", at=0.0)], 8.0),
    "through the next face round a boss on a turned block": (
        [PLATE, TURNED, BOSS, _keyway(NEXT, on="b", angle=45.0, width=3.0, length=6.0, at=None)], 16.0),
}


def _draft(items: list[dict[str, Any]]) -> dict[str, Any]:
    from forge_occ.resolve import resolve_draft

    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    resolved = resolve_draft(read_answer(found))  # through the next face: how deep, as the preview finds it
    assert resolved.notes == () and resolved.asked == (), (resolved.notes, resolved.asked)
    return resolved.draft


def _report(items: list[dict[str, Any]]) -> Any:
    return check_draft(BRIEF, _draft(items), strict=False)


class Placed(unittest.TestCase):
    @needs_occ
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (items, deep) in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                (copy_,) = report.layout.instances["key"]
                assert copy_.depth is not None
                self.assertAlmostEqual(copy_.depth, deep, places=6)
                judged = place(report.spec)
                (span,) = [c.span for c in judged.copies["key"]]
                assert span is not None
                if "everything" not in name:  # through everything, each as far past all as it takes
                    self.assertAlmostEqual(span[1], deep, places=6)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())

    @needs_occ
    def test_through_the_next_face_as_wide_as_the_bore(self) -> None:
        # 22 wide into a 20 mm bore: where it is out all across first is past the far wall, 30 in; not asked.
        report = _report([_shaft("tube"), _keyway(NEXT, width=22.0, length=30.0)])
        self.assertEqual([p.message for p in report.problems], [])
        (copy_,) = report.layout.instances["key"]
        assert copy_.depth is not None
        self.assertAlmostEqual(copy_.depth, 30.0, places=6)

    def test_up_to_a_face_deeper_than_the_material_is_asked(self) -> None:
        # Down to the block's underside, 30 mm in, where the rod has 6 + sqrt(36 - 4) under its long edges.
        deep = {"up_to": {"item": "base", "face": "-z"}, "from": {"assumed": "to it"}}
        report = check_draft(BRIEF, draft("base", [copy.deepcopy(BLOCK), copy.deepcopy(ROD),
                                                   _keyway(deep, on="rod", width=4.0, length=16.0, along="x", at=0.0)]),
                             strict=False)  # fmt: skip
        least = 6.0 + (36.0 - 4.0) ** 0.5
        self.assertTrue(any(f"30 mm deep in {least:g} mm of material" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip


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

        for name in ("through the next face, into a tube's bore", "through everything, a tube"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_half_a_millimetre_shallower_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.slot as plan_slot
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        real = plan_slot.__dict__["_extrude_along"]

        def shallower(chain: Any, item: Any, k: int, normal: str, axes: Any, w: Any, depth: float, *rest: Any) -> Any:
            return real(chain, item, k, normal, axes, w, depth - 0.5, *rest)

        for name in ("through the next face, into a tube's bore", "up to a face, a rod lying across a block"):
            with self.subTest(name), mock.patch.object(plan_slot, "_extrude_along", shallower):
                confirmed = _confirmed(CASES[name][0])
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap)
                self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


class TheGeneratorDrawsIt(unittest.TestCase):
    def _plans(self) -> list[Any]:
        from forge_eval.generator import End, Feature, Position

        rod = Feature("body", "cylinder", {"diameter": 20.0, "length": 50.0})

        def key(angle: float, ends: str) -> Any:
            return Feature("i0", "slot", {"length": 12.0, "width": 4.0}, ("body", "side"), None,
                           {"along": "z", "ends": ends}, None, {"z": Position("offset", 6.0)}, angle, None,
                           end=End())  # fmt: skip

        return [(rod, key(90.0, "round")), (rod, key(30.0, "square"))]

    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import draft_of, render
        from test_v2_plan_leanround import solved_like_drawn

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle):
                case = render(plan)
                (key,) = [i for i in draft_of(case.items)["items"] if i["id"] == "i0"]
                self.assertTrue(key["depth"]["through_all"])
                solved_like_drawn(self, case, plan[1])

    @needs_occ
    def test_its_own_shape(self) -> None:
        from forge_eval.generator import render
        from v2_exit4 import _built, _graded, _spec

        for plan in self._plans():
            with self.subTest(angle=plan[1].angle):
                case = render(plan)
                _, built = _built(_spec(case.items))
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(_graded(built.result.shape, case.truth, 0), [])


if __name__ == "__main__":
    unittest.main()

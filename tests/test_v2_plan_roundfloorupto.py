"""V2: a pocket's floor up to a face round the side of what stands on a turned or leaning item's face takes things, and
what stands on a pocket's floor round a side along x (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-eighth part;
pocket.md, "Round a side").

test_v2_plan_uptomoved.py's parts: a block 40 by 30 and 30 tall turned 30 degrees on a plate 8 thick, a boss 16 across
and 8 tall on its +x side; a cylinder 20 across leaning 20 degrees towards +x. A pocket 4 across round the boss at 90
degrees, up to the plate's top less 14 (from 31 mm up to 22: 9 mm), into its floor a hole 1 across and 1 deep, or on it
a boss 1.5 across and 1 high; one round the leaning cylinder at 90 degrees, 4 up from its middle, up to the plate's -y
side less 25 (15 mm), a hole into its floor. The block upright, a pocket 4 across and 2 deep round the boss at 0, 30 or
90 degrees, a boss, a cylinder 1.5 across and 1 long or a cone on its floor, a hole 0.5 across and 1 deep into that
boss's far face 0.3 off its middle.

- **Placed:** the solver and the judge each put each copy where the other
  does: the pocket up to a face round a moved side, its floor taking things
  as deep as from where it is moved to (it took nothing); a round body
  standing on the floor of a pocket round a side along x (the side's axis
  first in the names of faces facing its way, the floor named round it
  first), its far face named as the floor is (the solver failed an
  assertion: a face's axes and what stands on it).
- **Said:** a hole deeper than the floor of the one up to a face.
- **Walled:** a body standing on a pocket's floor or a hollow's inside
  lies wholly on it, its flat sides flush with a wall at most: a block 6,
  or 10, along a pocket 10 by 10 and 5 deep in a block 40 by 30 and 20
  high, and one 36 along the inside floor of that block hollowed 2 thick,
  open at its top, placed; a block 14 along, a cylinder 14 across, on the
  pocket's floor, and one 38 along the inside floor, said: each would run
  into the walls round it (a fuzz's block on a pocket's floor wider than
  it filled the pocket, which the part then hadn't: its graded part
  failed).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; the flush ones too.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_uptomoved import (
    BOSS,
    LEANING,
    MIDDLE,
    PLATE,
    TURNED,
    _a,
    _confirmed,
    _part,
    _report,
)
from v2_occ import needs_occ

SO = {"from": {"assumed": "so"}}
UPRIGHT = {**TURNED, "place": {"x": MIDDLE, "y": MIDDLE}}


def _pocket(place: dict[str, Any], depth: dict[str, Any], on: str = "b") -> dict[str, Any]:
    return {"id": "p", "kind": "pocket", "words": [0], "shape": {"choose": "circle", **SO}, "diameter": _a(4),
            "on": {"item": on, "face": "side"}, "place": place, "depth": depth}  # fmt: skip


def _to(item: str, face: str, offset: float) -> dict[str, Any]:
    return {"up_to": {"item": item, "face": face}, "offset": _a(offset), "from": {"assumed": "to it"}}


def _round(angle: float, **along: float) -> dict[str, Any]:
    return {"angle": _a(angle, "deg"), **{k: {"offset": _a(v)} for k, v in along.items()}}


def _on_floor(kind: str, **sizes: float) -> dict[str, Any]:
    return {"id": "s", "kind": kind, "words": [0], **{k: _a(v) for k, v in sizes.items()},
            "on": {"item": "p", "face": "bottom"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


HOLE = {**_on_floor("hole", diameter=1.0, depth=1.0)}
TOP_HOLE = {"id": "t", "kind": "hole", "words": [0], "diameter": _a(0.5), "depth": _a(1),
            "on": {"item": "s", "face": "+end"}, "place": {"u": {"offset": _a(0.3)}, "v": MIDDLE}}  # fmt: skip

CASES: dict[str, dict[str, Any]] = {
    "up to the plate round a boss on a turned block, a hole into its floor": _part(
        PLATE, TURNED, BOSS, _pocket(_round(90), _to("plate", "+z", 14.0)), HOLE),
    "so, a boss on its floor": _part(
        PLATE, TURNED, BOSS, _pocket(_round(90), _to("plate", "+z", 14.0)), _on_floor("boss", diameter=1.5, height=1.0)),
    "up to the plate's side round a leaning cylinder, a hole into its floor": _part(
        PLATE, LEANING, _pocket(_round(90, z=4.0), _to("plate", "-y", 25.0)), HOLE),
    "a boss on a floor round a side along x, at 0 degrees": _part(
        PLATE, UPRIGHT, BOSS, _pocket(_round(0), _a(2)), _on_floor("boss", diameter=1.5, height=1.0)),
    "so at 30 degrees, a hole into its far face off its middle": _part(
        PLATE, UPRIGHT, BOSS, _pocket(_round(30), _a(2)), _on_floor("boss", diameter=1.5, height=1.0), TOP_HOLE),
    "a cylinder on one at 90 degrees": _part(
        PLATE, UPRIGHT, BOSS, _pocket(_round(90), _a(2)), _on_floor("cylinder", diameter=1.5, length=1.0)),
    "a cone on one at 90 degrees": _part(
        PLATE, UPRIGHT, BOSS, _pocket(_round(90), _a(2)),
        _on_floor("cone", base_diameter=2.0, top_diameter=1.0, length=1.0)),
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, d in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_as_deep_its_floor_named(self) -> None:
        from forge_spec.placement import FlatFace

        for name, deep in (("up to the plate round a boss on a turned block, a hole into its floor", 9.0),
                           ("up to the plate's side round a leaning cylinder, a hole into its floor", 15.0)):  # fmt: skip
            with self.subTest(name):
                report = _report(CASES[name])
                assert report.layout is not None
                (pocket,) = report.layout.instances["p"]
                self.assertAlmostEqual(pocket.depth, deep, places=6)
                self.assertIsInstance(report.layout.faces[("p", 0)]["bottom"], FlatFace)
        # Round the boss along x, the floor is named round it first (z, then x); what stands on it so too.
        report = _report(CASES["a boss on a floor round a side along x, at 0 degrees"])
        assert report.layout is not None
        floor, top = report.layout.faces[("p", 0)]["bottom"], report.layout.faces[("s", 0)]["+end"]
        assert isinstance(floor, FlatFace) and isinstance(top, FlatFace)
        self.assertEqual((floor.axes, top.axes), (("z", "x"), ("z", "x")))

    def test_what_is_said(self) -> None:
        name = "up to the plate round a boss on a turned block, a hole into its floor"
        deep = {**CASES[name], "items": [*CASES[name]["items"][:-1], {**HOLE, "depth": _a(30)}]}
        said = [(p.kind, p.message) for p in _report(deep).problems]
        self.assertTrue(any(k in ("question", "fault") and "30 mm deep" in m for k, m in said), said)


BOX = {"id": "w", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(20)}
OPEN = {"id": "o", "kind": "shell", "words": [0], "of": "w", "thickness": _a(2), "open": {"faces": ["+z"], **SO}}
CUP = {"id": "c", "kind": "pocket", "words": [0], "shape": {"choose": "rectangle", **SO}, "length": _a(10),
       "width": _a(10), "depth": _a(5), "on": {"item": "w", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}  # fmt: skip


def _block_on(on: str, face: str, long: float, kind: str = "block") -> dict[str, Any]:
    sizes = {"length": _a(long), "width": _a(6), "height": _a(3)} if kind == "block" else {
        "diameter": _a(long), "length": _a(3)}  # fmt: skip
    return {"id": "k", "kind": kind, "words": [0], **sizes, "on": {"item": on, "face": face},
            "place": {"x": MIDDLE, "y": MIDDLE}}  # fmt: skip


WALLED: dict[str, dict[str, Any]] = {
    "a block 6 along a pocket's floor": _part(BOX, CUP, _block_on("c", "bottom", 6.0)),
    "one 10 along it, flush with its walls": _part(BOX, CUP, _block_on("c", "bottom", 10.0)),
    "one 36 along a hollow's inside floor, flush with its walls": _part(BOX, OPEN, _block_on("w", "inner -z", 36.0)),
}
PAST: dict[str, dict[str, Any]] = {
    "a block 14 along a pocket's floor": _part(BOX, CUP, _block_on("c", "bottom", 14.0)),
    "a cylinder 14 across on it": _part(BOX, CUP, _block_on("c", "bottom", 14.0, "cylinder")),
    "a block 38 along a hollow's inside floor": _part(BOX, OPEN, _block_on("w", "inner -z", 38.0)),
}


class Walled(unittest.TestCase):
    def test_within_its_walls(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, d in WALLED.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_past_them_said(self) -> None:
        for name, d in PAST.items():
            with self.subTest(name):
                said = [(p.kind, p.message) for p in _report(d).problems]
                self.assertTrue(any(k in ("question", "fault") and "into the wall round it" in m for k, m in said),
                                said)  # fmt: skip


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, d in {**CASES, **WALLED}.items():
            with self.subTest(name):
                confirmed = _confirmed(d)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("so, a boss on its floor", "so at 30 degrees, a hole into its far face off its middle"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

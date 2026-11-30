"""V2: a cut right through a leaning item's far face, on through what it leans on (V2-stage4b-0c.md 3.5, revision 26,
item 5; place.md, "A leaning item's far face").

On a plate 8 mm thick, a boss, a post, a block or a cylinder leans; a hole, a pocket or a slot goes right through its
far face: along its axis through its own material to the plate, and on until all of it is past the plate, ``(T + a
sin) / cos`` more, ``a`` how far its outline reaches along the lean.

- **Placed:** as deep as that, each copy its own (a row along the lean,
  each its own material over the plate); so down through what stands on
  its far face or is cut into it (a boss, a block turned on it, a pocket's
  floor); the solver and the judge each put it there.
- **Said:** on a face without the same material under all it crosses (a
  dome's flat face), leaning on a turned item's side, or a leaning hole
  through what stands on it, UNABLE (the judge refuses it too); coming out under a block standing under the
  plate, asked about, as a hole through an upright boss, or a hole or a
  pocket through a turned block, and the plate is now too; beside it, not.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; one cut only to the plate fails it.
- **The generator draws it:** a hole, a pocket or a slot right through a
  leaning item's far face, as deep as the solver finds it.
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

BRIEF = number_words("A plate with a boss, a post, a block or a cylinder leaning on it, a hole, a pocket or a slot "
                     "right through it, a block under the plate.")  # fmt: skip
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _lean(tilt: float, way: str) -> dict[str, Any]:
    return {"tilt": _a(tilt, "deg"), "tilt_towards": {"choose": way, "from": {"assumed": "that way"}}}


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
ON = {"item": "plate", "face": "+z"}
AT: dict[str, Any] = {"x": MIDDLE, "y": MIDDLE}
BOSS = {"id": "b", "kind": "boss", "words": [0], "diameter": _a(20), "height": _a(10), "on": ON, "place": AT}
POST = {"id": "b", "kind": "post", "words": [0], "length": _a(24), "width": _a(16), "height": _a(12), "on": ON,
        "place": AT}  # fmt: skip
BLOCK = {**POST, "kind": "block"}
CYLINDER = {"id": "b", "kind": "cylinder", "words": [0], "diameter": _a(20), "length": _a(15), "on": ON, "place": AT}


def _hole(face: str, **fields: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(4), "depth": THROUGH, "on": {"item": "b", "face": face},
            "place": {"u": MIDDLE, "v": MIDDLE}, **fields}  # fmt: skip


POCKET = {"id": "h", "kind": "pocket", "words": [0], "shape": {"choose": "rectangle", "from": {"assumed": "so"}},
          "length": _a(6), "width": _a(4), "depth": THROUGH, "on": {"item": "b", "face": "+z"},
          "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
SLOT = {"id": "h", "kind": "slot", "words": [0], "length": _a(8), "width": _a(3), "depth": THROUGH,
        "along": {"choose": "v", "from": {"assumed": "along"}}, "ends": {"choose": "round", "from": {"assumed": "round"}},
        "on": {"item": "b", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
ROW = {"row": {"count": {"count": 2, "from": {"assumed": "two"}}, "pitch": _a(6),
               "axis": {"choose": "u", "from": {"assumed": "along it"}}}}  # fmt: skip
#: What stands on a leaning item's far face: a boss, a block turned 30 degrees.
ON_TOP = {"id": "t", "kind": "boss", "words": [0], "diameter": _a(10), "height": _a(6), "on": {"item": "b", "face": "+z"},
          "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
TURNED_ON_TOP = {"id": "t", "kind": "block", "words": [0], "length": _a(10), "width": _a(8), "height": _a(5),
                 "on": {"item": "b", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(PLATE), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


def _cos_sin(degrees: float) -> tuple[float, float]:
    return math.cos(math.radians(degrees)), math.sin(math.radians(degrees))


def _deep(own: float, reach: float, tilt: float) -> float:
    """Its own material along its axis, and on through the plate 8 mm thick until all of it is past it."""
    c, s = _cos_sin(tilt)
    return own + (8.0 + reach * s) / c


#: Each part, and how deep each copy goes along its axis (mm): its own material at its point (on the axis, the item's
#: height; along the lean, tan(tilt) less for each millimetre), then on through the plate, ``a`` its outline's reach
#: along the lean (a pocket turned 30 degrees: the box round it, 3 cos 30 + 2 sin 30 along u).
CASES: dict[str, tuple[dict[str, Any], tuple[float, ...]]] = {
    "a hole through a boss": (_part({**BOSS, **_lean(20, "+x")}, _hole("+end")), (_deep(10.0, 2.0, 20),)),
    "a counterbored hole through a boss": (
        _part({**BOSS, **_lean(20, "+x")}, _hole("+end", counterbore={"diameter": _a(7), "depth": _a(2)})),
        (_deep(10.0, 2.0, 20),)),
    "a hole through a post leaning towards -y": (_part({**POST, **_lean(25, "-y")}, _hole("+z")), (_deep(12.0, 2.0, 25),)),
    "a hole through a cylinder": (_part({**CYLINDER, **_lean(30, "-x")}, _hole("+end")), (_deep(15.0, 2.0, 30),)),
    "a pocket through a block": (_part({**BLOCK, **_lean(15, "+x")}, POCKET), (_deep(12.0, 3.0, 15),)),
    "a pocket turned in it": (
        _part({**BLOCK, **_lean(15, "+x")}, {**POCKET, "place": {"u": MIDDLE, "v": MIDDLE, "turn": _a(30, "deg")}}),
        (_deep(12.0, 3.0 * _cos_sin(30)[0] + 2.0 * _cos_sin(30)[1], 15),)),
    "a slot through a post": (_part({**POST, **_lean(20, "+y")}, SLOT), (_deep(12.0, 4.0, 20),)),
    "a row of two holes along its lean": (
        _part({**POST, **_lean(20, "+x")}, {**_hole("+z"), "place": {"u": MIDDLE, "v": MIDDLE, "pattern": ROW}}),
        tuple(_deep(12.0 - u * math.tan(math.radians(20)), 2.0, 20) for u in (-3.0, 3.0))),
    # And down through what stands on it or is cut into it: its own height, the post's 12 on its axis, the plate.
    "a hole through a boss standing on its top": (
        _part({**POST, **_lean(20, "+x")}, ON_TOP, {**_hole("+end"), "on": {"item": "t", "face": "+end"}}),
        (_deep(6.0 + 12.0, 2.0, 20),)),
    "a hole through a block turned on its top": (
        _part({**POST, **_lean(20, "+x")}, TURNED_ON_TOP, {**_hole("+z"), "on": {"item": "t", "face": "+z"}}),
        (_deep(5.0 + 12.0, 2.0, 20),)),
    "a hole through the floor of a pocket in its top": (
        _part({**POST, **_lean(20, "+x")}, {**POCKET, "id": "t", "depth": _a(4), "length": _a(10), "width": _a(8)},
              {**_hole("+z"), "on": {"item": "t", "face": "bottom"}}),
        (_deep(12.0 - 4.0, 2.0, 20),)),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_as_deep_as_its_own_material_and_the_plate(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (d, deep) in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.layout is not None and report.spec is not None
                found = sorted(cut.depth for cut in report.layout.instances["h"])
                for got, want in zip(found, sorted(deep), strict=True):
                    self.assertAlmostEqual(got, want, places=6)
                judged = place(report.spec)
                for solved, copy_ in zip(report.layout.instances["h"], judged.copies["h"], strict=True):
                    assert copy_.span is not None and solved.depth is not None
                    self.assertAlmostEqual(copy_.span[1], solved.depth, places=6)
                self.assertEqual(compare_layouts(judged, solve(report.spec)), ())


def _under(x: float, y: float) -> dict[str, Any]:
    return {"id": "u", "kind": "block", "words": [0], "length": _a(4), "width": _a(4), "height": _a(5),
            "on": {"item": "plate", "face": "-z"}, "place": {"x": {"offset": _a(x)}, "y": {"offset": _a(y)}}}  # fmt: skip


class Said(unittest.TestCase):
    def test_what_isnt_yet(self) -> None:
        from forge_checks.place import PlaceError, place

        dome = {"id": "plate", "kind": "sphere", "words": [0], "diameter": _a(60),
                "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
        on_dome = {**BOSS, "diameter": _a(10), "height": _a(6), "on": {"item": "plate", "face": "-end"}, **_lean(20, "+x")}
        turned = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(20), "on": ON,
                  "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
        on_turned = {**BOSS, "diameter": _a(8), "height": _a(6), "on": {"item": "k", "face": "+x"},
                     "place": {"u": MIDDLE, "v": MIDDLE}, **_lean(20, "+u")}  # fmt: skip
        leaning = {**_hole("+end"), "on": {"item": "t", "face": "+end"}, **_lean(10, "+u")}
        for name, items, words in (
            ("on a dome's flat face", [dome, on_dome, _hole("+end", diameter=_a(3))], "would come out on more than one far face"),
            ("on a turned block's side", [PLATE, turned, on_turned, _hole("+end", diameter=_a(3))], "leans on a turned or leaning"),
            ("leaning, through a boss on its top", [PLATE, {**POST, **_lean(20, "+x")}, ON_TOP, leaning], "leaning"),
        ):  # fmt: skip
            with self.subTest(name):
                found = draft("p", copy.deepcopy(items))
                found["schema_version"] = "1.16"
                report = _report(found)
                self.assertTrue(any(p.kind == "unable" and words in p.message for p in report.problems),
                                [p.message for p in report.problems])  # fmt: skip
                assert report.spec is not None
                with self.assertRaisesRegex(PlaceError, "not yet"):
                    place(report.spec)

    def test_coming_out_under_what_stands_there(self) -> None:
        # Through a boss leaning 20 degrees, 10 tall, at the plate's middle: its axis meets the plate 10 sin 20 on
        # along +x, and comes out of its bottom 8 tan 20 back from there; a block 4 mm square under it is asked about,
        # one 10 mm off it isn't. Through an upright boss and the plate, the same.
        out = 10.0 * _cos_sin(20)[1] - 8.0 * math.tan(math.radians(20))
        leaning = {**BOSS, **_lean(20, "+x")}
        # And through a block turned 30 degrees, 8 mm along its own u from its middle: a hole or a pocket.
        turned = {**BLOCK, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}
        off = {"u": {"offset": _a(8)}, "v": MIDDLE}
        x, y = 8.0 * _cos_sin(30)[0], 8.0 * _cos_sin(30)[1]
        # Through a boss on a post's top, the post leaning so at the plate's middle: out 8 tan 20 back from there.
        stacked = ({**POST, **_lean(20, "+x")}, ON_TOP, {**_hole("+end"), "on": {"item": "t", "face": "+end"}})
        back = -8.0 * math.tan(math.radians(20))
        for name, part, asked in (("leaning, under it", _part(leaning, _hole("+end"), _under(out, 0.0)), True),
                                  ("on what stands on it, under it", _part(*stacked, _under(back, 0.0)), True),
                                  ("on what stands on it, beside it", _part(*stacked, _under(back + 10.0, 0.0)), False),
                                  ("leaning, beside it", _part(leaning, _hole("+end"), _under(out + 10.0, 0.0)), False),
                                  ("upright, under it", _part(BOSS, _hole("+end"), _under(0.0, 0.0)), True),
                                  ("upright, beside it", _part(BOSS, _hole("+end"), _under(10.0, 0.0)), False),
                                  ("turned, a hole under it", _part(turned, {**_hole("+z"), "place": off}, _under(x, y)),
                                   True),
                                  ("turned, a pocket under it", _part(turned, {**POCKET, "place": off}, _under(x, y)), True),
                                  ("turned, a pocket beside it", _part(turned, {**POCKET, "place": off}, _under(-x, -y)),
                                   False)):  # fmt: skip
            with self.subTest(name):
                said = [p.message for p in _report(part).problems if "comes out under u" in p.message]
                self.assertEqual(bool(said), asked, said)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(_report(d), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (d, _) in CASES.items():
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

        for name in ("a hole through a boss", "a pocket turned in it"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name][0]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_one_cut_only_to_the_plate_fails(self) -> None:
        from unittest import mock

        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from forge_spec import placement

        d = CASES["a hole through a boss"][0]
        confirmed = _confirmed(d)
        original = placement._through_leaning_far

        def short(*args: Any) -> float | None:
            found = original(*args)
            assert found is not None
            return found - (8.0 + 2.0 * _cos_sin(20)[1]) / _cos_sin(20)[0]  # its own material only

        with mock.patch.object(placement, "_through_leaning_far", short):
            built = build_plan(plan(_confirmed(d)))
        assert built.result is not None
        self.assertIsNotNone(Judge.of(confirmed.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


@needs_occ
class TheGeneratorDrawsIt(unittest.TestCase):
    def test_as_deep_as_the_solver_finds_it(self) -> None:
        from forge_eval.generator import _build, draft_of, generate
        from forge_spec.draft import read_draft
        from forge_spec.placement import solve
        from v2_exit4 import resolved

        case = generate(SEED)
        leaning = {f.id for f in case.plan if f.tilt is not None}
        through = [f for f in case.plan if f.on is not None and f.on[0] in leaning and f.on[1] != "side"
                   and f.depth is None and f.end is None and f.kind in ("hole", "pocket", "slot")]  # fmt: skip
        self.assertTrue(through)
        made = _build(case.plan, False)
        spec, problems = read_draft(resolved(draft_of(case.items)))
        assert spec is not None, problems
        layout = solve(spec)
        for f in through:
            drawn = [-step.solid.low for step in made.steps if step.item == f.id and not step.add]  # type: ignore[union-attr]
            solved = [cut.depth for cut in layout.instances[f.id]]
            self.assertEqual(len(drawn), len(solved))
            for got, want in zip(solved, drawn, strict=True):
                assert got is not None
                self.assertAlmostEqual(got, want, places=6)


#: A generated part with a cut right through a leaning item's far face.
SEED = 622


if __name__ == "__main__":
    unittest.main()

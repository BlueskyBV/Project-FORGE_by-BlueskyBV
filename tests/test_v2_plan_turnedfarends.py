"""V2: a revolution, a cylinder, a tube, a cone or a dome standing on a turned item's face, or on a leaning item's, and
hollowed there (V2-stage4b-0c.md 3.5, revision 26, item 7; revision 27, item 8; place.md, "A turned item's far face").

A block 40 by 30 and 20 tall turned 30 degrees on a plate 8 thick: a knob (a revolution, its half outline a flange 8
across its foot and a stem 5 across it, 10 tall) stands on its top 6 mm along its u, or on its +x side, or on a post
leaning 20 degrees; a cylinder, a tube, a cone or a dome so on its top. A hole 2 across goes into the far end of each,
or right through it, the block and the plate; round a cone's side, into a dome's surface. A cylinder 14 across and
10 long hollowed there, walls 2 thick, open at its end (a boss on its floor inside, a hole right through its wall) or
sealed (a hole into its end); a box so, open at its top. A revolution is round about its point: however it is
turned, it is the same, and its far end turned with its face, as a boss's and a cylinder's are; a cone's side and a
dome's surface are where they were, moved by its turn.

- **Placed:** the solver and the judge each put each copy, and what is on
  it, where the other does (the solver took a revolution's outline as one
  that doesn't turn, and said it turns one in a later step; the judge
  closed a cylinder's, a tube's, a cone's or a revolution's far end there,
  reading its far face as the one its face's normal names; a cone's side,
  a dome's surface and hollowing a round item there were UNABLE; the judge
  made the rim of a box hollowed there, open at its top, which the solver
  closes).
- **Said:** a region there (its shape designed later) is still a later
  step; the judge refuses it too.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
- **The generator draws it:** a revolution on a turned item's face, now and
  then, where the solver places it.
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

BRIEF = number_words("A plate with a block turned on it, or a post leaning, a knob, a cylinder, a tube or a cone on it, a "
                     "hole in its end.")  # fmt: skip
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(20),
          "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip
LEANING = {"id": "k", "kind": "post", "words": [0], "length": _a(30), "width": _a(24), "height": _a(12),
           "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, "tilt": _a(20, "deg"),
           "tilt_towards": {"choose": "+x", "from": {"assumed": "that way"}}}  # fmt: skip
PROFILE = {"start": [0.0, 0.0], "segments": [{"line_to": [8.0, 0.0]}, {"line_to": [8.0, 4.0]}, {"line_to": [5.0, 4.0]},
                                             {"line_to": [5.0, 10.0]}, {"line_to": [0.0, 10.0]}, {"line_to": [0.0, 0.0]}],
           "from": {"assumed": "so"}}  # fmt: skip
ALONG = {"u": {"offset": _a(6)}, "v": MIDDLE}


def _standing(kind: str, face: str = "+z", place: dict[str, Any] | None = None) -> dict[str, Any]:
    sizes = {
        "revolution": {"profile": PROFILE},
        "cylinder": {"diameter": _a(12), "length": _a(8)},
        "tube": {"outer_diameter": _a(14), "inner_diameter": _a(6), "length": _a(8)},
        "cone": {"base_diameter": _a(14), "top_diameter": _a(10), "length": _a(8)},
    }[kind]
    return {"id": "r", "kind": kind, "words": [0], **sizes, "on": {"item": "k", "face": face},
            "place": ALONG if place is None else place}  # fmt: skip


def _hole(depth: dict[str, Any], u: float = 1.0) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": depth, "on": {"item": "r", "face": "+end"},
            "place": {"u": {"offset": _a(u)}, "v": MIDDLE}}  # fmt: skip


def _round_hole(face: str, place: dict[str, Any], depth: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(2), "depth": depth or _a(2), "on": {"item": "r", "face": face},
            "place": place}  # fmt: skip


def _shell(open_faces: list[str]) -> dict[str, Any]:
    return {"id": "s", "kind": "shell", "words": [0], "of": "r", "thickness": _a(2),
            "open": {"faces": open_faces, "from": {"assumed": "so"}}}  # fmt: skip


def _on_floor() -> dict[str, Any]:
    return {"id": "h", "kind": "boss", "words": [0], "diameter": _a(2), "height": _a(2), "on": {"item": "r", "face": "inner -end"},
            "place": {"u": {"offset": _a(2)}, "v": MIDDLE}}  # fmt: skip


DOME = {"id": "r", "kind": "sphere", "words": [0], "diameter": _a(14), "portion": {"choose": "upper_half", "from": {"assumed": "so"}},
        "on": {"item": "k", "face": "+z"}, "place": ALONG}  # fmt: skip
HOLLOWED = {"id": "r", "kind": "cylinder", "words": [0], "diameter": _a(14), "length": _a(10), "on": {"item": "k", "face": "+z"},
            "place": ALONG}  # fmt: skip
ON_DOME = {"latitude": _a(45, "deg"), "angle": _a(30, "deg")}
ROUND = {"angle": _a(40, "deg"), "z": MIDDLE}
BOX = {"id": "r", "kind": "block", "words": [0], "length": _a(16), "width": _a(12), "height": _a(10),
       "on": {"item": "k", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(PLATE), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


ON_SIDE = _standing("revolution", "+x", {"u": MIDDLE, "v": MIDDLE})
ON_LEANING = _standing("revolution", place={"u": {"offset": _a(3)}, "v": MIDDLE})
CASES: dict[str, dict[str, Any]] = {
    "a knob on a turned block's top": _part(TURNED, _standing("revolution"), _hole(_a(6))),
    "so, a hole right through": _part(TURNED, _standing("revolution"), _hole(THROUGH)),
    "a knob on a turned block's side": _part(TURNED, ON_SIDE, _hole(_a(6))),
    "a knob on a leaning post's top": _part(LEANING, ON_LEANING, _hole(_a(6))),
    "a cylinder on a turned block's top": _part(TURNED, _standing("cylinder"), _hole(_a(6))),
    "a tube on a turned block's top": _part(TURNED, _standing("tube"), _hole(_a(6), 5.0)),
    "a cone on a turned block's top": _part(TURNED, _standing("cone"), _hole(_a(6))),
    "a hole round a cone's side there": _part(TURNED, _standing("cone"), _round_hole("side", {"angle": _a(30, "deg"), "z": MIDDLE})),
    "a hole into a dome's surface there": _part(TURNED, DOME, _round_hole("surface", ON_DOME)),
    "a cylinder hollowed there, open at its end": _part(TURNED, HOLLOWED, _shell(["+end"])),
    "so, a boss on its floor inside": _part(TURNED, HOLLOWED, _shell(["+end"]), _on_floor()),
    "so, a hole right through its wall": _part(TURNED, HOLLOWED, _shell(["+end"]), _round_hole("side", ROUND, THROUGH)),
    "sealed, a hole into its end": _part(TURNED, HOLLOWED, _shell([]), _hole(_a(1))),
    "a box hollowed there, open at its top": _part(TURNED, BOX, _shell(["+z"])),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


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
                self.assertEqual(len(report.layout.instances.get("h", ())), sum(i["id"] == "h" for i in d["items"]))


class Said(unittest.TestCase):
    def test_a_region_there_is_a_later_step(self) -> None:
        # A region's shape is designed later (stage 5): on a turned face it waits for that, the judge refusing it too.
        from forge_checks.place import PlaceError, place

        region = {"id": "r", "kind": "region", "words": [0], "length": _a(10), "width": _a(8), "height": _a(4),
                  "describe": {"text": "a grip", "from": {"assumed": "so"}}, "on": {"item": "k", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
        report = _report(_part(TURNED, region))
        self.assertTrue(any(p.kind == "unable" and "is turned with it" in p.message for p in report.problems),
                        [p.message for p in report.problems])  # fmt: skip
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "doesn't turn yet"):
            place(report.spec)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(_report(d), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, d in CASES.items():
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

        for name in ("so, a hole right through", "a knob on a leaning post's top", "a hole round a cone's side there"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        import random
        from dataclasses import replace

        from forge_eval.generator import _standing_profiled
        from test_v2_plan_leanround import drawn, solved_like_drawn

        # Generated part 14 has a hole on the -x side of a block turned 30 degrees: a knob stands there instead.
        def knob(k: int, f: Any, part: Any) -> Any:
            face = part.flats[(f.on[0], 0, f.on[1])]
            rng = random.Random(0)
            while True:
                found = _standing_profiled(rng, k, f.on[0], face)
                if found.kind == "revolution":
                    return replace(found, own_axes=face.axes)

        case, found = drawn(14, "i4", knob)
        self.assertEqual((found.kind, found.on), ("revolution", ("i2", "-x")))
        solved_like_drawn(self, case, found)


if __name__ == "__main__":
    unittest.main()

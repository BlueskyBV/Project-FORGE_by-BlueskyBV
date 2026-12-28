"""V2: a bevel of a ball's joint with the flat face it stands on, or of a dome's rim, made as its section turned round
the ball's axis (V2-stage4.md, 5.9; V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third to fifty-fifth parts).

A chamfer's legs lie ``size`` back from the edge measured along each face
(chamfer.md): round a ball, by arc length, as the oracle has it. OpenCascade's
chamfer of a dome's joint with a block's face set its leg round the ball some
2e-3 mm off that, and on a face whose way out isn't z (the dome made about z,
the joint over its poles) its edge on the face up to 0.04 mm in from where the
spec has it: every such part failed. The bevel is made now as the section the
definitions give, turned round the ball's axis: a joint's triangle joined to the
part (its side from the corner to the ball a chord within it), a rim's taken
from it (carried out into the air); the ball, its joint
bevelled, made with its poles out (the face's plane cutting it along its
equator, not through its poles, where the ring joined there warned of the
union). Where what is on the ball comes within the bevel's band, the ring would
run into it: made as before. A sealed dome's rim, bevelled before its hollow,
so too, its hollow keeping the wall's thickness inside the bevel (its corner
taken where it comes within it).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with a dome or a ball, its joint bevelled."
_ALONE = "A dome, its rim bevelled."
MIDDLE = {"centred": {"assumed": "middle"}}
SO = {"assumed": "so"}


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 43.2),
            "width": assumed("wide", 54.0), "height": assumed("high", 37.8)}  # fmt: skip


def _ball(b: Any, face: str, whole: bool = False, u: float | None = None) -> dict[str, Any]:
    at = {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE, "v": MIDDLE}
    return {"id": "d", "kind": "sphere", "words": cite(b, "ball" if whole else "dome"),
            "diameter": assumed("across", 8.64), "portion": {"choose": "whole" if whole else "upper_half", "from": SO},
            "on": {"item": "b", "face": face}, "place": at}  # fmt: skip


def _joint(b: Any) -> dict[str, Any]:
    return {"id": "c", "kind": "chamfer", "words": cite(b, "joint bevelled"), "size": assumed("so", 1.0),
            "edges": {"of": "d", "which": "joint", "where_meets": "b"}}  # fmt: skip


def _alone(b: Any) -> list[dict[str, Any]]:
    dome = {"id": "d", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 8.64),
            "portion": {"choose": "upper_half", "from": SO}}  # fmt: skip
    rim = {"id": "c", "kind": "chamfer", "words": cite(b, "rim bevelled"), "size": assumed("so", 1.0),
           "edges": {"of": "d", "which": "bottom"}}  # fmt: skip
    return [dome, rim]


def _top_hole() -> dict[str, Any]:
    """A hole 0.71 across right through a dome from near its top (a fuzz's, its rim bevelled 0.4 mm)."""
    return {"id": "h", "kind": "hole", "words": [0], "diameter": assumed("across", 0.71),
            "depth": {"through": True, "from": SO}, "on": {"item": "d", "face": "surface"},
            "place": {"latitude": assumed("lat", 84.8, "deg"), "angle": assumed("round", 215.9, "deg")}}  # fmt: skip


#: Each part whose bevel is made turned, and its brief.
CASES: dict[str, tuple[Any, str]] = {
    "a dome on a block's top, its joint bevelled": (lambda b: [_block(b), _ball(b, "+z"), _joint(b)], _TEXT),
    "on its bottom": (lambda b: [_block(b), _ball(b, "-z"), _joint(b)], _TEXT),
    "on its side, off its middle": (lambda b: [_block(b), _ball(b, "+x", u=2.9), _joint(b)], _TEXT),
    "on its other side": (lambda b: [_block(b), _ball(b, "+y"), _joint(b)], _TEXT),
    "a ball half sunk into its side": (lambda b: [_block(b), _ball(b, "+x", whole=True), _joint(b)], _TEXT),
    "a dome alone, its rim bevelled": (_alone, _ALONE),
    "a hole right through it from near its top": (lambda b: [*_alone(b), _top_hole()], _ALONE),
    "hollowed open at its flat face, its rim's outside and inside": (lambda b: [*_alone(b), {
        "id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": assumed("wall", 2.5),
        "open": {"faces": ["-end"], "from": SO}}], _ALONE),
    # Revision 28, step 4's fifty-fifth part: hollowed sealed, its rim bevelled before the hollow, the hollow's corner
    # within the wall of the bevel (a fuzz's: a dome 19.57 across, 0.8 thick, bevelled 0.9 mm).
    "hollowed sealed, its rim bevelled before its hollow": (lambda b: [*_alone(b), {
        "id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": assumed("wall", 0.8),
        "open": {"faces": [], "from": SO}}], _ALONE),
}


def _planned(make: Any, text: str = _TEXT) -> tuple[Any, Any]:
    from forge_plan import plan
    from forge_spec.checks import check_draft
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    report = check_draft(number_words(text), draft("part", make(number_words(text))), strict=False)
    assert not report.problems, [p.message for p in report.problems]
    spec = lock(report, number_words(text), by="draft", strict=False)
    return spec, plan(spec)


def _bevel(planned: Any) -> Any:
    """The bevel's planned item (made after a hollow, ``c-after``)."""
    return next(found for found in planned.items if found.item == "c")


class Planned(unittest.TestCase):
    def test_the_bevel_is_made_turned_first(self) -> None:
        for name, (make, text) in CASES.items():
            with self.subTest(name):
                _, planned = _planned(make, text)
                self.assertEqual(_bevel(planned).constructions[0].name, "turned")

    def test_not_where_what_is_on_the_ball_comes_within_its_band(self) -> None:
        def hole(latitude: float) -> dict[str, Any]:
            return {"id": "h", "kind": "hole", "words": [0], "diameter": assumed("across", 1.0),
                    "depth": assumed("deep", 1.0), "on": {"item": "d", "face": "surface"},
                    "place": {"latitude": assumed("lat", latitude, "deg"), "angle": assumed("round", 0.0, "deg")}}  # fmt: skip

        for latitude, turned in ((60.0, True), (18.0, False)):  # the band 13.3 degrees round, the hole 6.6 across it
            with self.subTest(latitude):
                _, planned = _planned(lambda b, at=latitude: [_block(b), _ball(b, "+z"), hole(at), _joint(b)])
                names = [c.name for c in _bevel(planned).constructions]
                self.assertEqual(names[0] == "turned", turned, names)
                self.assertEqual(names.index("turned"), 0 if turned else len(names) - 1)  # else a last way (5.13)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from test_v2_plan_build import judged_plan

        for name, (make, text) in CASES.items():
            with self.subTest(name):
                spec, planned = _planned(make, text)
                built, accounting, failed = judged_plan(spec.spec, planned)
                self.assertIsNone(built.gap, built.refusals)
                self.assertEqual(built.made_by[_bevel(planned).key], "turned")
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

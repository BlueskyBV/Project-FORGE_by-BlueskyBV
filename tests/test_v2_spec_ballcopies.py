"""V2: copies of a cut on a ball's surface or a cone's side overlapping at their mouths, a cut right through a dome
coming out under what stands on its surface, or through a rod from its side under what stands across it, and a hole's
rim bevelled right through a ball (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part;
placement._check_ball_overlaps, _check_cone_overlaps, _check_ball_exit, _check_side_exit; forge_plan.edges._flat_at).

Holes on a ball's surface converge towards its centre: those that reach it
meet there, as a cross-drilled ball's do, as drafted. A broad fuzz of the
solver and the judge found five holes right through a ball near its top,
their mouths overlapping, accepted, and refused (OpenCascade's subtract
warned): their mouths were never asked about where they reach the centre.
They are now, as on a cone's side. And a hole right through a dome from its
flat face, a dome standing near its top over where it comes out, was built
closed by it, and failed: a cut coming out under what stands on a dome's
surface is asked about, as on any face across, and so through a rod from its
side under what stands across it (a post there). And a hole right through a
ball, its rim bevelled, was built with the bevel round where it came out too:
the rim is found near the hole's point.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A ball with holes through it, a dome with a hole through it and a dome on it, a rod with a hole and a post."
SO = {"assumed": "so"}


def _ball(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 11.25),
            "portion": {"choose": "whole", "from": SO}}  # fmt: skip


def _holes(b: Any, latitude: float, count: int, d: float = 0.75) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", d),
            "depth": {"through": True, "from": SO}, "on": {"item": "b", "face": "surface"},
            "place": {"latitude": assumed("up", latitude, "deg"), "angle": assumed("round", 263.9, "deg"),
                      "pattern": {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}}}  # fmt: skip


def _domes(b: Any, latitude: float) -> list[dict[str, Any]]:
    """A dome 26.64 across, a hole 1.78 across right through it from the middle of its flat face, and a dome 15.98
    across on its surface at ``latitude`` (a fuzz's, at 82.7 degrees)."""
    dome = {"id": "b", "kind": "sphere", "words": cite(b, "dome"), "diameter": assumed("across", 26.64),
            "portion": {"choose": "upper_half", "from": SO}}  # fmt: skip
    hole = {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", 1.78),
            "depth": {"through": True, "from": SO}, "on": {"item": "b", "face": "-end"},
            "place": {"u": {"centred": {"assumed": "middle"}}, "v": {"centred": {"assumed": "middle"}}}}  # fmt: skip
    on = {"id": "d", "kind": "sphere", "words": cite(b, "dome", 2), "diameter": assumed("across", 15.98),
          "portion": {"choose": "upper_half", "from": SO}, "on": {"item": "b", "face": "surface"},
          "place": {"latitude": assumed("up", latitude, "deg"), "angle": assumed("round", 249.6, "deg")}}  # fmt: skip
    return [dome, hole, on]


#: Each part, and what is asked about it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "five holes right through near its top, their mouths overlapping": (
        lambda b: [_ball(b), _holes(b, 83.7, 5)], "copies 1 and 2 of h overlap"),
    "three crossing at its centre, a cross-drilled ball": (lambda b: [_ball(b), _holes(b, 0.0, 3, 2.0)], None),
    "three further down, apart at their mouths": (lambda b: [_ball(b), _holes(b, 45.0, 3, 2.0)], None),
    "a hole right through a dome, a dome on it over where it comes out": (
        lambda b: _domes(b, 82.7), "h copy 1 goes right through b and comes out under d copy 1 on its surface"),
    "the dome on it clear of it": (lambda b: _domes(b, 43.0), None),
    "a hole right through a rod from its side, a post across it over where it comes out": (
        lambda b: _rod(b, 199.6), "h copy 1 goes right through r and comes out across its side under p copy 1"),
    "the post clear of it": (lambda b: _rod(b, 150.0), None),
    "a hole right through a ball, its rim bevelled": (lambda b: _bevelled_through(b), None),
}


def _bevelled_through(b: Any) -> list[dict[str, Any]]:
    """A hole 1.8 across right through a ball 13.5 across, its rim bevelled 0.9 mm (a fuzz's)."""
    hole = {**_holes(b, 50.3, 1, 1.8), "depth": {"through_all": True, "from": SO}}
    bevel = {"id": "c", "kind": "chamfer", "words": cite(b, "hole"), "size": assumed("so", 0.9),
             "edges": {"of": "h", "which": "top"}}  # fmt: skip
    return [_ball(b), hole, bevel]


def _rod(b: Any, post_at: float) -> list[dict[str, Any]]:
    """A rod 6.24 across, a hole 0.62 across right through it from its side at 30.3 degrees round it, and a post 1.25
    round it at ``post_at`` (a fuzz's, at 199.6 degrees: half a turn round from the hole less 10.7)."""
    rod = {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 6.24),
           "length": assumed("long", 17.16)}  # fmt: skip
    hole = {"id": "h", "kind": "hole", "words": cite(b, "hole", 2), "diameter": assumed("across", 0.62),
            "depth": {"through": True, "from": SO}, "on": {"item": "r", "face": "side"},
            "place": {"angle": assumed("round", 30.3, "deg")}}  # fmt: skip
    post = {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 1.25),
            "width": assumed("wide", 1.87), "height": assumed("high", 1.25), "on": {"item": "r", "face": "side"},
            "place": {"angle": assumed("round", post_at, "deg")}}  # fmt: skip
    return [rod, hole, post]


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Asked(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(make), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

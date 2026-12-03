"""V2: what stands across edges a rounding rounds, asked about (V2-stage4b-0c.md 3.5, revision 28, step 4's
sixty-seventh part; forge_spec.items.checks._common.stood_across).

The fuzz of holes, letters and threads found a post on a ball, a round-ended
tab beside it standing across one of its top edges, those bevelled 0.56 mm:
OpenCascade refused the bevel every way. So too a round-ended tab across a
post's top edges on a plate. What stands across edges a rounding (a bevel)
rounds, its material over them, the edge going on past it either side, is
asked about: stand apart, or the rounding left off them. An edge all within
it, or running into it at an end, is built (a block beside a post,
test_v2_spec_footedges.py; a rod over the ends of two edges, the fuzz's). A
round-ended tab holds its material up to its round end and within the
half-circle there (``Tab.holds_point``).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A plate or a ball with a post, a tab and a rod beside it, the post's top bevelled."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _plate(b: Any, off: float, first: bool = False) -> list[dict[str, Any]]:
    """A post 4 mm square and 2 high on a plate, a round-ended tab ``off`` its middle, the post's top bevelled."""
    plate = {"id": "k", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 30.0),
             "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip
    post = {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 4.0),
            "width": assumed("wide", 4.0), "height": assumed("high", 2.0), "on": {"item": "k", "face": "+z"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
    tab = {"id": "t", "kind": "tab", "words": cite(b, "tab"), "length": assumed("long", 6.0),
           "width": assumed("wide", 3.0), "thickness": assumed("thick", 1.0), "end": {"choose": "round", "from": SO},
           "on": {"item": "k", "face": "+z"}, "place": {"u": {"offset": assumed("off", off)}, "v": MIDDLE},
           "thickness_along": {"choose": "u", "from": SO}}  # fmt: skip
    bevel = {"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.5),
             "edges": {"of": "p", "which": "top"}}  # fmt: skip
    return [plate, tab, post, bevel] if first else [plate, post, tab, bevel]


def _ball(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: a post, a round-ended tab and a rod on a ball 13.52 mm across, near its top; the post's top
    bevelled 0.56 mm. The tab stands across one of its top edges, the rod over the ends of two (built so, alone)."""
    def on(lat: float, angle: float) -> dict[str, Any]:
        return {"latitude": assumed("lat", lat, "deg"), "angle": assumed("round", angle, "deg")}

    return [
        {"id": "s", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 13.52),
         "portion": {"choose": "whole", "from": SO}},
        {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 2.41),
         "width": assumed("wide", 3.39), "height": assumed("high", 1.17), "on": {"item": "s", "face": "surface"},
         "place": on(80.4, 113.29)},
        {"id": "t", "kind": "tab", "words": cite(b, "tab"), "length": assumed("long", 5.23),
         "width": assumed("wide", 2.38), "thickness": assumed("thick", 0.9), "end": {"choose": "round", "from": SO},
         "on": {"item": "s", "face": "surface"}, "place": on(79.93, 66.33),
         "thickness_along": {"choose": "x", "from": SO}},
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 4.0),
         "length": assumed("long", 10.97), "on": {"item": "s", "face": "surface"}, "place": on(77.92, 202.51)},
        {"id": "c", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("bevel", 0.56),
         "edges": {"of": "p", "which": "top"}},
    ]  # fmt: skip


_ACROSS = "stands across p's top edges, which c bevels: the bevel would run into it"

#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "a round-ended tab across the post's top edges": (lambda b: _plate(b, 2.0), "t copy 1 " + _ACROSS),
    "the tab made first": (lambda b: _plate(b, 2.0, first=True), "t copy 1 " + _ACROSS),
    "the tab clear of the post": (lambda b: _plate(b, 5.0), None),
    "a tab across a post's top edge on a ball (a fuzz's)": (_ball, "t copy 1 " + _ACROSS),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


class RoundEnded(unittest.TestCase):
    def test_a_round_ended_tab_holds_its_half_circle(self) -> None:
        from forge_spec.placement import _inside_body

        report = _report(lambda b: _plate(b, 5.0))
        tab, (copy,) = report.layout.items["t"], report.layout.instances["t"]
        o = copy.origin  # its foot's middle; 6 mm high, 3 wide along y, its round end from 4.5 mm up
        self.assertTrue(_inside_body(tab, copy, (o[0], o[1] + 1.4, o[2] + 4.4), report.layout))
        self.assertTrue(_inside_body(tab, copy, (o[0], o[1], o[2] + 5.9), report.layout))
        self.assertFalse(_inside_body(tab, copy, (o[0], o[1] + 1.4, o[2] + 5.9), report.layout))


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

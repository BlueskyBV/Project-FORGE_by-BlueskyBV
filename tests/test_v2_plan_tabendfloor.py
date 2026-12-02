"""V2: a pocket's floor in a round-ended tab's end takes things (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-ninth
part; pocket.md, "Round a side"; tab.md).

test_v2_plan_tabendmore.py's tab, 14 long, 12 wide and 8 thick, its end round (6 round, 8 straight behind it to its
foot), on a plate: a pocket 4 by 4 and 1.5 deep 30 degrees round its end, into its floor a hole 1 across and 1 deep at
its middle or 1 off it round the end, or on it a boss 1 across and 1 high; one 3 by 3 and 1 deep at 60 degrees, a hole
1 across right through its floor; one at its tip, a hole 3 deep into its floor; the tab turned 30 degrees, one at 20.

- **Placed:** the solver and the judge each put each copy where the other
  does (it took nothing).
- **The material:** read along each line square to the floor across the
  tab's section, to where it leaves it: at 30 degrees, the hole's lines
  leave by the tab's foot, the least ``(8 + 6 cos 30 - 0.5 sin 30) / cos 30
  - 1.5``, said of a hole 30 deep; at 60, by its far flat side, right
  through as far as the most, ``(6 sin 60 + 0.5 cos 60 + 6) / sin 60 - 1``,
  both programs; worked out by hand.
- **Said:** right through the floor of the one at its tip, where it would
  go on down the tab through its foot, in both programs; a pocket 4 round
  and 0.3 deep at the tip, no deeper than the end falls away under its
  edges round it (its walls would be in the air: a fuzz's was built, its
  length nowhere on the part).
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_faceaxes import _TEXT, _plate
from test_v2_plan_tabend import _tab
from test_v2_plan_tabendmore import _flat
from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

THROUGH = {"through": True, "from": {"assumed": "through"}}
MIDDLE = {"centred": {"assumed": "middle"}}


def _on_floor(b: Any, kind: str, depth: float | dict[str, Any] = 1.0, u: float = 0.0) -> dict[str, Any]:
    found: dict[str, Any] = {"id": "f", "kind": kind, "words": cite(b, "post"), "on": {"item": "key", "face": "bottom"},
                             "diameter": assumed("across", 1.0),
                             "place": {"u": {"offset": assumed("off", u)} if u else MIDDLE, "v": MIDDLE}}  # fmt: skip
    if kind == "hole":
        found["depth"] = assumed("deep", depth) if isinstance(depth, float) else depth
    else:
        found["height"] = assumed("tall", 1.0)
    return found


def _at30(b: Any) -> dict[str, Any]:
    return _flat(b, "pocket", 30.0, depth=1.5, width=4.0, length=4.0)


CASES: dict[str, Any] = {
    "a hole into its floor at 30 degrees": lambda b: [_tab(b), _at30(b), _on_floor(b, "hole")],
    "one 1 off its middle round the end": lambda b: [_tab(b), _at30(b), _on_floor(b, "hole", u=1.0)],
    "a boss on it": lambda b: [_tab(b), _at30(b), _on_floor(b, "boss")],
    "right through the floor of one at 60 degrees": lambda b: [
        _tab(b), _flat(b, "pocket", 60.0, depth=1.0, width=3.0, length=3.0), _on_floor(b, "hole", THROUGH)],
    "a hole 3 deep into the floor of one at its tip": lambda b: [
        _tab(b), _flat(b, "pocket", None, depth=1.5, width=4.0, length=4.0), _on_floor(b, "hole", 3.0)],
    "the tab turned 30 degrees, a hole into the floor of one at 20": lambda b: [
        _tab(b, turn=30.0), _flat(b, "pocket", 20.0, depth=1.5, width=4.0, length=4.0), _on_floor(b, "hole")],
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    brief = number_words(_TEXT)
    return check_draft(brief, draft("plate", [_plate(brief), *make(brief)]), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, make in CASES.items():
            with self.subTest(name):
                report = _report(make)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_the_material(self) -> None:
        from forge_checks.place import place

        c30, s30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
        least = (8.0 + 6.0 * c30 - 0.5 * s30) / c30 - 1.5
        deep = lambda b: [_tab(b), _at30(b), _on_floor(b, "hole", 30.0)]  # noqa: E731
        said = [p.message for p in _report(deep).problems]
        self.assertTrue(any(f"30 mm deep in {least:g} mm of material" in m for m in said), (said, least))
        s60, c60 = math.sin(math.radians(60.0)), math.cos(math.radians(60.0))
        report = _report(CASES["right through the floor of one at 60 degrees"])
        assert report.spec is not None
        (hole,) = place(report.spec).copies["f"]
        assert hole.span is not None
        self.assertAlmostEqual(hole.span[1], (6.0 * s60 + 0.5 * c60 + 6.0) / s60 - 1.0, places=9)

    def test_what_is_said(self) -> None:
        from forge_checks.place import PlaceError, place

        down = lambda b: [_tab(b), _flat(b, "pocket", None, depth=1.5, width=4.0, length=4.0),  # noqa: E731
                          _on_floor(b, "hole", THROUGH)]  # fmt: skip
        report = _report(down)
        said = [(p.kind, p.message) for p in report.problems]
        self.assertTrue(any(k == "unable" and "would go on down the tab through its foot" in m for k, m in said), said)
        assert report.spec is not None
        with self.assertRaisesRegex(PlaceError, "go on down the tab"):
            place(report.spec)
        # A pocket 4 round at its tip, 0.3 deep where the end falls 6 - sqrt(36 - 4), 0.343, under its edges round it:
        # its walls facing round it would be in the air (a fuzz's pocket so was built and its length not found).
        shallow = lambda b: [_tab(b), _flat(b, "pocket", None, depth=0.3, width=3.0, length=4.0)]  # noqa: E731
        said = [(p.kind, p.message) for p in _report(shallow).problems]
        self.assertTrue(any("no deeper than tab's side falls away under its edges round it (0.343 mm)" in m
                            for _, m in said), said)  # fmt: skip


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from test_v2_plan_faceaxes import _judged

        for name, make in CASES.items():
            with self.subTest(name):
                built, accounting, failed = _judged(make)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from test_v2_plan_faceaxes import _planned

        for name in ("a boss on it", "right through the floor of one at 60 degrees"):
            with self.subTest(name):
                _, planned = _planned(CASES[name])
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

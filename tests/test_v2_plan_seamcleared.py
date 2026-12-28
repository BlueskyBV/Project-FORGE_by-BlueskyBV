"""V2: a round body made with its seam cleared, a ball or a dome with its poles out (V2-stage4.md, 5.8;
V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-first part).

OpenCascade makes a rod's side with its seam where its frame's first axis
points, square to its axis (round z, +x: where a hole at angle 0, the angle
Forge takes where a brief gives none, is), and a ball about z, its poles at
its top and bottom. A hole 8 across into a rod 20 across at angle 0, its rim
rounded 0.5 mm, the seam through its middle, was held 1.9e-4 mm loosely and
refused; three of 400 parts of a broad fuzz, a ball or a dome on a face that
isn't +z cut by the face's plane through its poles, warned of the union. Each
is built now by its last construction:

- **A rod's seam cleared:** the rod made turned about its axis so that
  nothing on its side comes near its seam, as a cone always is; what stands
  round its side cut by its side turned alike. Reached by the search where
  the rim's rounding is refused (section 8).
- **A ball's poles out:** a dome on a rib's side as wide as the rib is long;
  a dome on a block's side with a rod along its axis through it; balls half
  sunk into both faces of a hollowed block's wall.
- **Said:** a hole 18 across and 3 deep into a rod 30 across, as deep as the
  side falls away under its mouth's edges round it, its rim rounded 0.3 mm:
  its wall is nothing there (``cut_rounding_limit``).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A rod or a block with a hole, its rim rounded, a rib, domes and balls, hollowed."
MIDDLE = {"centred": {"assumed": "middle"}}
SO = {"assumed": "so"}


def _at(u: float | None = None, v: float | None = None) -> dict[str, Any]:
    return {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE,
            "v": {"offset": assumed("off", v)} if v is not None else MIDDLE}  # fmt: skip


def _rod(b: Any, d: float, long: float = 30.0) -> dict[str, Any]:
    return {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", d),
            "length": assumed("long", long)}  # fmt: skip


def _round_hole(b: Any, d: float, deep: float) -> dict[str, Any]:
    return {"id": "h", "kind": "hole", "words": cite(b, "hole"), "diameter": assumed("across", d),
            "depth": assumed("deep", deep), "on": {"item": "r", "face": "side"},
            "place": {"angle": assumed("round", 0.0, "deg")}}  # fmt: skip


def _rim(b: Any, size: float) -> dict[str, Any]:
    return {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", size),
            "edges": {"of": "h", "which": "top"}}  # fmt: skip


def _ball(b: Any, name: str, d: float, on: str, face: str, place: dict[str, Any], whole: bool) -> dict[str, Any]:
    return {"id": name, "kind": "sphere", "words": cite(b, "balls" if whole else "domes"), "diameter": assumed("across", d),
            "portion": {"choose": "whole" if whole else "upper_half", "from": SO}, "on": {"item": on, "face": face},
            "place": place}  # fmt: skip


def _block(b: Any, long: float, wide: float, high: float) -> dict[str, Any]:
    return {"id": "k", "kind": "block", "words": cite(b, "block"), "length": assumed("long", long),
            "width": assumed("wide", wide), "height": assumed("high", high)}  # fmt: skip


def _on_a_rib(b: Any) -> list[dict[str, Any]]:
    """A rod 10.2 across, on its end a rib 2.45 long, 0.82 thick and high; on the rib's side a dome 2.45 across."""
    rib = {"id": "i", "kind": "rib", "words": cite(b, "rib"), "length": assumed("long", 2.45),
           "thickness": assumed("thick", 0.82), "height": assumed("high", 0.82), "on": {"item": "r", "face": "+end"},
           "place": _at(-2.4), "along": {"choose": "u", "from": SO}}  # fmt: skip
    return [_rod(b, 10.2, 14.28), rib, _ball(b, "d", 2.45, "i", "+y", _at(), False)]


def _round_a_rod(b: Any) -> list[dict[str, Any]]:
    """A block 25.8 by 30.96 by 25.8, on its -y face a rod 6.19 across and 20.64 long and a dome 14.45 across, at
    its middle both."""
    rod = {"id": "c", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 6.19),
           "length": assumed("long", 20.64), "on": {"item": "k", "face": "-y"}, "place": _at()}  # fmt: skip
    return [_block(b, 25.8, 30.96, 25.8), rod, _ball(b, "d", 14.45, "k", "-y", _at(), False)]


def _in_a_wall(b: Any) -> list[dict[str, Any]]:
    """A block 21.36 by 13.35 by 26.7, hollowed 0.6 open at its bottom; four balls 9.61 across half sunk into its -y
    face, and one into the inside of that wall."""
    outside = _ball(b, "o", 9.61, "k", "-y", {**_at(-1.0), "pattern": {"rectangle": {
        "u": assumed("apart", 5.6), "v": assumed("apart", 3.9)}}}, True)  # fmt: skip
    shell = {"id": "s", "kind": "shell", "words": cite(b, "hollowed"), "of": "k", "thickness": assumed("wall", 0.6),
             "open": {"faces": ["-z"], "from": SO}}  # fmt: skip
    return [_block(b, 21.36, 13.35, 26.7), outside, shell, _ball(b, "n", 9.61, "k", "inner -y", _at(2.4, -0.9), True)]


#: Each part, and an item whose last construction makes it with its seam cleared, or its poles out (the one the
#: search takes, or another so made).
CASES: dict[str, tuple[Any, str]] = {
    "a hole 8 across into a rod 20 across, its rim rounded 0.5": (
        lambda b: [_rod(b, 20.0), _round_hole(b, 8.0, 3.0), _rim(b, 0.5)], "r"),
    "4 across into one 10 across, rounded 0.6": (
        lambda b: [_rod(b, 10.0), _round_hole(b, 4.0, 2.5), _rim(b, 0.6)], "r"),
    "a dome on a rib's side as wide as the rib is long": (_on_a_rib, "d"),
    "a dome with a rod along its axis through it": (_round_a_rod, "d"),
    "balls half sunk into both faces of a hollowed block's wall": (_in_a_wall, "n"),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


def _planned(make: Any) -> tuple[Any, Any]:
    from forge_plan import plan
    from forge_spec.lock import lock
    from forge_spec.words import number_words

    report = _report(make)
    assert not report.problems, [p.message for p in report.problems]
    spec = lock(report, number_words(_TEXT), by="draft", strict=False)
    return spec, plan(spec)


class Said(unittest.TestCase):
    def test_a_rim_no_wall_is_left_under(self) -> None:
        found = [p.message for p in _report(lambda b: [_rod(b, 30.0), _round_hole(b, 18.0, 3.0), _rim(b, 0.3)]).problems]
        self.assertTrue(any("a 0.3 mm fillet doesn't fit on h's top edges (at most 0 mm)" in m for m in found), found)


class Planned(unittest.TestCase):
    def test_the_last_construction_clears_it(self) -> None:
        for name, (make, item) in CASES.items():
            with self.subTest(name):
                _, planned = _planned(make)
                names = [c.name for c in planned.planned(item).constructions]
                # Last, but for a ball's or a dome's with its poles somewhere else altogether (5.8).
                named = [n for n in names if not n.endswith((" askew", " aside"))]
                self.assertTrue(named[-1].endswith(" cleared"), names)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from test_v2_plan_build import judged_plan

        for name, (make, _) in CASES.items():
            with self.subTest(name):
                spec, planned = _planned(make)
                # By the loop, and, where that needs no cleared seam now (a union that warned is made again of its
                # solids remade), with one all the same.
                built, accounting, failed = judged_plan(spec.spec, planned)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                if any(v.endswith(" cleared") for v in built.made_by.values()):
                    continue
                item, cleared = next((p.key, n) for p in planned.items for n, c in enumerate(p.constructions)
                                     if c.name.endswith(" cleared"))  # fmt: skip
                _, accounting, failed = judged_plan(spec.spec, planned, {item: cleared})
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan

        for name in ("a hole 8 across into a rod 20 across, its rim rounded 0.5", "a dome with a rod along its axis "
                     "through it"):  # fmt: skip
            with self.subTest(name):
                _, planned = _planned(CASES[name][0])
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

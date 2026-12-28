"""V2: a cut's rim on a ball or a cone rounded or bevelled no more than its wall is high where the surface falls away
under it (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-first part; forge_spec.items.checks._common.
cut_rounding_limit, _common.curved_rim_rounding, placement._curve_fall).

The fuzz of holes, letters and threads found a pocket 3.72 by 3.63 mm and
1.11 mm deep on a ball 21.17 mm across, its rim bevelled 0.82 mm: a cut on a
ball is cut from the plane touching it at its point, and the ball falls
away under its outline, so its walls are 0.79 mm high at its corners, and
the bevel took them whole there (OpenCascade made an invalid solid). A
bevel of a cut's rim on a ball is at most its depth less how far the ball
falls away under its outline's farthest reach, as round a rod's side. A
rounding's own ball, touching the ball's surface as it falls away, touches
the wall further down than its radius: it is at most
``(R^2 - w^2 - (R - depth)^2) / (2 (R + w))`` (a hole 8 mm across and 2
deep, its rim rounded 0.8 mm: OpenCascade made no fillet). On a cone's
side, its walls are lowest round it, the side falling away round it at its
narrowest under the cut (a hole 6 mm across and 1 deep, its rim bevelled
0.6 mm: OpenCascade made none; a square pocket 5 mm across, 0.5 mm,
built).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A ball or a cone with a hole or a pocket in it, its rim rounded or bevelled."
SO = {"assumed": "so"}


def _part(kind: str, size: float, depth: float, rounding: float, bevel: bool, width: float | None = None,
          at: tuple[float, float] = (40.0, 30.0), cone: bool = False) -> Any:
    """On a ball 21.17 mm across, at ``at`` (latitude, angle round), or halfway along a cone's side, 18 mm across
    there and 30 degrees round: a hole ``size`` across, a round pocket, or a square pocket ``size`` by ``width``;
    ``depth`` deep, its rim rounded (``bevel``: bevelled) ``rounding``."""
    def make(b: Any) -> list[dict[str, Any]]:
        cut: dict[str, Any] = {
            "id": "h", "kind": "hole" if kind == "hole" else "pocket", "words": cite(b, kind.split()[-1]),
            "depth": assumed("deep", depth), "on": {"item": "s", "face": "side" if cone else "surface"},
            "place": {"angle": assumed("round", 30.0, "deg"), "z": {"centred": {"assumed": "middle"}}} if cone else
            {"latitude": assumed("lat", at[0], "deg"), "angle": assumed("round", at[1], "deg")},
        }  # fmt: skip
        if kind == "hole":
            cut["diameter"] = assumed("across", size)
        elif kind == "round pocket":
            cut.update({"shape": {"choose": "circle", "from": SO}, "diameter": assumed("across", size)})
        else:
            cut.update({"shape": {"choose": "rectangle", "from": SO}, "length": assumed("long", size),
                        "width": assumed("wide", size if width is None else width)})  # fmt: skip
        made = {"size": assumed("bevel", rounding)} if bevel else {"radius": assumed("round", rounding)}
        host = ({"id": "s", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("across", 24.0),
                 "top_diameter": assumed("top", 12.0), "length": assumed("long", 20.0)} if cone else
                {"id": "s", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 21.17),
                 "portion": {"choose": "whole", "from": SO}})  # fmt: skip
        return [
            host,
            cut,
            {"id": "r", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
             **made, "edges": {"of": "h", "which": "top"}},
        ]  # fmt: skip

    return make


def _fits(kind: str, size: float, most: str) -> str:
    return f"a {size:g} mm {kind} doesn't fit on h's top edges (at most {most}"


#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "a square pocket's rim bevelled past its corners' walls (a fuzz's)": (
        _part("pocket", 3.72, 1.11, 0.82, True, 3.63, (65.76, 356.44)), _fits("chamfer", 0.82, "0.786")),
    "a hole's rim rounded past its walls, the ball falling away": (_part("hole", 8.0, 2.0, 0.8, False),
                                                                   _fits("fillet", 0.8, "0.7658")),
    "a round pocket's": (_part("round pocket", 6.0, 1.0, 0.45, False), _fits("fillet", 0.45, "0.4111")),
    "the square pocket's bevelled 0.7 mm": (_part("pocket", 3.72, 1.11, 0.7, True, 3.63, (65.76, 356.44)), None),
    "a hole's rim bevelled 0.7 mm of its walls' 0.81": (_part("hole", 4.0, 1.0, 0.7, True), None),
    "the wider hole's rounded 0.6 mm": (_part("hole", 8.0, 2.0, 0.6, False), None),
    "the round pocket's rounded 0.3 mm": (_part("round pocket", 6.0, 1.0, 0.3, False), None),
    "a hole's rim on a cone's side bevelled past its walls round it": (_part("hole", 6.0, 1.0, 0.6, True, cone=True),
                                                                      _fits("chamfer", 0.6, "0.4527")),
    "bevelled 0.4 mm": (_part("hole", 6.0, 1.0, 0.4, True, cone=True), None),
    "a square pocket's there, 0.5 mm (its walls lowest round the cone alone)": (
        _part("pocket", 5.0, 1.0, 0.5, True, cone=True), None),
}  # fmt: skip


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

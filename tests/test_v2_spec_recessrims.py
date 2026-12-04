"""V2: a counterbored or countersunk hole's rim rounded or bevelled no more than its recess holds (V2-stage4b-0c.md 3.5,
revision 28, step 4's seventy-third part; forge_spec.items.checks.hole.Hole.rounding_limit, Hole.bevel_limit).

The fuzz of holes, letters and threads found a hole counterbored 2.19 mm
across and 0.67 mm deep in a rod's end, its rim rounded 0.73 mm: the rim's
wall is the counterbore's, 0.67 mm high, and OpenCascade made no fillet
(0.62 mm, built). A counterbored hole's rim is rounded or bevelled no more
than its counterbore is deep. A countersunk one's rim is the edge round the
countersink's cone: bevelled no wider than the cone's slant from its mouth
to the hole's bore (1.3 mm of a slant of 1.21: OpenCascade made none), and
rounded so its round is set back no further along it, ``r tan(b / 2)`` for
a cone ``b`` off the face.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A rod with a counterbored or countersunk hole in its end, its rim rounded or bevelled."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _part(recess: str, size: float, bevel: bool) -> Any:
    """A rod 20 mm across; a hole right through its end, counterbored 2.19 mm across and 0.67 deep (1.29 across), or
    countersunk 4.15 mm across at 120 degrees (2.06 across); its rim rounded (``bevel``: bevelled) ``size``."""
    def make(b: Any) -> list[dict[str, Any]]:
        if recess == "counterbored":
            hole = {"diameter": assumed("across", 1.29),
                    "counterbore": {"diameter": assumed("across", 2.19), "depth": assumed("deep", 0.67)}}
        else:
            hole = {"diameter": assumed("across", 2.06),
                    "countersink": {"diameter": assumed("across", 4.15), "angle": assumed("sink", 120.0, "deg")}}
        made = {"size": assumed("bevel", size)} if bevel else {"radius": assumed("round", size)}
        return [
            {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 20.0),
             "length": assumed("long", 30.85)},
            {"id": "h", "kind": "hole", "words": cite(b, recess), **hole, "depth": {"through_all": True, "from": SO},
             "on": {"item": "r", "face": "-end"}, "place": {"u": MIDDLE, "v": MIDDLE}},
            {"id": "e", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
             **made, "edges": {"of": "h", "which": "top"}},
        ]  # fmt: skip

    return make


def _fits(kind: str, size: float, most: str) -> str:
    return f"a {size:g} mm {kind} doesn't fit on h's top edges (at most {most}"


#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "counterbored, its rim rounded past its counterbore's depth (a fuzz's)": (_part("counterbored", 0.73, False),
                                                                               _fits("fillet", 0.73, "0.67 mm")),
    "bevelled so": (_part("counterbored", 0.73, True), _fits("chamfer", 0.73, "0.67 mm")),
    "rounded 0.6 mm": (_part("counterbored", 0.6, False), None),
    "countersunk, its rim bevelled past its cone's slant": (_part("countersunk", 1.3, True),
                                                            _fits("chamfer", 1.3, "1.2066")),
    "bevelled 1.1 mm of it": (_part("countersunk", 1.1, True), None),
    "rounded 3 mm, its round set back 0.8 mm along it": (_part("countersunk", 3.0, False), None),
    "rounded 5 mm, set back past it": (_part("countersunk", 5.0, False), _fits("fillet", 5.0, "4.503")),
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

"""V2: a nearest point OpenCascade finds off its face not trusted, and a body started off its face held as made
(V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-fourth part; forge_occ.view.BrepView._feet_on_faces,
forge_spec.placement._inside_body).

The fuzz of holes, letters and threads found an M10 rod, a tube on its
other end, failed by the judge's check of which end the tube is on: a
point 16.5 mm over the rod's threaded end was read inside. Its side was
read from its nearest point of the part, and OpenCascade's nearest point
was on a thread flank's surface 0.35 mm past the flank's end, beyond the
part, its normal pointing back down. A nearest point found inside a face
counts only where the face's boundary holds it; otherwise the point's
side is OpenCascade's classifier's, and its distance no less than a sound
mesh's and its deviation.

And a rod 15 mm across sunk 2.33 mm into an M5 rod's threaded end: the
thread's groove there cut into it, and OpenCascade refused the thread. The
solver read the sunk rod as starting at the face (its sunk stretch
missed, and as far past its far end): a body started off its face, or
going on behind it, is read as made, its base so far behind the face.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A threaded rod with a tube or a rod on its ends, the tube's end rounded."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _thread(b: Any, size: str, length: float, hand: str = "right") -> dict[str, Any]:
    return {"id": "t", "kind": "thread", "words": cite(b, "threaded"), "of": "r",
            "designation": {"text": size, "from": {"assumed": size}}, "hand": {"choose": hand, "from": SO},
            "length": assumed("long", length)}  # fmt: skip


def _tubed(b: Any) -> list[dict[str, Any]]:
    """The fuzz's: a rod 10 mm across and 51.78 long, an M10 thread 13.54 long; a tube 11.01 mm across (5.31 bore)
    and 17.14 long on its -end, 1.92 mm off its middle; the tube's far end rounded 0.93 mm."""
    return [
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 10.0),
         "length": assumed("long", 51.78)},
        {"id": "u", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 11.01),
         "inner_diameter": assumed("bore", 5.31), "length": assumed("long", 17.14), "on": {"item": "r", "face": "-end"},
         "place": {"u": MIDDLE, "v": {"offset": assumed("off", -1.92)}}},
        _thread(b, "M10", 13.54),
        {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("round", 0.93),
         "edges": {"of": "u", "which": "top"}},
    ]  # fmt: skip


def _sunk(b: Any, sunk: float) -> list[dict[str, Any]]:
    """The fuzz's: a rod 5 mm across and 50.74 long, an M5 thread 16.5 long; a rod 15.05 mm across and 13.85 long on
    its +end, started ``sunk`` into it."""
    return [
        {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 5.0),
         "length": assumed("long", 50.74)},
        _thread(b, "M5", 16.5, "left"),
        {"id": "c", "kind": "cylinder", "words": cite(b, "rod", 2), "diameter": assumed("across", 15.05),
         "length": assumed("long", 13.85), "on": {"item": "r", "face": "+end"}, "place": {"u": MIDDLE, "v": MIDDLE},
         "start": {"offset": assumed("off", -sunk)}},
    ]  # fmt: skip


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


_IN_ITS_WAY = "c copy 1 is where t's groove is cut round r copy 1: the thread would cut into it too"


class Sunk(unittest.TestCase):
    def test_a_sunk_rod_holds_its_sunk_stretch(self) -> None:
        from forge_spec.placement import _inside_body

        report = _report(lambda b: _sunk(b, 2.33))
        (copy,) = report.layout.instances["c"]
        rod = report.layout.items["c"]
        top = copy.origin[2]  # the face it stands on
        self.assertTrue(_inside_body(rod, copy, (0.0, 0.0, top - 1.0), report.layout))
        self.assertTrue(_inside_body(rod, copy, (0.0, 0.0, top + 11.0), report.layout))
        self.assertFalse(_inside_body(rod, copy, (0.0, 0.0, top + 12.0), report.layout))  # 13.85 long from 2.33 in

    def test_the_thread_cutting_into_it_is_asked_about(self) -> None:
        found = [p.message for p in _report(lambda b: _sunk(b, 2.33)).problems]
        self.assertTrue(any(_IN_ITS_WAY in m for m in found), found)


@needs_occ
class Read(unittest.TestCase):
    def test_a_point_over_the_threaded_end_is_outside(self) -> None:
        import numpy as np
        from forge_checks.view import Side
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        spec = lock(_report(_tubed), number_words(_TEXT), by="draft", strict=False)
        built = build_plan(plan(spec))
        assert built.result is not None
        view = BrepView(built.result.shape)
        over = np.array([[4.1781181560951905, 0.18602154106062763, 68.29341394239538]])
        self.assertEqual(int(view.classify(over)[0]), Side.OUT)
        self.assertGreater(float(view.distance(over)[0]), 16.4)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_the_tubed_rod_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        spec = lock(_report(_tubed), number_words(_TEXT), by="draft", strict=False)
        built, accounting, failed = judged_plan(spec.spec, plan(spec))
        self.assertIsNone(built.gap, built.refusals)
        self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

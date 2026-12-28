"""V2: roundings and bevels of what stands round a side, on a ball and on a cone (edges.md; V2-stage4b-0c.md 3.5,
revision 28, step 4's thirty-first part; V2-stage4.md 5.5; V2-stage3.md 8.1).

What a fuzz of them found, each part here as it was drawn:

- **A post's joint with a rod, a post's with a ball, a tab's with a hollowed
  cone, bevelled:** OpenCascade's chamfer held them 4e-4 to 1.9e-3 mm
  loosely, or made none, and they were refused. A chamfer is made again
  by OpenCascade's own chamfer builder with its surfaces and curves
  approximated closer (forge_occ.make._Chamfer, _CLOSER), which its
  wrapper gives no tolerances to: built and judged.
- **A post's (a block's) vertical edges on a cone rounded, 20.5 degrees
  round:** OpenCascade's fillet on the part made an invalid solid. Its
  tool's vertical edges are rounded early (5.5), from as deep as it is
  carried, its tool being its prism less the cone: built and judged.
- **A round-ended tab's top or vertical edges, rounded or bevelled:** each
  runs on smoothly into the other, and no construction rounds some of them
  and stops there; UNABLE, said before anything is built (it was a gap at
  the build).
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

BRIEF = number_words("A rod, a ball or a cone with something on it, its edges rounded.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _c(value: str) -> dict[str, Any]:
    return {"choose": value, "from": {"assumed": "so"}}


def _round(kind: str, size: float, which: str, meets: str | None = "d") -> dict[str, Any]:
    edges: dict[str, Any] = {"of": "r", "which": which}
    if which == "joint" and meets is not None:
        edges["where_meets"] = meets
    return {"id": "f", "kind": kind, "words": [0], "radius" if kind == "fillet" else "size": _a(size), "edges": edges}


def _post(on: str, place: dict[str, Any], length: float, width: float, height: float) -> dict[str, Any]:
    return {"id": "r", "kind": "post", "words": [0], "length": _a(length), "width": _a(width), "height": _a(height),
            "on": {"item": "d", "face": on}, "place": place}  # fmt: skip


def _side(angle: float, offset: float) -> dict[str, Any]:
    return {"angle": _a(angle, "deg"), "z": {"offset": _a(offset)}}


CONE = {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(45.5), "top_diameter": _a(36.2), "length": _a(52.5)}

#: Each as the fuzz drew it (fuzz5 68, 104, 92, 96 and 75).
CASES: dict[str, list[dict[str, Any]]] = {
    "a post's joint with a rod bevelled": [
        {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(41.2), "length": _a(46.9)},
        _post("side", _side(78.9, -1.2), 2.1, 3.7, 3.0), _round("chamfer", 0.8, "joint")],
    "another post's joint with a rod bevelled": [
        {"id": "d", "kind": "cylinder", "words": [0], "diameter": _a(36.8), "length": _a(67.5)},
        _post("side", _side(262.5, -4.1), 2.5, 3.0, 3.2), _round("chamfer", 0.4, "joint")],
    "a post's joint with a ball bevelled": [
        {"id": "k", "kind": "block", "words": [0], "length": _a(69.9), "width": _a(69.9), "height": _a(20.0)},
        {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(29.9), "portion": _c("whole"),
         "on": {"item": "k", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}},
        _post("surface", {"latitude": _a(46.0, "deg"), "angle": _a(13.4, "deg")}, 3.9, 3.8, 3.1),
        _round("chamfer", 0.9, "joint")],
    "a tab's joint with a hollowed cone bevelled": [
        {"id": "d", "kind": "cone", "words": [0], "base_diameter": _a(60.5), "top_diameter": _a(28.9), "length": _a(30.1)},
        {"id": "s", "kind": "shell", "words": [0], "of": "d", "thickness": _a(3.4), "open": {"faces": [], "from": {"assumed": "so"}}},
        {"id": "r", "kind": "tab", "words": [0], "width": _a(8.8), "thickness": _a(2.0), "length": _a(4.2),
         "thickness_along": _c("x"), "end": _c("square"), "on": {"item": "d", "face": "side"}, "place": _side(121.1, -3.1)},
        _round("chamfer", 0.5, "joint")],
    "a post's vertical edges on a cone rounded": [CONE, _post("side", _side(20.5, -4.5), 7.1, 5.4, 3.6),
                                                  _round("fillet", 0.8, "vertical")],
    "a block's vertical edges on a cone rounded": [CONE, {**_post("side", _side(20.5, -4.5), 7.1, 5.4, 3.6), "kind": "block"},
                                                   _round("fillet", 0.8, "vertical")],
}  # fmt: skip


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


class Said(unittest.TestCase):
    def test_each_is_accepted(self) -> None:
        for name, items in CASES.items():
            with self.subTest(name):
                self.assertEqual([p.message for p in _report(items).problems], [])

    def test_a_round_ended_tab_s_top_and_vertical_edges_wait(self) -> None:
        tab = {"id": "r", "kind": "tab", "words": [0], "width": _a(8.6), "thickness": _a(2.6), "length": _a(6.3),
               "thickness_along": _c("x"), "end": _c("round"), "on": {"item": "d", "face": "surface"},
               "place": {"latitude": _a(30, "deg"), "angle": _a(275.2, "deg")}}  # fmt: skip
        ball = {"id": "d", "kind": "sphere", "words": [0], "diameter": _a(42.2), "portion": _c("upper_half")}
        plate = {"id": "d", "kind": "block", "words": [0], "length": _a(60), "width": _a(60), "height": _a(10)}
        flat = {**tab, "on": {"item": "d", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}
        for host, standing in ((ball, tab), (plate, flat)):
            for which in ("top", "vertical"):
                for kind in ("fillet", "chamfer"):
                    with self.subTest(f"{host['kind']} {which} {kind}"):
                        said = [(p.kind, p.message) for p in _report([host, standing, _round(kind, 0.7, which)]).problems]
                        self.assertTrue(any(k == "unable" and "is round-ended" in m for k, m in said), said)
                        joint = [p.message for p in _report([host, standing, _round(kind, 0.7, "joint")]).problems]
                        self.assertEqual(joint, [])


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from test_v2_plan_build import judged_plan

        for name, items in CASES.items():
            with self.subTest(name):
                confirmed = lock(_report(items), BRIEF, by="draft", strict=False)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_how_each_is_made(self) -> None:
        # On the part; or, where OpenCascade refuses that, the vertical edges early on the item's own tool.
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from forge_spec.lock import lock

        for name, items in CASES.items():
            with self.subTest(name):
                made = build_plan(plan(lock(_report(items), BRIEF, by="draft", strict=False)))
                self.assertIn(made.made_by["f"], ("on_the_part", "early") if "vertical" in name else ("on_the_part",))


if __name__ == "__main__":
    unittest.main()

"""V2: what no surface of the part measures, held all the same (V2-stage4b-0d1.md, 7 and 8).

- A number whose faces aren't on the part's surface, or aren't ones a check fits, is told from the part with it a
  little more and a little less, by points in one and out of the other (``forge_checks.varied``, ``compiler``'s
  ``by_their_shape``): no field is left unchecked.
- A rounding or a bevel along an edge on a curved face, whose surface the oracle only bounds, is measured at places all
  along the edge (``forge_checks.crossing``).

Each held to the part built as asked, and to one built with that number wrong.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_checks.classes import Verdict
from forge_checks.compiler import CheckSuite, compile_checks
from forge_checks.crossing import sections
from forge_checks.kinds.rounding import Sections
from forge_checks.measure import Probe
from forge_checks.oracle import oracle
from forge_checks.place import place
from forge_checks.varied import is_angle, varied
from forge_checks.view import ViewProxy
from forge_spec.checks import check_draft
from v2_fuzz import draft_of
from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item, outline


def _suite(items: list[dict[str, Any]]) -> tuple[CheckSuite, Any]:
    spec = confirmed(items).spec
    placed = place(spec)
    part = oracle(spec, placed)
    return compile_checks(spec, placed, part), part


def _verdict(suite: CheckSuite, part: Any, items: list[dict[str, Any]], check: str) -> Any:
    """What a check of one part's finds on another, built."""
    from forge_occ.planned import build_plan
    from forge_occ.view import BrepView
    from forge_plan import plan

    built = build_plan(plan(confirmed(items)))
    assert built.result is not None, built.gap
    (asked,) = [c for c in suite.checks if c.id == check]
    return asked.run(Probe(ViewProxy(BrepView(built.result.shape)), part, 0.5))


def _with(items: list[dict[str, Any]], name: str, **fields: Any) -> list[dict[str, Any]]:
    """The items with one drawn again, some of its fields otherwise."""
    return [{**i, **{k: v for k, v in item(name, i["kind"], **fields).items() if k in fields}} if i["id"] == name else i
            for i in items]  # fmt: skip


#: A wedge-ended plate, a boss on it placed by its pointed end; and a block a hole is cut in whose floor is in the air
#: of another across it.
POINTED = [
    item("a", "extrusion", profile=outline((-20.0, 0.0), (10.0, -12.0), (10.0, 12.0)), length=6),
    item("b", "boss", on=("a", "+end"), diameter=5, height=6, place={"u": 3.0})]  # fmt: skip
CROSSED = [
    item("a", "block", length=40, width=30, height=12),
    item("s", "hole", on=("a", "+y"), diameter=6, depth=THROUGH),
    item("h", "hole", on=("a", "+z"), diameter=4, depth=7)]  # fmt: skip

#: A boss on a rod's side, its joint rounded; and a hole's mouth in one bevelled.
BOSS = [
    item("a", "cylinder", diameter=24, length=40),
    item("b", "boss", on=("a", "side"), diameter=8, height=9, place={"angle": 30.0}),
    item("f", "fillet", radius=1.5, edges=("b", "joint", "a"))]  # fmt: skip
MOUTH = [
    item("a", "cylinder", diameter=30, length=40),
    item("h", "hole", on=("a", "side"), diameter=9, depth=10, place={"angle": 40.0}),
    item("f", "chamfer", size=1, edges=("h", "top"))]  # fmt: skip


class ItsValueALittleMore(unittest.TestCase):
    def test_each_kind_of_leaf(self) -> None:
        spec = check_draft(*draft_of([
            item("a", "block", length=60, width=40, height=12),
            item("h", "hole", on=("a", "+z"), diameter=6, depth=THROUGH, counterbore=(10, 3), place={"x": 5.0}),
            item("b", "boss", on=("a", "+z"), diameter=5, height=6, tilt=20, tilt_towards="+u", place={"x": -14.0})])).spec  # fmt: skip
        assert spec is not None
        hole, boss = spec.item("h"), spec.item("b")
        assert hole is not None and boss is not None
        more: Any = varied(hole, "diameter", 0.5)
        self.assertAlmostEqual(more.get("diameter").made_in("mm"), 6.5)
        more = varied(hole, "counterbore.depth", -1.0)
        self.assertAlmostEqual(more.get("counterbore").depth.made_in("mm"), 2.0)
        more = varied(hole, "place.x", 2.0)
        self.assertAlmostEqual(more.get("place").axes["x"].distance.made_in("mm"), 7.0)
        # An axis its place doesn't name is centred: off the middle by as much.
        more = varied(hole, "place.y", -2.0)
        self.assertAlmostEqual(more.get("place").axes["y"].distance.made_in("mm"), -2.0)
        more = varied(boss, "tilt", 5.0)
        self.assertAlmostEqual(more.get("tilt").made_in("deg"), 25.0)
        self.assertTrue(is_angle(boss, "tilt"))
        self.assertFalse(is_angle(boss, "height"))
        # No size of nothing, and no more of what has no number.
        self.assertIsNone(varied(hole, "diameter", -6.0))
        self.assertIsNone(varied(hole, "depth", 1.0))


class ToldByTheShape(unittest.TestCase):
    def test_no_number_is_left_unchecked(self) -> None:
        for name, items, leaf in (("pointed", POINTED, "b/place.u"), ("crossed", CROSSED, "h/depth")):
            with self.subTest(name):
                suite, _ = _suite(items)
                self.assertEqual([(n.item, n.field) for n in suite.unchecked if n.held_by is None], [])
                self.assertIn(leaf, [c.id for c in suite.checks if c.kind == "told"])
                (note,) = [n for n in suite.unchecked if f"{n.item}/{n.field}" == leaf]
                self.assertIn("told from the part with", note.why)

    @needs_occ
    def test_the_part_so_made_fails_it(self) -> None:
        for items, leaf, wrong in ((POINTED, "b/place.u", _with(POINTED, "b", place={"u": 4.5})),
                                   (CROSSED, "h/depth", _with(CROSSED, "h", depth=1.6))):  # fmt: skip
            with self.subTest(leaf):
                suite, part = _suite(items)
                self.assertIs(_verdict(suite, part, items, leaf).verdict, Verdict.PASS)
                found = _verdict(suite, part, wrong, leaf)
                self.assertIs(found.verdict, Verdict.FAIL)
                self.assertIn("built as the part with", found.reason)


class AlongACurvedEdge(unittest.TestCase):
    def test_where_a_ball_leaves_a_joint_on_a_rod(self) -> None:
        # In the rod's plane of symmetry across it the section is two circles and a ball between: a boss R 4 on a rod R 12.
        _, part = _suite(BOSS)
        ((crossed, box),) = part.crossed
        axis = 20.0  # the boss's, half way up the rod
        found = list(sections(crossed, box, 200))
        self.assertGreater(len(found), 100)
        way = np.array([math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0])
        round_it = np.array([-way[1], way[0], 0.0])
        for place_ in found:
            at, to = np.array(place_.at), np.array(place_.way)
            middle = at + (place_.far + 1.5) * to
            self.assertAlmostEqual(float(np.hypot(middle[0], middle[1])), 13.5, places=8)  # the rod's and its own
            across = np.hypot(middle @ round_it, middle[2] - axis)
            self.assertAlmostEqual(float(across), 5.5, places=8)  # the boss's and its own
            self.assertAlmostEqual(float(np.hypot(at[0], at[1])), 12.0, places=8)

    @needs_occ
    def test_measured_and_wrong(self) -> None:
        for items, check, wrong in ((BOSS, "f/radius/0", {"radius": 2.0}), (MOUTH, "f/size/0", {"size": 1.5})):
            with self.subTest(check):
                suite, part = _suite(items)
                self.assertEqual([(n.item, n.field) for n in suite.unchecked if n.held_by is None], [])
                (asked,) = [c for c in suite.checks if c.id == check]
                self.assertIsInstance(asked.target, Sections)
                right = _verdict(suite, part, items, check)
                self.assertIs(right.verdict, Verdict.PASS)
                self.assertAlmostEqual(right.measured.hi, asked.nominal, delta=0.02)
                self.assertIs(_verdict(suite, part, _with(items, "f", **wrong), check).verdict, Verdict.FAIL)
                # Not rounded at all.
                self.assertIs(_verdict(suite, part, items[:-1], check).verdict, Verdict.FAIL)


if __name__ == "__main__":
    unittest.main()

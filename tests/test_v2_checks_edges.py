"""forge_checks.edges: the edges of the spec's own shape, found from its solids with nothing built."""

from __future__ import annotations

import math
import sys
import unittest
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_checks.csg import Node
from forge_checks.edges import Edges, edges
from forge_checks.euler import NotToldError, TouchingError
from forge_checks.oracle import oracle
from forge_checks.place import place
from forge_checks.shapes import Disc, Frame, Prism
from forge_numeric import vector as fv
from test_v2_checks_euler import BLOCK, HIGH, LOW, SHAPES, box
from v2_occ import needs_occ
from v2_short import SO, confirmed, item

#: Of each plain shape: its outside, inside and smooth edges, its corners, how many edges close on themselves, and how long
#: they all are.
BY_SHAPE: dict[str, tuple[int, int, int, int, int, float]] = {
    "a block": (12, 0, 0, 8, 0, 320.0),
    "two blocks apart": (24, 0, 0, 16, 0, 400.0),
    "a hole through it": (14, 0, 0, 8, 2, 320.0 + 12 * math.pi),
    "a hole ending on both its faces": (14, 0, 0, 8, 2, 320.0 + 12 * math.pi),
    "a hole 0.01 mm across": (14, 0, 0, 8, 2, 320.0 + 0.02 * math.pi),
    "a blind one": (13, 1, 0, 8, 2, 320.0 + 12 * math.pi),
    "a sealed hollow": (12, 2, 0, 8, 2, 320.0 + 12 * math.pi),
    "a round sealed hollow": (12, 0, 0, 8, 0, 320.0),
    "a sealed hollow round a pillar": (12, 4, 0, 8, 4, 320.0 + 32 * math.pi),
    "a boss": (13, 1, 0, 8, 2, 320.0 + 12 * math.pi),
    "a boss, bored through all": (15, 1, 0, 8, 4, 320.0 + 18 * math.pi),
    "a boss, an equal bore through it": (14, 0, 0, 8, 2, 320.0 + 12 * math.pi),
    "a ring": (0, 0, 0, 0, 0, 0.0),
    "a ball": (0, 0, 0, 0, 0, 0.0),
    "a cone to a point": (1, 0, 0, 0, 1, 10 * math.pi),
    "a slot": (20, 0, 4, 16, 0, 320.0 + 40 + 12 * math.pi + 40),
    "a six-sided hole": (24, 6, 0, 20, 0, 320.0 + 48 + 60),
    "a foot past the edge": (24, 4, 0, 18, 0, 412.0),
    "a handle": (26, 10, 0, 24, 0, 440.0),
}


def told(items: list[dict[str, Any]]) -> Edges:
    spec = confirmed(items).spec
    part = oracle(spec, place(spec))
    return edges([(s.node, s.adds) for s in part.steps if s.form == "both"], part.lo, part.hi)


def counts(found: Edges) -> tuple[int, int, int, int, int]:
    turns = Counter(e.turn for e in found.edges)
    return turns["outside"], turns["inside"], turns["smooth"], len(found.corners), sum(e.closed for e in found.edges)


class PlainShapes(unittest.TestCase):
    def test_every_edge_and_which_way_it_turns(self) -> None:
        for name, (*wanted, long) in BY_SHAPE.items():
            steps, lo, hi, _ = SHAPES[name]
            with self.subTest(shape=name):
                found = edges(steps, lo, hi)
                self.assertEqual(counts(found), tuple(wanted))
                self.assertAlmostEqual(sum(e.length for e in found.edges), long, delta=2e-4 * long + 1e-9)

    def test_an_edges_places_are_on_both_its_faces_and_its_ends_at_its_corners(self) -> None:
        for name in ("a slot", "holes crossing", "a leaning hole", "a round foot past the edge"):
            steps, lo, hi, _ = SHAPES[name]
            found = edges(steps, lo, hi)
            for edge in found.edges:
                for n in edge.through:
                    self.assertLess(float(np.abs(found.sides[n].gap(edge.points)).max()), 1e-7, name)
                self.assertTrue({*edge.faces} <= {*edge.through})
                if edge.ends is not None:
                    for corner, at in zip(edge.ends, (edge.points[0], edge.points[-1]), strict=True):
                        self.assertLess(float(np.abs(found.corners[corner].at - at).max()), 1e-6, name)

    def test_two_equal_rods_crossing(self) -> None:
        """Their sides cross in two ellipses, which cross each other where the two touch: four edges between two corners."""
        flat = Prism(Frame.along((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), Disc(3.0), -10.0, 10.0)
        up = Prism(Frame.along((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), Disc(3.0), -10.0, 10.0)
        found = edges([(flat, True), (up, True)], (-10.0, -3.0, -10.0), (10.0, 3.0, 10.0))
        self.assertEqual(counts(found), (4, 4, 0, 2, 4))
        self.assertEqual(sorted(round(abs(float(c.at[1])), 6) for c in found.corners), [3.0, 3.0])
        inside = [e.length for e in found.edges if e.turn == "inside"]
        self.assertLess(max(inside) - min(inside), 1e-6)

    def test_blocks_that_only_share_an_edge_are_said_to(self) -> None:
        with self.assertRaises(NotToldError):
            edges([(BLOCK, True), (box(20, 15, 0, 30, 25, 10), True)], LOW, (30.0, 25.0, HIGH[2]))

    def test_an_angle_of_a_degree_is_an_edge(self) -> None:
        """A block's top turned down by one from half way along: its edge there, and how much it turns."""
        lean = math.radians(1.0)
        way = (math.sin(lean), 0.0, math.cos(lean))
        from forge_checks.csg import Inter
        from forge_checks.shapes import Halfspace

        steps: list[tuple[Node, bool]] = [(Inter((BLOCK, Halfspace((0.0, 0.0, 10.0), way))), True)]
        found = edges(steps, LOW, HIGH)
        slight = [e for e in found.edges if e.angle < 0.1]
        self.assertEqual([e.turn for e in slight], ["outside"])
        self.assertAlmostEqual(slight[0].angle, lean, delta=1e-9)
        self.assertAlmostEqual(slight[0].length, 30.0, delta=1e-9)


class Letters(unittest.TestCase):
    def test_a_letters_corners_have_edges_of_their_own(self) -> None:
        """An engraved L: six corners, each an edge down its groove's wall, a mouth's and a floor's edge on each side."""
        for text, wanted in (("L", (19, 11, 0, 20, 0)), ("I", (16, 8, 0, 16, 0)), ("O", (14, 2, 0, 8, 4))):
            with self.subTest(text=text):
                found = told([
                    item("a", "block", length=30, width=20, height=6),
                    item("t", "text", on=("a", "+z"), text=text, height=8, depth=1.0, mode={"choose": "engrave", "from": SO},
                         place={"u": 0.0, "v": 0.0})])  # fmt: skip
                self.assertEqual(counts(found), wanted)


class Compiled(unittest.TestCase):
    """The compiled edges and the NumPy ones they are held to: as many of each turn between the same surfaces, as long, and
    the same corners; where they aren't told, for the same reason."""

    #: Generated parts, each of which some of it is said in its own way: letters, holes that lean or cross, roundings.
    SEEDS = (301, 312, 320, 344, 356)

    def same(self, steps: list[tuple[Node, bool]], lo: Any, hi: Any) -> None:
        found: list[Any] = []
        for numpy in (False, True):
            with fv.numpy_twin() if numpy else nullcontext():
                try:
                    found.append(edges(steps, lo, hi))
                except NotToldError as why:
                    found.append(str(why).split(" at ")[0].split(" by ")[0])
        ours, theirs = found
        if isinstance(ours, str) or isinstance(theirs, str):
            self.assertEqual(ours, theirs)
            return
        kinds = [sorted((e.turn, e.faces, e.through, e.closed, e.out) for e in one.edges) for one in found]
        self.assertEqual(*kinds)
        self.assertEqual(len(ours.corners), len(theirs.corners))
        long = [sorted(e.length for e in one.edges) for one in found]
        np.testing.assert_allclose(*long, rtol=2e-3)
        corners = [sorted(tuple(np.round(c.at, 5) + 0.0) for c in one.corners) for one in found]
        np.testing.assert_allclose(*corners, atol=2e-5)

    @unittest.skipIf(fv.library() is None, "no compiled library here")
    def test_of_every_plain_shape(self) -> None:
        for name, (steps, lo, hi, _) in SHAPES.items():
            with self.subTest(shape=name):
                self.same(steps, lo, hi)

    @unittest.skipIf(fv.library() is None, "no compiled library here")
    def test_of_letters_and_generated_parts(self) -> None:
        from forge_eval.generator import generate
        from v2_exit4 import _spec

        specs = [_spec(generate(seed).items) for seed in self.SEEDS]
        specs += [confirmed([
            item("a", "block", length=30, width=20, height=6),
            item("t", "text", on=("a", "+z"), text=text, height=8, depth=1.0, mode={"choose": "engrave", "from": SO},
                 place={"u": 0.0, "v": 0.0})]).spec for text in ("L", "O")]  # fmt: skip
        for n, spec in enumerate(specs):
            with self.subTest(spec=n):
                part = oracle(spec, place(spec))
                self.same([(s.node, s.adds) for s in part.steps if s.form == "both"], part.lo, part.hi)

    def test_two_surfaces_that_touch_along_a_line_are_said_to_at_once(self) -> None:
        """A round hollow as wide as its block is high: found after thousands of cells, not millions."""
        for numpy in (False, True):
            with fv.numpy_twin() if numpy else nullcontext(), self.assertRaisesRegex(TouchingError, "two of its surfaces touch"):
                edges([(BLOCK, True), (Prism(Frame.along((0.0, -15.0, 5.0), (0.0, 1.0, 0.0)), Disc(5.0), 0.0, 4.0), False)], LOW, HIGH)


class BuiltParts(unittest.TestCase):
    #: Generated parts whose shape is exact throughout: roundings, tangent walls, leaning holes, cuts across cuts.
    SEEDS = (301, 320, 344, 356, 358)

    @needs_occ
    def test_they_are_the_built_parts(self) -> None:
        """As long in all, outside and inside, as those of the STEP file built of the same spec; no smooth one that isn't
        in it (a file has more: where one surface is cut in two)."""
        from forge_checks.stepview import open_step
        from forge_checks.view import ViewProxy
        from forge_eval.generator import generate
        from forge_occ.export import StepPart, write_step
        from v2_exit4 import _built, _spec

        for seed in self.SEEDS:
            with self.subTest(seed=seed):
                spec = _spec(generate(seed).items)
                part = oracle(spec, place(spec))
                self.assertEqual({s.form for s in part.steps}, {"both"})
                joins = ViewProxy(open_step(write_step([StepPart("part", _built(spec)[1].result.shape)]))).joins()
                built = Counter[str]()
                for n in np.unique(joins.edge):
                    rows = joins.edge == n
                    points, turn = joins.points[rows], math.degrees(float(np.median(joins.turn[rows])))
                    kind = "smooth" if abs(turn) < 0.012 else "outside" if turn > 0 else "inside"
                    built[kind] += float(np.sqrt(((points[1:] - points[:-1]) ** 2).sum(axis=1)).sum())  # type: ignore[assignment]
                ours = Counter[str]()
                for edge in edges([(s.node, s.adds) for s in part.steps], part.lo, part.hi).edges:
                    ours[edge.turn] += edge.length  # type: ignore[assignment]
                for kind in ("outside", "inside"):
                    self.assertAlmostEqual(ours[kind], built[kind], delta=1e-3 * built[kind] + 0.01)
                self.assertLess(ours["smooth"], 1.001 * built["smooth"] + 0.01)


if __name__ == "__main__":
    unittest.main()

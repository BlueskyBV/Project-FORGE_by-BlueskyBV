"""forge_checks.euler: the spec's own shape's Euler number, told from its solids with nothing built and no point tried."""

from __future__ import annotations

import math
import sys
import unittest
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from forge_checks import euler as counting
from forge_checks import oracle as oracle_module
from forge_checks.classes import Verdict
from forge_checks.csg import Inter, Node
from forge_checks.euler import NotToldError, counted, euler
from forge_checks.oracle import ExpectedTopology, Oracle, oracle
from forge_checks.place import place
from forge_checks.shapes import (
    Ball,
    Disc,
    Frame,
    Frustum,
    Halfspace,
    Polygon,
    Prism,
    RoundRect,
    Torus,
)
from forge_checks.topology import judge_topology
from forge_checks.view import Topology
from forge_numeric import vector as fv
from v2_short import SO, confirmed, ending, item

UP = Frame.along((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
ACROSS = Frame.along((0.0, 0.0, 5.0), (1.0, 0.0, 0.0))
BLOCK = Prism.box((-20.0, -15.0, 0.0), (20.0, 15.0, 10.0))
LOW, HIGH = (-20.0, -15.0, 0.0), (20.0, 15.0, 10.0)


def rod(r: float, t0: float, t1: float, at: tuple[float, float, float] = (0.0, 0.0, 0.0), way: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> Prism:
    return Prism(Frame.along(at, way), Disc(r), t0, t1)


def box(*sizes: float) -> Prism:
    x0, y0, z0, x1, y1, z1 = sizes
    return Prism.box((x0, y0, z0), (x1, y1, z1))


#: What is made in order (added or taken away), the box it is all in, and its Euler number: its pieces and sealed hollows
#: less its through-holes.
SHAPES: dict[str, tuple[list[tuple[Node, bool]], tuple[float, float, float], tuple[float, float, float], int]] = {
    "a block": ([(BLOCK, True)], LOW, HIGH, 1),
    "two blocks apart": ([(BLOCK, True), (box(30, 0, 0, 40, 5, 5), True)], LOW, (40.0, 15.0, 10.0), 2),
    "a hole through it": ([(BLOCK, True), (rod(3, -1, 11), False)], LOW, HIGH, 0),
    "a hole ending on both its faces": ([(BLOCK, True), (rod(3, 0, 10), False)], LOW, HIGH, 0),
    "a hole 0.01 mm across": ([(BLOCK, True), (rod(0.005, -1, 11, (3.0, 4.0, 0.0)), False)], LOW, HIGH, 0),
    "a blind one": ([(BLOCK, True), (rod(3, 4, 10), False)], LOW, HIGH, 1),
    "a blind one, 0.01 mm of floor left": ([(BLOCK, True), (rod(3, 0.01, 10), False)], LOW, HIGH, 1),
    "a sealed hollow": ([(BLOCK, True), (rod(3, 4, 8), False)], LOW, HIGH, 2),
    "a round sealed hollow": ([(BLOCK, True), (Ball((0.0, 0.0, 5.0), 3.0), False)], LOW, HIGH, 2),
    "a sealed hollow round a pillar": ([(BLOCK, True), (rod(6, 4, 8), False), (rod(2, 3, 9), True)], LOW, HIGH, 1),
    "a boss": ([(BLOCK, True), (rod(3, 10, 18), True)], LOW, (20.0, 15.0, 18.0), 1),
    "a boss, bored through all": ([(BLOCK, True), (rod(3, 10, 18), True), (rod(1.5, 0, 18), False)], LOW, (20.0, 15.0, 18.0), 0),
    "a boss, an equal bore through it": ([(BLOCK, True), (rod(3, 10, 18), True), (rod(3, 0, 18), False)], LOW, (20.0, 15.0, 18.0), 0),
    "a ring": ([(Torus(UP, 10.0, 3.0), True)], (-13.0, -13.0, -3.0), (13.0, 13.0, 3.0), 0),
    "a ball": ([(Ball((1.0, 2.0, 3.0), 4.0), True)], (-3.0, -2.0, -1.0), (5.0, 6.0, 7.0), 1),
    "a cone to a point": ([(Frustum(UP, 0, 10, 5, 0), True)], (-5.0, -5.0, 0.0), (5.0, 5.0, 10.0), 1),
    "holes crossing": ([(BLOCK, True), (rod(3, -1, 11), False), (Prism(ACROSS, Disc(2.0), -30, 30), False)], LOW, HIGH, -2),
    "equal holes crossing": ([(BLOCK, True), (rod(3, -1, 11), False), (Prism(ACROSS, Disc(3.0), -30, 30), False)], LOW, HIGH, -2),
    "a slot": ([(BLOCK, True), (Prism(UP, RoundRect(8, 3, (3, 3, 3, 3)), -1, 11), False)], LOW, HIGH, 0),
    "a six-sided hole": (
        [(BLOCK, True), (Prism(UP, Polygon(tuple((4 * math.cos(k * math.pi / 3 + 0.2), 4 * math.sin(k * math.pi / 3 + 0.2)) for k in range(6))), -1, 11), False)],
        LOW, HIGH, 0),
    "a foot past the edge": ([(BLOCK, True), (box(-2, 8, 10, 3, 22, 14), True)], LOW, (20.0, 22.0, 14.0), 1),
    "a round foot past the edge": ([(BLOCK, True), (rod(3, 10, 18, (5.0, 15.0, 0.0)), True)], LOW, (20.0, 18.0, 18.0), 1),
    "a foot past the edge, and a leg back down": (
        [(BLOCK, True), (box(-2, 8, 10, 3, 22, 14), True), (box(-2, 18, 0, 3, 22, 10), True)], LOW, (20.0, 22.0, 14.0), 1),
    "a handle": (
        [(BLOCK, True), (box(-2, -5, 10, 3, -3, 14), True), (box(-2, 3, 10, 3, 5, 14), True), (box(-2, -5, 14, 3, 5, 16), True)],
        LOW, (20.0, 15.0, 16.0), 0),
    "a corner cut off slanting": (
        [(Inter((BLOCK, Halfspace((15.0, 10.0, 6.0), tuple(x / math.sqrt(3.0) for x in (1.0, 1.0, 1.0))))), True)], LOW, HIGH, 1),
    "a leaning hole": ([(BLOCK, True), (rod(2, -30, 30, (0.0, 0.0, 5.0), (0.6, 0.0, 0.8)), False)], LOW, HIGH, 0),
    "a hole cut in two by a hole across its end": (
        [(BLOCK, True), (rod(3, 5, 11), False), (Prism(ACROSS, Disc(1.0), -30, 30), False)], LOW, HIGH, -1),
}  # fmt: skip


def turned(node: Prism | Frustum | Torus, by: Frame) -> Node:
    """A solid moved: its frame's origin and ways each taken to another frame."""
    f = node.frame

    def way(x: tuple[float, float, float]) -> tuple[float, float, float]:
        return tuple(by.turn(np.array([x[0]]), np.array([x[1]]), np.array([x[2]]))[0].tolist())

    return replace(node, frame=Frame(tuple(by.world(*(np.array([x]) for x in f.origin))[0].tolist()), way(f.u), way(f.v), way(f.w)))


class ShapesTest(unittest.TestCase):
    def test_each_shapes_number_is_told(self) -> None:
        for name, (steps, lo, hi, wanted) in SHAPES.items():
            with self.subTest(shape=name):
                self.assertEqual(euler(steps, lo, hi), wanted)

    def test_a_shape_turned_any_way_has_the_same(self) -> None:
        """No cut of a cell then runs along any of its walls."""
        by = Frame.along((3.0, -2.0, 1.0), (0.36, 0.48, 0.8))
        for name in ("a hole through it", "a sealed hollow round a pillar", "holes crossing", "a slot", "a handle", "a six-sided hole"):
            steps, lo, hi, wanted = SHAPES[name]
            ends = by.world(*np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]).T)
            with self.subTest(shape=name):
                moved = [(turned(node, by), adds) for node, adds in steps]  # type: ignore[arg-type]
                self.assertEqual(euler(moved, tuple(ends.min(axis=0).tolist()), tuple(ends.max(axis=0).tolist())), wanted)

    def test_what_touches_along_a_line_isnt_told(self) -> None:
        """Two blocks that share an edge, or a rod's side on a face's: neither joined nor apart. It is said, however far cut."""
        lying = Frame.along((0.0, 0.0, 13.0), (0.6, 0.8, 0.0))
        for steps, high, wanted in (
            ([(BLOCK, True), (box(20, 15, 0, 30, 25, 10), True)], (30.0, 25.0, 10.0), r"what meets at \(20, 15, .*\) isn't told"),
            ([(BLOCK, True), (Prism(lying, Disc(3.0), -5, 5), True)], (20.0, 15.0, 16.0), r"two of its surfaces touch at \(.*, .*, 10\)"),
            ([(BLOCK, True), (Ball((3.0, 4.0, 13.0), 3.0), True)], (20.0, 15.0, 16.0), r"at \(3, 4, 10\)"),
        ):  # fmt: skip
            with self.assertRaisesRegex(NotToldError, wanted):
                euler(steps, LOW, high)

    def test_blocks_sharing_a_corner_are_one_piece(self) -> None:
        """A corner's rays each stay where they are, however the walls through it lie: it is told by its point."""
        self.assertEqual(euler([(BLOCK, True), (box(20, 15, 10, 30, 25, 20), True)], LOW, (30.0, 25.0, 20.0)), 1)

    def test_too_fine_a_shape_is_said_to_be(self) -> None:
        with patch.object(counting, "_MOST", 50), self.assertRaisesRegex(NotToldError, "too fine for its size: more than 50 cells"):
            euler(*SHAPES["holes crossing"][:3])


class TwinTest(unittest.TestCase):
    """The compiled count and the NumPy one it is held to: the same number, of the same cells."""

    @unittest.skipIf(fv.library() is None, "no compiled library here")
    def test_each_shape(self) -> None:
        for name, (steps, lo, hi, wanted) in SHAPES.items():
            with self.subTest(shape=name):
                compiled = counted(steps, lo, hi)
                with fv.numpy_twin():
                    self.assertEqual(counted(steps, lo, hi), compiled)
                self.assertEqual(compiled[0], wanted)

    @unittest.skipIf(fv.library() is None, "no compiled library here")
    def test_drawn_parts(self) -> None:
        """Letters, threads, leaning items, roundings of roundings and long parts among them, in both their forms."""
        for seed in (9, 20, 31, 42, 47, 48, 100_006, 100_026, 200_006):
            spec = confirmed(v2_fuzz.draw(seed)).spec
            part = oracle(spec, place(spec))
            for form in ("inner", "outer"):
                steps = [(s.node, s.adds) for s in part.steps if s.form in ("both", form)]
                with self.subTest(seed=seed, form=form):
                    self.assertEqual(self.said(steps, part), self.said(steps, part, numpy=True))

    @staticmethod
    def said(steps: list[tuple[Node, bool]], part: Oracle, *, numpy: bool = False) -> int | str:
        with fv.numpy_twin() if numpy else nullcontext():
            try:
                return euler(steps, part.lo, part.hi)
            except NotToldError as why:
                return str(why)


class SidesTest(unittest.TestCase):
    """What each kind of side says holds at every place of it in a cell."""

    def test_a_cells_reach_and_ways_hold_all_of_it(self) -> None:
        sides = counting._Sides()
        lean = Frame.along((1.0, -2.0, 0.5), (0.48, 0.6, 0.64))
        for node in (Prism(lean, RoundRect(8, 5, (2, 0, 1, 3)), -3, 6), Frustum(lean, -2, 9, 6, 2), Ball((1.0, 2.0, 3.0), 5.0), Torus(lean, 7.0, 2.0),
                     Torus(lean, -3.0, 6.0)):  # fmt: skip
            sides.made(node)
        rng = np.random.default_rng(5)
        for k, side in enumerate(sides.each):
            middle, half = rng.uniform(-9.0, 9.0, (400, 3)), np.exp(rng.uniform(math.log(0.01), math.log(2.0), (400, 3)))
            gap, reach = side.gap(middle), side.reach(half)
            row, way, spread = side.ways(middle, half)
            for _ in range(40):
                at = middle + rng.uniform(-1.0, 1.0, (400, 3)) * half
                here = side.gap(at)
                self.assertLessEqual(float((np.abs(here - gap) - reach).max()), 1e-9, (k, side))
                # Its normal at places of the cell, by how the gap grows there: none is out of the ways' own hull, so any
                # way each of them goes along (more than by its spread) goes along it.
                normal = np.stack([(side.gap(at + step) - side.gap(at - step)) / 2e-6 for step in 1e-6 * np.eye(3)], axis=1)
                along = rng.normal(size=(400, 3))
                along /= np.sqrt((along * along).sum(axis=1))[:, None]
                least = np.full(400, np.inf)
                np.minimum.at(least, row, (way * along[row]).sum(axis=1) - spread)
                near = np.abs(here) < 0.05  # (the ways are those of the surface; the gap's own, close to it)
                sure = near & (least > 0.12)
                self.assertGreaterEqual(float((normal * along).sum(axis=1)[sure].min(initial=1.0)), 0.0, (k, side))

    def test_one_surface_is_one_side(self) -> None:
        """A boss's foot and the face it stands on; a rod and an equal one along the same axis, the other way."""
        sides = counting._Sides()
        face, foot = sides.made(Halfspace((0.0, 0.0, 10.0), (0.0, 0.0, 1.0))), sides.made(Halfspace((5.0, 3.0, 10.0), (0.0, 0.0, -1.0)))
        self.assertEqual(foot, ~face)  # type: ignore[operator]
        first, second = sides.made(rod(3, 0, 5)), sides.made(rod(3, -9, -5, (0.0, 0.0, 3.0), (0.0, 0.0, -1.0)))
        self.assertEqual(first[1][2], second[1][2])  # type: ignore[index]

    def test_what_there_is_round_a_point(self) -> None:
        """Planes through one point part what is round it: three any way in 8; four in 14, not 16; three through one line and
        one across it in 12; five, two threes of them through a line each, in 18; and each place about it is in one of those."""
        across = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.48, 0.6, 0.64)]
        line = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.6, 0.8, 0.0), (0.0, 0.0, 1.0)]
        rng = np.random.default_rng(7)
        for normals, wanted in ((across[:3], 8), (across, 14), (line, 12), ([*line, (0.0, 0.6, 0.8)], 18)):
            n = np.array(normals)
            found = counting._round_a_point(n)
            self.assertEqual(len(found), wanted)
            inside = (rng.normal(size=(5000, 3)) @ n.T) < 0.0
            self.assertLessEqual({tuple(row) for row in np.unique(inside, axis=0).tolist()}, found)

    def test_a_corner_that_is_only_air_isnt_one(self) -> None:
        """A flat wall, a round one it runs on into and a wall across through one edge, and a face across that: of the
        ways of being in and out of them beside the round wall, what is inside the flat one and out of the round one there
        is no place of (a wall's top edge rounded, where the wall turns into a round: draft 400081)."""
        spec = confirmed(v2_fuzz.draw(400_081)).spec
        part = oracle(spec, place(spec))
        steps = [(s.node, s.adds) for s in part.steps if s.item in ("ext1", "fil2")]
        self.assertEqual(euler(steps, part.lo, part.hi), 1)
        self.assertEqual(oracle_module._euler(part)[0], 1)

    def test_three_planes_through_a_line_make_six_corners(self) -> None:
        """Of the eight ways of being in and out of them, two there is no place of."""
        sides = [counting._Flat(np.array(n), 0.0) for n in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.6, 0.8, 0.0))]
        rows = {k: (np.arange(8) >> k) & 1 == 1 for k in range(3)}
        can = counting._can_be(rows, sides)
        gone = [tuple(bool(rows[k][i]) for k in range(3)) for i in np.flatnonzero(~can).tolist()]
        self.assertEqual(sorted(gone), [(False, False, True), (True, True, False)])


class JudgedTest(unittest.TestCase):
    """A built part is held to it."""

    @staticmethod
    def built(voids: int, *genus: int, inner: int = 0) -> Topology:
        return Topology(shells=len(genus) + voids, solids=len(genus), voids=voids, open_edges=0, bad_edges=0, bad_vertices=0, bad_triangles=0,
                        self_intersections=0, misnested=0, genus=genus, handles=sum(genus) + inner)  # fmt: skip

    def test_a_hole_more_or_fewer_fails(self) -> None:
        expected = ExpectedTopology(1, 0, -3, ())
        self.assertIs(judge_topology(expected, self.built(0, 4)).verdict, Verdict.PASS)
        for genus in (3, 5):
            found = judge_topology(expected, self.built(0, genus))
            self.assertIs(found.verdict, Verdict.FAIL)
            self.assertEqual([(f.what, f.expected, f.found) for f in found.findings], [("through-holes", "4", str(genus))])

    def test_a_way_round_a_pillar_in_a_sealed_hollow_counts(self) -> None:
        expected = ExpectedTopology(1, 1, 1, ())
        self.assertIs(judge_topology(expected, self.built(1, 0, inner=1)).verdict, Verdict.PASS)
        self.assertIs(judge_topology(expected, self.built(1, 0)).verdict, Verdict.FAIL)

    def test_another_count_than_one_not_sure_is_said(self) -> None:
        """A post's rounded edges uncover a letter's groove under it: the part has three passages the spec's shape without
        them has not (fuzz draft 689)."""
        expected = ExpectedTopology(1, 0, 0, (), sure=False)
        self.assertEqual(judge_topology(expected, self.built(0, 1)).unchecked, ())
        found = judge_topology(expected, self.built(0, 4))
        self.assertIs(found.verdict, Verdict.PASS)
        self.assertRegex(found.unchecked[0], "the part has 4, and the spec's shape 1 without what it is only bounded at")

    def test_uncounted_is_said(self) -> None:
        found = judge_topology(ExpectedTopology(1, 0, None, ("through-holes are not counted yet: what meets at (1, 2, 3) isn't told",)), self.built(0, 4))
        self.assertIs(found.verdict, Verdict.PASS)
        self.assertEqual(found.unchecked, ("through-holes are not counted yet: what meets at (1, 2, 3) isn't told",))


class BoundedTest(unittest.TestCase):
    """Parts whose shape is only bounded somewhere: the two bounds' own shapes, a rounding wholly taken off or not at all,
    can differ, and what the part has before any rounding says which is its own."""

    #: Drafts (tests/v2_fuzz.py) whose bounds differ, and the numbers of the parts built of them. The last's bounds agree,
    #: each with a passage more than the part has.
    DRAFTS = ((47, 1), (87, 0), (129, 0), (153, 2), (280, 1))

    def test_the_parts_own_number(self) -> None:
        for seed, wanted in self.DRAFTS:
            with self.subTest(seed=seed):
                spec = confirmed(v2_fuzz.draw(seed)).spec
                self.assertEqual(oracle_module._euler(oracle(spec, place(spec))), (wanted, False, ""))

    def test_bounds_that_agree_make_it_sure(self) -> None:
        for seed, wanted in ((20, 1), (52, 1)):
            with self.subTest(seed=seed):
                spec = confirmed(v2_fuzz.draw(seed)).spec
                self.assertEqual(oracle_module._euler(oracle(spec, place(spec))), (wanted, True, ""))

    def test_a_cut_by_what_is_bounded_leaves_it_unsure(self) -> None:
        """A thread whose groove breaks into a letter's beside it: the part built has a passage more, and is right."""
        items = [
            item("a", "cylinder", diameter=20, length=15),
            item("t", "text", on=("a", "+end"), text="K", height=5, depth=1.6, mode={"choose": "engrave", "from": SO},
                 place={"u": 0.0, "v": 6.0}),
            item("m", "thread", of="a", designation="M20", length=8, hand={"choose": "right", "from": SO})]  # fmt: skip
        for some, sure in ((items, False), ([items[0], items[2]], True)):
            spec = confirmed(some).spec
            self.assertEqual(oracle_module._euler(oracle(spec, place(spec))), (1, sure, ""))
        if find_spec("OCP") is None:
            self.skipTest("built by OpenCascade, which isn't here")
        self.assertEqual(ending(items)[0], "passed")


if __name__ == "__main__":
    unittest.main()

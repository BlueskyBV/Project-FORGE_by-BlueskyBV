"""V2: the generator's parts whose leaning items' joints and leaning holes' rims are rounded (V2-stage4b-0d1.md, 6): its
own solids for them (``forge_eval.truth.Wedge``, ``OvalRing``), made from what the definitions mean and held to the
judge's; and parts drawn, their truth held by the judge as a mesh and as a B-rep.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_detection
import v2_exit4
import v2_truth_occ
from forge_checks.csg import bound
from forge_checks.judge import Judge
from forge_checks.oracle import oracle
from forge_checks.place import place
from forge_checks.rounds import OvalEdge
from forge_checks.view import Side, ViewProxy
from forge_eval.generator import Case, generate
from forge_eval.truth import Corner, OvalRing, Wedge, bounds
from v2_occ import needs_occ

#: Seeds whose parts have one: a boss, a block bevelled, a hole blind, a row of posts.
SEEDS = (264, 307, 251, 1954)


def _rounded(case: Case) -> list[str]:
    """The items rounded where they lean on their faces, or lean into them."""
    return [f.of for f in case.plan if f.id.startswith("foot_") and f.of is not None]


class ItsSolids(unittest.TestCase):
    def test_the_ball_by_what_it_means_is_the_judge_s_corner(self) -> None:
        rng = np.random.default_rng(3)
        for tilt in (3.0, 20.0, 45.0, 65.0, 74.0):
            c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
            for radius, size in ((4.0, 0.8), (3.0, 1.0)):
                with self.subTest(tilt=tilt, radius=radius, size=size):
                    where = ((1.0, 2.0, 3.0), (0.0, 0.0, 1.0), (0.6 * s, 0.8 * s, c), radius)
                    ring = OvalRing(*where, size)
                    lo, hi = bounds(ring)
                    points = rng.uniform(lo - 0.3, hi + 0.3, (30000, 3))
                    held = ring.contains(points)
                    self.assertGreater(int(held.sum()), 200)
                    self.assertTrue(np.array_equal(held, bound(OvalEdge(*where).node(size), points) < 0))
                    self.assertTrue(np.all((points[held] >= lo) & (points[held] <= hi)))

    def test_a_wedge_of_square_faces_is_a_corner(self) -> None:
        points = np.random.default_rng(4).uniform(-0.2, 2.0, (20000, 3))
        for round_ in (True, False):
            where = ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.5, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.2, round_)
            self.assertTrue(np.array_equal(Wedge(*where).contains(points), Corner(*where).contains(points)))

    def test_a_wedge_by_the_ball_s_middle(self) -> None:
        # Between faces 60 and 120 degrees apart, the ball touches them size / tan(half) from the edge.
        for turn in (60.0, 120.0):
            t = math.radians(turn)
            wedge = Wedge((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0, (1.0, 0.0, 0.0), (math.cos(t), math.sin(t), 0.0), 2.0, True)
            self.assertAlmostEqual(wedge.back, 2.0 / math.tan(t / 2), places=12)
            way = np.array([math.cos(t / 2), math.sin(t / 2), 0.0])
            last = 2.0 / math.sin(t / 2) - 2.0  # as far along their middle as the ball
            middle = np.array([[0.0, 0.0, 0.5]])
            self.assertTrue(wedge.contains(middle + (last - 1e-9) * way)[0])
            self.assertFalse(wedge.contains(middle + (last + 1e-9) * way)[0])


class ItsParts(unittest.TestCase):
    def test_the_judge_and_the_truth_agree_on_every_side(self) -> None:
        for seed in SEEDS:
            with self.subTest(seed=seed):
                case = generate(seed)
                self.assertTrue(_rounded(case))
                assert case.truth is not None
                spec = v2_detection._spec(case.items)
                part = oracle(spec, place(spec))
                rng = np.random.default_rng(seed)
                for step in case.truth.steps:
                    if not isinstance(step.solid, (Wedge, OvalRing)):
                        continue
                    lo, hi = bounds(step.solid)
                    points = rng.uniform(lo - 0.2, hi + 0.2, (4000, 3))
                    points = points[~case.truth.unsure(points)]
                    side = part.classify(points)
                    inside = case.truth.inside(points)
                    self.assertFalse(bool((inside & (side == Side.OUT)).any()))
                    self.assertFalse(bool((~inside & (side == Side.IN)).any()))

    def test_the_truth_as_a_mesh_and_its_faults(self) -> None:
        report = v2_detection.Report()
        for seed in SEEDS[:2]:
            v2_detection.judge_part(seed, report, leaves=2, taken=False, transforms=())
        self.assertEqual((report.held, report.missed, report.unsound), ([], [], 0))

    @needs_occ
    def test_the_truth_as_a_b_rep(self) -> None:
        from forge_occ.view import BrepView

        for seed in SEEDS:
            with self.subTest(seed=seed):
                case = generate(seed)
                shape = v2_truth_occ.build(case.truth)
                verdict = Judge.of(v2_detection._spec(case.items)).view(ViewProxy(BrepView(shape)), "B-rep", 7)
                self.assertEqual(v2_exit4._held(verdict), [])


class CornersLeftUnsaidTests(unittest.TestCase):
    def test_a_turned_foot_s_corner_is_all_in_its_zone(self) -> None:
        """Where the bevels of a turned foot's two edges meet, the truth leaves the corner unsaid, in a box along the part's
        axes: the square between them reaches farther along those than it is wide (generated part 2028, a tab turned 31.5
        degrees: 0.2 mm of its joint's bevel out of its zone, and a sound part graded wrong)."""
        from types import SimpleNamespace

        from forge_eval.generator import _corner_zone
        from forge_numeric import scalar as fs

        for turn in (0.0, 31.5, 45.0, 80.0):
            c, s = fs.cos(math.radians(turn)), fs.sin(math.radians(turn))
            ways = np.array([0.0, c, s]), np.array([0.0, -s, c])
            part = SimpleNamespace(zones=[])
            _corner_zone(part, np.zeros(3), 2.45, 0.3, ways)  # type: ignore[arg-type]
            lo, hi = np.array(part.zones[0])
            for a in (-2.75, 2.75):
                for b in (-2.75, 2.75):
                    corner = a * ways[0] + b * ways[1]
                    self.assertTrue(np.all((lo < corner) & (corner < hi)), turn)

if __name__ == "__main__":
    unittest.main()

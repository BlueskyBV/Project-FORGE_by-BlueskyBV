"""V2: the generator's parts whose tabs' edges are rounded (tab.md, "Edges"; ``generator._rounded_last_now_and_then``):
a square tab's vertical edges, the edges round its top and its joint, a round-ended tab's rim, which either name takes
all of, and its joint; its truth held by the judge as points, as a mesh with its faults, and as a B-rep.
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_detection
import v2_exit4
import v2_truth_occ
from forge_checks.judge import Judge
from forge_checks.oracle import oracle
from forge_checks.place import place
from forge_checks.view import Side, ViewProxy
from forge_eval.generator import Case, Feature, _rooms, generate, mutants, render
from forge_eval.truth import RingCorner, bounds
from v2_occ import needs_occ

#: Seeds whose parts have one: a round-ended tab's rim with a hole through it, one bevelled, its joint; a square tab's
#: top, its joint, its vertical edges.
SEEDS = (196, 603, 180, 53, 247, 245)


def _rounded(case: Case) -> list[Feature]:
    return [f for f in case.plan if f.id.startswith("edge_")]


class ItsParts(unittest.TestCase):
    def test_the_judge_and_the_truth_agree_on_every_side(self) -> None:
        for seed in SEEDS:
            with self.subTest(seed=seed):
                case = generate(seed)
                names = {f.id for f in _rounded(case)}
                self.assertTrue(names)
                assert case.truth is not None
                spec = v2_detection._spec(case.items)
                part = oracle(spec, place(spec))
                rng = np.random.default_rng(seed)
                for step in case.truth.steps:
                    if step.item not in names:
                        continue
                    lo, hi = bounds(step.solid)
                    points = rng.uniform(lo - 0.2, hi + 0.2, (4000, 3))
                    points = points[~case.truth.unsure(points)]
                    side = part.classify(points)
                    inside = case.truth.inside(points)
                    self.assertFalse(bool((inside & (side == Side.OUT)).any()))
                    self.assertFalse(bool((~inside & (side == Side.IN)).any()))

    def test_either_name_of_a_round_ended_tab_s_rim_is_one_part(self) -> None:
        case = generate(196)
        rim = next(f for f in _rounded(case))
        self.assertEqual(rim.choices["which"], "vertical")
        other = render(tuple(replace(f, choices={"which": "top"}) if f is rim else f for f in case.plan))
        assert case.truth is not None and other.truth is not None
        self.assertEqual(case.truth.steps, other.truth.steps)
        # ... so naming the other isn't one of its faults.
        self.assertNotIn("edges", {leaf for (item, leaf), _ in mutants(case) if item == rim.id})

    def test_the_rooms_round_half_a_ring_hold_it(self) -> None:
        ring = RingCorner((1.0, 2.0, 3.0), (0.0, 0.6, 0.8), 6.0, 0.0, (-1.0, 0.0), (0.0, -1.0), 1.5, True,
                          (1.0, 0.0, 0.0), (0.0, 3.141592653589793))  # fmt: skip
        lo, hi = bounds(ring)
        points = np.random.default_rng(5).uniform(lo, hi, (200000, 3))
        points = points[ring.contains(points)]
        self.assertGreater(len(points), 500)
        held = np.zeros(len(points), dtype=bool)
        for a, b in _rooms(ring):
            held |= ((points >= a - 1e-9) & (points <= b + 1e-9)).all(axis=1)
        self.assertTrue(held.all())

    def test_the_truth_as_a_mesh_and_its_faults(self) -> None:
        report = v2_detection.Report()
        for seed in (603, 247):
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


if __name__ == "__main__":
    unittest.main()

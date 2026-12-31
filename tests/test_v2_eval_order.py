"""The generator draws the order (V2-stage4b-0d2.md, 11): items listed out of it and said to be made after one another, cuts
across a rounded edge made after it, and cuts of the first body as it stood before a boss over their end."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from forge_eval.generator import Case, _with_its_hollow, draft_of, generate, mutants
from forge_eval.items.draw import DRAW
from forge_spec.draft import read_draft
from forge_spec.placement import solve

SEEDS = range(60)


class TheOrderIsDrawn(unittest.TestCase):
    cases: dict[int, Case]

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = {seed: generate(seed) for seed in SEEDS}

    def test_the_part_is_the_same_however_it_is_listed(self) -> None:
        """The solver makes the items in the generator's own order, whatever the draft's."""
        listed = {seed: case for seed, case in self.cases.items() if any(f.listed is not None for f in case.plan)}
        self.assertGreater(len(listed), 8)
        out_of_order = 0
        for seed, case in listed.items():
            draft = draft_of(case.items)
            spec, problems = read_draft(draft)
            assert spec is not None and not problems.faults, (seed, problems.faults)
            late = {f.id for f in case.plan if DRAW[f.kind].order_rank}
            late |= {f.id for f in case.plan if {*f.after} & late}
            rest = [f.id for f in case.plan if not _with_its_hollow(f, case.plan)]
            made = [name for name in dict.fromkeys(solve(spec).order) if name in rest]
            self.assertEqual(made, [i for i in rest if i not in late] + [i for i in rest if i in late], seed)
            out_of_order += [i["id"] for i in case.items] != [f.id for f in case.plan]
            if any(f.after for f in case.plan):
                self.assertEqual(draft["schema_version"], "1.19")
        self.assertGreater(out_of_order, 8)

    def test_a_cut_across_a_round(self) -> None:
        """Its truth is the rounded part less the cut: nothing of the cut is there, over the round too."""
        found = 0
        for seed, case in self.cases.items():
            rounds = {f.id for f in case.plan if DRAW[f.kind].rounds_edges}
            for f in case.plan:
                if not {*f.after} & rounds or not DRAW[f.kind].cut_out:
                    continue
                found += 1
                assert case.truth is not None
                last = next(step for step in reversed(case.truth.steps) if step.item == f.id)
                self.assertGreater(case.truth.steps.index(last), min(n for n, s in enumerate(case.truth.steps) if s.item in rounds), seed)
        self.assertGreaterEqual(found, 2)

    def test_a_cut_of_the_body_as_it_stood(self) -> None:
        """It ends in the plane the boss stands on; as of nothing, it goes on through the boss: a mutant."""
        found = 0
        for seed, case in self.cases.items():
            for f in case.plan:
                if f.end is None or not f.end.as_of:
                    continue
                found += 1
                boss = next(g for g in case.plan if g.kind == "boss" and case.plan.index(g) == case.plan.index(f) - 1)
                assert case.truth is not None
                copy, over = case.truth.copies[f.id][0], case.truth.copies[boss.id][0]
                axis, out = np.array(copy.point), np.array(over.direction)
                foot = axis + (np.array(over.point) - axis) @ out * out
                there = case.truth.inside(np.array([foot - 0.1 * out, foot + 0.1 * out]))
                self.assertEqual(there.tolist(), [False, True], seed)
                self.assertIn((f.id, "depth.as_of"), [at for at, _ in mutants(case)], seed)
        self.assertGreaterEqual(found, 2)


if __name__ == "__main__":
    unittest.main()

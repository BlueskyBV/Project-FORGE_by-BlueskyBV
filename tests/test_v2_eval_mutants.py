"""Rule R1, a mutant per leaf, on generated parts (tests/test_v2_eval_truth.py's helpers).

For every leaf field of every item, the part with that one value changed
beyond its tolerance, accepted by the solver as a part of its own, is
rejected by that leaf's own checks, or by face accounting where that alone
holds it (a line's words) (a change that leaves the shape as it was, a hole
through moved to the far face, is no mutant: face accounting says so).
Apart from tests/test_v2_eval_truth.py, as a file of its own, so that the
two share the time over two runners.
"""

from __future__ import annotations

import unittest
from typing import Any

from forge_checks.accounting import account_faces
from forge_checks.classes import Verdict
from forge_checks.measure import Probe
from forge_eval.generator import mutants
from forge_spec.placement import solve
from test_v2_eval_truth import (
    LEAVES,
    MUTATED,
    case,
    first_mutable,
    judged,
    same_shape,
    spec_of,
    unsaid,
    view_of,
)
from v2_meshes import HAVE_MANIFOLD


@unittest.skipUnless(HAVE_MANIFOLD, "the generated parts are built with manifold3d")
class AMutantPerLeaf(unittest.TestCase):
    def mutated(self, seed: int, kinds: tuple[str, ...] = (), least: int = 6) -> None:
        """A spread of a part's mutants (every item's, a few of each), or every mutant of its items of these ``kinds`` (at least ``least`` of them)."""
        if not view_of(case(seed)).topology().sound:
            self.skipTest("the mesh library made this part's mesh unsoundly")
        suite, part = judged(seed)
        found = list(mutants(case(seed)))
        if kinds:
            kind = {f.id: f.kind for f in case(seed).plan}
            chosen = [(key, m) for key, m in found if kind[key[0]] in kinds]
        else:
            chosen = found[:: max(1, len(found) // LEAVES)][:LEAVES]
        self.assertGreaterEqual(len(chosen), least)
        for (item, leaf), mutant in chosen:
            with self.subTest(seed=seed, item=item, leaf=leaf):
                self.assertEqual(
                    sum(
                        unsaid(a) != unsaid(b)
                        for a, b in zip(case(seed).items, mutant.items, strict=True)
                    ),
                    1,
                )
                self.assertEqual(
                    [str(i) for i in solve(spec_of(mutant.items)).issues], []
                )
                if same_shape(case(seed), mutant, item):
                    continue  # the same shape (a hole through, from the far face): no mutant
                view = view_of(mutant)
                if not view.topology().sound:
                    continue
                probe = Probe(view, part, suite.resolution)
                mine = [c for c in suite.checks if c.item == item and c.field == leaf]
                held = {
                    u.held_by
                    for u in suite.unchecked
                    if u.item == item and u.field == leaf
                }
                verdicts = [c.run(probe).verdict for c in mine]
                if Verdict.FAIL not in verdicts and "face accounting" in held:
                    # Held by face accounting (a line's words, its letters' height; a choice whose other shape
                    # differs by less than the tolerances, which no point tells): it fails there.
                    accounted = account_faces(part, view, 1.0)
                    self.assertIs(accounted.verdict, Verdict.FAIL, (item, leaf))
                    continue
                self.assertIn(Verdict.FAIL, verdicts, (item, leaf, verdicts))

    def test_a_thread_s_and_a_line_s_leaves(self) -> None:
        """Generated part 6, a threaded stud and a line of letters on it: every leaf of the thread's and the line's, mutated, is rejected (by the thread's own checks; by face accounting for the words)."""
        self.mutated(6, ("thread", "text"))

    def test_a_shell_s_leaves(self) -> None:
        """The first hollowed block with things in it whose shell has two leaves to change: each, mutated, is rejected."""
        self.mutated(
            first_mutable("a block hollowed, things in it", ("shell",), 2),
            ("shell",),
            2,
        )

    def test_a_rounding_s_leaves(self) -> None:
        """The first part with a block's edges all rounded and four leaves of its roundings to change (two roundings at least: each has two at most): each, mutated, is rejected. Five was asked until a rounding of a pocket's floor where it goes through everything, which has none, was no mutant (2b's second step): no part of the first thousand then had five."""
        self.mutated(
            first_mutable("a block's edges all rounded", ("fillet", "chamfer"), 4),
            ("fillet", "chamfer"),
            4,
        )

    def test_standing_outlines_leaves(self) -> None:
        """The first part with a revolution standing and six leaves of its outlines to change: each, mutated, is rejected."""
        self.mutated(
            first_mutable("a revolution standing", ("extrusion", "revolution"), 6),
            ("extrusion", "revolution"),
        )


def _mutant_test(seed: int) -> Any:
    def test(self: AMutantPerLeaf) -> None:
        self.mutated(seed)

    test.__doc__ = (
        f"Generated part {seed}: each mutated leaf is rejected by its own checks."
    )
    return test


for _seed in MUTATED:
    setattr(AMutantPerLeaf, f"test_part_{_seed}", _mutant_test(_seed))


if __name__ == "__main__":
    unittest.main()

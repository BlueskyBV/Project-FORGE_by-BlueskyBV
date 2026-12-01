"""Generated reference parts (tests/test_v2_eval_truth.py's helpers): each built with manifold3d from its truth.

Built with manifold3d from the truth, a generated part is a **reference
part**: its mesh passes face accounting at its honest deflection, and every
check compiled from its spec passes. The first twelve parts are built, and
each kept plan that once found a fault in the judge (tests/v2_regressions.py)
but those whose truth's mesh strays (``STRAYING_MESHES``): every second of
them here from the first, the rest in tests/test_v2_eval_reference_rest.py. A mesh the mesh
library makes unsoundly is no fair reference: such parts are counted and
skipped, and must stay rare. Apart from tests/test_v2_eval_truth.py, as a
file of its own, so that the two share the time over two runners.
"""

from __future__ import annotations

import unittest
from typing import Any

from forge_checks.accounting import account_faces
from forge_checks.classes import Verdict
from forge_checks.measure import Probe
from test_v2_eval_truth import BUILT, case, generated, judged, view_of
from v2_meshes import HAVE_MANIFOLD


def built(test: unittest.TestCase, seed: int) -> None:
    """A generated part built with manifold3d from its truth: accounted for, and every check compiled from its spec
    passes (skipped where the mesh library made its mesh unsoundly)."""
    suite, part = judged(seed)
    view = view_of(case(seed))
    if not view.topology().sound:
        test.skipTest("the mesh library made this part's mesh unsoundly")
    found = account_faces(part, view, 1.0)
    test.assertIs(found.verdict, Verdict.PASS, found.misses[:3])
    probe = Probe(view, part, suite.resolution)
    for check in suite.checks:
        with test.subTest(seed=seed, check=check.id):
            evidence = check.run(probe)
            test.assertIs(evidence.verdict, Verdict.PASS, evidence)


@unittest.skipUnless(HAVE_MANIFOLD, "the generated parts are built with manifold3d")
class GeneratedReferenceParts(unittest.TestCase):
    def built(self, seed: int) -> None:
        built(self, seed)

    def test_meshes_are_seldom_unsound(self) -> None:
        unsound = [
            seed for seed in range(40) if not view_of(generated(seed)).topology().sound
        ]
        self.assertLessEqual(len(unsound), 2, unsound)


def _built_test(seed: int) -> Any:
    def test(self: GeneratedReferenceParts) -> None:
        self.built(seed)

    test.__doc__ = f"Generated part {seed}: accounted for, and every check passes."
    return test


# Every second from the first; the rest, tests/test_v2_eval_reference_rest.py's.
for _seed in BUILT[0::2]:
    setattr(GeneratedReferenceParts, f"test_part_{_seed}", _built_test(_seed))


if __name__ == "__main__":
    unittest.main()

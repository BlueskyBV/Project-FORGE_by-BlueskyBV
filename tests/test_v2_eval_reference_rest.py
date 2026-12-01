"""Generated reference parts, the other half (tests/test_v2_eval_reference.py's): every second of them from the second.

Each built with manifold3d from its truth: its mesh passes face accounting
at its honest deflection, and every check compiled from its spec passes.
Apart from the first half, as a file of its own, so that the two share the
time over two runners.
"""

from __future__ import annotations

import unittest
from typing import Any

from test_v2_eval_reference import built
from test_v2_eval_truth import BUILT
from v2_meshes import HAVE_MANIFOLD


@unittest.skipUnless(HAVE_MANIFOLD, "the generated parts are built with manifold3d")
class TheOtherHalfOfTheReferenceParts(unittest.TestCase):
    """The reference parts every second from the second: accounted for, and every check passes."""


def _built_test(seed: int) -> Any:
    def test(self: TheOtherHalfOfTheReferenceParts) -> None:
        built(self, seed)

    test.__doc__ = f"Generated part {seed}: accounted for, and every check passes."
    return test


for _seed in BUILT[1::2]:
    setattr(TheOtherHalfOfTheReferenceParts, f"test_part_{_seed}", _built_test(_seed))


if __name__ == "__main__":
    unittest.main()

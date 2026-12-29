"""V2: a rounding made again closer is tried first where it can't hold the build up (forge_occ.bounded;
V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part).

Where OpenCascade holds a fillet or a chamfer only loosely, it is made again
with its surfaces approximated closer. On one shape that never finished: the
bevel of a rod's joint over a rod's end's rim (the rod standing 5.5 mm off
the end's middle). Tried first in a worker process, it is cut off after its
bound and left out: the bevel is refused, saying so, and the build goes on.
A retry that ends is made as before.
"""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ


def _rod_over_a_rim() -> tuple[Any, list[Any]]:
    """A rod 12.67 across, a rod 5 across standing on its -end 5.5 mm off its middle, over its rim, joined; and the
    arcs of the joint round the standing rod's foot (where its side meets the end)."""
    from forge_occ.bounded import _middle
    from forge_occ.occt import edges
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain

    rod = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 6.335, 25.35).Shape()
    standing = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, -5.5, -6.08), gp_Dir(0, 0, 1)), 2.5, 6.08).Shape()
    joined = ShapeUpgrade_UnifySameDomain(BRepAlgoAPI_Fuse(rod, standing).Shape(), True, True, True)
    joined.Build()
    shape = joined.Shape()
    foot = []
    for edge in edges(shape):
        x, y, z = _middle(edge)
        if abs(z) < 1e-6 and abs(math.hypot(x, y + 5.5) - 2.5) < 1e-6 and math.hypot(x, y) < 6.335:
            foot.append(edge)
    return shape, foot


@needs_occ
class ARetryIsBounded(unittest.TestCase):
    def test_one_that_never_ends_is_cut_off(self) -> None:
        from forge_occ import bounded, make
        from forge_occ.errors import OperationError
        from forge_occ.make import round_edges
        from forge_occ.occt import is_valid, volume

        shape, foot = _rod_over_a_rim()
        self.assertEqual(len(foot), 2)
        start = time.monotonic()
        with (mock.patch.object(bounded, "FLOOR", 3.0), mock.patch.object(bounded, "TIMES", 1.0),
              mock.patch.object(make, "_by_sections", lambda *args: None),
              self.assertRaises(OperationError) as said):  # fmt: skip
            round_edges(shape, foot, 0.4, bevel=True)
        self.assertLess(time.monotonic() - start, 60.0)
        self.assertIn("made closer, it ran past 3 s", str(said.exception))
        # Forge's own sections taken along the joint (forge_occ.sections) then make it, its ends square to the joint.
        with mock.patch.object(bounded, "FLOOR", 3.0), mock.patch.object(bounded, "TIMES", 1.0):
            made = round_edges(shape, foot, 0.4, bevel=True)
        self.assertTrue(is_valid(made.shape))
        added = volume(made.shape) - volume(shape)

        def beside(out: float) -> float:
            """What it adds ``out`` mm off the standing rod, all the way round within the end's rim."""
            r = 2.5 + out
            return (0.4 - out) * r * 2 * (math.pi - math.acos((6.335**2 - 5.5**2 - r * r) / (2 * 5.5 * r)))

        self.assertAlmostEqual(added, sum(beside(0.4 * (k + 0.5) / 200) for k in range(200)) * 0.4 / 200, delta=0.0005)

    def test_one_that_ends_is_made_as_before(self) -> None:
        """The fillet of the same edges, held loosely at first, is made closer: alike tried in the worker first and
        made here alone."""
        from forge_occ import bounded
        from forge_occ.make import round_edges
        from forge_occ.occt import loosest_tolerance

        shape, foot = _rod_over_a_rim()
        made = round_edges(shape, foot, 0.4)
        with mock.patch.object(bounded, "tried", lambda *args: None):
            here = round_edges(shape, foot, 0.4)
        self.assertEqual(loosest_tolerance(made.shape), loosest_tolerance(here.shape))
        self.assertEqual(len(made.rounded), len(here.rounded))

    def test_edges_not_on_the_shape(self) -> None:
        """Edges the worker can't find on the shape it read (a box's, asked of the rods): not tried there (None: made
        here, as before); the rods' own top rim is."""
        from forge_occ import bounded
        from forge_occ.make import _CLOSER
        from forge_occ.occt import edges
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        shape, _ = _rod_over_a_rim()
        box = edges(BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Shape())
        self.assertIsNone(bounded.tried(shape, box[:1], [0.4], False, _CLOSER[1], 60.0))
        rim = [e for e in edges(shape) if bounded._middle(e)[2] > 25.0]
        found = bounded.tried(shape, rim, [0.4] * len(rim), False, _CLOSER[1], 60.0)
        assert found is not None
        self.assertTrue(found.finished and found.done)


if __name__ == "__main__":
    unittest.main()

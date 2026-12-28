"""V2: a line of letters beside a cell of another surface: clear of it only where none of the letters' surface comes
into it (V2-stage4.md, 13.11; forge_checks.oracle._apart, _near_other).

The spec's coverage keeps a cell whole where another solid's surface comes
near it but surely doesn't cut it, shown for a convex solid from its
distance at the cell's middle and corners. Letters were taken for convex:
a cell whose middle and corners were in an H's strokes, or out of them, was
said clear with a stroke's edge, or the gap between two, all across it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from forge_checks.letters import Ink, LetterPrism, Letters2D
from forge_checks.oracle import _apart
from forge_checks.shapes import Frame

FRAME = Frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


class LettersBesideCellsTests(unittest.TestCase):
    def setUp(self) -> None:
        ink = Ink.of("HE8a", 10.0)
        self.letters = LetterPrism(FRAME, Letters2D(ink, 1.0), 0.0, 2.0)

    def cells(self, height: float, size: float, n: int = 4000) -> tuple[np.ndarray, ...]:
        """Square cells of a plane at a height over the letters' base, their middles anywhere round them."""
        rng = np.random.default_rng(3)
        lo, hi = np.array(self.letters.lo) - 1, np.array(self.letters.hi) + 1
        centres = rng.uniform(lo, hi, (n, 3))
        centres[:, 2] = height
        half = size / 2
        corners = centres[:, None, :] + np.array([[-half, -half, 0], [half, -half, 0], [half, half, 0], [-half, half, 0]])
        reach = np.full(n, size / np.sqrt(2) + 1e-6)
        return centres, corners, np.tile([0.0, 0.0, 1.0], (n, 1)), reach, np.zeros((n, 2))

    def cut(self, centres: np.ndarray, size: float) -> np.ndarray:
        """Whether some of each cell is in the letters and some out of them, by a fine grid of its points."""
        steps = (np.arange(24) + 0.5) / 24 * size - size / 2
        out = np.empty(len(centres), dtype=bool)
        for k, c in enumerate(centres):
            u, v = np.meshgrid(c[0] + steps, c[1] + steps)
            some = self.letters.shape.inside(u.ravel(), v.ravel())
            out[k] = some.any() and not some.all()
        return out

    def test_no_cell_cut_is_said_clear(self) -> None:
        for size in (0.5, 1.5, 3.0, 6.0):
            with self.subTest(size=size):
                centres, corners, normals, reach, bend = self.cells(1.0, size, 1500)
                clear = _apart(self.letters, centres, corners, normals, reach, bend)
                self.assertFalse((clear & self.cut(centres, size)).any())
                self.assertTrue(clear.any())  # (those farther than their reach, and within a stroke, are)

    def test_a_cell_within_a_stroke_by_the_top(self) -> None:
        # In the plane 0.01 mm under the letters' top: near it, never cut by it, clear all the same.
        centres, corners, normals, reach, bend = self.cells(1.99, 0.5)
        clear = _apart(self.letters, centres, corners, normals, reach, bend)
        within = self.letters.shape.sd(centres[:, 0], centres[:, 1]) < -reach - 1e-6
        self.assertTrue(within.any())
        self.assertTrue(clear[within].all())


if __name__ == "__main__":
    unittest.main()

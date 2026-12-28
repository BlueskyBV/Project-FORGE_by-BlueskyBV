"""V2: a body joined to a part it doesn't meet is said to be clear of it, and how far (V2-stage4b-0c.md 3.5, revision
28, step 4's seventy-eighth part; forge_occ.apart.meets_nothing; frame.md, "A body at its own place").

The solver asks that a body at its own place meet the box of what is made
before it. A fuzz's channel round the end of a rib met its box and not it,
0.34 mm clear all round, and a turned body's flat end touched a ball at its
lowest point: each join left two solids whichever way it was made, and the
ending was UNABLE, as if Forge couldn't make what no one can.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import ending, item, outline


@needs_occ
class MeetsNothingTests(unittest.TestCase):
    PLATE = item("p", "block", length=20, width=20, height=5)

    def test_clear_of_it(self) -> None:
        # A channel round the plate: its box holds the plate, none of it within 1 mm.
        u = item("u", "extrusion", length=5, at=(0.0, 0.0, 0.0),
                 profile=outline((-14.0, -14.0), (14.0, -14.0), (14.0, 14.0), (11.0, 14.0), (11.0, -11.0), (-11.0, -11.0),
                                 (-11.0, 14.0), (-14.0, 14.0)))  # fmt: skip
        outcome, why = ending([self.PLATE, u])
        self.assertEqual(outcome, "said")
        self.assertIn("u doesn't meet what it is joined to: it is 1 mm clear", why)

    def test_only_touching(self) -> None:
        ball = item("b", "sphere", diameter=10, portion="whole", at=(0.0, 0.0, 5.0))
        outcome, why = ending([self.PLATE, ball])
        self.assertEqual(outcome, "said")
        self.assertIn("b doesn't meet what it is joined to: it only touches", why)

    def test_meeting_it(self) -> None:
        self.assertEqual(ending([self.PLATE, item("b", "sphere", diameter=10, portion="whole", at=(0.0, 0.0, 4.0))]),
                         ("passed", ""))  # fmt: skip


if __name__ == "__main__":
    unittest.main()

"""V2: an extrusion's start and second direction move its far end, and its foot is its outline's own (V2-stage4b-0c.md
3.5, revision 28, step 4's seventy-eighth part; extrusion.md, "``start``", "``second``").

The solver took an extrusion to have no height, its length being no
``height``: its start off its face, and its second direction, moved nothing
the solver has, so what stood on its far end was placed where that would
have been without them, and the planner, which moves the tool itself, built
the two apart. A fuzz's cone on one sunk 3 mm stood 3 mm off it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from typing import Any

from v2_occ import needs_occ
from v2_short import ending, item, outline, report, said, value

SQUARE = outline((-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0))


class ExtrusionStartTests(unittest.TestCase):
    PLATE = item("p", "block", length=40, width=40, height=6)

    def part(self, long: float = 10.0, x: float = 0.0, **more: Any) -> list[dict[str, Any]]:
        return [self.PLATE, item("e", "extrusion", profile=SQUARE, length=long, on=("p", "+z"), place={"x": x, "y": 0.0},
                                 **more), item("b", "boss", diameter=4, height=3, on=("e", "+end"))]  # fmt: skip

    def test_where_its_far_end_is(self) -> None:
        for more, z in (({}, 16.0), ({"start": -7.0}, 9.0), ({"second": value(8.0)}, 16.0)):
            with self.subTest(more=more):
                found = report(self.part(**more))
                self.assertEqual([p.message for p in found.problems], [])
                self.assertAlmostEqual(found.layout.faces[("e", 0)]["+end"].centre[2], z)
                self.assertAlmostEqual(found.layout.instances["b"][0].origin[2], z)

    def test_sunk_wholly(self) -> None:
        self.assertIn("it doesn't rise out of it", said(self.part(long=3.0, start=-7.0))[0])

    def test_within_the_plate_or_over_its_edge(self) -> None:
        # Sunk 2 mm all over the plate, nothing changes there; half of its foot off the plate, it does.
        self.assertIn("changes nothing in", said(self.part(start=-2.0))[0])
        self.assertEqual(said(self.part(x=20.0, start=-2.0)), [])

    @needs_occ
    def test_built(self) -> None:
        self.assertEqual(ending(self.part(start=-7.0)), ("passed", ""))


if __name__ == "__main__":
    unittest.main()

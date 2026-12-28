"""V2: what is cut into or stands on a pocket's floor round a side along x is drawn along the floor's own axes
(V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part; pocket.md, "Round a side";
forge_plan.items.plan._tools).

Such a floor names the axis round the side first, (z, x) or (y, x), the
other way round from the plane its profiles are drawn on. A round pocket in
one was drawn with its two coordinates swapped, 18 mm off it, its cut said
to take nothing; an extrusion standing there was refused by the planner.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, ending, item, outline


@needs_occ
class FloorNamesTests(unittest.TestCase):
    def test_each_kind_off_the_floor_s_middle(self) -> None:
        rod = item("r", "cylinder", diameter=30, length=60, axis="x")
        floor = item("p", "pocket", shape="rectangle", length=20, width=12, corner_radius=2, on=("r", "side"), depth=6,
                     place={"angle": 0.0})  # fmt: skip
        at = {"on": ("p", "bottom"), "place": {"u": 4.0, "v": 1.0}}
        for q in (
            item("q", "pocket", shape="circle", diameter=4, depth=3, **at),
            item("q", "pocket", shape="rectangle", length=5, width=3, corner_radius=0.5, depth=3, **at),
            item("q", "pocket", shape="rectangle", length=7, width=3, corner_radius=1.5, depth=3, **at),
            item("q", "pocket", shape="hexagon", across_flats=5, depth=3, **at),
            item("q", "slot", length=7, width=3, along="u", ends="round", depth=3, **at),
            item("q", "slot", length=7, width=3, along="v", ends="square", depth=3, **at),
            item("q", "hole", diameter=3, depth=THROUGH, **at),
            item("q", "post", length=4, width=6, height=9, **at),
            item("q", "extrusion", length=8, **at, profile=outline((-2.0, -1.0), (3.0, -1.0), (3.0, 1.0), (0.0, 2.0), (-2.0, 1.0))),
        ):  # fmt: skip
            with self.subTest(q["kind"], **{k: v for k, v in q.items() if k in ("shape", "ends")}):
                self.assertEqual(ending([rod, floor, q]), ("passed", ""))


if __name__ == "__main__":
    unittest.main()

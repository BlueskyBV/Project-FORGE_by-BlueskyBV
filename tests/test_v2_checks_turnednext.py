"""V2: a pocket, a slot or a keyway through the next face, cut into a ball, a dome or a cone turned with what it is
(V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-ninth part; forge_checks.place).

The judge asks how deep each goes of its outline where the turned face puts
it. On a turned ball or cone it had only a round side's way to do so, and
stopped on an assertion: a fuzz's pocket on a ball turned at its own place.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from typing import Any

from v2_occ import needs_occ
from v2_short import THROUGH_NEXT, ending, item


@needs_occ
class TurnedNextTests(unittest.TestCase):
    def hosts(self) -> list[tuple[dict[str, Any], str, dict[str, float]]]:
        at = (0.0, 0.0, 6.0)
        on_ball = {"latitude": 25.0, "angle": 40.0}
        return [
            (item("s", "sphere", diameter=20, portion="whole", at=at, turns=[("x", -110.0)]), "surface", on_ball),
            (item("s", "sphere", diameter=20, portion="upper_half", at=at, turns=[("x", 30.0)]), "surface", on_ball),
            (item("s", "cone", base_diameter=20, top_diameter=12, length=20, at=at, turns=[("x", 30.0), ("z", 10.0)]), "side",
             {"angle": 40.0}),
        ]  # fmt: skip

    def test_each_outline_on_each(self) -> None:
        plate = item("a", "block", length=40, width=40, height=8)
        for host, face, place in self.hosts():
            on = {"on": ("s", face), "depth": THROUGH_NEXT, "place": place}
            for cut in (
                item("c", "pocket", shape="rectangle", length=5, width=3, corner_radius=1, **on),
                item("c", "slot", length=6, width=3, along="z", ends="round", **on),
                item("c", "pocket", shape="hexagon", across_flats=4, **on),
            ):
                with self.subTest(host=host["kind"], portion=host.get("portion"), cut=cut["kind"], shape=cut.get("shape")):
                    self.assertEqual(ending([plate, host, cut]), ("passed", ""))


if __name__ == "__main__":
    unittest.main()

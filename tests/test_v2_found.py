"""V2: parts a fuzz found the judge, the planner or OpenCascade held or refused though sound, each cut down to what made
it so (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).

- A rounding of a joint a later body buries part of, which OpenCascade can't
  make in what is made by then: made sooner, right after the body it is of,
  before that later one (V2-stage4.md, 5.13).
- A centre measured from the + edge of a face to an outline with an arc: the
  arc's centre was measured from the - edge, off by the face's width.
- A cut right through, seen from its mouth through a later body's bore.
- A rounding round a sharp corner, its zone as wide as the corner's point.
- An outline turned round an axis its arc's centre is past: its feet and box
  in closed form, not OpenCascade's search.
- A square cut turned a little, coming out by an edge bevelled after it: its
  corners were taken for where they would be unturned.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, ending, item, outline, said, ways


@needs_occ
class FoundTests(unittest.TestCase):
    def passes(self, *items: dict) -> None:
        self.assertEqual(ending(list(items)), ("passed", ""))

    def test_made_sooner(self) -> None:
        dome = item("s", "sphere", diameter=32, portion="upper_half")
        boss = item("b", "boss", diameter=15, height=16, on=("s", "surface"), place={"latitude": 45.0, "angle": 76.0})
        tube = item("t", "tube", outer_diameter=36, inner_diameter=10, length=110, at=(0.0, 0.0, -26.0))
        round_ = item("f", "fillet", radius=5, edges=("b", "joint", "s"))
        found = ways([dome, boss, tube, round_], "f")
        self.assertTrue(found.get("sooner"), found)
        self.passes(dome, boss, tube, round_)

    def test_an_arc_measured_from_the_far_edge(self) -> None:
        plate = item("p", "block", length=40, width=30, height=6)
        far = item("e", "extrusion", on=("p", "+z"), length=8, place={"u": ("+u", 10.0, "centre"), "v": 2.0},
                   profile=outline((-6.0, -5.0), (1.0, -5.0), (1.0, 5.0, 1.0, 0.0), (-6.0, 5.0)))  # fmt: skip
        self.passes(plate, far)

    def test_a_cut_seen_through_a_later_bore(self) -> None:
        rod = item("c", "cylinder", diameter=32, length=50)
        cut = item("h", "pocket", shape="circle", diameter=20, on=("c", "side"), depth=THROUGH, place={"angle": 346.0})
        shell = item("s", "shell", of="c", thickness=2.4, open=())
        tube = item("t", "tube", outer_diameter=26, inner_diameter=8, length=40, at=(0.0, -2.0, -19.0))
        self.passes(rod, cut, shell, tube)

    def test_a_sharp_corner_rounded(self) -> None:
        wedge = item("e", "extrusion", length=6, axis="y", profile=outline((-5.0, -8.6), (5.0, -8.6), (-4.0, 8.6)))
        self.passes(wedge, item("f", "fillet", radius=1, edges=("e", "all")))

    def test_a_bulging_side_cut_into(self) -> None:
        # The side's arc has its centre past the axis: no torus to OpenCascade.
        barrel = item("r", "revolution", profile=outline((0.0, 0.0), (34.6, 0.0), (34.6, 109.4, -63.9, 54.7), (0.0, 109.4)))
        tube = item("t", "tube", outer_diameter=45, inner_diameter=17.8, length=16, at=(-47.8, 0.0, 0.0))
        self.passes(barrel, tube)


    def test_a_last_way_the_judge_holds(self) -> None:
        # A tube's bore's rim that a rod's end covers most of, the two crossing at 29 degrees: OpenCascade makes no fillet
        # there, and what the ways whose proof fails make isn't the spec's. Without Forge's own sections, which make it
        # (V2-stage4.md 5.17), the gap is told, not a part held as if a kernel had misread it.
        rod = item("r", "cylinder", diameter=10, length=11)
        tube = item("t", "tube", outer_diameter=16, inner_diameter=10.96, length=11, at=(-2.65, 0.0, 0.0))
        items = [rod, tube, item("f", "fillet", radius=0.63, edges=("t", "bottom"))]
        self.assertEqual(ending(items), ("passed", ""))
        with mock.patch("forge_occ.make._by_sections", lambda *args: None):
            outcome, why = ending(items)
        self.assertEqual(outcome, "refused")
        self.assertIn("f: OpenCascade refused every way to make it that is surely the definition's", why)

    def test_a_last_way_the_judge_passes(self) -> None:
        # Bottom edges a tube, flush with them, buries but for 0.065 mm: OpenCascade makes no fillet of what is left, and
        # does of the block before the tube is joined.
        block = item("b", "block", length=3.5, width=5.333, height=5.333)
        tube = item("t", "tube", outer_diameter=6.97, inner_diameter=2.17, length=9.77, at=(-1.8, 0.0, 0.0))
        outcome, why = ending([block, tube, item("f", "fillet", radius=0.7, edges=("b", "bottom"))])
        self.assertEqual((outcome, why), ("passed", ""))


class TurnedCutTests(unittest.TestCase):
    def cut(self, turn: float) -> list[str]:
        """A square cut 7 x 7 right through a block, its corners 0.5 mm clear of the bevel on the far face's edges, or
        run into it once turned."""
        block = item("b", "block", length=14, width=14, height=10)
        cut = item("s", "pocket", shape="rectangle", length=7, width=7, on=("b", "+z"), depth=THROUGH, place={"turn": turn})
        return said([block, item("c", "chamfer", size=3, edges=("b", "bottom")), cut])

    def test_turned(self) -> None:
        self.assertEqual(self.cut(0.0), [])
        self.assertIn("coming out on b's -z face is within 3 mm of an edge that c bevels", self.cut(45.0)[0])


if __name__ == "__main__":
    unittest.main()

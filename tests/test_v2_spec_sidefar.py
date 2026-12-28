"""V2: the material under the far face of what stands round a side is the side's, line by line (V2-stage4b-0c.md 3.5,
revision 28, step 4's seventy-eighth part; frame.md, "The material under a face";
forge_spec.placement._touching_plane, forge_checks.place._side_under).

It was taken as deep as the side is on the line through the item's point,
under all of the face. Over a tube's bore, which falls away either side of
that line, a hole right through a boss on the tube stopped short of it: a
skin was left at two edges of its mouth, 0.48 mm thick for a hole 8 mm
across into a bore of 34, and the part, pinched along the line where the
hole's flat end touched the bore, was held by its judge, for as plain a
part as a port on a pipe. Solver and judge each read it line by line now.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import math
from typing import Any

from v2_occ import needs_occ
from v2_short import THROUGH, ending, item, report, said

BORE, OUTER = 17.0, 20.0


def _pipe(axis: str = "z", **kind: Any) -> dict[str, Any]:
    return item("t", "tube", outer_diameter=2 * OUTER, inner_diameter=2 * BORE, length=60, axis=axis)


def _boss(angle: float = 0.0) -> dict[str, Any]:
    return item("b", "boss", diameter=14, height=10, on=("t", "side"), place={"angle": angle})


def _port(across: float = 8, depth: Any = THROUGH, place: dict[str, Any] | None = None) -> dict[str, Any]:
    return item("h", "hole", on=("b", "+end"), diameter=across, depth=depth, place=place or {})


class SideFarTests(unittest.TestCase):
    def far(self, items: list[dict[str, Any]]) -> tuple[Any, Any]:
        """The boss's far face as the solver has it and as the judge does."""
        from forge_checks.place import place

        found = report(items)
        self.assertEqual([p.message for p in found.problems], [])
        return (found.layout.faces[("b", 0)]["+end"].upright(), place(found.spec).face(("b", 0, "+end")))

    def test_line_by_line(self) -> None:
        from forge_checks.outlines import Outline
        from forge_spec.geometry import disc

        for axis, angle in (("z", 0.0), ("z", 20.0), ("x", 0.0), ("y", 90.0)):
            with self.subTest(axis=axis, angle=angle):
                mine, theirs = self.far([_pipe(axis), _boss(angle)])
                for r, off in ((4.0, 0.0), (2.0, 3.0)):
                    # So far off the line round the side: which of the face's axes that is, its axes' names say.
                    k = next(n for n, a in enumerate(mine.axes) if a != axis)
                    at = tuple(off if n == k else 0.0 for n in (0, 1))
                    deep = 10 + OUTER - math.sqrt(BORE**2 - (r + off) ** 2)
                    least = 10 + OUTER - math.sqrt(BORE**2 - max(off - r, 0.0) ** 2)
                    self.assertAlmostEqual(mine.most_material_under((disc(r),), at), deep, places=9)
                    self.assertAlmostEqual(mine.material_under((disc(r),), at), least, places=9)
                    centre = theirs.outline.centre
                    mouth = Outline.disc(r, (centre[0] + at[0], centre[1] + at[1]))
                    self.assertAlmostEqual(theirs.most_under([mouth]), deep, places=9)
                    self.assertAlmostEqual(theirs.least_under(mouth), least, places=9)

    def test_a_blind_hole_just_touching_the_bore(self) -> None:
        self.assertIn("its floor just touching the far side", said([_pipe(), _boss(), _port(depth=13)])[0])
        self.assertEqual(said([_pipe(), _boss(), _port(depth=12.9)]), [])

    def test_past_the_bore_s_side(self) -> None:
        # A mouth as wide as the bore and wider: some of it over the bore, some past it.
        wide = item("b", "post", length=39, width=18, height=10, on=("t", "side"), place={"angle": 0.0})
        cuts = [item("h", "pocket", shape="rectangle", length=long, width=10, on=("b", "+x"), depth=THROUGH) for long in (38, 33)]
        self.assertIn("some of it is over the bore under it and some past it", said([_pipe(), wide, cuts[0]])[0])
        self.assertEqual(said([_pipe(), wide, cuts[1]]), [])

    @needs_occ
    def test_a_port_right_through(self) -> None:
        hollow = item("s", "shell", of="t", thickness=OUTER - BORE, open=["+end"])
        rod = item("t", "cylinder", diameter=2 * OUTER, length=60)
        for name, items in {
            "a tube": [_pipe(), _boss(20.0), _port()],
            "a tube along x, off its middle": [_pipe("x"), _boss(), _port(place={"u": 2.0, "v": 1.0})],
            "a hollowed rod": [rod, hollow, _boss(20.0), _port()],
            "a solid rod": [rod, _boss(20.0), _port()],
        }.items():
            with self.subTest(name):
                self.assertEqual(ending(items), ("passed", ""))


if __name__ == "__main__":
    unittest.main()

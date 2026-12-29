"""V2: what the table of plain combinations found (`v2_grid`, the fuzz's seeds from 500,000: V2-stage4b-0c.md 3.5,
revision 28, step 4's eighty-sixth part), each cut down to what made it so.

- Files: a corner whose upright edge is rounded as much as its top is
  bevelled, a cone's tip, no mesh of which was sound.
- Built: what stands on a pocket's floor, its joint rounded and then its other
  edges, in error where the plan asked for the pocket's own material.
- Asked once: what OpenCascade measures of a shape, remembered by the shape.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from v2_occ import needs_occ
from v2_short import item


def edges(name: str, bevel: bool, size: float, *of: str) -> dict[str, Any]:
    kind, field = ("chamfer", "size") if bevel else ("fillet", "radius")
    return item(name, kind, edges=of, **{field: size})


@needs_occ
class FoundTests(unittest.TestCase):
    def passes(self, *items: dict[str, Any], files: bool = False) -> None:
        found = v2_fuzz.ends(list(items), files=files)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_a_corner_rounded_as_much_as_it_is_bevelled(self) -> None:
        self.passes(item("p", "block", length=40, width=30, height=10),
                    item("x", "block", length=9, width=5, height=9, on=("p", "+z"), place={}),
                    edges("r", False, 1, "x", "vertical"), edges("t", True, 1, "x", "top"), files=True)  # fmt: skip

    def test_on_a_pockets_floor_its_joint_rounded_first(self) -> None:
        plate = item("h", "block", length=40, width=40, height=18)
        pocket = item("k", "pocket", on=("h", "+z"), shape="rectangle", length=30, width=26, depth=6, place={})
        box = item("x", "block", length=9, width=7, height=8, on=("k", "bottom"), place={})
        for bevel, which in ((False, "all"), (True, "vertical")):
            with self.subTest(which=which, bevel=bevel):
                self.passes(plate, pocket, box, edges("r", False, 1.9, "x", "joint", "k"), edges("t", bevel, 1.9, "x", which))


@needs_occ
class FlatTrianglesTests(unittest.TestCase):
    def test_a_flat_one_and_its_neighbour_made_two(self) -> None:
        import numpy as np
        from forge_occ.export import _flat_ones_flipped

        # A tip (0), two points down one line from it (1, 2), and one beside (3): the flat triangle 0-1-2 lies along the
        # longest side of the one beside it. And another flat one on that one's other side, alike.
        points = np.array([[0.0, 0, 0], [1, 0, -1], [2, 0, -2], [0, 2, -2], [0, 1, -1]])
        corners = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
        uv = np.arange(18.0).reshape(3, 3, 2)
        mesh, owner, params = _flat_ones_flipped(points, corners, np.zeros(3, dtype=np.int64), uv)
        at = mesh.vertices[mesh.faces]
        area = np.linalg.norm(np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0]), axis=1) / 2.0
        self.assertGreater(float(area.min()), 0.4)
        whole = np.linalg.norm(np.cross(points[2], points[3])) / 2.0
        self.assertAlmostEqual(float(area.sum()), float(whole))
        self.assertEqual((len(mesh.faces), len(owner), params.shape), (3, 3, (3, 3, 2)))
        # Each side still used once each way within, and the outline's as they were.
        sides = [(int(a), int(b)) for f in mesh.faces for a, b in zip(f, np.roll(f, -1), strict=True)]
        self.assertEqual(len(sides), len(set(sides)))
        self.assertEqual({s for s in sides if s[::-1] not in sides}, {(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)})


@needs_occ
class RememberedTests(unittest.TestCase):
    def test_by_the_shape_and_no_more_than_so_many(self) -> None:
        from forge_occ.occt import Remembered
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        asked: list[Any] = []

        def find(shape: Any) -> int:
            asked.append(shape)
            return len(asked)

        remembered = Remembered(2)
        a, b, c = (BRepPrimAPI_MakeBox(1.0, 1.0, float(k + 1)).Shape() for k in range(3))
        self.assertEqual([remembered.of(x, find) for x in (a, a, b, a)], [1, 1, 2, 1])
        self.assertEqual(remembered.of(a.Reversed(), find), 3)  # another way round: another
        self.assertEqual(remembered.of(c, find), 4)
        self.assertEqual(remembered.of(b, find), 5)  # the one asked longest ago, forgotten

    def test_a_step_file_written_once(self) -> None:
        from unittest import mock

        from forge_occ import export
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder

        rod = BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape()
        parts = [export.StepPart("rod", rod)]
        with mock.patch.object(export, "_step_bytes", wraps=export._step_bytes) as written:
            first = export.write_step(parts)
            times = written.call_count
            export.check_step(first, parts)
            self.assertEqual(export.write_step(parts), first)
            self.assertEqual(written.call_count, times)
            self.assertIn(b"other", export.write_step([export.StepPart("other", rod)]))
            self.assertGreater(written.call_count, times)


if __name__ == "__main__":
    unittest.main()

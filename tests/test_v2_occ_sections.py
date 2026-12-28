"""V2: Forge's own bevels and rounds, by their section taken along the edges (V2-stage4.md 5.17): the same part as
OpenCascade's fillets and chamfers make, where they make it, and one where they don't."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item, outline

BLOCK = item("a", "block", length=40, width=30, height=20)
PLATE = item("p", "block", length=60, width=60, height=10)
POCKET = item("p1", "pocket", on=("a", "+z"), shape="rectangle", length=20, width=12, depth=6)


def rounding(size: float, bevel: bool, *edges: str) -> dict[str, Any]:
    kind, field = ("chamfer", "size") if bevel else ("fillet", "radius")
    return item("r", kind, edges=edges, **{field: size})


def made(items: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
    """What a part's rounding is made of, what OpenCascade makes of it, and what its own sections make."""
    from forge_occ.backend import OccBackend
    from forge_occ.make import _by_sections, round_edges
    from forge_occ.room import resolve_reference
    from forge_plan import plan

    kept: dict[str, Any] = {}
    document = plan(confirmed(items)).written({}).document
    OccBackend().build(document, "part", kept=kept)
    step = next(s for s in document.steps("part") if s.id.startswith("r."))
    part, bevel = kept[step.inputs[0]].shape, step.op == "chamfer"
    chosen = resolve_reference(kept[step.inputs[0]], step.references["edges"], tangent=True).edges
    size = next(i["size" if bevel else "radius"]["value"] for i in items if i["id"] == "r")
    own = _by_sections(part, chosen, [size] * len(chosen), bevel)
    return part, round_edges(part, chosen, size, bevel=bevel).shape, None if own is None else own.shape


@needs_occ
class SectionTests(unittest.TestCase):
    def alike(self, items: list[dict[str, Any]], volume: float | None = None) -> None:
        """The two alike in volume and in area, OpenCascade's own or as worked out by hand."""
        from forge_occ.occt import is_valid
        from forge_occ.occt import volume as volume_of

        part, theirs, own = made(items)
        self.assertIsNotNone(own)
        self.assertTrue(is_valid(own))
        self.assertNotAlmostEqual(volume_of(own), volume_of(part), places=2)
        self.assertAlmostEqual(volume_of(own), volume_of(theirs) if volume is None else volume, places=2)

    def test_between_flat_faces(self) -> None:
        for bevel in (True, False):
            with self.subTest(bevel=bevel):
                self.alike([BLOCK, rounding(3, bevel, "a", "top")])
                self.alike([BLOCK, rounding(3, bevel, "a", "vertical")])
        self.alike([BLOCK, rounding(3, False, "a", "all")])  # the ball rests in each corner
        # Bevelled all over, the three planes meet in a point at each corner, where OpenCascade cuts that off too: what
        # each edge's takes, less what two of them share there, and that three do added again.
        shared = 3 * 3**3 / 3 - 3**3 / 4
        self.alike([BLOCK, rounding(3, True, "a", "all")], 40 * 30 * 20 - 3 * 3 / 2 * 4 * (40 + 30 + 20) + 8 * shared)

    def test_round_circles(self) -> None:
        rod = item("a", "cylinder", diameter=20, length=30)
        boss = item("a", "boss", diameter=20, height=20, on=("p", "+z"), place={})
        cone = item("a", "cone", base_diameter=24, top_diameter=12, length=20, on=("p", "+z"), place={})
        for bevel in (True, False):
            with self.subTest(bevel=bevel):
                self.alike([rod, rounding(2, bevel, "a", "both")])
                self.alike([PLATE, boss, rounding(2, bevel, "a", "joint", "p")])
                self.alike([PLATE, cone, rounding(2, bevel, "a", "joint", "p")])

    def test_beside_a_ball(self) -> None:
        ball = item("a", "sphere", diameter=20, portion="whole", on=("p", "+z"), place={})
        dome = item("a", "sphere", diameter=40, portion="upper_half")
        self.alike([PLATE, ball, rounding(2, False, "a", "joint", "p")])
        self.alike([dome, rounding(2, False, "a", "bottom")])

    def test_an_outline_that_turns_in(self) -> None:
        bracket = item("a", "extrusion", profile=outline((0, 0), (40, 0), (40, 15), (15, 15), (15, 30), (0, 30)), length=20)
        self.alike([bracket, rounding(2, False, "a", "all")])
        for bevel in (True, False):
            with self.subTest(bevel=bevel):
                self.alike([bracket, rounding(2, bevel, "a", "top")])
                self.alike([bracket, rounding(2, bevel, "a", "vertical")])

    def test_inside_edges(self) -> None:
        post = item("a", "post", length=20, width=12, height=20, on=("p", "+z"), place={})
        bore = item("h", "hole", on=("a", "+z"), diameter=8, depth=THROUGH, place={"u": 0, "v": 5})
        self.alike([PLATE, post, rounding(2, True, "a", "joint", "p")])
        for bevel in (True, False):
            with self.subTest(bevel=bevel):
                self.alike([BLOCK, POCKET, rounding(1.5, bevel, "p1", "bottom")])
                self.alike([BLOCK, bore, POCKET, rounding(1.5, bevel, "p1", "bottom")])  # its edges end at the bore
        # Round a foot's corner the ball goes on round it: left to OpenCascade.
        self.assertIsNone(made([PLATE, post, rounding(2, False, "a", "joint", "p")])[2])

    def test_an_upright_edge_down_to_what_is_no_flat_square_across_it(self) -> None:
        """What a post's upright edges lose stops at the ball, the rod or the slope it stands on, and takes nothing of
        it: as much as the same post loses alone, down to there."""
        ball = item("p", "sphere", diameter=26, portion="whole")
        rod = item("p", "cylinder", diameter=26, length=40)
        cone = item("p", "cone", base_diameter=34, top_diameter=20, length=30)
        for host, on in ((ball, {"on": ("p", "surface"), "place": {"latitude": 45.0, "angle": 30.0}}),
                         (rod, {"on": ("p", "side"), "place": {"angle": 30.0}}),
                         (cone, {"on": ("p", "side"), "place": {"angle": 30.0}}),
                         (PLATE, {"on": ("p", "+z"), "tilt": 20.0, "tilt_towards": "+u"})):  # fmt: skip
            post = item("a", "post", length=8, width=6, height=9, **on)
            for bevel in (True, False):
                with self.subTest(host=host["kind"], bevel=bevel):
                    self.alike([host, post, rounding(1, bevel, "a", "vertical")])

    def test_a_foot_worked_out(self) -> None:
        """A bevel round a 20 x 12 mm foot, mitred at its corners: 2 mm legs, along it, and a pyramid's part at each."""
        from forge_occ.occt import volume

        post = item("a", "post", length=20, width=12, height=20, on=("p", "+z"), place={})
        part, _, own = made([PLATE, post, rounding(2, True, "a", "joint", "p")])
        self.assertAlmostEqual(volume(own) - volume(part), 2 * 2 / 2 * 2 * (20 + 12) + 4 * 2**3 / 3, places=6)
        rod = item("a", "cylinder", diameter=20, length=30)
        part, _, own = made([rod, rounding(2, True, "a", "top")])
        self.assertAlmostEqual(volume(part) - volume(own), 2 * math.pi * 2 * (10 - 2 / 3), places=6)


if __name__ == "__main__":
    unittest.main()

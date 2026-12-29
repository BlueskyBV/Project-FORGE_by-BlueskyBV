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
from v2_short import THROUGH, THROUGH_ALL, confirmed, item, outline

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

    def test_along_a_rods_side(self) -> None:
        # A straight edge between a slot's flat side and the rod it is cut into, and between a post's and the rod's: a
        # circle in every section of it, from outside and from within (a bore's).
        rod, tube = item("a", "cylinder", diameter=40, length=30), item("a", "tube", outer_diameter=40, inner_diameter=24, length=30)
        slot = item("p1", "slot", on=("a", "side"), width=8, length=12, along="z", ends="square", depth=6, place={"angle": 30.0})
        for bevel in (True, False):
            with self.subTest(what="a slot's rim", bevel=bevel):
                self.alike([rod, slot, rounding(1.0, bevel, "p1", "top")])
        from forge_occ.occt import volume as volume_of

        for host, face in ((rod, "side"), (tube, "bore")):  # (rounded, a ball goes on round a foot's corners: not made here)
            with self.subTest(what="a box's joint", on=face):
                box = item("p1", "block", length=8, width=7, height=4, on=("a", face), place={"angle": 30.0})
                part, theirs, own = made([host, box, rounding(1.0, True, "p1", "joint", "a")])
                self.assertIsNotNone(own)
                filled = [volume_of(shape) - volume_of(part) for shape in (theirs, own)]
                # OpenCascade's leg on the rod is as long as its chord, or as its arc: one in a hundred of what is filled.
                self.assertAlmostEqual(filled[0], filled[1], delta=0.01 * filled[0])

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

    def test_an_edge_over_a_slot_rounded_out_over_its_side(self) -> None:
        """A post's upright edges end in the air over a slot's mouth, their rounds reaching out over the slot's side: the
        part under them loses nothing."""
        rod = item("p", "cylinder", diameter=64, length=16)
        post = item("a", "post", length=20, width=20, height=20, on=("p", "+end"), place={"u": 13.57})
        slot = item("s", "slot", on=("p", "+end"), width=15, length=40, along="v", ends="round", depth=THROUGH_ALL, place={"v": 2})
        self.alike([rod, post, slot, rounding(8, False, "a", "vertical")])

    def test_a_foot_worked_out(self) -> None:
        """A bevel round a 20 x 12 mm foot, mitred at its corners: 2 mm legs, along it, and a pyramid's part at each."""
        from forge_occ.occt import volume

        post = item("a", "post", length=20, width=12, height=20, on=("p", "+z"), place={})
        part, _, own = made([PLATE, post, rounding(2, True, "a", "joint", "p")])
        self.assertAlmostEqual(volume(own) - volume(part), 2 * 2 / 2 * 2 * (20 + 12) + 4 * 2**3 / 3, places=6)
        # Its corners cut off first, each side's end is aslant to the next: the bevel goes on round there too.
        cut = item("c", "chamfer", edges=("a", "vertical"), size=3)
        part, _, own = made([PLATE, post, cut, rounding(2, True, "a", "joint", "p")])
        round_it = 2 * (14 + 6) + 4 * 3 * math.sqrt(2)
        self.assertAlmostEqual(volume(own) - volume(part), 2 * 2 / 2 * round_it + 8 * 2**3 / 3 * math.tan(math.pi / 8), places=6)
        rod = item("a", "cylinder", diameter=20, length=30)
        part, _, own = made([rod, rounding(2, True, "a", "top")])
        self.assertAlmostEqual(volume(part) - volume(own), 2 * math.pi * 2 * (10 - 2 / 3), places=6)


if __name__ == "__main__":
    unittest.main()

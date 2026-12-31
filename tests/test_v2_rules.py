"""V2: every rule a rounding could name its edges by comes to the same on the built part and on the judge's own shape
(``v2_rules``; edges.md, "Edges by a rule").

Parts drafted by hand for what found edges had wrong, and a few of the fuzz's; the fuzz itself asks it of every part it
passes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
import v2_rules
from v2_occ import needs_occ
from v2_short import SO, THROUGH, item, outline

PLATE = item("p", "block", length=40, width=30, height=10)
ROD = item("c", "cylinder", diameter=30, length=20)
BALL = item("d", "sphere", diameter=30, portion={"choose": "whole", "from": SO})
SPOOL = item("v", "revolution", profile=outline((4, 0), (12, 0), (12, 3), (8, 3), (8, 9), (12, 9), (12, 12), (4, 12)))
FOUR = {"pattern": {"circle": {"count": {"count": 4, "from": SO}}}}


@needs_occ
class BothComeToTheSame(unittest.TestCase):
    def same(self, items: list[dict[str, object]], least: int) -> None:
        found = v2_rules.of_draft(items)
        self.assertIsInstance(found, v2_rules.Compared, found)
        assert isinstance(found, v2_rules.Compared)
        self.assertEqual(found.differ, [])
        self.assertGreaterEqual(found.some, least)  # how many rules came to an edge: that many were held

    def test_faces_nothing_is_placed_on(self) -> None:
        ell = item("e", "extrusion", profile=outline((0, 0), (30, 0), (30, 10), (12, 10), (12, 25), (0, 25)), length=8)
        for name, items, least in (
            ("a turned outline", [SPOOL, item("h", "hole", on=("v", "+end"), diameter=2, depth=THROUGH, place={"u": 6})], 11),
            ("an outline's side", [ell, item("h", "hole", on=("e", "+end"), diameter=4, depth=THROUGH, place={"u": -9, "v": -7.5})], 12),
            ("an open end's rim", [PLATE, item("s", "shell", of="p", thickness=3, open=["+z", "+x"])], 25),
            ("a foot that hangs over", [PLATE, item("b", "cylinder", on=("p", "+z"), diameter=36, length=5)], 18),
        ):
            with self.subTest(name):
                self.same(items, least)

    def test_a_foot_on_a_round_side_or_a_ball(self) -> None:
        for name, items, least in (
            ("a cone on a ball", [BALL, item("k", "cone", on=("d", "surface"), base_diameter=8, top_diameter=5, length=9)], 5),
            ("a dome on a rod", [ROD, item("k", "sphere", on=("c", "side"), diameter=8, portion={"choose": "upper_half", "from": SO})], 8),
            ("a post over a hole", [ROD, item("h", "hole", on=("c", "side"), diameter=4, depth=8, place={"z": 2}),
                                    item("k", "post", on=("c", "side"), length=6, width=6, height=5, place={"z": -1})], 15),
        ):  # fmt: skip
            with self.subTest(name):
                self.same(items, least)

    def test_one_copy_beside_the_next(self) -> None:
        pocket = item("k", "pocket", on=("c", "side"), shape="rectangle", length=8, width=8, depth=5, place=FOUR)
        self.same([ROD, pocket], 12)

    def test_whose_a_flush_face_is(self) -> None:
        tab = item("t", "tab", on=("p", "+x"), length=8, width=10, thickness=4, thickness_along="z", end="round",
                   place={"z": ("+z", 0, "edge")})  # fmt: skip
        rib = item("t", "post", on=("p", "-z"), length=20, width=8, height=5)
        down = item("h", "hole", on=("p", "+z"), diameter=6, depth=10)
        early = item("f", "chamfer", edges=("p", "vertical"), size=3)
        for name, items, least in (
            ("a tab's top", [PLATE, tab, early], 25),
            ("a floor at a foot", [PLATE, rib, down], 25),
            ("a rounding's end", [PLATE, item("b", "post", on=("p", "-y"), length=9, width=5, height=4),
                                  item("f", "fillet", edges=("b", "vertical"), radius=1)], 25),
        ):  # fmt: skip
            with self.subTest(name):
                self.same(items, least)

    def test_some_of_the_fuzzs(self) -> None:
        """Each quick, and wrong once: a cone on a ball, a tab turned on one, letters across a slot, a hollow seen from under a
        post, posts round a ball over a pocket's mouth, a bevel's end beside a turned post."""
        for seed in (10, 18, 25, 24, 132, 600026):
            with self.subTest(seed=seed):
                items = [i for i in v2_fuzz.draw(seed) if "every" not in (i.get("edges") or {})]
                self.same(items, 5)


if __name__ == "__main__":
    unittest.main()

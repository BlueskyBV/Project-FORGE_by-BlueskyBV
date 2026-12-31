"""forge_checks.ruled: what a rounding's rule comes to on the spec's own shape, nothing built (edges.md, "Edges by a rule")."""

from __future__ import annotations

import math
import sys
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_checks.oracle import CannotMakeError, OracleError, UntoldRuleError, oracle
from forge_checks.place import place
from forge_checks.rounds import Line2, Made, RoundEdge, StraightEdge, blended, parting
from forge_checks.ruled import Shape
from forge_spec.draft import EdgeRule, FaceOf, FoundEdge, On, PartSpec, read_draft
from v2_fuzz import draft_of
from v2_short import SO, THROUGH, item, outline

PLATE = item("p", "block", length=40, width=30, height=10)
HOLE = item("h", "hole", on=("p", "+z"), diameter=6, depth=THROUGH, place={"u": 5})
BOSS = item("b", "boss", on=("p", "+z"), diameter=10, height=8, place={"u": -10})
POCKET = item("k", "pocket", on=("p", "+z"), shape="rectangle", length=8, width=6, corner_radius=1.5, depth=4, place={"u": 12, "v": 8})


def spec_of(items: list[dict[str, Any]]) -> PartSpec:
    spec, problems = read_draft(draft_of(items)[1])
    assert spec is not None and not problems.faults, problems.faults
    return spec


def rounded(items: list[dict[str, Any]], rule: dict[str, Any], kind: str = "fillet", size: float = 1) -> Any:
    """What the oracle rounds by a rule after some items: each run's edge."""
    last = item("r", kind, edges=rule, **{"radius" if kind == "fillet" else "size": size})
    spec = spec_of([*items, last])
    return oracle(spec, place(spec))


def sorts(part: Any) -> Counter[tuple[str, bool]]:
    """How many edges are rounded, straight ones and round ones, taking away and filling."""
    return Counter((type(r.edge).__name__, r.fill) for r in part.rounded if r.item == "r")


STRAIGHT, ROUND = ("StraightEdge", False), ("RoundEdge", False)
IN_STRAIGHT, IN_ROUND = ("StraightEdge", True), ("RoundEdge", True)


class WhatARuleComesTo(unittest.TestCase):
    def check(self, items: list[dict[str, Any]], rule: dict[str, Any], wanted: dict[tuple[str, bool], int]) -> None:
        self.assertEqual(sorts(rounded(items, rule)), Counter(wanted), rule)

    def test_every_edge_that_turns_one_way(self) -> None:
        self.check([PLATE], {"every": "outside"}, {STRAIGHT: 12})
        self.check([PLATE, HOLE], {"every": "outside"}, {STRAIGHT: 12, ROUND: 2})
        self.check([PLATE, HOLE, BOSS], {"every": "inside"}, {IN_ROUND: 1})
        self.check([PLATE, HOLE, BOSS], {"every": "any"}, {STRAIGHT: 12, ROUND: 3, IN_ROUND: 1})

    def test_by_who_made_the_faces(self) -> None:
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "of": "h"}, {ROUND: 2})
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "of": ["h", "b"]}, {ROUND: 3})
        self.check([PLATE, HOLE, BOSS], {"every": "any", "between": ["b", "p"]}, {IN_ROUND: 1})
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "between": ["b", "b"]}, {ROUND: 1})
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "but_not": "h"}, {STRAIGHT: 12, ROUND: 1})

    def test_round_a_face(self) -> None:
        top = {"item": "p", "face": "+z"}
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "round": top}, {STRAIGHT: 4, ROUND: 1})
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "round": top, "loop": "outer"}, {STRAIGHT: 4})
        self.check([PLATE, HOLE, BOSS], {"every": "any", "round": top, "loop": "inner"}, {ROUND: 1, IN_ROUND: 1})
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "round": {"item": "b", "face": "+end"}}, {ROUND: 1})

    def test_along_an_axis(self) -> None:
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "along": "z"}, {STRAIGHT: 4})
        self.check([PLATE, HOLE, BOSS], {"every": "outside", "along": "x", "round": {"item": "p", "face": "-z"}}, {STRAIGHT: 2})

    def test_a_pocket_with_round_corners(self) -> None:
        """Its mouth one run of eight; its floor another, filled; its walls run on smoothly into its corners: no edge there."""
        part = rounded([PLATE, POCKET], {"every": "any", "of": "k"}, size=0.5)
        self.assertEqual(sorts(part), Counter({STRAIGHT: 4, ROUND: 4, IN_STRAIGHT: 4, IN_ROUND: 4}))
        self.assertEqual([step.form for step in part.steps if step.item == "r"], ["both", "both"])  # known everywhere

    def test_an_edge_that_runs_on_smoothly_is_the_rules_too(self) -> None:
        """The top's two straight edges along y alone meet this rule; round the corners rounded before it, they run on all
        round. The bottom's are left."""
        before = [PLATE, item("f", "fillet", edges=("p", "vertical"), radius=4)]
        part = rounded(before, {"every": "outside", "round": {"item": "p", "face": "+z"}, "along": "y"})
        self.assertEqual(sorts(part)[ROUND], 4)
        self.assertEqual({round(float(r.edge.at(r.a)[0][2]), 6) for r in part.rounded if r.item == "r"}, {10.0})

    def test_a_hollows_faces_are_the_shells_and_its_bodys(self) -> None:
        hollow = [PLATE, item("s", "shell", of="p", thickness=3, open=["+z"])]
        self.check(hollow, {"every": "inside", "of": "s"}, {IN_STRAIGHT: 8})
        self.check(hollow, {"every": "inside", "of": "p"}, {IN_STRAIGHT: 8})
        self.check(hollow, {"every": "outside", "of": "s"}, {STRAIGHT: 4})

    def test_a_threads_and_letters_own_edges_are_never_a_rules(self) -> None:
        letters = item("t", "text", on=("p", "+z"), text="L", height=5, depth=0.5, mode="engrave", place={"u": -10})
        self.check([PLATE, letters], {"every": "any"}, {STRAIGHT: 12})

    def test_none_is_said(self) -> None:
        with self.assertRaisesRegex(CannotMakeError, "no edge of the shape"):
            rounded([PLATE], {"every": "inside"})

    def test_an_edge_forge_doesnt_round_yet_is_said(self) -> None:
        rod = item("c", "cylinder", diameter=30, length=20)
        across = item("h", "hole", on=("c", "side"), diameter=6, depth=THROUGH)
        with self.assertRaisesRegex(UntoldRuleError, "an edge that is no circle"):
            rounded([rod, across], {"every": "outside"})
        self.assertEqual(sorts(rounded([rod, across], {"every": "outside", "but_not": "h"})), Counter({ROUND: 2}))

    def test_a_mitre_two_rounds_meet_in_is_said(self) -> None:
        """A box's top rounded, its upright edges sharp: which edges are at its corners isn't told, and the upright ones run
        on smoothly into them. Its bottom's four are clear of them."""
        before = [PLATE, item("f", "fillet", edges=("p", "top"), radius=3)]
        with self.assertRaises(UntoldRuleError):
            rounded(before, {"every": "outside"})
        self.check(before, {"every": "outside", "round": {"item": "p", "face": "-z"}}, {STRAIGHT: 4})


class FacesWhole(unittest.TestCase):
    """Where one item's face lies flush with another's and runs on into it, the two are one, made by both."""

    def test_a_tab_flush_with_the_top(self) -> None:
        """Its top is the plate's: the hole's rim in the one, the outline of both, are edges of that face."""
        tab = item("t", "tab", on=("p", "+x"), length=8, width=10, thickness=4, thickness_along="z", end="square",
                   place={"z": ("+z", 0, "edge")})  # fmt: skip
        part = rounded([PLATE, HOLE, tab], {"every": "outside", "round": {"item": "t", "face": "+z"}}, size=0.5)
        # The plate's three sides and the two pieces of its fourth, the tab's three; and the hole's rim, across the face.
        self.assertEqual(sorts(part), Counter({STRAIGHT: 8, ROUND: 1}))

    def test_a_boss_as_wide_as_its_rod(self) -> None:
        rod = item("c", "cylinder", diameter=20, length=30)
        boss = item("b", "boss", on=("c", "+end"), diameter=20, height=6)
        self.assertEqual(sorts(rounded([rod, boss], {"every": "outside", "of": "b"})), Counter({ROUND: 2}))

    def test_a_fills_end_is_the_ends(self) -> None:
        """An L's inside corner bevelled, then all of an end's edges: the bevel's own end is flush with it, and round it all."""
        ell = item("e", "extrusion", profile=outline((0, 0), (30, 0), (30, 10), (12, 10), (12, 25), (0, 25)), length=8)
        corner = item("c", "chamfer", edges=("e", [[12, 10]]), size=2)
        part = rounded([ell, corner], {"every": "outside", "round": {"item": "e", "face": "+end"}}, size=0.5)
        self.assertEqual(sorts(part), Counter({STRAIGHT: 7}))


class NamedFaces(unittest.TestCase):
    """The face a rule names, whether or not anything can be placed on it."""

    #: Turned: a disc, a neck and a disc, bored through.
    SPOOL = item("v", "revolution", profile=outline((4, 0), (12, 0), (12, 3), (8, 3), (8, 9), (12, 9), (12, 12), (4, 12)))

    def rims(self, items: list[dict[str, Any]], face: tuple[str, str], every: str = "any", **more: Any) -> list[float]:
        part = rounded(items, {"every": every, "round": {"item": face[0], "face": face[1]}, **more}, size=0.3, kind="chamfer")
        return sorted(round(float(r.edge.at(r.a)[0][2]), 6) for r in part.rounded if r.item == "r")

    def test_all_of_a_turned_outline_but_its_ends(self) -> None:
        """Its shoulders face the way its ends do, and are its side."""
        self.assertEqual(self.rims([self.SPOOL], ("v", "side")), [0, 0, 3, 3, 9, 9, 12, 12])
        self.assertEqual(self.rims([self.SPOOL], ("v", "+end")), [12, 12])
        self.assertEqual(self.rims([self.SPOOL], ("v", "+end"), loop="inner"), [12])

    def test_the_rim_an_open_end_leaves(self) -> None:
        hollow = [PLATE, item("s", "shell", of="p", thickness=3, open=["+z"])]
        self.assertEqual(self.rims(hollow, ("p", "+z")), [10] * 8)
        self.assertEqual(self.rims(hollow, ("p", "+z"), loop="inner"), [10] * 4)
        self.assertEqual(self.rims(hollow, ("p", "inner -z")), [3] * 4)
        with self.assertRaisesRegex(CannotMakeError, "no edge"):  # open there: nothing inside it
            self.rims(hollow, ("p", "inner +z"))

    def test_a_loop_that_touches_another(self) -> None:
        """A boss as wide as what is left beside the face's edge: its foot is none of what is round the face."""
        for at, across in (({"u": 15}, 10), ({"u": 15, "v": 10}, 10), ({"u": 5}, 30)):  # on one edge; on two; across it
            boss = item("b", "boss", on=("p", "+z"), diameter=across, height=8, place=at)
            for loop, turn in (("outer", "outside"), ("inner", "inside")):
                part = spec_of([PLATE, boss])
                found = Shape.of(oracle(part, place(part)).steps, {i.id: i for i in part.items}, place(part)).edges_by(
                    EdgeRule("any", round=On("p", "+z"), loop=loop), 0.0)  # fmt: skip
                self.assertEqual({found.all.edges[k].turn for k in found.mine}, {turn}, (at, loop))

    def test_a_foot_that_hangs_over(self) -> None:
        cap = item("c", "cylinder", on=("p", "+z"), diameter=36, length=5)
        self.assertEqual(self.rims([PLATE, cap], ("c", "-end")), [10] * 4)  # round what hangs over either side, along the plate's

    def test_a_tubes_bore_and_its_side(self) -> None:
        tube = item("t", "tube", outer_diameter=20, inner_diameter=12, length=8)
        hole = item("h", "hole", on=("t", "side"), diameter=3, depth=THROUGH)
        for face, across in (("side", 20.0), ("bore", 12.0)):
            part = rounded([tube], {"every": "outside", "round": {"item": "t", "face": face}}, size=0.3)
            self.assertEqual({round(2 * r.edge.rho, 6) for r in part.rounded if r.item == "r"}, {across}, face)
        with self.assertRaisesRegex(UntoldRuleError, "no circle"):  # and where a hole comes through each
            rounded([tube, hole], {"every": "outside", "round": {"item": "t", "face": "bore"}})

    def test_a_round_ended_tabs_end_and_its_sides(self) -> None:
        tab = item("t", "tab", on=("p", "+x"), length=12, width=8, thickness=4, thickness_along="z", end="round")
        end = rounded([PLATE, tab], {"every": "outside", "round": {"item": "t", "face": "+x"}}, size=0.3)
        narrow = rounded([PLATE, tab], {"every": "inside", "round": {"item": "t", "face": "+y"}}, size=0.3)
        self.assertEqual(sorts(end), Counter({ROUND: 2, STRAIGHT: 4}))  # its two half-circles, and what runs on smoothly
        self.assertEqual(sorts(narrow), Counter({IN_STRAIGHT: 1}))

    def test_one_copys_wall_is_not_the_nexts_floor(self) -> None:
        """Four square pockets round a rod: the floor of one faces the way a wall of the next does."""
        rod = item("c", "cylinder", diameter=40, length=30)
        pocket = item("k", "pocket", on=("c", "side"), shape="rectangle", length=8, width=8, depth=5,
                      place={"pattern": {"circle": {"count": {"count": 4, "from": SO}}}})  # fmt: skip
        part = rounded([rod, pocket], {"every": "inside", "round": {"item": "k", "face": "bottom"}}, size=0.5)
        self.assertEqual(sorts(part), Counter({IN_STRAIGHT: 16}))

    def test_a_round_that_ends_half_way_across(self) -> None:
        """A round as deep as half the block: its face touches the top's along the line it ends on, half way across, and is
        its own all the same."""
        half = item("f", "fillet", radius=15, edges=("p", ["+y+z"]))
        block = item("p", "block", length=40, width=30, height=32)
        self.assertEqual(sorts(rounded([block, half], {"every": "outside", "of": "f"}, "chamfer", 0.5)), Counter({ROUND: 2, STRAIGHT: 4}))  # and what these run on into

    def test_an_edge_over_letters_something_covers(self) -> None:
        """A letter engraved in a face, a boss over it, a hole through both: where the hole's wall meets the boss's foot over
        the letter, an edge of its own."""
        letter = item("t", "text", on=("p", "+z"), text="L", height=12, depth=2, mode="engrave")
        boss = item("b", "boss", on=("p", "+z"), diameter=18, height=5)
        through = item("h", "hole", on=("b", "+end"), diameter=3, depth=THROUGH, place={"u": -1.7, "v": -2.3})
        items = [item("p", "block", length=40, width=30, height=10), letter, boss, through]
        for these, wanted in ((items[:1] + items[2:], 2), (items, 3)):
            self.assertEqual(sorts(rounded(these, {"every": "outside", "of": "h"}, "chamfer", 0.05)), Counter({ROUND: wanted}))

    def test_a_floor_is_the_cuts_that_ends_there(self) -> None:
        """A rib across a hole's mouth, and a hole down to it from the other side: its floor is the rib's own foot's plane, and
        its own."""
        rib = item("t", "post", on=("p", "-z"), length=20, width=8, height=5)
        down = item("h", "hole", on=("p", "+z"), diameter=6, depth=10)
        self.assertEqual(sorts(rounded([PLATE, rib, down], {"every": "inside", "of": "h"}, size=0.5)), Counter({IN_ROUND: 1}))
        with self.assertRaisesRegex(CannotMakeError, "no edge"):
            rounded([PLATE, rib, down], {"every": "inside", "between": ["t", "h"]})

    def test_a_loop_a_thread_runs_out_across(self) -> None:
        """The rim of a threaded rod's end: where its groove runs out isn't known, nor which edge there is outer; its bore's is
        inner only by that. Letters in the end are no matter."""
        rod = item("c", "cylinder", diameter=20, length=30)
        bore = item("h", "hole", on=("c", "+end"), diameter=6, depth=10)
        letters = item("t", "text", on=("c", "+end"), text="O", height=3, depth=0.5, mode="engrave", place={"u": 6})
        thread = item("m", "thread", of="c", designation="M20", hand="right")
        inner = {"every": "outside", "round": {"item": "c", "face": "+end"}, "loop": "inner"}
        self.assertEqual(sorts(rounded([rod, bore, letters], inner, size=0.3)), Counter({ROUND: 1}))
        with self.assertRaisesRegex(UntoldRuleError, "a thread's groove runs across"):
            rounded([rod, bore, thread], inner, size=0.3)
        self.assertEqual(sorts(rounded([rod, bore, thread], {"every": "outside", "of": "h"}, size=0.3)), Counter({ROUND: 1}))


class WhatWasConfirmed(unittest.TestCase):
    """What the preview found is held to the rule both ways."""

    RIM = FoundEdge((FaceOf("p", 0, "+z"), FaceOf("h", 0, "wall")), (), (5.0, 0.0, 10.0), (0.0, 0.0, 1.0), 3.0)
    FAR = FoundEdge((FaceOf("p", 0, "-z"), FaceOf("h", 0, "wall")), (), (5.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0)

    def judged(self, *found: FoundEdge) -> str:
        spec = spec_of([PLATE, HOLE, item("r", "chamfer", edges={"every": "outside", "of": "h"}, size=0.5)])
        last = spec.items[-1]
        rule = last.get("edges")
        assert isinstance(rule, EdgeRule)
        with_it = replace(last, fields={**last.fields, "edges": replace(rule, found=found)})
        given = replace(spec, items=(*spec.items[:-1], with_it))
        try:
            oracle(given, place(given))
        except OracleError as why:
            return str(why)
        return ""

    def test_all_of_them(self) -> None:
        self.assertEqual(self.judged(self.RIM, self.FAR), "")

    def test_one_missing(self) -> None:
        self.assertRegex(self.judged(self.RIM), "meets the rule, and isn't among them")

    def test_one_more(self) -> None:
        more = FoundEdge((FaceOf("p", 0, "+x"), FaceOf("p", 0, "+z")), ((20.0, -15.0, 10.0), (20.0, 15.0, 10.0)))
        self.assertRegex(self.judged(self.RIM, self.FAR, more), "doesn't meet the rule")

    def test_one_elsewhere_or_turning_the_other_way(self) -> None:
        beside = replace(self.RIM, centre=(5.01, 0.0, 10.0))
        self.assertRegex(self.judged(beside, self.FAR), "isn't among them")
        self.assertRegex(self.judged(replace(self.RIM, turn="inside"), self.FAR), "isn't among them")


class WhereRoundsMeet(unittest.TestCase):
    """How far from a corner two rounded edges still show each other."""

    def test_straight_ones_by_their_angle(self) -> None:
        one = StraightEdge((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 10.0, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), Line2((1.0, 0.0)), Line2((0.0, 1.0)))
        for degrees in (30.0, 90.0, 150.0):
            a = math.radians(degrees)
            way = (math.cos(a), math.sin(a), 0.0)
            other = replace(one, along=way, u=(-way[1], way[0], 0.0))
            self.assertAlmostEqual(parting((one, 0.0, True, 0.5), (other, 0.0, True, 0.5)), 0.5 / math.sin(a / 2), places=9)

    def test_one_that_bends_towards_the_other_farther(self) -> None:
        """A tube's end's rim, 9 mm across, and the line a block's face cuts across it 2.06 mm out: 27 degrees apart where they
        meet, and their bevels 0.15 mm wide part 0.76 mm on."""
        half = math.sqrt(4.5**2 - 4.0**2)
        line = StraightEdge((-4.0, -half, 0.0), (0.0, 1.0, 0.0), 2 * half, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
                            Line2((1.0, 0.0)), Line2((0.0, 1.0)))  # fmt: skip
        u = (-4.0 / 4.5, -half / 4.5, 0.0)
        rim = RoundEdge((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), u, (u[1], -u[0], 0.0), 4.5, 0.0, Line2((1.0, 0.0)), Line2((0.0, 1.0)),
                        0.0, 2 * math.atan2(half, 4.0))  # fmt: skip
        far = parting((line, 0.0, True, 0.15), (rim, 0.0, True, 0.15))
        self.assertGreater(far, half - math.sqrt(4.35**2 - 4.15**2) - 0.03)
        self.assertLess(far, 1.0)
        # One stops short of the corner, where the end isn't as wide as it reaches: they still blend round the corner.
        zones = blended([(line, 0.32, True, 0.15)], [(rim, 0.07, True, 0.15)], 0.15)
        self.assertEqual(len(zones), 1)

    def test_outside_and_inside_at_one_corner(self) -> None:
        """A post on a plate, every edge of it rounded: at each foot corner what is filled and what is taken meet, known within
        limits; along the edges both are known."""
        post = item("t", "post", on=("p", "+z"), length=12, width=8, height=9)
        part = rounded([PLATE, post], {"every": "any", "of": "t"}, kind="chamfer", size=0.8)
        self.assertEqual(sorts(part), Counter({STRAIGHT: 8, IN_STRAIGHT: 4}))
        self.assertEqual({step.form for step in part.steps if step.item == "r"}, {"both", "inner", "outer"})
        self.assertIsInstance(Made((), (), True, 1.0, True).stops, tuple)


class OutlinesAndCopies(unittest.TestCase):
    def test_an_outlines_inside_corner(self) -> None:
        corner = item("e", "extrusion", profile=outline((0, 0), (30, 0), (30, 10), (12, 10), (12, 25), (0, 25)), length=8)
        self.assertEqual(sorts(rounded([corner], {"every": "inside"})), Counter({IN_STRAIGHT: 1}))
        self.assertEqual(sorts(rounded([corner], {"every": "outside"})), Counter({STRAIGHT: 17}))


if __name__ == "__main__":
    unittest.main()

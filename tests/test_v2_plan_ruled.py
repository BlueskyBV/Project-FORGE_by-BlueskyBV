"""V2: edges by a rule (schema 1.18; V2-stage4b-0d2.md 4; edges.md, "Edges by a rule").

- **Read and written:** which way they turn, and what narrows them; what Forge
  found of them; a fault below 1.18, and for what is no rule.
- **Checked:** the items and the face it names are there; a rule that comes to
  nothing is asked about; a count of the brief's is held to what it comes to.
- **Found** by the preview on the part built before the rounding, and written
  beside the rule; what can't be found is an UNABLE, never a crash; none is
  locked without it. **Shown**: marked on the views, and said by whose faces
  they lie between.
- **Built and judged:** of plain parts, turned and leaning ones, hollows,
  outlines, after other roundings, on a part turned whole; each way the planner
  offers; the wrong edges rounded fail.
- **By Forge's own sections:** a corner four edges meet at, and a bevel on a
  round side, its size measured along it.
- **The generator** drafts a rounding by a rule now and then.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from forge_eval import generator
from forge_spec.draft import EdgeRule, read_draft
from forge_spec.items.words._common import _edges
from forge_spec.lock import LockError, lock
from forge_spec.wire import to_wire
from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, ending, item, outline, report, said, ways

PLATE = item("p", "block", length=40, width=30, height=10)
TALL = item("p", "block", length=40, width=30, height=20)
HOLE = item("h", "hole", on=("p", "+z"), diameter=6, depth=THROUGH, place={"u": 5})
BOSS = item("b", "boss", on=("p", "+z"), diameter=10, height=8, place={"u": -10})
ROD = item("c", "cylinder", diameter=30, length=20)
ELL = item("p", "extrusion", profile=outline((0, 0), (30, 0), (30, 10), (12, 10), (12, 25), (0, 25)), length=8)


def ruled(every: str = "outside", radius: float = 1, name: str = "r", **narrowed: Any) -> dict[str, Any]:
    return item(name, "fillet", edges={"every": every, **narrowed}, radius=radius)


def bevelled(every: str = "outside", size: float = 1, name: str = "r", **narrowed: Any) -> dict[str, Any]:
    return item(name, "chamfer", edges={"every": every, **narrowed}, size=size)


def rule_of(items: list[dict[str, Any]]) -> EdgeRule:
    spec, problems = read_draft(v2_fuzz.draft_of(items)[1])
    assert spec is not None and not problems.faults, problems.faults
    rule = spec.items[-1].get("edges")
    assert isinstance(rule, EdgeRule)
    return rule


class TheRuleIsRead(unittest.TestCase):
    def test_as_it_is_written(self) -> None:
        rule = rule_of([PLATE, HOLE, BOSS, ruled(of=["p", "h"], round={"item": "p", "face": "+z"}, loop="inner", but_not="b")])
        self.assertEqual((rule.every, rule.of, rule.loop, rule.but_not, rule.found), ("outside", ("p", "h"), "inner", ("b",), None))
        self.assertEqual(set(rule.names()), {"p", "h", "b"})

    def test_and_written_as_it_is_read(self) -> None:
        for narrowed in ({}, {"of": "h"}, {"between": ["b", "p"]}, {"along": "x", "but_not": ["b"]}):
            spec, _ = read_draft(v2_fuzz.draft_of([PLATE, HOLE, BOSS, ruled(**narrowed)])[1])
            assert spec is not None
            again, problems = read_draft(to_wire(spec))
            self.assertEqual(problems.faults, [])
            self.assertEqual(again, spec)

    def test_what_is_no_rule_is_a_fault(self) -> None:
        for wrong, why in {
            "all": ({"every": "all"}, 'every "outside" edge'),
            "between one": ({"every": "any", "between": ["p"]}, "two items"),
            "a loop of no face": ({"every": "any", "loop": "outer"}, "name it in round"),
            "along no axis": ({"every": "any", "along": "u"}, "x, y or z"),
            "of nothing": ({"every": "any", "of": []}, "an item's id"),
            "an edge set too": ({"every": "any", "which": "top"}, "unknown field"),
        }.values():
            with self.subTest(wrong):
                self.assertRegex(" ".join(said([PLATE, item("r", "fillet", edges=wrong, radius=1)])), why)

    def test_a_fault_below_its_version(self) -> None:
        _, draft = v2_fuzz.draft_of([PLATE, ruled()])
        self.assertEqual(draft["schema_version"], "1.18")
        _, problems = read_draft({**draft, "schema_version": "1.17"})
        self.assertRegex(" ".join(p.message for p in problems.faults), "1.18")

    def test_how_it_is_said(self) -> None:
        for narrowed, words in (
            ({}, "every outside edge of the part"),
            ({"of": ["h", "b"]}, "every outside edge of h or b"),
            ({"between": ["b", "p"]}, "every outside edge between b and p"),
            ({"round": {"item": "p", "face": "+z"}, "loop": "outer"}, "every outside edge of p's +z face (its outer edges)"),
            ({"along": "z", "but_not": "h"}, "every outside edge of the part that runs along z, but those of h"),
        ):
            self.assertEqual(_edges(rule_of([PLATE, HOLE, BOSS, ruled(**narrowed)])), words)


class TheChecksOfIt(unittest.TestCase):
    def test_the_items_and_the_face_it_names(self) -> None:
        letters = item("t", "text", on=("p", "+z"), text="L", height=5, depth=0.5, mode="engrave", place={"u": -10})
        for name, (items, why) in {
            "no such item": ([PLATE, ruled(of="x")], "no other item 'x'"),
            "itself": ([PLATE, ruled(but_not="r")], "makes no edge before it is made"),
            "no such face": ([PLATE, ruled(round={"item": "p", "face": "side"})], "no face 'side'"),
            "a round face's outer edge": ([ROD, ruled(round={"item": "c", "face": "side"}, loop="outer")], "isn't flat"),
            "letters'": ([PLATE, letters, ruled(of="t")], "never a rule's"),
        }.items():
            with self.subTest(name):
                self.assertRegex(" ".join(said(items)), why)

    def test_nothing_is_said_of_a_good_one(self) -> None:
        for narrowed in ({}, {"of": "h"}, {"between": ["b", "p"]}, {"round": {"item": "p", "face": "+z"}, "loop": "inner"}):
            self.assertEqual(said([PLATE, HOLE, BOSS, ruled(**narrowed)]), [], narrowed)

    def test_it_is_not_locked_before_its_edges_are_found(self) -> None:
        brief, _ = v2_fuzz.draft_of([PLATE, ruled()])
        with self.assertRaisesRegex(LockError, "by a rule"):
            lock(report([PLATE, ruled()]), brief, by="draft", strict=False)


@needs_occ
class ThePreviewFindsThem(unittest.TestCase):
    def found(self, items: list[dict[str, Any]]) -> Any:
        from forge_occ.resolve import resolve_draft

        return resolve_draft(v2_fuzz.draft_of(items)[1])

    def test_each_by_its_two_faces_and_where_it_runs(self) -> None:
        resolved = self.found([PLATE, HOLE, BOSS, ruled("any", round={"item": "p", "face": "+z"}, loop="inner")])
        self.assertEqual((resolved.notes, resolved.asked), ((), ()))
        rim, joint = sorted(resolved.draft["items"][-1]["edges"]["found"], key=lambda e: e.get("turn", ""))
        self.assertEqual(rim["between"], [["p", 0, "+z"], ["h", 0, "wall"]])
        self.assertEqual((rim["centre"], rim["radius"], "ends" in rim), ([5.0, 0.0, 10.0], 3.0, False))
        self.assertEqual((joint["between"], joint["turn"]), ([["p", 0, "+z"], ["b", 0, "side"]], "inside"))

    def test_they_are_shown(self) -> None:
        """Marked on each view, in front or behind, and said by whose faces they lie between."""
        from forge_spec.checks import check_draft
        from forge_spec.render_views import render_views

        items = [PLATE, HOLE, BOSS, ruled("any", 0.5)]
        report = check_draft(v2_fuzz.draft_of(items)[0], self.found(items).draft, strict=False)
        assert report.spec is not None
        said_ = _edges(report.spec.items[-1].get("edges"))
        self.assertEqual(said_, "every edge of the part (16 of them: 12 of p, 1 between p and b, 2 between p and h, 1 of b; 1 inside)")
        marked = {view.name: view.svg.partition('<g class="found"')[2].partition("</g>")[0].count("<poly") for view in render_views(report).views}
        # From above: the outline's four, over and under it one, its corners each a point; and the four circles.
        self.assertEqual(set(marked), {"top", "front", "side"})
        self.assertTrue(all(count >= 7 for count in marked.values()), marked)
        without = render_views(check_draft(v2_fuzz.draft_of([PLATE])[0], v2_fuzz.draft_of([PLATE])[1], strict=False))
        self.assertFalse(any('class="found"' in view.svg for view in without.views))

    def test_the_judge_comes_to_the_same(self) -> None:
        """What each finds in its own way: the oracle raises where they differ."""
        from forge_checks.oracle import oracle
        from forge_checks.place import place

        for items in (
            [PLATE, HOLE, BOSS, ruled("any", 0.5)],
            [TALL, item("s", "shell", of="p", thickness=3, open=["+z"]), ruled("any", 0.5)],
            [TALL, item("f", "fillet", edges=("p", "vertical"), radius=4), ruled(round={"item": "p", "face": "+z"})],
            [ELL, item("f", "chamfer", edges=("p", "vertical"), size=1), ruled("any", 0.3, round={"item": "p", "face": "-end"})],
        ):
            spec, problems = read_draft(self.found(items).draft)
            assert spec is not None and not problems.faults
            oracle(spec, place(spec))

    def test_none_is_asked_about(self) -> None:
        resolved = self.found([PLATE, ruled("inside")])
        self.assertEqual(resolved.draft["items"][-1]["edges"]["found"], [])
        brief, _ = v2_fuzz.draft_of([PLATE, ruled("inside")])
        from forge_spec.checks import check_draft

        asked = check_draft(brief, resolved.draft, strict=False)
        self.assertEqual([p.kind for p in asked.problems], ["question"])

    def test_one_after_another(self) -> None:
        """The second's edges are the part's once the first is made: its own bevels' edges among them."""
        resolved = self.found([PLATE, bevelled(size=2, name="a", round={"item": "p", "face": "+z"}), ruled(radius=0.5, of="a")])
        self.assertEqual([len(i["edges"]["found"]) for i in resolved.draft["items"][1:]], [4, 12])

    def test_what_forge_doesnt_round_yet_is_an_unable(self) -> None:
        from forge_cli.spec import ruled_alike, with_unresolved
        from forge_spec.checks import check_draft

        across = item("h", "hole", on=("c", "side"), diameter=6, depth=THROUGH)
        items = [ROD, across, ruled()]
        resolved = self.found(items)
        self.assertRegex(resolved.notes[0][1], "neither straight nor round a circle")
        checked = check_draft(v2_fuzz.draft_of(items)[0], resolved.draft, strict=False)
        said_ = with_unresolved(checked, resolved.notes)
        self.assertEqual([(p.kind, p.at) for p in said_.problems], [("unable", "/items/2/edges")])
        # Where the judge can't tell, though the preview can: said before a person confirms it.
        mitred = [TALL, item("f", "fillet", edges=("p", "top"), radius=4), ruled(but_not="f")]
        self.assertEqual(ending(mitred)[0], "said")
        good = [PLATE, HOLE, ruled()]
        checked = check_draft(v2_fuzz.draft_of(good)[0], self.found(good).draft, strict=False)
        self.assertIs(ruled_alike(checked), checked)

    def test_a_cut_before_it_with_nothing_to_take_is_its_own(self) -> None:
        wide = item("a", "hole", on=("p", "-z"), diameter=8, depth=THROUGH)
        inside = item("h", "hole", on=("p", "+z"), diameter=6, depth=THROUGH, place={"u": 0.3})
        kind, why = ending([PLATE, wide, inside, ruled()])
        self.assertEqual(kind, "said")
        self.assertNotIn("couldn't find which edges", why)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes_its_own_specs_judge(self) -> None:
        turned = item("t", "post", on=("p", "+z"), length=12, width=8, height=9, place={"u": -8, "turn": 30.0})
        leaning = item("t", "post", on=("p", "+z"), length=12, width=8, height=9, tilt=20, tilt_towards="+u", place={"u": -8})
        slot = item("s", "slot", on=("p", "+z"), width=6, length=20, depth=4, along="u", ends="round")
        tab = item("t", "tab", on=("p", "+x"), length=8, width=10, thickness=4, thickness_along="z", end="square",
                   place={"z": ("+z", 0, "edge")})  # fmt: skip
        whole = {**PLATE, "orientation": item("x", "block", turns=[("x", 90.0), ("z", 30.0)])["orientation"]}
        for name, items in {
            "a block's": [PLATE, ruled()],
            "and a hole's and a boss's": [PLATE, HOLE, BOSS, bevelled()],
            "inside and outside at once": [PLATE, HOLE, BOSS, ruled("any", 0.5)],
            "a turned post's and its foot's": [PLATE, turned, ruled("any", of="t")],
            "a leaning post's": [PLATE, leaning, bevelled(of="t")],
            "a round slot's": [PLATE, slot, ruled("any", 0.8, of="s")],
            "a rod's ends": [ROD, ruled(radius=2)],
            "a tube's": [item("c", "tube", outer_diameter=30, inner_diameter=20, length=25), bevelled(size=2)],
            "a cone's": [item("c", "cone", base_diameter=30, top_diameter=10, length=25), ruled()],
            "a hollow's rim": [TALL, item("s", "shell", of="p", thickness=3, open=["+z"]), ruled(round={"item": "p", "face": "+z"})],
            "an outline's": [ELL, ruled("any")],
            "round corners rounded before": [TALL, item("f", "fillet", edges=("p", "vertical"), radius=4), ruled()],
            "under a tab flush with it": [PLATE, HOLE, tab, bevelled(size=0.5, round={"item": "t", "face": "+z"})],
            "of a part turned whole": [whole, HOLE, ruled(of="h")],
            "one rule, then another": [PLATE, BOSS, ruled("inside", 2, name="a"), bevelled(size=0.5, of="b")],
        }.items():
            with self.subTest(name):
                self.assertEqual(ending(items), ("passed", ""))

    def test_a_corner_four_edges_meet_at(self) -> None:
        """A box's top bevelled, then every edge of it rounded: at each corner under the bevels one ball rests against all
        four faces. OpenCascade's own patch there is held only loosely; Forge's is the ball."""
        before = [TALL, item("f", "chamfer", edges=("p", "top"), size=4)]
        for last in (ruled(), bevelled(size=0.6)):
            self.assertEqual(ending([*before, last]), ("passed", ""), last["kind"])

    def test_a_tube_through_a_block(self) -> None:
        """Its ends' rims are cut short by the block's faces, whose own edges with them turn in: bevels that take away and that
        fill meet at eight corners, two of their edges 27 degrees apart."""
        block = item("p", "block", length=8, width=12, height=12)
        tube = item("t", "cylinder", at=(0, 0, 2.41), diameter=9, length=9)
        self.assertEqual(ending([block, tube, bevelled("any", 0.15)]), ("passed", ""))

    def test_a_bevel_on_a_round_side_is_measured_along_it(self) -> None:
        """Where a rod stands out of a block's side, 2 mm along each: straight from the edge, OpenCascade's would be 4 thousandths
        too wide."""
        block = item("p", "block", length=16, width=40, height=30)
        rod = item("t", "cylinder", at=(0, 0, 5), diameter=20, length=20)
        self.assertEqual(ending([block, rod, bevelled("inside", 2, along="z")]), ("passed", ""))

    def test_every_way_it_is_made_is_right(self) -> None:
        found = ways([PLATE, HOLE, BOSS, ruled("any", 0.5)], "r")
        self.assertEqual(found, dict.fromkeys(
            ("by_its_rule", "by_its_rule, outside first", "by_its_rule, inside first", "by_its_rule, apart"), True))  # fmt: skip

    def test_one_too_big_is_said(self) -> None:
        kind, why = ending([PLATE, HOLE, BOSS, ruled(radius=6)])
        self.assertEqual(kind, "said")
        self.assertRegex(why, "^cant")

    def test_the_wrong_edges_rounded_fail_it(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.backend import OccBackend
        from forge_occ.view import BrepView
        from forge_plan import plan

        judge = Judge.of(confirmed([PLATE, HOLE, BOSS, ruled(round={"item": "p", "face": "+z"})]).spec)
        for wrong in ({"loop": "outer"}, {"loop": "inner"}, {"along": "x"}, {"but_not": "h"}):
            with self.subTest(wrong):
                other = plan(confirmed([PLATE, HOLE, BOSS, ruled(**{"round": {"item": "p", "face": "+z"}, **wrong})]))
                built = OccBackend().build(other.document({}), "part")
                self.assertFalse(judge.view(ViewProxy(BrepView(built.shape)), "B-rep", 1).passed)


@needs_occ
class ForgesOwnSections(unittest.TestCase):
    def test_the_ball_at_a_corner_of_four_faces(self) -> None:
        """Under a box's bevelled top: 1 mm in from both sides and both bevels, whatever the corner."""
        from forge_occ.occt import edges
        from forge_occ.refs import describe_edge
        from forge_occ.sections import _along, _corner_of, edge_faces
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.TopoDS import TopoDS

        box = BRepPrimAPI_MakeBox(10.0, 8.0, 6.0).Shape()
        beside = edge_faces(box)
        here = [e for e in edges(box) if all(abs(v) < 1e-6 for v in describe_edge(e).lo)]
        meeting = [a for e in here if (a := _along(TopoDS.Edge(e), beside)) is not None]
        import numpy as np

        corner = _corner_of(np.zeros(3), meeting, 1.0, beside)
        assert corner is not None
        np.testing.assert_allclose(corner[0], [1.0, 1.0, 1.0], atol=1e-12)
        self.assertEqual(len(corner[1]), 6)  # a cube's sides
        self.assertIsNone(_corner_of(np.zeros(3), meeting[:2], 1.0, beside))  # one of its edges isn't rounded


class TheGeneratorDraftsThem(unittest.TestCase):
    def test_now_and_then_the_same_part(self) -> None:
        """A rounding whose set a rule comes to is drafted by it: what the generator knows of the part is as it was."""
        drawn = [f for seed in range(60, 180) for f in generator.generate(seed).plan if f.rule is not None]
        self.assertGreater(len(drawn), 6)
        self.assertGreater(len({tuple(sorted(f.rule or ())) for f in drawn}), 1)
        for f in drawn:
            self.assertTrue(f.choices["which"])

    def test_what_is_drafted_reads_with_nothing_asked(self) -> None:
        case = generator.generate(70)
        draft = generator.draft_of(case.items)
        self.assertEqual(draft["schema_version"], "1.18")
        self.assertRegex(case.brief, "every (outside|inside) edge")
        self.assertEqual(read_draft(draft)[1].faults, [])


if __name__ == "__main__":
    unittest.main()

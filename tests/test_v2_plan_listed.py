"""V2: edges named one by one: a box's, each by the two faces it lies between, and an extrusion's along it, each by its
outline's corner (schema 1.17; V2-stage4b-0d2.md 3; edges.md, "Edges named one by one").

- **Read and written:** a list of edges, each two of the item's faces, in any
  order; a fault below 1.17, for two faces that don't meet, one listed twice,
  or none; on a kind whose edges have no such names.
- **Said:** to the person, by the faces.
- **Checked:** too big for the face it runs along; as big as fits; an edge
  that runs on smoothly round an earlier fillet's corner into one not named;
  one an earlier rounding has already; two that meet across a face; a foot's.
- **Built and judged:** one edge, two that meet, three that meet; round an
  earlier corner; at a bevelled one; the end of a plate made round; the rim of
  a hollow, inside and out; an outline's corners, inside and outside ones,
  sizes of their own, and an end's edges round them; each passes its own
  spec's judge, and the wrong edges rounded fail it.
- **The generator** draws them now and then, and what it says of the shape is
  what the judge does.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from forge_eval import generator
from forge_spec.draft import EdgeSet, read_draft
from forge_spec.edge_names import (
    EdgeNameError,
    corners_of,
    drafted,
    faces_of,
    read_edges,
)
from forge_spec.edge_names import said as edges_said
from forge_spec.placement import solve
from forge_spec.wire import to_wire
from v2_occ import needs_occ
from v2_short import confirmed, ending, item, outline, said

PLATE = item("p", "block", length=80, width=60, height=10)
TALL = item("p", "block", length=80, width=60, height=40)
ELL = item("p", "extrusion", profile=outline((0, 0), (40, 0), (40, 5), (5, 5), (5, 30), (0, 30)), length=20)
POST = item("q", "post", on=("p", "+z"), length=10, width=8, height=20)


def fillet(name: str, which: Any, radius: float, of: str = "p") -> dict[str, Any]:
    return item(name, "fillet", edges=(of, which), radius=radius)


def bevel(name: str, which: Any, size: float, of: str = "p") -> dict[str, Any]:
    return item(name, "chamfer", edges=(of, which), size=size)


def hollow(*opened: str) -> dict[str, Any]:
    return item("s", "shell", of="p", thickness=2, open=opened)


class TheListIsRead(unittest.TestCase):
    def test_each_edge_is_two_faces_in_any_order(self) -> None:
        self.assertEqual(read_edges(["+z+x", "-y+x"]), "+x-y,+x+z")
        self.assertEqual(read_edges(["-y+x", "+x+z"]), read_edges(["+z+x", "+x-y"]))
        self.assertEqual(faces_of("+x-y,+x+z"), (("+x", "-y"), ("+x", "+z")))
        self.assertEqual(faces_of("vertical"), ())
        for wrong in ([], ["+x-x"], ["+x+x"], ["+x+z", "+z+x"], ["x+z"], ["+x"], [3], ["+x+y+z"], ["top"]):
            with self.assertRaises(EdgeNameError, msg=str(wrong)):
                read_edges(wrong)

    def test_an_outlines_corners_are_points(self) -> None:
        self.assertEqual(read_edges([[40, 10], [0, 10]]), "(0.0,10.0),(40.0,10.0)")
        self.assertEqual(corners_of("(0.0,10.0),(40.0,10.0)"), ((0.0, 10.0), (40.0, 10.0)))
        self.assertEqual(drafted("(0.0,10.0),(40.0,10.0)"), [[0.0, 10.0], [40.0, 10.0]])
        for wrong in ([[0]], [[0, "y"]], [[0, 1], [0.0, 1]], [[0, 1], "+x+z"], [[0, float("nan")]]):
            with self.assertRaises(EdgeNameError, msg=str(wrong)):
                read_edges(wrong)
        _, draft = v2_fuzz.draft_of([ELL, fillet("f", [[5, 5]], 2)])
        spec, problems = read_draft(draft)
        self.assertEqual(problems.faults, [])
        assert spec is not None
        self.assertEqual(to_wire(spec)["items"][1]["edges"]["which"], [[5.0, 5.0]])

    def test_a_draft_lists_them_from_1_17_on_and_a_name_is_no_list(self) -> None:
        _, draft = v2_fuzz.draft_of([PLATE, fillet("f", ["+x+z"], 2)])
        spec, problems = read_draft(draft)
        self.assertEqual(problems.faults, [])
        assert spec is not None
        edges = spec.items[1].get("edges")
        assert isinstance(edges, EdgeSet)
        self.assertEqual(edges.which, "+x+z")
        self.assertEqual(to_wire(spec)["items"][1]["edges"]["which"], ["+x+z"])
        _, problems = read_draft(dict(draft, schema_version="1.16"))
        self.assertIn("schema 1.17", " ".join(str(f) for f in problems.faults))
        self.assertIn("are a list", " ".join(said([PLATE, fillet("f", "+x+z", 2)])))

    def test_it_is_said_by_its_faces(self) -> None:
        self.assertEqual(edges_said("+x+z"), "edge between +x and +z")
        self.assertEqual(edges_said("+x+y,+x-y"), "edges between +x and +y, and between +x and -y")
        self.assertEqual(edges_said("vertical"), "vertical edges")
        self.assertEqual(edges_said("(0.0,10.0),(40.0,10.0)"), "edges at its outline's corners (0, 10) and (40, 10)")


class WhatIsAskedOfThem(unittest.TestCase):
    def test_a_box_has_them_and_nothing_else_does(self) -> None:
        self.assertEqual(said([PLATE, fillet("f", ["+x+z", "-y-z"], 2)]), [])
        self.assertIn("aren't named by their faces", said([item("p", "cylinder", diameter=20, length=10), fillet("f", ["+x+z"], 2)])[0])
        tab = item("t", "tab", on=("p", "+x"), length=20, width=12, thickness=4, thickness_along="z", end="round")
        self.assertIn("unable: t's end is round", said([PLATE, tab, fillet("f", ["+x+z"], 1, of="t")])[0])

    def test_a_foot_has_none_but_its_joint(self) -> None:
        self.assertIn("is its foot", said([PLATE, POST, fillet("f", ["+x-z"], 2, of="q")])[0])
        on_its_side = item("q", "post", on=("p", "+x"), length=10, width=8, height=20)
        self.assertEqual(said([PLATE, on_its_side, fillet("f", ["+x+y"], 2, of="q")]), [])
        self.assertIn("is its foot", said([PLATE, on_its_side, fillet("f", ["-x+y"], 2, of="q")])[0])

    def test_each_is_as_big_as_its_faces_let_it_be(self) -> None:
        self.assertIn("at most 10 mm", said([PLATE, fillet("f", ["+x+z"], 12)])[0])
        self.assertIn("as big as fits", said([PLATE, fillet("f", ["+x+z"], 10)])[0])
        self.assertEqual(said([PLATE, fillet("f", ["+x+y"], 50)]), [])  # nothing across from it
        self.assertIn("at most 30 mm", said([PLATE, fillet("f", ["+x+y", "+x-y"], 31)])[0])
        self.assertEqual(said([PLATE, fillet("f", ["+x+y", "+x-y"], 30)]), [])  # its end round

    def test_two_roundings_of_one_box(self) -> None:
        self.assertIn("rounded or bevelled once", said([PLATE, fillet("f", "top", 3), fillet("g", ["+x+z"], 2)])[0])
        self.assertIn("they would meet", said([PLATE, fillet("f", ["+x+y"], 30), fillet("g", ["+x-y"], 31)])[0])
        self.assertEqual(said([PLATE, fillet("f", ["+x+y"], 30), fillet("g", ["+x-y"], 29)]), [])
        self.assertIn("no bigger than they are", said([PLATE, fillet("f", ["+x+y"], 2), fillet("g", ["+x+z", "+y+z"], 3)])[0])

    def test_an_outlines_corners(self) -> None:
        self.assertEqual(said([ELL, fillet("f", [[5, 5]], 20)]), [])
        self.assertIn("has no corner at (40, 1): its corners are at (40, 0), ", said([ELL, fillet("f", [[40, 1]], 2)])[0])
        self.assertIn("at most 5 mm", said([ELL, fillet("f", [[40, 0]], 6)])[0])
        self.assertIn("at most 3 mm", said([ELL, fillet("f", [[40, 0]], 2), fillet("g", [[40, 5]], 4)])[0])
        self.assertIn("corner (0, 0), which f has already", said([ELL, fillet("f", "vertical", 2), fillet("g", [[0, 0]], 1)])[0])
        self.assertIn("aren't named by their corners", said([PLATE, fillet("f", [[40, 30]], 2)])[0])
        self.assertIn("aren't named by their faces", said([ELL, fillet("f", ["+x+y"], 2)])[0])

    def test_one_that_runs_on_round_a_rounded_corner_is_asked_about(self) -> None:
        corners = fillet("f", "vertical", 8)
        found = said([PLATE, corners, fillet("g", ["+x+z"], 2)])
        self.assertEqual(len(found), 1)
        self.assertRegex(found[0], "question: .* runs on smoothly round the corner f rounds into the edge between its .* too, or neither")
        self.assertEqual(said([PLATE, corners, fillet("g", ["+x+z", "-x+z", "+y+z", "-y+z"], 2)]), [])
        self.assertEqual(said([PLATE, bevel("f", "vertical", 8), fillet("g", ["+x+z"], 2)]), [])  # a bevel's corner is one
        # The other way round: the top's edge rounded first, an upright one runs on over it.
        self.assertIn("runs on smoothly", said([PLATE, fillet("f", ["+x+z"], 4), fillet("g", ["+x+y"], 2)])[0])
        self.assertEqual(said([PLATE, fillet("f", ["+x+z"], 4), fillet("g", ["+x+y", "+y+z"], 2)]), [])


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes_its_own_specs_judge(self) -> None:
        for name, items in {
            "one": [PLATE, fillet("f", ["+x+z"], 3)],
            "two that meet": [PLATE, fillet("f", ["+x+z", "+y+z"], 3)],
            "three that meet": [PLATE, fillet("f", ["+x+z", "+y+z", "+x+y"], 3)],
            "a corner each": [PLATE, bevel("f", ["+x+y", "-x-y"], 8)],
            "round a corner": [PLATE, fillet("f", ["+x+y"], 25), fillet("g", ["+x+z", "+y+z"], 2)],
            "over an edge": [PLATE, fillet("f", ["+x+z"], 8), bevel("g", ["+x+y", "+y+z"], 2)],
            "round two, one at the top": [TALL, fillet("f", ["+x+y", "-x+z"], 15), fillet("g", ["+x+z", "+y+z", "-x+y"], 2)],
            "at a bevelled corner": [PLATE, bevel("f", "vertical", 8), fillet("g", ["+x+z"], 2)],
            "along a bevelled corner": [PLATE, bevel("f", ["+x+y"], 25), fillet("g", ["+x+z", "+y+z"], 2)],
            "an end made round": [PLATE, fillet("f", ["+x+y", "+x-y"], 30), fillet("g", ["+x+z", "+y+z", "-y+z"], 2)],
            "a post's": [PLATE, POST, fillet("f", ["+x+y", "+x-y"], 2, of="q")],
        }.items():
            with self.subTest(name):
                self.assertEqual(said(items), [])
                self.assertEqual(ending(items), ("passed", ""))

    def test_a_hollow_follows_them_and_its_rim_is_rounded_inside_and_out(self) -> None:
        for name, items in {
            "two of the rim's edges": [TALL, fillet("f", ["+y+z", "-x+z"], 0.6), hollow("+z")],
            "round the hollow's own corner": [TALL, fillet("f", ["-x+y"], 8), fillet("g", ["-x+z", "+y+z"], 0.6), hollow("+z")],
            "along its bevelled corner": [TALL, bevel("f", ["-x+y"], 8), fillet("g", ["-x+z", "+y+z"], 0.6), hollow("+z")],
        }.items():
            with self.subTest(name):
                self.assertEqual(said(items), [])
                self.assertEqual(ending(items), ("passed", ""))

    def test_an_outlines_corners_each_passes_its_own_specs_judge(self) -> None:
        turned = item("p", "extrusion", on=("q", "+z"), length=20, place={"u": -10, "v": -10, "turn": 30.0},
                      profile=outline((0, 0), (40, 0), (40, 5), (5, 5), (5, 30), (0, 30)))  # fmt: skip
        under = item("q", "block", length=80, width=60, height=5)
        inside, outside = fillet("f", [[5, 5]], 6), fillet("g", [[0, 0]], 11)
        for name, items in {
            "an inside one": [ELL, inside],
            "one of each, its bend even": [ELL, inside, outside],
            "and an end's edges round them": [ELL, inside, outside, fillet("h", "top", 1)],
            "bevels, and sharp ones between": [ELL, bevel("f", [[40, 0], [0, 30]], 2), bevel("g", "bottom", 1)],
            "after the end's": [ELL, fillet("e", "top", 1), inside],
            "turned in its face": [under, turned, inside, outside, fillet("h", "top", 0.8)],
        }.items():
            with self.subTest(name):
                self.assertEqual(said(items), [])
                self.assertEqual(ending(items), ("passed", ""))

    def test_the_wrong_edges_rounded_fail_it(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.backend import OccBackend
        from forge_occ.view import BrepView
        from forge_plan import plan

        judge = Judge.of(confirmed([PLATE, fillet("f", ["+x+z", "+x+y"], 3)]).spec)
        for wrong in (["-x+z", "+x+y"], ["+x+z"], ["+x+z", "+x+y", "+y+z"], ["+x+z", "+x-y"], "top"):
            with self.subTest(wrong):
                other = plan(confirmed([PLATE, fillet("f", wrong, 3)]))
                built = OccBackend().build(other.document({}), "part")
                self.assertFalse(judge.view(ViewProxy(BrepView(built.shape)), "B-rep", 1).passed)


class TheGeneratorDrawsThem(unittest.TestCase):
    def test_now_and_then_and_round_corners_too(self) -> None:
        listed = {}
        for seed in range(40, 100):
            for f in generator.generate(seed).plan:
                if generator._draw(f.kind).rounds_edges and generator._listed(f.choices["which"]):
                    listed.setdefault(f.id.split("_")[0], []).append(seed)
        self.assertGreater(len(listed["some"]), 5)
        self.assertGreater(len(listed["beyond"]), 1)

    def test_what_is_drafted_places_with_nothing_asked(self) -> None:
        case = generator.generate(138)
        self.assertTrue([f for f in case.plan if f.id == "beyond_body"])
        draft = generator.draft_of(case.items)
        self.assertEqual(draft["schema_version"], "1.17")
        spec, problems = read_draft(draft)
        self.assertEqual(problems.faults, [])
        assert spec is not None
        self.assertEqual(solve(spec).issues, [])


if __name__ == "__main__":
    unittest.main()

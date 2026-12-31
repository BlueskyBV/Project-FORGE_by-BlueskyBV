"""V2, 4b.0d2's step 4: the order the part is made in, as the spec says it (schema 1.19; frame.md, "The order the part is
made in"; sizes.md, "As of an item").

- **After:** a hole across a rounded edge, a post on what a rounding left, a rounding of an edge that hole made; every
  program works out the same order, and builds and judges the part as asked.
- **As of:** a cut through the next face, or through everything, of the part as it stood once an item was made, and edges
  by a rule of it: a hole through a plate and not into the boss under it already.
- **One after another:** the preview finds each cut's depth and each rule's edges as the part is made.
- **What is said:** a loop, an item that isn't there, one made too late; at confirmation, the order.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import (
    THROUGH,
    THROUGH_ALL,
    THROUGH_NEXT,
    confirmed,
    ending,
    item,
    report,
    said,
)

BLOCK = item("p", "block", length=40, width=30, height=20)
PLATE = item("p", "block", length=40, width=30, height=6)
TOP = item("r", "fillet", radius=5, edges=("p", "top"))
UPRIGHT = item("r", "fillet", radius=6, edges=("p", "vertical"))
UNDER = item("b", "boss", on=("p", "-z"), diameter=12, height=8)
SHELL = item("s", "shell", of="p", thickness=3, open=["+x"])


def after(one: dict[str, Any], *names: str) -> dict[str, Any]:
    return {**one, "after": list(names)}


def of_(name: str, every: bool = False) -> dict[str, Any]:
    return {**(THROUGH_ALL if every else THROUGH_NEXT), "as_of": name}


def rule(name: str, **more: Any) -> dict[str, Any]:
    return {"every": "outside", "as_of": name, **more}


def hole(depth: Any, u: float = 0.0, v: float = 0.0, face: str = "+z", d: float = 5, of: str = "p") -> dict[str, Any]:
    return item("h", "hole", on=(of, face), diameter=d, depth=depth, place={"u": u, "v": v})


#: What is made after a rounding, and the order it is all made in.
LATER: dict[str, tuple[list[dict[str, Any]], str]] = {
    "a hole across a round": ([BLOCK, TOP, after(hole(THROUGH, 17), "r")], "p r h"),
    "a blind one": ([BLOCK, TOP, after(hole(8, 17), "r")], "p r h"),
    "at a round corner": ([BLOCK, UPRIGHT, after(hole(THROUGH, 15, 10), "r")], "p r h"),
    "a slot from side to side": (
        [BLOCK, TOP, after(item("h", "slot", on=("p", "+z"), length=40, width=5, depth=3, ends="square", along="x"), "r")], "p r h"),
    "a post on what is left": ([BLOCK, TOP, after(item("t", "post", on=("p", "+z"), length=8, width=8, height=6, place={"u": 10}), "r")], "p r t"),
    "a rounding of the hole's mouth": (
        [BLOCK, item("q", "fillet", radius=1, edges=("h", "top")), TOP, after(hole(8, 8), "r")], "p r h q"),
    "a rod on a side, and its joint": (
        [BLOCK, after(item("c", "cylinder", on=("p", "+x"), diameter=10, length=12), "r"), TOP,
         item("q", "fillet", radius=1, edges=("c", "joint", "p"))], "p r c q"),
    "through all of a rounded side": ([BLOCK, TOP, after(item("h", "hole", on=("p", "+x"), diameter=5, depth=THROUGH_ALL, place={"z": 7}), "r")], "p r h"),
    "through its next face": ([BLOCK, TOP, after(item("h", "hole", on=("p", "+x"), diameter=5, depth=THROUGH_NEXT, place={"z": 7}), "r")], "p r h"),
    "a hole down a threaded rod": (
        [item("p", "cylinder", diameter=8, length=20), after(hole(5, face="+end", d=2), "r"),
         item("r", "thread", of="p", designation="M8", hand="right")], "p r h"),
    "a hollow box's own rounding, late": ([BLOCK, after(TOP, "h"), item("s", "shell", of="p", thickness=3, open=["-z"]), hole(THROUGH)], "p s h r"),
    "two, the one between them": (
        [BLOCK, TOP, after(hole(8, 17), "r"), after(item("q", "chamfer", size=1, edges=("p", "bottom")), "h")], "p r h q"),
}  # fmt: skip

#: Cuts of the part as it stood: how deep each goes.
STOOD: dict[str, tuple[list[dict[str, Any]], float]] = {
    "a plate, not the boss under it": ([PLATE, UNDER, hole(of_("p"), 2)], 6),
    "half over the boss's edge": ([PLATE, UNDER, hole(of_("p"), 6)], 6),
    "the boss elsewhere": ([PLATE, UNDER, hole(of_("p"), 14)], 6),
    "a pocket": ([PLATE, UNDER, item("h", "pocket", on=("p", "+z"), shape="rectangle", length=20, width=5, depth=of_("p"))], 6),
    "a hollow box's two walls, not its foot": ([BLOCK, SHELL, UNDER, hole(of_("s", True))], 20),
    "its one wall": ([BLOCK, SHELL, item("t", "rib", on=("p", "inner -z"), along="x", length=20, thickness=3, height=5), hole(of_("s"))], 3),
    "both, as before it was hollowed": ([BLOCK, SHELL, UNDER, hole(of_("p"))], 20),
    "across a rod, not the post behind it": (
        [item("p", "cylinder", diameter=20, length=40, axis="x"), item("t", "post", on=("p", "side"), length=8, width=8, height=6, place={"angle": 180}),
         item("h", "hole", on=("p", "side"), diameter=5, depth=of_("p"), place={"angle": 0})], 20),
    "after a rounding, as before it": ([PLATE, item("r", "fillet", radius=2, edges=("p", "top")), after(hole(of_("p"), 16), "r"), UNDER], 6),
}  # fmt: skip

#: Rules of the part as it stood: how many edges of it now each comes to.
RULED: dict[str, tuple[list[dict[str, Any]], int]] = {
    "a plate's own, not its hole's": ([PLATE, hole(THROUGH), item("r", "chamfer", size=1, edges=rule("p"))], 12),
    "a slot across two of them": (
        [PLATE, item("h", "slot", on=("p", "+z"), length=30, width=5, depth=3, ends="square", along="y"),
         item("r", "chamfer", size=1, edges=rule("p", round={"item": "p", "face": "+z"}))], 6),
    "a post along one": (
        [PLATE, item("t", "post", on=("p", "+z"), length=8, width=8, height=6, place={"u": 16}),
         item("r", "fillet", radius=1, edges=rule("p", round={"item": "p", "face": "+z"}))], 5),
    "a box's, not its hollow's": ([BLOCK, SHELL, hole(THROUGH), item("r", "fillet", radius=1, edges=rule("p"))], 12),
}  # fmt: skip


class TheOrder(unittest.TestCase):
    def test_every_program_works_it_out_alike(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, (items, order) in LATER.items():
            with self.subTest(name):
                self.assertEqual(said(items), [])
                if "through_next" in str(items):
                    continue  # (how deep, the preview finds: below)
                spec = report(items).spec
                layout = solve(spec)
                self.assertEqual(" ".join(dict.fromkeys(layout.order)), order)
                self.assertEqual(compare_layouts(place(spec), layout), ())

    def test_what_is_said(self) -> None:
        drilled = after(hole(THROUGH), "r")
        for items, wanted in (
            ([BLOCK, after(TOP, "h"), drilled], "in a loop: r, h"),
            ([BLOCK, after(TOP, "zz")], "no item 'zz' to be made after"),
            ([BLOCK, after(TOP, "r")], "r is made after itself"),
            ([BLOCK, after(SHELL, "h"), hole(THROUGH)], "after"),
            ([BLOCK, TOP, after(item("t", "post", on=("p", "+z"), length=8, width=8, height=6, place={"u": 16}), "r")], "r"),
            ([PLATE, UNDER, hole(of_("zz"))], "no item 'zz' the part could stand as once made"),
            ([PLATE, hole(of_("h"))], "the part as it stood before h was made"),
            ([PLATE, UNDER, hole(of_("p"), of="b", face="+end")], "b is made after p: name b, or an item made after it"),
            ([PLATE, UNDER, item("r", "chamfer", size=1, edges=rule("p", of=["b"]))], "b is made after p"),
        ):
            with self.subTest(wanted):
                found = said(items)
                self.assertTrue(found and wanted in found[0], found)

    def test_before_1_19(self) -> None:
        from forge_spec.draft import read_draft
        from v2_fuzz import draft_of

        for items in ([BLOCK, TOP, after(hole(THROUGH), "r")], [PLATE, UNDER, hole(of_("p"))],
                      [PLATE, item("r", "chamfer", size=1, edges=rule("p"))]):  # fmt: skip
            draft = draft_of(items)[1]
            self.assertFalse(read_draft(draft)[1].faults)
            self.assertIn("schema 1.19's", read_draft({**draft, "schema_version": "1.18"})[1].faults[0].message)

    def test_written_as_read(self) -> None:
        from forge_spec.draft import read_draft
        from forge_spec.wire import to_wire

        for items in (LATER["two, the one between them"][0], STOOD["a hollow box's two walls, not its foot"][0],
                      RULED["a plate's own, not its hole's"][0]):  # fmt: skip
            spec = report(items).spec
            self.assertEqual(read_draft(to_wire(spec))[0], spec)

    def test_shown_at_confirmation(self) -> None:
        from forge_spec.render import render
        from v2_fuzz import draft_of

        def shown(items: list[dict[str, Any]]) -> str:
            return render(report(items), draft_of(items)[0]).text()

        text = shown([BLOCK, after(hole(8, 17), "r"), TOP])
        self.assertIn("made after 'r'", text)
        self.assertIn("Made in this order: p, r, h.", text)
        self.assertNotIn("Made in this order", shown([BLOCK, TOP]))
        self.assertIn("as it stood once p was made", shown([PLATE, UNDER, hole(of_("p"))]))
        self.assertIn("as the part stood once p was made", shown([PLATE, hole(THROUGH), item("r", "chamfer", size=1, edges=rule("p"))]))

    def test_two_drafts_that_differ_in_it(self) -> None:
        from forge_spec.compare import differences

        one, other = report([BLOCK, TOP, hole(8, 5)]), report([BLOCK, TOP, after(hole(8, 5), "r")])
        self.assertEqual(differences(other, other), ())
        for a, b, at in ((one, other, ""), (other, one, "/items/2/after")):
            (found,) = differences(a, b)
            self.assertEqual(found.at, at)
            self.assertIn("hole made after fillet", found.message)


@needs_occ
class WhatIsBuilt(unittest.TestCase):
    def test_after_a_rounding(self) -> None:
        for name, (items, _) in LATER.items():
            with self.subTest(name):
                self.assertEqual(ending(items), ("passed", ""))

    def test_as_the_part_stood(self) -> None:
        for name, (items, deep) in STOOD.items():
            with self.subTest(name):
                spec = confirmed(items).spec
                self.assertAlmostEqual(spec.item("h").get("depth").reaches, deep, places=6)
                self.assertEqual(ending(items), ("passed", ""))

    def test_a_rule_of_the_part_as_it_stood(self) -> None:
        for name, (items, many) in RULED.items():
            with self.subTest(name):
                self.assertEqual(len(confirmed(items).spec.item("r").get("edges").found), many)
                self.assertEqual(ending(items), ("passed", ""))

    def test_each_found_in_turn(self) -> None:
        """A hole through the next face made after a rounding by a rule, which is asked of what a pocket through the next
        face left: each found on what is made before it."""
        pocket = item("k", "pocket", on=("p", "+z"), shape="rectangle", length=10, width=8, depth=THROUGH_NEXT)
        eased = item("r", "fillet", radius=2, edges={"every": "outside", "round": {"item": "p", "face": "+x"}})
        spec = confirmed([PLATE, after(item("h", "hole", on=("p", "+x"), diameter=3, depth=THROUGH_NEXT), "r"), eased, pocket]).spec
        self.assertEqual([spec.item("k").get("depth").reaches, len(spec.item("r").get("edges").found), spec.item("h").get("depth").reaches],
                         [6.0, 4, 15.0])  # fmt: skip

    def test_the_judge_finds_the_depth_again(self) -> None:
        """One written deeper than the plate went is not taken."""
        from forge_checks.place import PlaceError, place
        from forge_spec.draft import read_draft
        from forge_spec.wire import to_wire

        draft = to_wire(confirmed([PLATE, UNDER, hole(of_("p"), 2)]).spec)
        draft["items"][2]["depth"]["reaches"] = 7.5
        spec = read_draft(draft)[0]
        assert spec is not None
        with self.assertRaisesRegex(PlaceError, "7.5 mm in"):
            place(spec)


if __name__ == "__main__":
    unittest.main()

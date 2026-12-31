"""V2, 4b.0d2's step 3: a rim, and a floor with a hole, as faces (shell.md, "The rim"; pocket.md, "Over a hole").

- **The rim of every open hollow:** a box's with side walls open (a U, an L, two strips, a lone wall's end), its
  mouth's corners as the hollow has them where its upright edges are rounded or bevelled; a hollow cone's end and an
  open dome's, the wall under them sloping or curving; turned, leaning and standing bodies' too.
- **A cut round a mouth:** a pocket that covers all of a hollow's mouth or a tube's bore (a rebate for a lid), and its
  floor, the hole running on through it, a face of its own; deeper than the hollow, a whole floor.
- **Every program's layout agrees**, and what is built is what was placed.
- **What is said:** a cut in the mouth, one half over its edge, one a rounding leaves no face under.
- **Found on the way:** a hollow cone's rim drilled through, out of its slope (refused, most ways round it, until its
  tool was carried past); a leaning body hollowed open at its foot (its hollow stopped short of the face it leans on).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_occ import needs_occ
from v2_short import SO, THROUGH, confirmed, ending, item, outline, report, said

BOX = item("p", "block", length=40, width=30, height=20)
ROD = item("p", "cylinder", diameter=30, length=20)
TUBE = item("p", "tube", outer_diameter=30, inner_diameter=20, length=20)
CUP = item("p", "cone", base_diameter=20, top_diameter=36, length=24)
CAP = item("p", "cone", base_diameter=30, top_diameter=20, length=24)
DOME = item("p", "sphere", diameter=40, portion="upper_half")
PLATE = item("q", "block", length=80, width=70, height=8)
THREE = {"count": 3, "from": SO}


def on(body: dict[str, Any], face: str = "+z", **more: Any) -> dict[str, Any]:
    return {**body, **item("p", body["kind"], on=("q", face), **more)}


def shell(*left_open: str, t: float = 3, **more: Any) -> dict[str, Any]:
    return item("s", "shell", of="p", thickness=t, open=left_open, **more)


def hole(face: str, u: float, v: float = 0.0, d: float = 1.0, depth: Any = 4, of: str = "p", **more: Any) -> dict[str, Any]:
    return item("h", "hole", on=(of, face), diameter=d, depth=depth, place={"u": u, "v": v}, **more)


def boss(face: str, u: float, v: float = 0.0, of: str = "p") -> dict[str, Any]:
    return item("b", "boss", on=(of, face), diameter=1, height=2, place={"u": u, "v": v})


def round_it(face: str, depth: float = 2.0, place: dict[str, Any] | None = None, **size: Any) -> dict[str, Any]:
    """A pocket round a mouth: its sizes, or a circle's or a hexagon's."""
    shape = "circle" if "diameter" in size else "hexagon" if "across_flats" in size else "rectangle"
    return item("k", "pocket", on=("p", face), shape=shape, depth=depth, place=place or {}, **size)


ROUNDED = item("r", "fillet", radius=6, edges=("p", "vertical"))
BEVELLED = item("r", "chamfer", size=6, edges=("p", "vertical"))

#: What is on a rim.
ON_RIMS: dict[str, list[dict[str, Any]]] = {
    "a U's back": [BOX, shell("+z", "+x"), hole("+z", -18.5, 3.0)],
    "a U's back, thicker": [BOX, shell("+z", "+x", floor=5), hole("+z", -17.5, 3.0, 3)],
    "a U's arm": [BOX, shell("+z", "-y"), boss("+z", 18.5, -12.0)],
    "an L": [BOX, shell("+z", "+x", "-y"), hole("+z", -18.5, 13.5, 2)],
    "two strips": [BOX, shell("+z", "+x", "-x"), hole("+z", 5.0, -13.5, depth=THROUGH)],
    "a lone wall's end": [BOX, shell("+z", "+x", "+y", "-y"), hole("+z", 0.0, 5.0)],
    "a lone wall's, on a plate": [PLATE, on(BOX), shell("+z", "+x", "+y", "-y"), hole("+z", 0.0, 5.0, depth=THROUGH)],
    "a side's": [BOX, shell("+x"), hole("+x", 13.5)],
    "a round corner's wall": [BOX, ROUNDED, shell("+z", t=2), hole("+z", 17.5355, 12.5355, 0.8)],
    "a bevelled corner's wall": [BOX, BEVELLED, shell("+z", t=2), hole("+z", 16.5, 11.5, 0.8)],
    "a cup's": [CUP, shell("+end"), hole("+end", 16.3, depth=3)],
    "a cup's, deep": [CUP, shell("+end"), hole("+end", 15.4, depth=6)],
    "a funnel's narrow end": [CAP, shell("+end", "-end"), boss("+end", 8.5)],
    "a party hat's": [item("p", "cone", base_diameter=30, top_diameter=0, length=24), shell("-end"), hole("-end", 13.4, d=0.6, depth=1.5)],
    "a dome's": [DOME, shell("-end"), hole("-end", 18.4)],
    "a dome's, through": [DOME, shell("-end"), hole("-end", 18.5, depth=THROUGH)],
    "turned": [PLATE, on(BOX, place={"turn": 30}), shell("+z"), hole("+z", 18.5)],
    "leaning": [PLATE, on(BOX, tilt=15, tilt_towards="+u"), shell("+z"), hole("+z", 18.5)],
    "leaning, a lone wall's": [PLATE, on(BOX, tilt=15, tilt_towards="+u"), shell("+z", "+x", "+y", "-y"), hole("+z", 0.0, 5.0, depth=13)],
    "leaning, a side's": [PLATE, on(BOX, tilt=20, tilt_towards="+v"), shell("+x"), hole("+x", 13.5, 3.0)],
    "leaning, open at its foot and a side": [PLATE, on(BOX, tilt=20, tilt_towards="+v"), shell("+x", "-z"), hole("+x", 13.5, -6.0)],
    "round a rod": [item("q", "cylinder", diameter=60, length=80, axis="x"), {**ROD, "on": {"item": "q", "face": "side"},
                                                                          **item("p", "cylinder", place={"angle": 30})},
                    shell("+end"), hole("+end", 13.5)],
}  # fmt: skip

#: Cuts round a mouth, and what is on their floors.
ROUND_MOUTHS: dict[str, list[dict[str, Any]]] = {
    "a lid's rebate in a box": [BOX, shell("+z"), round_it("+z", length=37, width=27), hole("bottom", 17.75, d=0.6, depth=1, of="k")],
    "off its middle": [BOX, shell("+z"), round_it("+z", place={"u": 1}, length=37, width=27), boss("bottom", 17.75, of="k")],
    "round corners": [BOX, ROUNDED, shell("+z"), round_it("+z", length=37, width=27, corner_radius=4.5),
                      item("b", "boss", on=("k", "bottom"), diameter=0.7, height=1, place={"u": 17.75})],
    "a rebate in a rebate": [BOX, shell("+z"), round_it("+z", length=38, width=28),
                             item("m", "pocket", on=("k", "bottom"), shape="rectangle", depth=2, length=36, width=26),
                             hole("bottom", 17.5, d=0.5, depth=1, of="m")],
    "a circle over a square mouth": [item("p", "block", length=30, width=30, height=20), shell("+z", t=8),
                                     round_it("+z", diameter=22), hole("bottom", 9.0, depth=3, of="k")],
    "turned in its face": [item("p", "block", length=30, width=30, height=20), shell("+z", t=8),
                           round_it("+z", place={"turn": 20}, length=22, width=22), hole("bottom", 9.0, depth=3, of="k")],
    "deeper than the hollow": [BOX, shell("+z", floor=10), round_it("+z", 12, length=37, width=27),
                               item("b", "boss", on=("k", "bottom"), diameter=5, height=3)],
    "a tube's counterbore": [TUBE, round_it("+end", diameter=26), hole("bottom", 11.5, depth=THROUGH, of="k")],
    "off a tube's middle": [TUBE, round_it("+end", place={"u": 1}, diameter=22), hole("bottom", 10.3, d=0.8, of="k")],
    "a square on a tube": [TUBE, round_it("+end", length=20.5, width=20.5), boss("bottom", 9.5, 9.5, of="k")],
    "a hexagon on a tube": [TUBE, round_it("+end", 3, across_flats=24), hole("bottom", 12.5, depth=3, of="k")],
    "a cup's": [CUP, shell("+end"), round_it("+end", diameter=33), hole("bottom", 15.7, d=0.6, depth=1, of="k")],
    "a dome's": [DOME, shell("-end"), round_it("-end", diameter=36.5), hole("bottom", 17.6, d=0.4, depth=1, of="k")],
    "on a turned box": [PLATE, on(BOX, place={"turn": 30}), shell("+z"), round_it("+z", length=37, width=27),
                        hole("bottom", 17.75, d=0.6, depth=1, of="k")],
    "on a leaning cup": [PLATE, on(ROD, tilt=20, tilt_towards="-u"), shell("+end"), round_it("+end", diameter=27),
                         hole("bottom", 12.75, d=0.6, depth=1, of="k")],
    "a turned outline's bore": [item("p", "revolution", profile=outline((8, 0), (15, 0), (15, 20), (8, 20))),
                                round_it("+end", diameter=22), hole("bottom", 9.5, of="k")],
}  # fmt: skip

#: What is asked about: a draft, and what of its message.
ASKED: dict[str, tuple[list[dict[str, Any]], str]] = {
    "in the mouth": ([BOX, shell("+z"), hole("+z", 0.0, d=5)], "lies wholly in the hole in the middle of face +z: it would cut nothing"),
    "as wide as the mouth": ([BOX, shell("+z"), round_it("+z", length=34, width=24)], "it would cut nothing"),
    "turned, in the mouth": ([BOX, shell("+z"), round_it("+z", place={"turn": 20}, length=8, width=6)], "it would cut nothing"),
    "over the mouth's edge": ([BOX, shell("+z"), hole("+z", 17.0, d=2)], "breaks into the hole in the middle of face +z"),
    "past a U's arm": ([BOX, shell("+z", "+x"), hole("+z", 10.0, 0.0, d=2)], "runs past the edge of face +z"),
    "in a bevelled corner's mouth": ([BOX, BEVELLED, shell("+z", t=2), hole("+z", 15.5, 10.5, 0.8)], "breaks into the hole"),
    "off a round corner": ([BOX, ROUNDED, shell("+z", t=5), hole("+z", 18.0, 13.0, 1.6)],
                           "the rounding leaves none of the face under some of it (p is hollowed"),
    "by the mouth's own round": ([BOX, item("r", "fillet", radius=1.5, edges=("p", "top")), shell("+z", t=5),
                                  hole("+z", 16.2, d=1.5)], "is within 1.5 mm of an edge that r rounds"),
    "by a rod's mouth's round": ([ROD, item("r", "fillet", radius=1.5, edges=("p", "top")), shell("+end", t=5),
                                  hole("+end", 11.2, d=1.5)], "is within 1.5 mm of an edge that r rounds"),
    "on a floor's opening": ([TUBE, round_it("+end", diameter=26), hole("bottom", 9.8, of="k")], "breaks into the hole"),
    "over a mouth that widens under it": ([CAP, shell("+end", "-end"), round_it("+end", diameter=15)], "2 mm deep in 0 mm of material"),
    "no wall left": ([BOX, shell("+z", "+x", "-x", "+y", "-y"), hole("+z", 0.0)], "no wall beside it: nothing is left there"),
    "an end it stands on": ([PLATE, on(ROD), shell("-end"), hole("-end", 13.5)], "p's -end face is joined to q"),
    "deeper than what has the bore": ([PLATE, on(TUBE), round_it("+end", 22, diameter=26), hole("bottom", 0.0, of="k")],
                                      "deeper than the hole in the middle of its face runs"),
}  # fmt: skip


class WhatIsPlaced(unittest.TestCase):
    def test_every_programs_layout_agrees(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in {**ON_RIMS, **ROUND_MOUTHS}.items():
            with self.subTest(name):
                self.assertEqual(said(items), [])
                spec = confirmed(items).spec
                self.assertEqual(compare_layouts(place(spec), solve(spec)), ())

    def test_the_rims_themselves(self) -> None:
        def rim(items: list[dict[str, Any]], face: str = "+z", of: str = "p") -> Any:
            return report(items).layout.faces[(of, 0)][face]

        u = rim([BOX, shell("+z", "+x", floor=5)])
        self.assertAlmostEqual(u.profile.area(), 5 * 30 + 2 * 35 * 3)  # its back as thick as its floor
        self.assertIsNone(u.opening)
        strips = rim([BOX, shell("+z", "+x", "-x")])
        self.assertEqual((len(strips.profile.loops()), strips.opening), (2, None))
        alone = rim([BOX, shell("+z", "+x", "+y", "-y")])
        self.assertEqual((alone.shape, alone.half, alone.centre), ("rect", (1.5, 15.0), (-18.5, 0.0, 20.0)))
        frame = rim([BOX, ROUNDED, shell("+z", t=2)])
        self.assertAlmostEqual(frame.opening.area(), 36 * 26 - (4 - math.pi) * 4**2)  # its corners 6 less 2
        cut = rim([BOX, BEVELLED, shell("+z", t=2)])
        self.assertAlmostEqual(cut.opening.area(), 36 * 26 - 4 * (6 - 2 * (2 - math.sqrt(2))) ** 2 / 2)

    def test_a_floor_round_a_hole(self) -> None:
        def floor(items: list[dict[str, Any]]) -> Any:
            return report(items).layout.faces[("k", 0)]["bottom"]

        ring = floor([TUBE, round_it("+end", diameter=26)])
        self.assertEqual((ring.shape, ring.half[0], ring.inner_radius), ("annulus", 13.0, 10.0))
        frame = floor([BOX, shell("+z"), round_it("+z", place={"u": 1}, length=37, width=27)])
        self.assertAlmostEqual(frame.profile.area(), 37 * 27 - 34 * 24)
        self.assertEqual(frame.opening.box(), ((-18.0, -12.0), (16.0, 12.0)))
        for deep, hollow in ((9.9, True), (10.0, False), (12.0, False)):  # the hollow 10 deep
            found = floor([BOX, shell("+z", floor=10), round_it("+z", deep, length=37, width=27)])
            self.assertEqual(found.opening is not None, hollow, deep)

    def test_what_is_asked(self) -> None:
        for name, (items, words) in ASKED.items():
            with self.subTest(name):
                found = said(items)
                self.assertTrue(any(words in one for one in found), found)


@needs_occ
class BuiltAsPlaced(unittest.TestCase):
    def _ends(self, cases: dict[str, list[dict[str, Any]]]) -> None:
        for name, items in cases.items():
            with self.subTest(name):
                self.assertEqual(ending(items), ("passed", ""))

    def test_on_every_rim(self) -> None:
        self._ends(ON_RIMS)

    def test_round_every_mouth(self) -> None:
        self._ends(ROUND_MOUTHS)

    def test_out_of_a_hollow_cones_slope(self) -> None:
        """A hole down through the rim of a hollow cone wider there, out of its side: its tool's end on the slope at a
        point, OpenCascade's cut removed nothing from it most ways round; carried past, it is made every way."""
        cone, open_ = item("p", "cone", base_diameter=40, top_diameter=58.85, length=40), shell("+end", "-end", t=10)
        self._ends({f"{a} degrees round": [cone, open_, hole("+end", round(24.288 * math.cos(math.radians(a)), 3),
                                                             round(24.288 * math.sin(math.radians(a)), 3), 1.5, THROUGH)]
                    for a in (0, 90, 180, 247.5, 300)})  # fmt: skip

    def test_leaning_and_open_at_its_foot(self) -> None:
        turned = item("p", "block", on=("t", "+z"), length=8, width=6, height=15, tilt=20, tilt_towards="-u")
        self._ends({
            "a rod's": [PLATE, on(ROD, tilt=20, tilt_towards="-u"), shell("-end")],
            "a pipe's": [PLATE, on(ROD, tilt=20, tilt_towards="-u"), shell("+end", "-end")],
            "a box's": [PLATE, on(BOX, tilt=25, tilt_towards="+v"), shell("-z", "+z")],
            "a box's, a side open too": [PLATE, on(BOX, tilt=25, tilt_towards="+v"), shell("-z", "+y")],
            "on a turned block": [PLATE, item("t", "block", on=("q", "+z"), length=30, width=30, height=12, place={"turn": 30}),
                                  turned, shell("-z", t=1.4)],
            "on a leaning post": [PLATE, item("t", "post", on=("q", "+z"), length=20, width=20, height=20, tilt=15, tilt_towards="+u"),
                                  turned, shell("-z", t=1.4)],
        })  # fmt: skip


class Outlines(unittest.TestCase):
    def test_run_through_and_moved(self) -> None:
        from forge_spec.outline import Shape, moved_left, turned_across

        outer, inner = Shape.rect((0.0, 0.0), (5.0, 4.0)), Shape.disc((1.0, 0.0), 2.0)
        frame = outer.pierced(inner)
        self.assertEqual([round(loop.area(), 9) for loop in frame.loops()], [80.0, round(4 * math.pi, 9)])
        found = frame.opened()
        assert found is not None
        self.assertEqual((found[0], found[1].box()), (outer, ((-1.0, -2.0), (3.0, 2.0))))
        self.assertIsNone(Shape(outer.pieces + inner.moved(20.0, 0.0).pieces).opened())  # beside each other
        self.assertIsNone(outer.opened())
        self.assertIsNone(moved_left(outer, [4.5, 0.0, 4.5, 0.0]))  # nothing left between
        cup = Shape.of((0.0, 0.0), [(p, None, False) for p in ((9.0, 0.0), (9.0, 8.0), (5.0, 8.0), (5.0, 3.0), (0.0, 3.0), (0.0, 0.0))])
        self.assertEqual([turned_across(cup, True, by) for by in (4.9, 5.0, 7.0)], [False, True, True])

    def test_the_judges_own(self) -> None:
        from forge_checks.outlines import Outline

        disc, box = Outline.disc(6.0), Outline.rect(9.0, 8.0)
        self.assertEqual(disc.round_opening(Outline.disc(2.0)).shape, "ring")
        frame = box.round_opening(disc)
        found = frame.opened
        assert found is not None
        self.assertEqual((found[0].half, found[1].half), ((9.0, 8.0), (6.0, 6.0)))
        self.assertTrue(frame.contains((7.0, 0.0)) and not frame.contains((5.0, 0.0)))
        self.assertIsNone(box.opened)
        # Level with where a circle closes: the ray that asks passes neither or one side of it.
        for y in (0.0, 1e-16, -1e-16, 5e-17):
            self.assertTrue(disc.round_opening(Outline.disc(2.0, (1.0, 0.0))).contains((4.0, y), -1e-9), y)


if __name__ == "__main__":
    unittest.main()

"""V2 stage 4: each item's other constructions, and the build loop that tries them (docs/V2-stage4.md, sections 5 and 8).

- **The same solid:** every alternative whose proof holds, on every
  reference part and on generated parts, builds the very solid the first
  construction builds (their symmetric difference has no volume, and they
  have the same faces): one copy at a time (5.1), carried into the air
  (5.2), sunk into what it stands on (5.3), a dome cut (5.4), a block's
  vertical edges rounded early (5.5), a hole's round tools turned about
  their axes (5.7; an eighth of a turn from a round side, a bore or a
  cone's side, where a quarter put generated part 0's hole's end circles'
  vertex on the line it touches its rod along).
- **Every construction is written** where it applies: a turned post's
  vertical edges are not offered rounded early (generated part 312).
- **Roundings made otherwise** (5.5, 5.6): the same solid where nothing
  meets them; where roundings meet, judged (face accounting and every
  check) against the spec; a joint under an overhang, which OpenCascade's
  fillet can't make, made as its regions.
- **The proofs refuse** where they don't hold: the air past a cut's mouth
  taken by a tool added before, a foot over a cut, an edge another tool
  covers; past a hole into a round side, the host's own box left out but
  any other tool's in the way, a far end within the carry of the bore's
  axis, a hollow that doesn't hold the hole's span.
- **The build loop** tries the next construction where OpenCascade
  refuses one (or leaves the part in more than one solid), carried first
  for a hole into a round side and a cut through the next face (its end
  past where it comes out shown air by the preview: 4944), a hole's round
  tools turned last, searches
  the earlier items that meet a refused one, records every refusal, ends
  with the refused item as the gap when every way is refused, and stops at
  its bound: two generated holes OpenCascade warned of flush, built turned
  (2231, 4599). The flush hole that OpenCascade 7.9.3
  left in two solids (seed 10517) is cut right by 8.0.1; the fault is put
  back by hand to keep the after-check held to it.
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forge_plan import plan
from forge_plan.tools import CARRY, Context, carried_ways, clear_of, early_applies
from forge_plan.write import Box, Chain
from forge_spec.lock import LockError
from test_v2_plan import LATER, confirmed, item
from v2_occ import needs_occ
from v2_reference import PARTS, on, side, through
from v2_specs import SAY, a, pick

try:
    from forge_occ.backend import OccBackend
    from forge_occ.errors import OperationError
    from forge_occ.occt import faces, volume
    from forge_occ.planned import build_plan
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
except ImportError:  # no OpenCascade here: the classes that build are skipped
    pass


_TUBE = item("t", "tube", outer_diameter=a(30), inner_diameter=a(20), length=a(40))
_ROD = item("r", "cylinder", diameter=a(20), length=a(40))
_CAN = item("c", "cylinder", diameter=a(30), length=a(40))
_HOLLOW = item(
    "hollow", "shell", of="c", thickness=a(2), open={"faces": [], "from": SAY}
)
_AT = {"angle": a(30, "deg")}


def _hole(face: tuple[str, str], **fields: Any) -> dict[str, Any]:
    return item(
        "h",
        "hole",
        on=on(*face),
        diameter=a(4),
        **{"depth": through(), "place": _AT, **fields},
    )


#: Holes into round sides, each carried into the air (5.2): every way the side's radius proves it.
ROUND_SIDE_HOLES: dict[str, list[dict[str, Any]]] = {
    "through a tube's wall": [_TUBE, _hole(("t", "side"))],
    "into a tube's wall, blind": [_TUBE, _hole(("t", "side"), depth=a(2))],
    "out of a tube's bore": [_TUBE, _hole(("t", "bore"))],
    "across a rod": [_ROD, _hole(("r", "side"))],
    "across a rod, counterbored": [_ROD, _hole(("r", "side"), counterbore={"diameter": a(7), "depth": a(3)})],
    "through a hollowed cylinder's wall": [_CAN, _HOLLOW, _hole(("c", "side"))],
    "out of a hollowed cylinder's hollow": [_CAN, _HOLLOW, _hole(("c", "inner side"))],
}  # fmt: skip


def apart(first: Any, other: Any) -> float:
    """The volume of the symmetric difference of two solids."""
    return float(
        volume(BRepAlgoAPI_Cut(first, other).Shape())
        + volume(BRepAlgoAPI_Cut(other, first).Shape())
    )


@needs_occ
class EveryAlternativeMakesTheSameSolid(unittest.TestCase):
    def check(self, name: str, found: Any) -> int:
        first = OccBackend().build(found.document(), "part").shape
        tried = 0
        for planned in found.items:
            for index in found.applying({}, planned.key)[1:]:
                construction = planned.constructions[index].name
                if construction in (
                    "early",
                    "regions",
                ):  # a rounding made otherwise: judged below
                    continue
                other = (
                    OccBackend()
                    .build(found.document({planned.key: index}), "part")
                    .shape
                )
                with self.subTest(
                    part=name, item=planned.key, construction=construction
                ):
                    self.assertLessEqual(apart(first, other), 1e-6)
                    if construction != "flush cleared":  # its seam elsewhere, a face it crossed may be one, not two
                        self.assertEqual(len(faces(first)), len(faces(other)))
                tried += 1
        return tried

    def test_the_reference_parts(self) -> None:
        tried = 0
        for name, make in PARTS.items():
            if name in LATER or name == "rounded block":
                continue
            items, _ = make()
            tried += self.check(name, plan(confirmed(items)))
        self.assertGreater(tried, 25)

    def test_generated_parts(self) -> None:
        from forge_eval.generator import draft_of, generate
        from forge_occ.resolve import resolve_draft
        from forge_roles.spec_writer import read_answer
        from forge_spec import number_words
        from forge_spec.checks import check_draft
        from forge_spec.lock import lock

        tried = 0
        for seed in range(6):
            case = generate(seed)
            brief = number_words(case.brief)
            draft = read_answer(resolve_draft(draft_of(case.items)).draft)  # the edges a rule comes to, found
            tried += self.check(f"generated {seed}", plan(lock(check_draft(brief, draft), brief, by="draft", strict=False)))
        self.assertGreater(tried, 10)

    def test_holes_into_round_sides(self) -> None:
        """Carried into the air from a round side (5.2), the same solid: through a tube's wall from outside and out of its bore, blind into it, across a rod (counterbored too), through a hollowed cylinder's wall from outside and out of its hollow."""
        for name, items in ROUND_SIDE_HOLES.items():
            found = plan(confirmed(items))
            with self.subTest(part=name):
                self.assertEqual(found.applying({}, "h"), [0, 1, 2])
            self.assertGreaterEqual(self.check(name, found), 1)

    def test_standing_on_a_ball_sunk(self) -> None:
        """Sunk into a whole ball (5.3), not cut by it: a boss and a post on its surface, the same solid (V2-stage4b-0c.md
        3.5, revision 28, step 4's fifty-sixth part)."""
        ball = item("b", "sphere", diameter=a(20), portion={"choose": "whole", "from": SAY})
        boss = item("o", "boss", diameter=a(4), height=a(3), on=on("b", "surface"),
                    place={"latitude": a(40, "deg"), "angle": a(30, "deg")})  # fmt: skip
        post = item("p", "post", length=a(3), width=a(2), height=a(3), on=on("b", "surface"),
                    place={"latitude": a(-20, "deg"), "angle": a(200, "deg")})  # fmt: skip
        from forge_spec.checks import check_draft
        from forge_spec.lock import lock
        from test_v2_plan import BRIEF
        from v2_drafts import draft

        found = plan(lock(check_draft(BRIEF, draft("part", [ball, boss, post]), strict=False), BRIEF, by="draft",
                          strict=False))  # fmt: skip
        for key in ("o", "p"):
            # and, cut by the ball made as before where turned is refused, unseamed (5.8; the fifty-eighth part)
            self.assertEqual([c.name for c in found.planned(key).constructions], ["flush", "sunk", "flush unseamed"])
        # The ball's own too: its seam cleared, its poles askew and aside.
        self.assertEqual(self.check("a boss and a post on a ball", found), 5)

    def test_vertical_edges_rounded_early(self) -> None:
        block = item("box", "block", length=a(40), width=a(10), height=a(8))
        for kind, size in (
            ("fillet", 2.0),
            ("chamfer", 1.5),
            ("fillet", 5.0),
        ):  # 5: to half the width, a strap
            rounding = item("r", kind, edges={"of": "box", "which": "vertical"},
                            **{"radius" if kind == "fillet" else "size": a(size)})  # fmt: skip
            found = plan(confirmed([block, rounding]))
            names = [c.name for c in found.planned("r").constructions]
            self.assertEqual(names[:3], ["on_the_part", "early", "regions"])
            self.assertLessEqual({*names[3:]}, {"what_it_takes", "what_it_takes beside", "what_it_takes alone"})  # last ways (5.13)
            self.assertEqual(found.applying({}, "r"), [0, 1, 2])
            early = OccBackend().build(found.document({"r": 1}), "part").shape
            if size < 5.0:
                late = OccBackend().build(found.document(), "part").shape
                self.assertLessEqual(apart(late, early), 1e-6)
            # As the definition takes it: the corners' squares less their quarter discs, or their triangles.
            corner = (
                size * size * ((1 - 3.141592653589793 / 4) if kind == "fillet" else 0.5)
            )
            self.assertAlmostEqual(
                volume(early), 40 * 10 * 8 - 4 * corner * 8, delta=1e-6
            )


class EveryConstructionIsWritten(unittest.TestCase):
    """Every construction offered for an item, where it applies, is written (V2-stage4b-0c.md 3.5, revision 28, step 4's
    fifty-fifth part: generated part 312's post, turned 154.5 degrees in its face, its vertical edges rounded, was
    offered them rounded early, which its turned tool refuses to write, and the build loop would have stopped there
    had their rounding on the part been refused)."""

    def test_generated_part_312(self) -> None:
        from forge_eval.generator import generate
        from forge_plan.planner import _plan
        from forge_spec.placement import solve
        from v2_detection import _spec

        spec = _spec(generate(312).items)
        found = _plan(spec, solve(spec), digest=None)
        names = [c.name for c in found.planned("round3").constructions]
        self.assertEqual(names[:3], ["on_the_part", "on_its_tool", "sooner"])
        self.assertLessEqual({*names[3:]}, {"first of all", "what_it_takes", "what_it_takes beside", "what_it_takes alone"})
        for planned in found.items:
            for index in found.applying({}, planned.key):
                with self.subTest(item=planned.key, construction=planned.constructions[index].name):
                    found.document({planned.key: index})


@needs_occ
class RoundingsMadeOtherwise(unittest.TestCase):
    """A rounding made early (5.5) or as its regions (5.6): the same where nothing meets it, and where roundings meet, within the oracle's zones: judged."""

    def judge(self, items: list[dict[str, Any]], choice: dict[str, int]) -> None:
        from forge_checks.accounting import account_faces
        from forge_checks.classes import Verdict
        from forge_checks.compiler import compile_checks
        from forge_checks.measure import Probe
        from forge_checks.oracle import oracle
        from forge_checks.place import place
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        spec = confirmed(items)
        built = OccBackend().build(plan(spec).document(choice), "part")
        placed = place(spec.spec)
        part = oracle(spec.spec, placed)
        view = ViewProxy(BrepView(built.shape))
        self.assertIs(account_faces(part, view, 1.0).verdict, Verdict.PASS)
        suite = compile_checks(spec.spec, placed, part)
        probe = Probe(view, part, suite.resolution)
        failed = [
            check.id
            for check in suite.checks
            if check.run(probe).verdict is not Verdict.PASS
        ]
        self.assertEqual(failed, [])

    def test_a_lone_block_s_edges_as_regions(self) -> None:
        block = item("box", "block", length=a(40), width=a(10), height=a(8))
        for kind, which, size in (
            ("chamfer", "vertical", 1.5),
            ("chamfer", "all", 1.0),
            ("fillet", "bottom", 1.0),
        ):
            rounding = item("r", kind, edges={"of": "box", "which": which},
                            **{"radius" if kind == "fillet" else "size": a(size)})  # fmt: skip
            found = plan(confirmed([block, rounding]))
            regions = [c.name for c in found.planned("r").constructions].index(
                "regions"
            )
            with self.subTest(kind=kind, which=which):
                self.assertIn(regions, found.applying({}, "r"))
                late = OccBackend().build(found.document(), "part").shape
                made = OccBackend().build(found.document({"r": regions}), "part").shape
                if which != "all":  # the same, but where three bevels meet at a corner
                    self.assertLessEqual(apart(late, made), 1e-6)
                self.judge([block, rounding], {"r": regions})

    def test_where_roundings_meet(self) -> None:
        items, _ = PARTS["rounded block"]()
        self.judge(items, {"bevel": 1})  # early
        self.judge(items, {"bevel": 2})  # as its regions
        items, _ = PARTS["post and its joint"]()
        self.judge(items, {"foot": 1, "crown": 1})

    def test_a_joint_under_an_overhang(self) -> None:
        # OpenCascade's fillet can't run from the post's sides on round under its overhang: the regions can.
        plate = item("plate", "block", length=a(80), width=a(50), height=a(5))
        over = item("b", "block", on={"item": "plate", "face": "+z"}, length=a(20), width=a(20), height=a(10),
                    place={"x": {"offset": a(35)}})  # fmt: skip
        joint = item(
            "f",
            "fillet",
            edges={"of": "b", "which": "joint", "where_meets": "plate"},
            radius=a(2),
        )
        built = build_plan(plan(confirmed([plate, over, joint])))
        self.assertIsNone(built.gap)
        self.assertEqual(built.made_by["f"], "regions")
        self.judge([plate, over, joint], dict(built.choice))


class TheProofsRefuse(unittest.TestCase):
    def test_air_taken_by_a_tool_added_before(self) -> None:
        chain = Chain()
        chain.add_box(Box((-20, -20, 0), (20, 20, 5), "plate", 0))
        mouth = ((-3.0, -3.0, 5.0), (3.0, 3.0, 5.0 + CARRY))
        self.assertTrue(clear_of(chain, mouth))
        chain.add_box(Box((-5, -5, 5), (5, 5, 15), "post", 0))
        self.assertFalse(clear_of(chain, mouth))

    def test_air_past_a_hole_into_a_round_side(self) -> None:
        def ways(
            items: list[dict[str, Any]], *boxes: Box, wide: float | None = None
        ) -> tuple[bool, bool]:
            spec = confirmed(items)
            layout = copy.deepcopy(spec.layout)
            if wide is not None:
                layout.diameters["h"] = wide
            chain = Chain()
            for box in boxes:
                chain.add_box(box)
            target = next(i for i in spec.spec.items if i.id == "h")
            (at,) = layout.instances["h"]
            return carried_ways(chain, Context(spec.spec, layout), target, at)

        tube, wall = (
            ROUND_SIDE_HOLES["through a tube's wall"],
            Box((-15, -15, 0), (15, 15, 40), "t", 0),
        )
        # The host's own box holds the hole's air both ends: it is left out, the side's radius standing for it.
        self.assertEqual(ways(tube, wall), (True, True))
        # Another tool in the bore, past the far end: that end isn't carried; one over the mouth too: neither.
        core = Box((5, 0, 15), (11, 10, 25), "core", 0)
        self.assertEqual(ways(tube, wall, core), (True, False))
        self.assertEqual(
            ways(tube, wall, core, Box((12, 5, 15), (16, 12, 25), "lug", 0)),
            (False, False),
        )
        # A hole all but as wide as the bore: its far end's centre within the carry of the axis.
        self.assertEqual(
            ways(tube, wall, wide=2 * math.sqrt(100 - (CARRY / 2) ** 2)), (True, False)
        )
        # Through a hollowed cylinder's wall by its cap: the hollow doesn't hold the hole's span. Its mouth runs past
        # the hollow's end, beside the cap's wall: asked about at the spec now (placement._check_into_hollows), it
        # never comes to be carried.
        cap = [_CAN, _HOLLOW, _hole(("c", "side"), place={**_AT, "z": side("-z", 2.5)})]
        with self.assertRaises(LockError):
            ways(cap)
        # Out of a bore: it starts at the axis, its mouth in air already, and only its far end is carried.
        self.assertEqual(
            ways(ROUND_SIDE_HOLES["out of a tube's bore"], wall), (False, True)
        )
        self.assertEqual(
            ways(ROUND_SIDE_HOLES["into a tube's wall, blind"], wall), (True, False)
        )

    def test_an_edge_another_tool_covers(self) -> None:
        block = item("box", "block", length=a(40), width=a(30), height=a(20))
        rounding = item(
            "r", "fillet", edges={"of": "box", "which": "vertical"}, radius=a(2)
        )
        spec = confirmed([block, rounding])
        copies = spec.layout.instances["box"]
        target = spec.spec.items[0]
        chain = Chain()
        chain.add_box(Box((-20, -15, 0), (20, 15, 20), "box", 0))
        self.assertTrue(early_applies(chain, target, copies, "vertical", 2.0, "r"))
        # A body stacked flush on top touches the edges only at their ends: the rounding stops there either way.
        chain.add_box(Box((-20, -15, 20), (20, 15, 30), "lid", 0))
        self.assertTrue(early_applies(chain, target, copies, "vertical", 2.0, "r"))
        # A wall flush against a side covers two of the edges.
        chain.add_box(Box((20, -15, 0), (25, 15, 20), "wall", 0))
        self.assertFalse(early_applies(chain, target, copies, "vertical", 2.0, "r"))

    def test_a_foot_over_a_cut_isnt_sunk(self) -> None:
        plate = item("plate", "block", length=a(60), width=a(40), height=a(5))
        post = item(
            "post",
            "post",
            on={"item": "plate", "face": "+z"},
            length=a(10),
            width=a(10),
            height=a(10),
        )
        # A pocket from below leaving 0.02 mm under the post's foot: less than the carry.
        under = item("pocket", "pocket", on={"item": "plate", "face": "-z"}, shape=pick("rectangle"),
                     length=a(8), width=a(8), depth=a(4.98))  # fmt: skip
        self.assertEqual(plan(confirmed([plate, post])).applying({}, "post"), [0, 1])
        self.assertEqual(
            plan(confirmed([plate, under, post])).applying({}, "post"), [0]
        )


def _refusing(steps: set[str]) -> Any:
    """A backend whose build refuses any document with one of these steps."""
    real = OccBackend.build

    def build(self: Any, document: Any, component: str, **options: Any) -> Any:
        for step in document.steps(component):
            if step.id in steps:
                raise OperationError("refused here, for the test", step=step.id)
        return real(self, document, component, **options)

    return mock.patch.object(OccBackend, "build", build)


@needs_occ
class TheBuildLoop(unittest.TestCase):
    def test_the_rounded_block_is_built_early_and_judged(self) -> None:
        from forge_checks.accounting import account_faces
        from forge_checks.classes import Verdict
        from forge_checks.oracle import oracle
        from forge_checks.place import place
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        items, _ = PARTS["rounded block"]()
        spec = confirmed(items)
        built = build_plan(plan(spec))
        self.assertIsNone(built.gap)
        self.assertEqual(built.made_by["bevel"], "early")
        self.assertEqual(
            [(r.item, r.construction) for r in built.refusals],
            [("bevel", "on_the_part")],
        )
        self.assertIn("smoothly", built.refusals[0].error["message"])
        assert built.result is not None
        part = oracle(spec.spec, place(spec.spec))
        self.assertIs(
            account_faces(part, ViewProxy(BrepView(built.result.shape)), 1.0).verdict,
            Verdict.PASS,
        )

    def test_the_next_construction_then_the_gap(self) -> None:
        items, _ = PARTS["plate with holes"]()
        found = plan(confirmed(items))
        with _refusing({"corners.cut"}):
            built = build_plan(found)
        self.assertIsNone(built.gap)
        self.assertEqual(built.made_by["corners"], "flush one by one")
        self.assertEqual([r.construction for r in built.refusals], ["flush", "carried"])
        # Every way refused: the plate has no other way to be made, and the holes are the gap.
        everything = {"corners.cut", *(f"corners.cut.{k}" for k in range(4))}
        with _refusing(everything):
            built = build_plan(found)
        self.assertIsNone(built.result)
        assert built.gap is not None
        self.assertEqual(built.gap.item, "corners")
        self.assertEqual([r.construction for r in built.refusals],
                         ["flush", "carried", "flush one by one", "carried one by one", "flush turned"])  # fmt: skip

    def test_a_hole_into_a_round_side_is_carried_first(self) -> None:
        """5.2: from outside a round side, the definition's tool touches it along a line; carried goes first there."""
        for name, items in ROUND_SIDE_HOLES.items():
            names = [c.name for c in plan(confirmed(items)).planned("h").constructions]
            outside = "out of" not in name
            with self.subTest(part=name):
                self.assertEqual(
                    names, (["carried", "flush"] if outside else ["flush", "carried"]) + ["flush turned"]
                )
        items, _ = PARTS["plate with holes"]()
        self.assertEqual([c.name for c in plan(confirmed(items)).planned("corners").constructions][:2],
                         ["flush", "carried"])  # fmt: skip

    def test_a_cut_that_leaves_the_part_in_two_solids_is_refused(self) -> None:
        """Held-out seed 10517: a blind hole into a tube's wall cut flush, its plug kept beside the part as a second solid with no flag raised. Refused (section 8, step 2); carried, it is built right.

        OpenCascade 7.9.3 kept that plug; 8.0.1 cuts the hole right (the
        next test). The fault is put back here as 7.9.3 made it, the plug
        (what the tool held of the part) beside the cut part, so the
        after-check and the search are still held to it on any kernel.
        """
        import dataclasses

        from forge_occ.cache import StepCache
        from forge_occ.make import compound
        from forge_occ.planned import _Search
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common

        class KeepsThePlug:
            def __init__(self, real: Any) -> None:
                self.real = real

            def build(self, document: Any, component: str, asked: Any = None, **options: Any) -> Any:
                result = self.real.build(document, component, **options)
                made = result.products
                plug = BRepAlgoAPI_Common(
                    made["i4.cut"].shape, made["i5.0.bore"].shape
                ).Shape()
                cut = dataclasses.replace(
                    made["i5.cut"], shape=compound([made["i5.cut"].shape, plug])
                )
                options["kept"].update({"i5.cut": cut})
                for step in made:  # each asked of once made, as the kernel asks
                    asked(step)
                return dataclasses.replace(result, products={**made, "i5.cut": cut})  # fmt: skip

        found = _plan_10517()
        search = _Search(found, StepCache(), 64)
        search.backend = KeepsThePlug(search.backend)
        flush = dict.fromkeys(("i0", "i1", "i2", "i4", "i5"), 1)
        result, refused = search.build(flush)
        self.assertIsNone(result)
        self.assertEqual(refused, "i5")
        first = search.refusals[0]
        self.assertEqual((first.construction, first.step), ("flush", "i5.cut"))
        self.assertIn("2 solids after it", first.error["message"])
        built = build_plan(found)
        self.assertIsNone(built.gap)
        self.assertEqual((built.made_by["i5"], built.refusals), ("carried", ()))

    def test_opencascade_8_cuts_that_flush_hole_right(self) -> None:
        """Held-out seed 10517 on OpenCascade 8.0.1: the flush cut that 7.9.3 left in two solids is one solid, and right.

        The hole (4.552 mm, 1.845 mm deep) is drilled radially into the
        tube's side, its flat mouth touching the side along a line, so the
        cut removes the tool less the sliver of it outside the side, the
        integral of (R - sqrt(R^2 - y^2)) over the mouth. Forge's own
        engine agrees with the part. Carried still goes first (5.2).
        """
        from forge_occ.agreement import agree
        from forge_occ.cache import StepCache
        from forge_occ.planned import _Search

        found = _plan_10517()
        flush = dict.fromkeys(("i0", "i1", "i2", "i4", "i5"), 1)
        self.assertEqual({found.chosen(flush, key).name for key in flush}, {"flush"})
        result, refused = _Search(found, StepCache(), 64).build(flush)
        self.assertIsNone(refused)
        assert result is not None
        self.assertEqual(result.solids, 1)
        volume = {trace.step: trace.volume for trace in result.traces}
        r, big = 4.552 / 2, 88.881 / 2
        steps = 20000  # the midpoint rule over the mouth, y = r sin(t)
        outside = sum(
            (big - math.sqrt(big**2 - (r * math.sin(t)) ** 2)) * 2 * r * math.cos(t) * r * math.cos(t) * (math.pi / steps)
            for t in (-math.pi / 2 + (k + 0.5) * math.pi / steps for k in range(steps))
        )  # fmt: skip
        self.assertAlmostEqual(volume["i5.0.bore"], math.pi * r * r * 1.845, places=6)
        self.assertAlmostEqual(
            volume["i4.cut"] - volume["i5.cut"], volume["i5.0.bore"] - outside, places=5
        )
        self.assertTrue(
            agree(found.written(flush).document, "part", exact=result).holds
        )
        self.assertEqual(build_plan(found).made_by["i5"], "carried")

    def test_a_hole_whose_carrying_doesnt_hold_is_made_by_its_definition(self) -> None:
        """Generated part 4935: a hole through a tube hung from a closed hollow's ceiling, no air past it proven clear.

        Carried goes first for a hole into a round side only where its proof
        holds (5.2). Here it doesn't: the plan writes the definition's, the
        part is built by it, and a refusal of it is the definition's.
        """
        from forge_plan.errors import PlanError

        found = _kept_plan(4935)
        names = [c.name for c in found.planned("i4").constructions]
        self.assertEqual(names, ["carried", "flush", "flush turned"])
        self.assertEqual(found.applying({}, "i4"), [1, 2])
        written = found.written()
        self.assertEqual((written.made["i4"], written.made_by["i4"]), (1, "flush"))
        self.assertEqual(found.next_choice({}, "i4"), 2)  # its round tools turned (5.7)
        with self.assertRaisesRegex(PlanError, "'carried' doesn't apply here"):
            found.written({"i4": 0})
        built = build_plan(found)
        self.assertIsNone(built.gap)
        self.assertEqual((built.made_by["i4"], built.refusals), ("flush", ()))
        with _refusing({"i4.cut"}):
            built = build_plan(found)
        assert built.gap is not None
        self.assertEqual(built.gap.item, "i4")
        first = built.refusals[0]
        self.assertEqual((first.item, first.construction), ("i4", "flush"))

    def test_the_search_tries_the_earlier_items_that_meet_it(self) -> None:
        # The joint's fillet refused, however it is made, until the post under it is made another way (sunk).
        items, _ = PARTS["post and its joint"]()
        found = plan(confirmed(items))
        real = OccBackend.build

        def build(self: Any, document: Any, component: str, **options: Any) -> Any:
            foot = [
                step.id
                for step in document.steps(component)
                if step.id.startswith("foot.")
            ]
            if foot and not _sunk(
                document
            ):  # every way of making the joint, until the post is sunk
                raise OperationError("refused here, for the test", step=foot[-1])
            return real(self, document, component, **options)

        with mock.patch.object(OccBackend, "build", build):
            built = build_plan(found)
        self.assertIsNone(built.gap)
        self.assertEqual(built.made_by["post"], "sunk")
        self.assertEqual(built.refusals[0].item, "foot")

    def test_the_builds_are_bounded(self) -> None:
        items, _ = PARTS["plate with holes"]()
        with _refusing({"corners.cut", *(f"corners.cut.{k}" for k in range(4))}):
            built = build_plan(plan(confirmed(items)), most=2)
        self.assertEqual(built.builds, 2)
        assert built.gap is not None
        self.assertIn("within 2 builds", built.gap.reason)
        with self.assertRaises(ValueError):
            build_plan(plan(confirmed(items)), most=0)


@needs_occ
class AHolesRoundToolsTurned(unittest.TestCase):
    """5.7: a hole's last construction, its definition's with each cylinder and cone it makes turned a quarter turn
    about its own axis (the same points, OpenCascade's seam elsewhere)."""

    def test_its_steps(self) -> None:
        items, _ = PARTS["plate with holes"]()
        found = plan(confirmed(items))
        names = [c.name for c in found.planned("corners").constructions]
        self.assertEqual(names[-1], "flush turned")
        steps = [step for component in found.written({"corners": len(names) - 1}).document.as_json()["components"]
                 for step in component["steps"]]  # fmt: skip
        by_id = {step["id"]: step for step in steps}
        round_ = [step for step in steps if step["op"] in ("cylinder", "cone") and step["for_items"] == ["corners"]]
        self.assertTrue(round_)
        for step in round_:
            turned = by_id[f"{step['id']}.turned"]
            self.assertEqual((turned["op"], turned["inputs"]), ("transform", [step["id"]]))
            self.assertAlmostEqual(turned["params"]["rotate_angle"]["magnitude"], 90.0, places=6)
            axis = [c["magnitude"] for c in turned["params"]["rotate_axis"]["vector"]]
            along = [c["magnitude"] for c in step["params"]["axis"]["vector"]]
            self.assertAlmostEqual(abs(sum(p * q for p, q in zip(axis, along, strict=True))), 1.0, places=6)
        takes = [step for step in steps if step.get("inputs") and step["id"].startswith("corners.cut")]
        self.assertTrue(takes)
        for step in takes:  # what takes a turned tool takes it turned, never as it was made
            self.assertFalse(any(i in {s["id"] for s in round_} for i in step["inputs"]), step["inputs"])

    def test_where_opencascade_warned_of_its_definitions(self) -> None:
        """Generated parts 2231 and 4599 (tests/v2_regressions.py): a hole through the next face from a turned face,
        and from a dome's surface, OpenCascade's subtract warning of its definition's (and, before its far end was
        carried, of every other way); turned, it builds (2231's with the hole across the rod it comes out into made
        by its definition too). Carried past its end (5.2), it builds first. (Held to one try of each boolean: tried
        again on its solids remade, 2231's definition's builds too: V2-stage4b-0c.md 3.5, revision 28, step 4's
        seventy-eighth part; written to twelve decimal places, not nine, it builds at once.)"""
        from unittest import mock

        from forge_occ import make
        from forge_occ.cache import StepCache
        from forge_occ.planned import _Search

        for seed, key, others, warned in ((2231, "i5", {"i0": 1}, False), (4599, "i1", {}, True)):
            with self.subTest(seed=seed):
                found = _kept_plan(seed, resolved=True)
                names = [c.name for c in found.planned(key).constructions]
                self.assertEqual(names, ["carried", "flush", "flush turned"])
                with mock.patch.object(make, "REMADE", ()):
                    _, refused = _Search(found, StepCache(), 64).build({**others, key: names.index("flush")})
                self.assertEqual(refused, key if warned else None)
                result, refused = _Search(found, StepCache(), 64).build({**others, key: names.index("flush turned")})
                self.assertIsNone(refused)
                self.assertIsNotNone(result)
                self.assertEqual(build_plan(found).made_by[key], "carried")

    def test_an_eighth_from_a_round_side(self) -> None:
        """From a round side, a bore or a cone's side, an eighth of a turn: a quarter puts its end circles' vertex on
        the line its bore touches the side along (generated part 0's hole across its rod, 5179538's CI: OpenCascade's
        subtract warned of it); the same solid so. From a flat face, a quarter (:meth:`test_its_steps`)."""
        from forge_eval.generator import Feature, Position, render
        from forge_plan.planner import _plan
        from forge_spec.placement import solve
        from v2_detection import _spec

        rod = Feature("body", "cylinder", {"diameter": 75.477, "length": 26.823})
        hole = Feature("i2", "hole", {"diameter": 1.508}, ("body", "side"), None,
                       place={"z": Position("offset", -3.435, "", "centre")}, angle=116.5)  # fmt: skip
        spec = _spec(render((rod, hole)).items)
        found = _plan(spec, solve(spec), digest=None)
        names = [c.name for c in found.planned("i2").constructions]
        self.assertEqual(names[-1], "flush turned")
        first = OccBackend().build(found.document(), "part").shape
        other = OccBackend().build(found.document({"i2": len(names) - 1}), "part").shape
        self.assertLessEqual(apart(first, other), 1e-6)
        self.assertEqual(len(faces(first)), len(faces(other)))
        cone = item("c", "cone", base_diameter=a(40), top_diameter=a(20), length=a(30))
        for name, planned, key in (("across a rod", found, "i2"),
                                   ("out of a tube's bore", plan(confirmed(ROUND_SIDE_HOLES["out of a tube's bore"])), "h"),
                                   ("into a cone's side", plan(confirmed([cone, _hole(("c", "side"), depth=a(3))])), "h")):  # fmt: skip
            with self.subTest(name):
                last = len(planned.planned(key).constructions) - 1
                steps = [step for component in planned.written({key: last}).document.as_json()["components"]
                         for step in component["steps"]]  # fmt: skip
                turned = [step for step in steps if step["op"] == "transform" and step["id"].endswith(".turned")]
                self.assertTrue(turned)
                for step in turned:
                    self.assertAlmostEqual(step["params"]["rotate_angle"]["magnitude"], 45.0, places=6)


@needs_occ
class ACutThroughTheNextFaceCarriedFirst(unittest.TestCase):
    """5.2, past its far end: the air there shown by the preview, so carried first, its end touching nothing."""

    def test_generated_4944(self) -> None:
        """A hole through the next face from a cone's side, out of a flange's underside at a slant: flush, its end
        touched the underside at a point, and OpenCascade left a face across it without a flag."""
        from forge_eval.generator import render
        from forge_spec.placement import solve
        from v2_exit4 import _spec
        from v2_regressions import REGRESSIONS

        found = _kept_plan(4944, resolved=True)
        self.assertEqual([c.name for c in found.planned("i2").constructions], ["carried", "flush", "flush turned"])
        spec = _spec(render(REGRESSIONS[4944][1]).items)
        reaches = spec.item("i2").get("depth").reaches
        copy = solve(spec).instances["i2"][0]
        steps = {step["id"]: step for component in found.written().document.as_json()["components"]
                 for step in component["steps"]}  # fmt: skip
        bore = steps["i2.0.bore"]["params"]
        start = [c["magnitude"] for c in bore["origin"]["vector"]]
        axis = [c["magnitude"] for c in bore["axis"]["vector"]]
        height = bore["height"]["magnitude"]
        for k in range(3):  # its far end CARRY past where it first comes out
            self.assertAlmostEqual(start[k] + height * axis[k], copy.origin[k] - (reaches + CARRY) * copy.normal[k],
                                   places=6)  # fmt: skip
        built = build_plan(found)
        self.assertIsNone(built.gap, built.refusals)
        self.assertEqual((built.made_by["i2"], built.refusals), ("carried", ()))

    def test_a_countersunk_one_and_the_second_kernel(self) -> None:
        """Generated part 18: a countersunk hole through the next face, carried first, its mouth's carried air a tool
        of its own, all air: the exact part has no face of it, and the agreement says why."""
        from forge_occ.agreement import agree

        found = _kept_plan(18, resolved=True)
        built = build_plan(found)
        self.assertIsNone(built.gap, built.refusals)
        self.assertEqual(built.made_by["i0"], "carried")
        report = agree(found.document(built.choice), "part", exact=built.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes, report.names, report.topology))
        self.assertTrue(any("countersink_air" in why for why in report.names["excused"]), report.names)


def _plan_10517() -> Any:
    """Held-out seed 10517's plan: a tube with holes and bosses in its side (tests/v2_regressions.py)."""
    return _kept_plan(10517)


def _kept_plan(seed: int, *, resolved: bool = False) -> Any:
    """A kept generated part's plan (tests/v2_regressions.py); ``resolved``, as a run reads it, a cut through the next
    face given how deep it goes by the preview first."""
    import v2_detection
    import v2_exit4
    from forge_eval.generator import render
    from forge_plan.planner import _plan
    from forge_spec.placement import solve
    from v2_regressions import REGRESSIONS

    spec = (v2_exit4 if resolved else v2_detection)._spec(render(REGRESSIONS[seed][1]).items)
    return _plan(spec, solve(spec), digest=None)


def _sunk(document: Any) -> bool:
    """Whether the post's box reaches below the plate's top (sunk into it)."""
    post = next(step for step in document.steps("part") if step.id == "post.0.box")
    return (
        float(post.params["origin"].components[2].quantity.value_in("mm")) < 5.0 - 1e-9
    )


if __name__ == "__main__":
    unittest.main()

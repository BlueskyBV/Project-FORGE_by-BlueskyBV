"""V2: what 422df88's exit pairs found (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-third part), each kept
as the plan it was drawn as.

- **An impossible part from a pocket's floor round a rod's side:** that
  floor is no flat face of the part's; the generator's impossible parts
  take a cut on a flat face only (generated parts 1720, 2050, 2130, 2810,
  3090, 3490, 3740, 4750, 5770, 8300, 9100, 9620 and 9780: a KeyError).
- **Through the next face, in turn:** the preview finds each cut through
  the next face on what is made before it with those before it found
  (1534: a hole from a pocket's floor on a dome came out into an earlier
  hole's way, made as deep as the material under its mouth, 2.5 mm short).
- **Right through a cone's side, out of its base:** where it comes out is
  taken, so nothing stands there after (3202: a post turned on the base
  of a cone that is the first body, over the hole's end).
- **A slot running round a hollowed rod's side:** its length round it,
  as the solver places it, where the check of what goes right through
  into a hollow took it along the axis (9326, 9861: asked about, over the
  hollow); one running past the hollow's end is asked about.
- **Right through a hollowed cone's side:** into its hollow, not out of its
  base (8375: asked about, under a tab on its base).
- **A ball on a flared cone's side, in the exact model:** one solid with
  the cone (2211, 5179538's exit pairs: OpenCascade's union left the ball
  apart, unwarned, and the model held its 58.2 mm3 twice over, graded
  wrong; its seam turned an eighth about its pole, it fuses).
"""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_eval.generator import Feature, Pattern, Position
from v2_occ import needs_occ

_NONE = Position("none", 0.0, "", "centre")


def _offset(d: float) -> Position:
    return Position("offset", d, "", "centre")


def _solved(plan: tuple[Feature, ...]) -> list[str]:
    from forge_eval.generator import draft_of, render
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve
    from v2_exit4 import resolved

    spec, problems = read_draft(resolved(draft_of(render(plan).items)))
    assert spec is not None and not problems.faults, problems
    return [issue.message for issue in solve(spec).issues]


#: 9326's plan: a cylinder hollowed, open at its +end, a slot running round its side near that end, right through.
SLOTTED = (
    Feature("body", "cylinder", {"diameter": 87.632, "length": 28.694}),
    Feature("hollow", "shell", {"thickness": 3.483}, of="body", faces=("+end",)),
    Feature("i4", "slot", {"length": 13.644, "width": 3.606}, ("body", "side"), None, {"along": "y", "ends": "round"},
            None, {"z": Position("side", 3.296, "+z", "centre")}, 267.5),
)  # fmt: skip

#: 8375's plan, but for what is on what stands there: a cone hollowed, sealed, a row of tabs on its base, a hole right
#: through its side into its hollow over where a solid cone's would come out of its base.
CUPPED = (
    Feature("body", "cone", {"base_diameter": 88.806, "top_diameter": 52.018, "length": 34.154}),
    Feature("hollow", "shell", {"thickness": 3.76}, of="body"),
    Feature("i1", "tab", {"thickness": 3.238, "width": 5.956, "length": 9.113}, ("body", "-end"), None,
            {"thickness_along": "x", "end": "square"}, None, {"x": _offset(-1.25), "y": _offset(1.865)}, None,
            Pattern("row", {"pitch": 9.52}, {"count": 2}, "x")),
    Feature("i4", "hole", {"diameter": 8.932}, ("body", "side"), None, place={"z": _offset(-4.0)}, angle=335.5),
)  # fmt: skip


class WhatTheExitPairsFound(unittest.TestCase):
    def test_an_impossible_part_from_a_pocket_s_floor_round_a_side(self) -> None:
        from forge_eval.generator import impossible

        for seed in (1720, 2130, 9100):
            with self.subTest(seed):
                self.assertIsNotNone(impossible(seed).cant)

    def test_through_the_next_face_in_turn(self) -> None:
        from forge_eval.generator import draft_of, generate
        from forge_occ.resolve import resolve_draft

        draft = draft_of(generate(1534).items)
        found = {item["id"]: item["depth"].get("reaches") for item in resolve_draft(draft).draft["items"]
                 if isinstance(item.get("depth"), dict) and item["depth"].get("through_next")}  # fmt: skip
        # i3 from the dome's surface, out of its flat face; i4 from a pocket's floor, out into i3's way first (the
        # generator's own shape: 25.578).
        self.assertAlmostEqual(found["i3"], 39.8975, places=3)
        self.assertAlmostEqual(found["i4"], 25.578, places=2)

    def test_where_it_comes_out_of_a_cone_s_base_is_taken(self) -> None:
        from forge_eval.generator import DoesNotFitError, render

        cone = Feature("body", "cone", {"base_diameter": 72.211, "top_diameter": 0.0, "length": 28.811})
        hole = Feature("i0", "hole", {"diameter": 1.6}, ("body", "side"), None, place={"z": _offset(-4.5)}, angle=307.0)
        post = Feature("i2", "post", {"length": 13.691, "width": 23.269, "height": 8.47}, ("body", "-end"),
                       place={"x": _NONE, "y": _offset(-13.919)})  # fmt: skip
        render((cone, hole, post))  # beside where it comes out
        with self.assertRaises(DoesNotFitError):
            render((cone, hole, replace(post, turn=70.5)))  # turned over it

    def test_a_slot_running_round_a_hollowed_rod_s_side(self) -> None:
        self.assertEqual(_solved(SLOTTED), [])
        from forge_eval.generator import draft_of, render
        from forge_spec.draft import read_draft
        from forge_spec.placement import solve
        from v2_exit4 import resolved

        # Its edge 0.5 mm from the floor's: past the hollow's end, it would end in the floor.
        draft = draft_of(render(SLOTTED).items)
        draft["items"][-1]["place"]["z"] = {"offset": {"value": -10.0, "unit": "mm", "from": {"assumed": "here"}}}
        spec, _ = read_draft(resolved(draft))
        assert spec is not None
        said = [issue.message for issue in solve(spec).issues]
        self.assertTrue(any("runs past the edge of the hollow behind it" in m for m in said), said)

    def test_right_through_a_hollowed_cone_s_side(self) -> None:
        self.assertEqual(_solved(CUPPED), [])

    @needs_occ
    def test_a_ball_on_a_flared_cone_s_side_in_the_exact_model(self) -> None:
        from forge_eval.generator import generate
        from forge_occ.occt import solids, volume
        from v2_truth_occ import build

        model = build(generate(2211).truth)
        found = solids(getattr(model, "shape", model))
        self.assertEqual(len(found), 1, [round(volume(s), 3) for s in found])


if __name__ == "__main__":
    unittest.main()

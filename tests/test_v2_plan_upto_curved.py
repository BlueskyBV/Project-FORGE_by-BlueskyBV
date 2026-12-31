"""V2: a hole up to a face from a curved face (V2-stage4b-0c.md 3.5, 2b's fourth step; sizes.md, "Through everything,
and up to a face").

- **Placed**: round a rod's side from outside, on a ball's or a dome's
  surface, a hole goes up to the plane of a flat face square to it where it
  is, as from a flat face: each copy its own depth from its own point. A
  copy not square to the face is asked about; one deeper than the material
  under it, as a blind one is; a keyway so too, a tab's round end and what
  stands on a turned item's face (revision 28's step 4, revision 26's item
  7).
- **Built and judged**: a hole down from a dome's top to 2 mm above the
  block it stands on, its tool not carried past its floor; made 1 mm
  deeper, it fails.
- **The generator** squares a blind hole round a side to a quarter turn
  now and then (on a ball, takes one at its pole), and cuts it up to a
  face behind it, as deep as drawn.
"""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_roles.spec_writer import read_answer
from forge_spec import number_words
from forge_spec.checks import check_draft
from v2_drafts import assumed, cite, draft, made_of, mm, said
from v2_occ import needs_occ

DOME = ("A 40 mm square PLA block 10 mm thick with a 30 mm dome on its top, and a 4 mm hole down from the dome's top "
        "to 2 mm above the block.")  # fmt: skip
ROD = ("A 40 mm square PLA plate 10 mm thick with a 10 mm rod 30 mm tall standing on it, a 3 mm hole into the rod's "
       "side up to the plane of the wall's face, and a 4 mm thick wall beside it.")  # fmt: skip


def _dome(latitude: float = 90.0, offset: float = 2.0, target: tuple[str, str] = ("block", "+z"),
          **depth: Any) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    b = number_words(DOME)
    block = {"id": "block", "kind": "block", "words": cite(b, "A 40 mm square PLA block 10 mm thick"),
             "length": mm(b, 40, "40 mm square"), "width": mm(b, 40, "40 mm square"), "height": mm(b, 10, "10 mm thick")}
    dome = {"id": "dome", "kind": "sphere", "words": cite(b, "a 30 mm dome on its top"), "diameter": mm(b, 30, "30 mm dome"),
            "portion": {"choose": "upper_half", "from": said(b, "dome")}, "on": {"item": "block", "face": "+z"},
            "place": {"x": {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}}
    hole = {"id": "hole", "kind": "hole", "words": cite(b, "a 4 mm hole down from the dome's top to 2 mm above the block"),
            "diameter": mm(b, 4, "4 mm hole"), "on": {"item": "dome", "face": "surface"},
            "depth": depth or {"up_to": {"item": target[0], "face": target[1]},
                               "offset": mm(b, 2, "2 mm above") if offset == 2.0 else assumed("a test's", offset),
                               "from": said(b, "down from the dome's top to")},
            "place": {"latitude": assumed("its top", latitude, "deg")}}  # fmt: skip
    return b, draft("dome", [block, dome, hole], material=made_of(b, "PLA"))


def _rod(angle: float = 0.0, offset: float = 1.0, *, kind: str = "hole") -> tuple[Any, dict[str, Any]]:
    """A rod standing on a plate, a wall beside it whose -x face's plane runs through the rod 3 mm from its axis, and
    a hole into the rod's side at ``angle`` up to that plane, ``offset`` short of it."""
    b = number_words(ROD)
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 40 mm square PLA plate 10 mm thick"),
             "length": mm(b, 40, "40 mm square"), "width": mm(b, 40, "40 mm square"), "height": mm(b, 10, "10 mm thick")}
    rod = {"id": "rod", "kind": "cylinder", "words": cite(b, "a 10 mm rod 30 mm tall standing on it"),
           "diameter": mm(b, 10, "10 mm rod"), "length": mm(b, 30, "30 mm tall"), "on": {"item": "plate", "face": "+z"},
           "place": {"x": {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}}
    wall = {"id": "wall", "kind": "post", "words": cite(b, "a 4 mm thick wall beside it"), "on": {"item": "plate", "face": "+z"},
            "length": mm(b, 4, "4 mm thick"), "width": assumed("wide", 10.0), "height": assumed("tall", 20.0),
            "place": {"x": {"offset": assumed("its face through the rod's", 5.0)},
                      "y": {"offset": assumed("beside the rod", 15.0)}}}  # fmt: skip
    cut: dict[str, Any] = {"id": "hole", "kind": kind, "words": cite(b, "a 3 mm hole into the rod's side up to the plane of the wall's face"),
                           "on": {"item": "rod", "face": "side"},
                           "depth": {"up_to": {"item": "wall", "face": "-x"}, "offset": assumed("short of it", offset),
                                     "from": said(b, "up to the plane of the wall's face")},
                           "place": {"angle": assumed("on its far side from the wall", angle, "deg")}}  # fmt: skip
    if kind == "hole":
        cut["diameter"] = mm(b, 3, "3 mm hole")
    else:  # a keyway
        cut.update(length=assumed("long", 8.0), width=assumed("wide", 3.0),
                   along={"choose": "z", "from": {"assumed": "along the rod"}},
                   ends={"choose": "round", "from": {"assumed": "a keyway's"}})
    return b, draft("rod", [plate, rod, wall, cut], material=made_of(b, "PLA"))


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(p.kind, p.at, p.message) for p in check_draft(b, read_answer(copy.deepcopy(d))).problems
            if not p.message.endswith("nothing in the spec uses it")]  # fmt: skip


def _depths(b: Any, d: dict[str, Any], item: str = "hole") -> list[float | None]:
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve

    spec, _ = read_draft(copy.deepcopy(d))
    assert spec is not None
    return [c.depth for c in solve(spec).instances[item]]


class Placed(unittest.TestCase):
    def test_from_a_dome_s_top(self) -> None:
        b, d = _dome()
        self.assertEqual(_problems(b, d), [])
        self.assertEqual(_depths(b, d), [13.0])  # from its top, 25 mm up, to 2 mm above the block's top at 10 mm

    def test_round_a_rod_s_side(self) -> None:
        # From the rod's side facing away from the wall (at 180 degrees, its -x), in along +x to 1 mm short of the
        # wall's -x face, 3 mm from the rod's axis: 5 + 3 - 1 deep.
        b, d = _rod(180.0)
        self.assertEqual(_problems(b, d), [])
        self.assertAlmostEqual(_depths(b, d)[0] or 0.0, 7.0, places=9)
        # A keyway so, its floor in that plane (revision 28, step 4).
        b, d = _rod(180.0, kind="slot")
        self.assertEqual(_problems(b, d), [])
        self.assertAlmostEqual(_depths(b, d)[0] or 0.0, 7.0, places=9)

    def test_what_is_asked_and_what_isn_t_made_yet(self) -> None:
        b, d = _dome(latitude=60.0)
        self.assertIn(("question", "/items/2/depth/up_to", "block's +z face isn't square to hole where it goes in: "
                       "should it go to a depth, or stand where it is square to it?"), _problems(b, d))  # fmt: skip
        b, d = _dome(target=("block", "-z"))
        self.assertIn(("question", "/items/2/depth", "hole's depth is 23 mm deep in 15 mm of material: should it go "
                       "through, or be shallower?"), _problems(b, d))  # fmt: skip
        b, d = _rod(0.0, offset=3.0)  # from the rod's side facing the wall: 2 mm to the plane, 3 back from it
        self.assertIn(("fault", "/items/3/depth/up_to", "the plane of wall's -x face, 3 mm back, isn't behind "
                       "hole's mouth"), [(k, a, m.split(" (it rests")[0]) for k, a, m in _problems(b, d)])  # fmt: skip


def _built(b: Any, d: dict[str, Any]) -> tuple[Any, Any]:
    from forge_checks.judge import Judge
    from forge_occ.planned import build_plan
    from forge_occ.resolve import resolve_draft
    from forge_plan import plan
    from forge_spec.lock import lock

    confirmed = lock(check_draft(b, read_answer(resolve_draft(copy.deepcopy(d)).draft)), b, by="draft", strict=False)
    built = build_plan(plan(confirmed))
    assert built.result is not None, built.gap
    return Judge.of(confirmed.spec), built.result.shape


def _without_the_unused_number(d: dict[str, Any], b: Any) -> dict[str, Any]:
    """The draft, the brief's "2" listed as not modelled (a test's hole is drafted otherwise)."""
    d = copy.deepcopy(d)
    d["not_modelled"] = [*d.get("not_modelled", []), {"words": cite(b, "2 mm above"), "reason": "a test's hole"}]
    return d


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_a_hole_down_from_a_dome_s_top(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        b, d = _dome()
        judge, shape = _built(b, d)
        view = BrepView(shape)
        found = view.volume()
        # The block, the dome, less the hole: 13 mm deep from its top, less the cap the dome's curve leaves over it.
        sag = 15.0 - math.sqrt(15.0 * 15.0 - 4.0)
        cap = math.pi * sag * sag * (3 * 15.0 - sag) / 3
        hole = math.pi * 4.0 * 13.0 - (math.pi * 4.0 * sag - cap)
        self.assertAlmostEqual((found.lo + found.hi) / 2, 16000 + 2 / 3 * math.pi * 15**3 - hole, delta=0.05)
        self.assertEqual(judge.view(ViewProxy(view), "B-rep", 1).held, ())
        b, deeper = _dome(offset=1.0)
        _, shape = _built(b, _without_the_unused_number(deeper, b))
        self.assertIsNotNone(judge.first_failure(ViewProxy(BrepView(shape)), 1))

    def test_round_a_rod_s_side(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        judge, shape = _built(*_rod(180.0))
        self.assertEqual(judge.view(ViewProxy(BrepView(shape)), "B-rep", 1).held, ())


class TheGenerator(unittest.TestCase):
    SEED = 537  # a hole round the body's side, at a quarter turn, up to the plane of a block's face beside it

    def test_cuts_a_hole_up_to_a_face_from_a_rod_s_side_now_and_then(self) -> None:
        from forge_eval.generator import _build, draft_of, generate

        case = generate(self.SEED)
        hole = next(f for f in case.plan if f.id == "i5")
        assert hole.end is not None and hole.end.face is not None and hole.on is not None
        self.assertEqual(hole.end.face, ("i0", "+y"))
        part = _build(case.plan, False)
        self.assertIn((hole.on[0], 0, hole.on[1]), part.rounds)
        self.assertEqual((hole.angle or 0.0) % 90.0, 0.0)  # squared to a quarter turn
        report = check_draft(number_words(case.brief), read_answer(draft_of(case.items)))
        self.assertEqual([p.message for p in report.problems if p.kind != "note"], [])
        # On a ball, only a hole drawn at its pole is cut up to a face (moved there, it crowds what is round the pole:
        # generated parts 2624 and 4338 as they were drawn, each drawn otherwise since); off it, none is (2610, 2629 and
        # 2648 as they are drawn now: holes, a pocket and a slot round a ball off its pole).
        from forge_eval.generator import _draw

        off_pole = [f for seed in (2610, 2629, 2648) for f in generate(seed).plan
                    if f.on is not None and f.on[1] == "surface" and f.latitude not in (None, 90.0) and _draw(f.kind).cut_out]  # fmt: skip
        self.assertGreaterEqual(len(off_pole), 5)
        self.assertEqual([f.id for f in off_pole if f.end is not None and f.end.face is not None], [])

    @needs_occ
    def test_its_part_graded_and_judged(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_eval.generator import draft_of, generate
        from forge_eval.grade import grade
        from forge_occ.view import BrepView

        case = generate(self.SEED)
        judge, shape = _built(number_words(case.brief), draft_of(case.items))
        assert case.truth is not None
        self.assertEqual(grade(case.truth, ViewProxy(BrepView(shape))).problems(), [])
        self.assertEqual(judge.first_failure(ViewProxy(BrepView(shape)), 1), None)


if __name__ == "__main__":
    unittest.main()

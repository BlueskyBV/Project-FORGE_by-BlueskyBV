"""V2: a hole from inside a bore through the next face, through everything or up to a face (V2-stage4b-0c.md 3.5, 2b's
fourth step; sizes.md, "Through everything, and up to a face"; hole.md, "On a round side").

- **Placed**: out of a tube's bore along the radius from its point, as
  from outside, its tool from the bore's axis: through the next face as
  deep as the preview finds it first comes out (out of the wall); through
  everything as far as all that is made before it reaches behind its point;
  up to the plane of a flat face square to it there, less the offset, held
  as a blind hole is (no deeper than the wall under its mouth, which is
  least at its rim across the bore's axis). A copy not square to the face
  is asked about.
- **Built and judged**: each, the judge finding each depth its own way; the
  second kernel agrees; out of a hollowed cylinder's hollow alike.
- **The generator** draws holes inside a tube's bore now and then (its own
  stream; it drew none there before): blind, out through the wall, through
  the next face, through everything, or up to a face.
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

BRIEF = ("A 60 mm square PLA plate 8 mm thick with a tube 40 mm across with a 30 mm bore standing 30 mm tall on it, "
         "a 6 mm square post 20 mm tall beside it, and a 4 mm hole out of the bore through the tube's wall.")  # fmt: skip


def _part(depth: dict[str, Any], angle: float = 0.0) -> tuple[Any, dict[str, Any]]:
    """The plate, the tube standing on its middle (its bore 15 mm from its axis, its outside 20), a post beside it
    from 23 to 29 mm out along x, and a hole 4 mm across 15 mm up the bore, at ``angle`` round it from x, out to
    ``depth``."""
    b = number_words(BRIEF)
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 60 mm square PLA plate 8 mm thick"),
             "length": mm(b, 60, "60 mm square"), "width": mm(b, 60, "60 mm square"), "height": mm(b, 8, "8 mm thick")}
    tube = {"id": "tube", "kind": "tube",
            "words": cite(b, "a tube 40 mm across with a 30 mm bore standing 30 mm tall on it"),
            "outer_diameter": mm(b, 40, "40 mm across"), "inner_diameter": mm(b, 30, "30 mm bore"),
            "length": mm(b, 30, "30 mm tall"), "on": {"item": "plate", "face": "+z"},
            "place": {"x": {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}}  # fmt: skip
    post = {"id": "post", "kind": "post", "words": cite(b, "a 6 mm square post 20 mm tall beside it"),
            "on": {"item": "plate", "face": "+z"}, "length": mm(b, 6, "6 mm square"), "width": mm(b, 6, "6 mm square"),
            "height": mm(b, 20, "20 mm tall"),
            "place": {"x": {"offset": assumed("beside the tube", 26.0)}, "y": {"centred": {"assumed": "middle"}}}}  # fmt: skip
    hole = {"id": "hole", "kind": "hole", "words": cite(b, "a 4 mm hole out of the bore through the tube's wall"),
            "diameter": mm(b, 4, "4 mm hole"), "on": {"item": "tube", "face": "bore"}, "depth": depth,
            "place": {"angle": assumed("towards the post", angle, "deg")}}  # fmt: skip
    return b, draft("tube", [plate, tube, post, hole], material=made_of(b, "PLA"))


def _said(b: Any) -> dict[str, Any]:
    return said(b, "through the tube's wall")


def _next(b: Any) -> dict[str, Any]:
    return {"through_next": True, "from": _said(b)}


def _all(b: Any) -> dict[str, Any]:
    return {"through_all": True, "from": _said(b)}


def _up_to(b: Any, face: str = "+x", offset: float = 12.0) -> dict[str, Any]:
    return {"up_to": {"item": "plate", "face": face}, "offset": assumed("short of it", offset), "from": _said(b)}


#: Each end, the angle the hole is at, and how deep it goes from its point as every program has it (mm): through the
#: wall's 5 mm (out where its middle line is, last); past the plate's +x face 15 mm out and on 1 mm (the judge carries
#: it 2); to 12 mm short of that face's plane.
ENDS: dict[str, tuple[Any, float, float]] = {
    "through the next face": (_next, 0.0, 5.0),
    "through the next face, at an angle round": (_next, 30.0, 5.0),
    "through everything": (_all, 0.0, 16.0),
    "up to a face": (_up_to, 0.0, 3.0),
}


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(p.kind, p.at, p.message.split(" (it rests")[0])
            for p in check_draft(b, read_answer(copy.deepcopy(d)), strict=False).problems]  # fmt: skip


def _solved(d: dict[str, Any], item_id: str = "hole") -> list[Any]:
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve

    spec, _ = read_draft(copy.deepcopy(d))
    assert spec is not None
    return list(solve(spec).instances[item_id])


class Placed(unittest.TestCase):
    def test_each_end(self) -> None:
        for name, (end, angle, deep) in ENDS.items():
            with self.subTest(name):
                b = number_words(BRIEF)
                _, d = _part(end(b), angle)
                self.assertEqual(_problems(b, d), [])
                (hole,) = _solved(d)
                if end is not _next:  # through the next face: as deep as the preview finds (below)
                    self.assertAlmostEqual(hole.depth or 0.0, deep, places=9)
                self.assertAlmostEqual(hole.origin[0], 15.0 * math.cos(math.radians(angle)), places=9)  # on the bore

    def test_what_is_asked(self) -> None:
        b = number_words(BRIEF)
        _, d = _part(_up_to(b, offset=2.0))  # 13 mm out, past the wall
        self.assertIn(("fault", "/items/3/depth", "hole's depth is 13 mm deep in 4.89975 mm of material: should it go "
                       "through, or be shallower?"), _problems(b, d))  # fmt: skip
        # Each rests on a value the writer assumed (its angle, its offset): the writer's to choose one that fits.
        _, d = _part(_up_to(b, face="+y"))
        self.assertIn(("fault", "/items/3/depth/up_to", "plate's +y face isn't square to hole where it goes in: "
                       "should it go to a depth, or stand where it is square to it?"), _problems(b, d))  # fmt: skip
        _, d = _part(_up_to(b, face="-x"))
        self.assertIn(("fault", "/items/3/depth/up_to", "the plane of plate's -x face, 12 mm back, isn't behind "
                       "hole's mouth"), _problems(b, d))  # fmt: skip


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_occ.resolve import resolve_draft
    from forge_spec.lock import lock

    b = number_words(BRIEF)
    resolved = resolve_draft(copy.deepcopy(d))
    assert resolved.notes == (), resolved.notes
    report = check_draft(b, read_answer(copy.deepcopy(resolved.draft)), strict=False)
    assert not report.problems, [p.message for p in report.problems]
    return resolved.draft, lock(report, b, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_the_preview_finds_how_deep(self) -> None:
        for name, (end, angle, deep) in ENDS.items():
            if end is not _next:
                continue
            with self.subTest(name):
                found, _ = _confirmed(_part(end(number_words(BRIEF)), angle)[1])
                (hole,) = [i for i in found["items"] if i["id"] == "hole"]
                self.assertAlmostEqual(hole["depth"]["reaches"], deep, places=5)

    def test_built_and_judged(self) -> None:
        from forge_checks.classes import Verdict
        from forge_checks.place import place
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (end, angle, deep) in ENDS.items():
            with self.subTest(name):
                _, confirmed = _confirmed(_part(end(number_words(BRIEF)), angle)[1])
                (hole,) = place(confirmed.spec).copies["hole"]
                assert hole.span is not None
                self.assertEqual(hole.span[0], -15.0)  # from the bore's axis
                self.assertAlmostEqual(hole.span[1], deep + (1.0 if end is _all else 0.0), places=5)
                planned = plan(confirmed)
                built, accounting, failed = judged_plan(confirmed.spec, planned)
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                made = build_plan(planned)
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_out_of_a_hollowed_cylinder_s_hollow(self) -> None:
        # A cylinder 30 mm across, hollowed with a 2 mm wall, sealed: out of its hollow through the next face, the
        # wall's 2 mm; through everything, on past it; up to the -x face of a block at its own place, 1 mm out.
        from forge_checks.classes import Verdict
        from forge_checks.place import place
        from forge_occ.resolve import resolve_draft
        from forge_plan import plan
        from forge_spec.lock import lock
        from test_v2_plan import BRIEF as RANDOM
        from test_v2_plan import item
        from test_v2_plan_build import judged_plan
        from v2_reference import on
        from v2_specs import SAY, a
        from v2_specs import draft as spec_draft

        can = item("c", "cylinder", diameter=a(30), length=a(40))
        hollow = item("hollow", "shell", of="c", thickness=a(2), open={"faces": [], "from": SAY})
        block = item("blk", "block", length=a(10), width=a(10), height=a(10), at={"x": a(19), "y": a(0), "z": a(20)})
        for depth, others, deep in (({"through_next": True, "from": SAY}, [], 2.0),
                                    ({"through_all": True, "from": SAY}, [], 3.0),
                                    ({"up_to": {"item": "blk", "face": "-x"}, "from": SAY}, [block], 1.0)):  # fmt: skip
            with self.subTest(next(iter(depth))):
                hole = item("h", "hole", on=on("c", "inner side"), diameter=a(4), depth=depth, place={"angle": a(0, "deg")})
                found = spec_draft([can, hollow, *others, hole])
                del found["spec_format"]
                found["schema_version"] = "1.13"
                resolved = resolve_draft(found)
                self.assertEqual(resolved.notes, ())
                report = check_draft(RANDOM, resolved.draft, strict=False)
                self.assertEqual([p.message for p in report.problems], [])
                confirmed = lock(report, RANDOM, by="draft", strict=False)
                self.assertEqual(_solved(resolved.draft, "h")[0].depth, deep)
                self.assertEqual((place(confirmed.spec).copies["h"][0].span or (0.0, 0.0))[0], -13.0)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_made_deeper_it_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        b = number_words(BRIEF)
        _, confirmed = _confirmed(_part(_up_to(b))[1])
        _, deeper = _confirmed(_part(_up_to(b, offset=11.0))[1])
        built = build_plan(plan(deeper))
        assert built.result is not None
        self.assertIsNotNone(Judge.of(confirmed.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


#: Seeds whose generated parts have a hole inside a tube's bore, and how it ends: a circle of six through the next face;
#: out through the wall; through everything; up to the +x face of the block the tube stands on, at a quarter turn.
BORED = {11: "next", 82: "through", 142: "everything", 1091: "up to"}  # 843's up to, till slots running round a rod took
# its draws (revision 28, step 4)


class TheGenerator(unittest.TestCase):
    def _bored(self, seed: int) -> Any:
        from forge_eval.generator import generate

        case = generate(seed)
        holes = [f for f in case.plan if f.on is not None and f.on[1] == "bore"]
        self.assertTrue(holes)
        return case, holes[0]

    def test_draws_holes_inside_a_bore_now_and_then(self) -> None:
        from forge_eval.generator import draft_of

        for seed, how in BORED.items():
            with self.subTest(seed):
                case, hole = self._bored(seed)
                said = ("next" if hole.end is not None and hole.end.next else "everything"
                        if hole.end is not None and hole.end.face is None else "up to" if hole.end is not None
                        else "through" if hole.depth is None else "blind")  # fmt: skip
                self.assertEqual(said, how)
                if how == "up to":
                    assert hole.end is not None
                    self.assertEqual(hole.end.face, ("body", "+x"))
                    self.assertEqual((hole.angle or 0.0) % 90.0, 0.0)
                report = check_draft(number_words(case.brief), read_answer(draft_of(case.items)))
                self.assertEqual([p.message for p in report.problems if p.kind != "note"], [])

    @needs_occ
    def test_its_part_graded_and_judged(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_eval.generator import draft_of
        from forge_eval.grade import grade
        from forge_occ.planned import build_plan
        from forge_occ.resolve import resolve_draft
        from forge_occ.view import BrepView
        from forge_plan import plan
        from forge_spec.lock import lock

        for seed in (11, 1091):
            with self.subTest(seed):
                case, _ = self._bored(seed)
                b = number_words(case.brief)
                resolved = resolve_draft(draft_of(case.items))
                confirmed = lock(check_draft(b, read_answer(resolved.draft)), b, by="draft", strict=False)
                built = build_plan(plan(confirmed))
                assert built.result is not None and case.truth is not None, built.gap
                view = ViewProxy(BrepView(built.result.shape))
                self.assertEqual(grade(case.truth, view).problems(), [])
                self.assertEqual(Judge.of(confirmed.spec).first_failure(view, 1), None)


if __name__ == "__main__":
    unittest.main()

"""V2: leaning on a face without the same material under all of it (V2-stage4b-0c.md 3.5, revision 25: the material
along a direction; forge_spec.lean; place.md, "Leaning on the face").

The part: a plate 100 x 60 x 8 mm, a block 40 x 30 x 10 mm standing on its top, 40 mm along +x from its middle, so
its +x half overhangs the plate's +x end (the plate ends at x 50, the block at 60). Under the block's top there are 18
mm of material over the plate and 10 mm over the overhang.

- **Placed:** a blind hole leaning towards the overhang is held to the
  material along its lean, strip by strip (asked where it would break out
  of the overhang's underside, not where it stays over the plate); leaning
  away, it fits as deep as the 18 mm allow. Right through, over the plate
  all along, it goes on until its whole circle is past the 18 mm; where it
  would come out on both the overhang's underside and the plate's: UNABLE
  for now. A boss leaning on the overhang reaches back into its 10 mm.
- **The same as before** on a face with the same material under all of it:
  the strips' answer is the closed form's, to a micrometre.
- **Built and judged:** each passes its own spec's judge and the second
  kernel; one leaning further, or deeper, fails it.
- **The generator** leans a blind hole, a boss or a post on a dome's flat
  face or a flared cone's top now and then.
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
from v2_drafts import assumed, draft
from v2_occ import needs_occ

BRIEF = number_words("A plate with a block standing on it, over its end, and a hole or a boss on the block.")
THROUGH = {"through": True, "from": {"assumed": "right through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _along(x: float) -> dict[str, Any]:
    return {"x": {"offset": _a(x)} if x else {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}


def _part(*top: dict[str, Any]) -> dict[str, Any]:
    plate = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
    block = {"id": "blk", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(10),
             "on": {"item": "plate", "face": "+z"}, "place": _along(40.0)}  # fmt: skip
    found = draft("p", [plate, block, *top])
    found["schema_version"] = "1.16"
    return found


def _lean(degrees: float, way: str) -> dict[str, Any]:
    return {"tilt": _a(degrees, "deg"), "tilt_towards": {"choose": way, "from": {"assumed": "that way"}}}


def _hole(depth: Any, x: float, way: str, degrees: float = 30.0) -> dict[str, Any]:
    """A hole 6 mm across into the block's top, ``x`` along it from its middle, leaning ``way``."""
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(6), "depth": depth,
            "on": {"item": "blk", "face": "+z"}, "place": _along(x), **_lean(degrees, way)}  # fmt: skip


def _boss(x: float, way: str, degrees: float = 30.0) -> dict[str, Any]:
    return {"id": "h", "kind": "boss", "words": [0], "diameter": _a(10), "height": _a(12),
            "on": {"item": "blk", "face": "+z"}, "place": _along(x), **_lean(degrees, way)}  # fmt: skip


def _problems(d: dict[str, Any]) -> list[tuple[str, str]]:
    return [(p.kind, p.message.split(" (it rests")[0]) for p in check_draft(BRIEF, read_answer(copy.deepcopy(d)),
                                                                           strict=False).problems]  # fmt: skip


def _placed(d: dict[str, Any]) -> list[Any]:
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve

    spec, _ = read_draft(copy.deepcopy(d))
    assert spec is not None
    return list(solve(spec).instances.get("h", []))


class Placed(unittest.TestCase):
    def test_a_blind_hole_held_to_the_material_along_its_lean(self) -> None:
        # Over the plate, leaning away from the overhang: 14 cos 30 + 3 sin 30 = 13.6 of the 18 mm.
        self.assertEqual(_problems(_part(_hole(_a(14), 5.0, "-x"))), [])
        # Leaning towards it, from 5 mm short of the plate's end: its floor's back edge is over the overhang's 10 mm.
        self.assertTrue(any(k == "fault" and m.startswith("h's depth is 14 mm deep in 10.88")
                            for k, m in _problems(_part(_hole(_a(14), 5.0, "+x")))), _problems(_part(_hole(_a(14), 5.0, "+x"))))  # fmt: skip
        # Within the overhang's 10 mm, it fits either way: 9 cos 30 + 3 sin 30 = 9.3.
        self.assertEqual(_problems(_part(_hole(_a(9), 5.0, "+x"))), [])

    def test_right_through(self) -> None:
        # Over the plate all along, 12 mm short of the block's middle, leaning away: the same 18 mm under all of it.
        (hole,) = _placed(_part(_hole(THROUGH, -12.0, "-x")))
        self.assertAlmostEqual(hole.depth, (18.0 + 3.0 * 0.5) / math.cos(math.radians(30.0)), places=9)
        self.assertEqual(_problems(_part(_hole(THROUGH, -12.0, "-x"))), [])
        # Across the plate's end, it would come out of the overhang's underside and the plate's: not yet.
        self.assertTrue(any(k == "unable" and "would come out on more than one far face" in m
                            for k, m in _problems(_part(_hole(THROUGH, 5.0, "+x")))))  # fmt: skip

    def test_a_boss_on_the_overhang(self) -> None:
        self.assertEqual(_problems(_part(_boss(12.0, "+x"))), [])
        # Leaning 75 degrees at the block's middle, its foot 19.3 mm either way along its lean, over the plate's end:
        # a boss 10 mm across reaches 5 tan 75 = 18.7 mm back into the face, past the overhang's 10.
        found = _problems(_part(_boss(0.0, "+x", 75.0)))
        self.assertTrue(any(m.startswith("h copy 1, leaning 75\u00b0, reaches 18.66") and m.endswith(
            "which has 10 mm of material under it there") for _, m in found), found)  # fmt: skip

    def test_the_strips_agree_with_the_closed_form(self) -> None:
        from forge_spec.geometry import FlatFace
        from forge_spec.items.solve._common import cos_sin
        from forge_spec.lean import Lean, along_in, through_in

        face = FlatFace("+z", (0.0, 0.0, 10.0), "+z", ("x", "y"), "rect", (30.0, 30.0), depth_below=10.0)
        for tilt in (5.0, 30.0, 60.0, 75.0):
            c, s = cos_sin(tilt)
            lean = Lean(tilt, c, s, (1.0, 0.0), True)
            with self.subTest(tilt=tilt):
                self.assertAlmostEqual(along_in(face, (0.0, 0.0), lean, 2.0), (10.0 - 2.0 * s) / c, delta=2e-6)
                found = through_in(face, (0.0, 0.0), lean, 2.0)
                assert found is not None
                self.assertAlmostEqual(found, (10.0 + 2.0 * s) / c, places=9)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def _built(self, d: dict[str, Any]) -> tuple[Any, Any]:
        from forge_checks.classes import Verdict
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        confirmed = _confirmed(d)
        planned = plan(confirmed)
        built, accounting, failed = judged_plan(confirmed.spec, planned)
        self.assertIsNone(built.gap, built.refusals)
        self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
        self.assertEqual(failed, [])
        made = build_plan(planned)
        assert made.result is not None
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))
        return confirmed, made

    def test_each_passes(self) -> None:
        for name, item in (("blind, towards the overhang", _hole(_a(9), 5.0, "+x")),
                           ("blind, over the plate", _hole(_a(14), 5.0, "-x")),
                           ("right through, over the plate", _hole(THROUGH, -12.0, "-x")),
                           ("a boss on the overhang", _boss(12.0, "+x"))):  # fmt: skip
            with self.subTest(name):
                self._built(_part(item))

    def test_a_wrong_one_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        confirmed, _ = self._built(_part(_hole(THROUGH, -12.0, "-x")))
        for wrong in (_hole(THROUGH, -12.0, "-x", 31.0), _hole(THROUGH, -11.5, "-x")):
            built = build_plan(plan(_confirmed(_part(wrong))))
            assert built.result is not None
            self.assertIsNotNone(Judge.of(confirmed.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


class TheGenerator(unittest.TestCase):
    #: A hole leaning 60 degrees on a dome's flat face, a post leaning 10 degrees on a flared cone's top (156 and 356,
    #: drawn otherwise since revision 28's twelfth part and since a cone that comes to a point is hollowed).
    SEEDS = (63, 996)

    def test_leans_on_a_dome_s_flat_face_or_a_flared_cone_s_top_now_and_then(self) -> None:
        from forge_eval.generator import _build, draft_of, generate

        for seed in self.SEEDS:
            with self.subTest(seed=seed):
                case = generate(seed)
                flats = _build(case.plan, True).flats
                leaning = [f for f in case.plan if f.tilt is not None and f.on is not None
                           and (flats[(f.on[0], 0, f.on[1])].dome > 0 or flats[(f.on[0], 0, f.on[1])].flare[1] > 0)]  # fmt: skip
                self.assertEqual(len(leaning), 1)
                report = check_draft(number_words(case.brief), read_answer(draft_of(case.items)))
                self.assertEqual([p.message for p in report.problems if p.kind != "note"], [])

    @needs_occ
    def test_their_parts_graded_and_judged(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_eval.generator import draft_of, generate
        from forge_eval.grade import grade
        from forge_occ.planned import build_plan
        from forge_occ.resolve import resolve_draft
        from forge_occ.view import BrepView
        from forge_plan import plan
        from forge_spec.lock import lock

        for seed in self.SEEDS:
            with self.subTest(seed=seed):
                case = generate(seed)
                b = number_words(case.brief)
                confirmed = lock(check_draft(b, read_answer(resolve_draft(draft_of(case.items)).draft)), b,
                                 by="draft", strict=False)  # fmt: skip
                built = build_plan(plan(confirmed))
                assert built.result is not None and case.truth is not None, built.gap
                view = ViewProxy(BrepView(built.result.shape))
                self.assertEqual(grade(case.truth, view).problems(), [])
                self.assertEqual(Judge.of(confirmed.spec).first_failure(view, 1), None)


if __name__ == "__main__":
    unittest.main()

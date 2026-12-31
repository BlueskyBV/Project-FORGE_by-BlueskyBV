"""V2: a cut's second direction and mid-plane (schema 1.15; V2-stage4b-0c.md 3.5, revision 23; frame.md, "Out of its
face"), and a cut whose mouth what stands on its face covers.

- **A covered mouth:** a cut under a boss made before it, closed there:
  asked about, blind or through; a region over it isn't a solid, and isn't;
  a boss made after it, covering it, is a lid, as drafted, and isn't.
- **Read and written:** a cut's ``second``, a size, ``{"through_all":
  true}`` or ``{"symmetric": true}``; a fault below 1.15; a body's through
  everything, a fault.
- **Placed:** as far out of its face as it goes, through the boss standing
  over its mouth: flush with its far end, past it, out through everything;
  symmetric, half its depth each way. Ending within the boss, it is closed
  there; with nothing over its mouth, it changes nothing: each asked. A
  symmetric through cut is a fault; one with a counterbore, UNABLE for now.
- **Built and judged:** a hole through a plate and the boss on it, cut from
  the plate's face, blind or through, flush, past it, or out through
  everything, and a pocket through a plate and the post over it; each
  passes its own spec's judge and the second kernel (the generator's
  mutants move how far one goes on out of its face).
- **The generator** draws a hole through a plate and the boss standing
  over it now and then.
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

BRIEF = "A 60 mm square PLA plate 8 mm thick with a 20 mm boss 10 mm tall and a 6 mm hole 4 mm deep through it all."


def _part(second: Any = None, depth: Any = None, *, order: str = "boss first", **fields: Any) -> tuple[Any, dict[str, Any]]:
    """The plate (z 0 to 8), the boss on its middle (to z 18), and a hole 6 mm across into the plate's +z face under it
    (4 mm deep, or ``depth``), going on ``second`` out of its face; ``order``: "boss first", "hole first", or
    "no boss"."""
    b = number_words(BRIEF)
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 60 mm square PLA plate 8 mm thick"),
             "length": mm(b, 60, "60 mm square"), "width": mm(b, 60, "60 mm square"), "height": mm(b, 8, "8 mm thick")}
    middle = {"x": {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}
    boss = {"id": "boss", "kind": "boss", "words": cite(b, "a 20 mm boss 10 mm tall"), "diameter": mm(b, 20, "20 mm boss"),
            "height": mm(b, 10, "10 mm tall"), "on": {"item": "plate", "face": "+z"}, "place": middle}
    hole: dict[str, Any] = {"id": "hole", "kind": "hole", "words": cite(b, "a 6 mm hole 4 mm deep"),
                            "diameter": mm(b, 6, "6 mm hole"), "depth": depth or mm(b, 4, "4 mm deep"),
                            "on": {"item": "plate", "face": "+z"}, "place": middle, **fields}
    if second is not None:
        hole["second"] = second
    items = {"boss first": [plate, boss, hole], "hole first": [plate, hole, boss], "no boss": [plate, hole]}[order]
    found = draft("p", items, material=made_of(b, "PLA"))
    found["schema_version"] = "1.15"
    return b, found


def _all(b: Any) -> dict[str, Any]:
    return {"through_all": True, "from": said(b, "through it all")}


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str]]:
    return [(p.kind, p.message.split(" (it rests")[0]) for p in check_draft(b, read_answer(copy.deepcopy(d)), strict=False).problems
            if not p.message.endswith("nothing in the spec uses it")]  # fmt: skip


def _outs(d: dict[str, Any]) -> list[tuple[float, float]]:
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve

    spec, _ = read_draft(copy.deepcopy(d))
    assert spec is not None
    return [(c.out, c.depth or 0.0) for c in solve(spec).instances.get("hole", [])]


class ACoveredMouth(unittest.TestCase):
    def test_is_asked_about(self) -> None:
        b = number_words(BRIEF)
        through = {"through": True, "from": said(b, "through it all")}
        for order, depth, said_ in (
            ("boss first", None, "hole copy 1's mouth is all under boss copy 1, made before it, which closes it: should "
                                 "hole be cut into boss's own face, or go on out through it?"),
            ("boss first", through, "hole copy 1's mouth is all under boss copy 1"),
        ):  # fmt: skip
            with self.subTest(order=order, through=depth is not None):
                _, d = _part(depth=depth, order=order)
                self.assertTrue(any(k == "question" and m.startswith(said_) for k, m in _problems(b, d)), _problems(b, d))

    def test_a_lid_made_after_is_as_drafted(self) -> None:
        # The boss made after the hole covers its mouth: a hollow sealed under it, as the part is drafted to be made
        # (the reference parts' covered pocket; V2-stage4b-0c.md 3.5, revision 25), not asked about.
        b = number_words(BRIEF)
        _, d = _part(order="hole first")
        self.assertFalse(any("mouth" in m for _, m in _problems(b, d)), _problems(b, d))

    def test_not_by_a_region(self) -> None:
        b, d = _part()
        d["items"][1] = {"id": "boss", "kind": "region", "words": cite(b, "a 20 mm boss 10 mm tall"),
                         "on": {"item": "plate", "face": "+z"}, "place": d["items"][1]["place"],
                         "length": mm(b, 20, "20 mm boss"), "width": assumed("square", 20.0),
                         "height": mm(b, 10, "10 mm tall"), "describe": {"text": "a boss", "from": {"assumed": "so"}}}
        self.assertFalse(any("closes it" in m for _, m in _problems(b, d)), _problems(b, d))


class ReadAndWritten(unittest.TestCase):
    def test_its_three_forms(self) -> None:
        from forge_spec.draft import Symmetric, Through, read_draft
        from forge_spec.values import Value
        from forge_spec.wire import to_wire

        b = number_words(BRIEF)
        for second, kind in ((assumed("out", 10.0), Value), (_all(b), Through),
                             ({"symmetric": True, "from": said(b, "through it all")}, Symmetric)):  # fmt: skip
            _, d = _part(second)
            spec, problems = read_draft(copy.deepcopy(d))
            assert spec is not None, problems.faults
            self.assertIsInstance(spec.items[2].get("second"), kind)
            self.assertEqual(to_wire(spec)["items"][2]["second"], second)
        _, d = _part(assumed("out", 10.0))
        d["schema_version"] = "1.14"
        self.assertIn('/items/2/second: a cut\'s second direction is schema 1.15\'s: give the draft\'s '
                      '"schema_version": "1.15"', [f"{p.at}: {p.message}" for p in read_draft(d)[1].faults])  # fmt: skip

    def test_a_body_doesn_t_go_through_everything(self) -> None:
        b, d = _part()
        d["items"][1]["second"] = _all(b)
        self.assertTrue(any(k == "fault" and "through everything is a cut's" in m for k, m in _problems(b, d)))


class Placed(unittest.TestCase):
    def test_out_of_its_face(self) -> None:
        b = number_words(BRIEF)
        for second, depth, outs in ((assumed("out", 10.0), None, [(10.0, 0.0)]),
                                    (assumed("out", 12.0), None, [(12.0, 0.0)]),
                                    (_all(b), None, [(11.0, 0.0)])):  # flush, past it, through everything: 10 and on 1
            with self.subTest(second=second):
                _, d = _part(second, depth)
                self.assertEqual(_problems(b, d), [])
                self.assertEqual(_outs(d), outs)

    def test_what_is_asked_said_or_not_made_yet(self) -> None:
        b = number_words(BRIEF)
        _, d = _part(assumed("out", 6.0))
        self.assertIn(("fault", "hole copy 1 goes on 6 mm out of its face and ends within boss copy 1, closing it there: "
                       "should it go on out of it (10 mm), or stop short of it?"), _problems(b, d))  # fmt: skip
        _, d = _part({"symmetric": True, "from": said(b, "through it all")}, assumed("both ways", 8.0))
        self.assertIn(("question", "hole copy 1 goes on 4 mm out of its face and ends within boss copy 1, closing it "
                       "there: should it go on out of it (10 mm), or stop short of it?"), _problems(b, d))  # fmt: skip
        _, d = _part(assumed("out", 10.0), order="no boss")
        self.assertIn(("fault", "hole copy 1 goes on 10 mm out of its face, where nothing stands over its mouth: it "
                       "changes nothing: should it stop at its face?"), _problems(b, d))  # fmt: skip
        _, d = _part({"symmetric": True, "from": said(b, "through it all")}, {"through": True, "from": said(b, "it all")})
        self.assertTrue(any(k == "fault" and "half each way is a blind cut's" in m for k, m in _problems(b, d)))
        _, d = _part(assumed("out", 10.0), counterbore={"diameter": assumed("wide", 8.0), "depth": assumed("deep", 1.0)})
        self.assertTrue(any(k == "unable" and "no counterbore or countersink" in m for k, m in _problems(b, d)))

    def test_said_in_words(self) -> None:
        from forge_spec.render import render

        b, d = _part(_all(b := number_words(BRIEF)))
        self.assertIn("out through everything in front of it", render(check_draft(b, read_answer(d)), b).text())


def _confirmed(b: Any, d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    d = copy.deepcopy(d)
    report = check_draft(b, read_answer(copy.deepcopy(d)), strict=False)
    unused = [p for p in report.problems if p.message.endswith("nothing in the spec uses it")]
    if unused:
        d["not_modelled"] = [{"words": cite(b, "4 mm deep"), "reason": "a test's"}]
    return lock(check_draft(b, read_answer(d), strict=False), b, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def _passes(self, b: Any, d: dict[str, Any], volume: float) -> None:
        from forge_checks.classes import Verdict
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        confirmed = _confirmed(b, d)
        planned = plan(confirmed)
        built, accounting, failed = judged_plan(confirmed.spec, planned)
        self.assertIsNone(built.gap, built.refusals)
        self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
        self.assertEqual(failed, [])
        made = build_plan(planned)
        assert made.result is not None
        found = BrepView(made.result.shape).volume()
        self.assertAlmostEqual((found.lo + found.hi) / 2, volume, delta=0.05)
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_a_hole_through_a_plate_and_its_boss(self) -> None:
        b = number_words(BRIEF)
        whole = 60.0 * 60.0 * 8.0 + math.pi * 100.0 * 10.0
        hole = math.pi * 9.0
        through = {"through": True, "from": said(b, "through it all")}
        self._passes(*_part(assumed("out", 10.0)), whole - hole * 14.0)  # 4 into the plate, out of the boss's top
        self._passes(*_part(assumed("out", 12.0)), whole - hole * 14.0)
        self._passes(*_part(_all(b)), whole - hole * 14.0)
        self._passes(*_part(_all(b), through), whole - hole * 18.0)  # right through both

    def test_a_pocket_through_a_plate_and_its_post(self) -> None:
        b, d = _part()
        d["items"][1] = {"id": "boss", "kind": "post", "words": cite(b, "a 20 mm boss 10 mm tall"),
                         "length": mm(b, 20, "20 mm boss"), "width": assumed("square", 20.0),
                         "height": mm(b, 10, "10 mm tall"), "on": {"item": "plate", "face": "+z"},
                         "place": d["items"][1]["place"]}  # fmt: skip
        d["items"][2] = {"id": "hole", "kind": "pocket", "words": cite(b, "a 6 mm hole 4 mm deep"),
                         "shape": {"choose": "rectangle", "from": {"assumed": "square"}},
                         "length": mm(b, 6, "6 mm hole"), "width": assumed("square", 6.0),
                         "depth": {"through": True, "from": said(b, "through it all")},
                         "on": {"item": "plate", "face": "+z"}, "place": d["items"][1]["place"],
                         "second": assumed("out", 10.0)}  # fmt: skip
        self._passes(b, d, 60.0 * 60.0 * 8.0 + 400.0 * 10.0 - 36.0 * 18.0)


class TheGenerator(unittest.TestCase):
    SEED = 1106  # a hole into the body's -z face, 4.757 mm deep, going on 6.385 mm out of it through what stands there

    def test_draws_a_hole_through_a_plate_and_its_boss_now_and_then(self) -> None:
        from forge_eval.generator import _draw, draft_of, generate

        case = generate(self.SEED)
        holes = [f for f in case.plan if f.second is not None and _draw(f.kind).cut_out]
        self.assertTrue(holes)
        found = draft_of(case.items)
        self.assertEqual(found["schema_version"], "1.15")
        report = check_draft(number_words(case.brief), read_answer(found))
        self.assertEqual([p.message for p in report.problems if p.kind != "note"], [])

    @needs_occ
    def test_its_part_graded_and_judged(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_eval.generator import draft_of, generate
        from forge_eval.grade import grade
        from forge_occ.planned import build_plan
        from forge_occ.resolve import resolve_draft
        from forge_occ.view import BrepView
        from forge_plan import plan
        from forge_spec.lock import lock

        case = generate(self.SEED)
        b = number_words(case.brief)
        confirmed = lock(check_draft(b, read_answer(resolve_draft(draft_of(case.items)).draft)), b, by="draft",
                         strict=False)  # fmt: skip
        built = build_plan(plan(confirmed))
        assert built.result is not None and case.truth is not None, built.gap
        view = ViewProxy(BrepView(built.result.shape))
        self.assertEqual(grade(case.truth, view).problems(), [])
        self.assertEqual(Judge.of(confirmed.spec).first_failure(view, 1), None)


if __name__ == "__main__":
    unittest.main()

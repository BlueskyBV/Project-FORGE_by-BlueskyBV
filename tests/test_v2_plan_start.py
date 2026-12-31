"""V2: where an item starts, off its face (schema 1.16; V2-stage4b-0c.md 3.5, revision 24; frame.md, "Where it
starts").

- **Read and written:** ``start: {"offset": size}``, signed; a fault below
  1.16, at 0, or not a length.
- **A body placed:** its foot sunk into a plate, on through it and out of
  the far side by its second direction; out of the face and back to it by
  its second direction, or short of it (CAN'T); sunk wholly, or gone on
  into the face wholly within material the same under all its foot: each
  asked. At its own place or the first body, a fault; leaning, UNABLE for
  now.
- **A cut placed:** its mouth out of its face, its depth so much less in;
  through what stands over its mouth, ending within it (asked), or out of
  it with its second direction; its mouth inside the material, or a depth
  no more than its offset: asked. With a counterbore, UNABLE for now.
- **Built and judged:** a pin sunk into a plate and out of both faces, a
  blind hole and a hole right through whose mouths are out of the face,
  and one out through the boss over it; each passes its own spec's judge
  and the second kernel.
- **The generator** draws a hole whose mouth is out of its face now and
  then, and a pin sunk into its plate.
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
#: The brief of each part :func:`_part` drafts, by what it has.
BRIEFS = {"boss first": BRIEF, "no hole": "A 60 mm square PLA plate 8 mm thick with a 20 mm boss 10 mm tall.",
          "no boss": "A 60 mm square PLA plate 8 mm thick with a 6 mm hole 4 mm deep through it all."}


def _start(value: float) -> dict[str, Any]:
    return {"offset": assumed("off its face", value)}


def _part(*, order: str = "boss first", boss: dict[str, Any] | None = None, **hole: Any) -> tuple[Any, dict[str, Any]]:
    """The plate (z 0 to 8), the boss on its middle (10 mm tall, with ``boss``'s fields), and a hole 6 mm across into
    the plate's +z face under it (4 mm deep, with ``hole``'s fields); ``order``: "boss first", "no hole", or "no
    boss". A hole's ``depth="through"``: right through, as the brief says."""
    b = number_words(BRIEFS[order])
    if hole.get("depth") == "through":
        hole["depth"] = {"through": True, "from": said(b, "through it all")}
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 60 mm square PLA plate 8 mm thick"),
             "length": mm(b, 60, "60 mm square"), "width": mm(b, 60, "60 mm square"), "height": mm(b, 8, "8 mm thick")}
    middle = {"x": {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}
    items = [plate]
    if order != "no boss":
        items.append({"id": "boss", "kind": "boss", "words": cite(b, "a 20 mm boss 10 mm tall"),
                      "diameter": mm(b, 20, "20 mm boss"), "height": mm(b, 10, "10 mm tall"),
                      "on": {"item": "plate", "face": "+z"}, "place": middle, **(boss or {})})  # fmt: skip
    if order != "no hole":
        items.append({"id": "hole", "kind": "hole", "words": cite(b, "a 6 mm hole 4 mm deep"),
                      "diameter": mm(b, 6, "6 mm hole"), "depth": mm(b, 4, "4 mm deep"),
                      "on": {"item": "plate", "face": "+z"}, "place": middle, **hole})  # fmt: skip
    found = draft("p", items, material=made_of(b, "PLA"))
    found["schema_version"] = "1.16"
    return b, found


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str]]:
    return [(p.kind, p.message.split(" (it rests")[0]) for p in check_draft(b, read_answer(copy.deepcopy(d)), strict=False).problems
            if not p.message.endswith("nothing in the spec uses it")]  # fmt: skip


def _placed(d: dict[str, Any], item_id: str) -> list[Any]:
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve

    spec, _ = read_draft(copy.deepcopy(d))
    assert spec is not None
    return solve(spec).instances.get(item_id, [])


class ReadAndWritten(unittest.TestCase):
    def test_its_offset_signed(self) -> None:
        from forge_spec.draft import Start, read_draft
        from forge_spec.wire import to_wire

        for value in (2.0, -1.5):
            with self.subTest(offset=value):
                _, d = _part(order="no boss", start=_start(value))
                spec, problems = read_draft(copy.deepcopy(d))
                assert spec is not None, problems.faults
                start = spec.items[1].get("start")
                assert isinstance(start, Start)
                self.assertEqual(start.offset.made_in("mm"), value)
                self.assertEqual(to_wire(spec)["items"][1]["start"], _start(value))

    def test_what_it_isn_t(self) -> None:
        from forge_spec.draft import read_draft

        def faults(d: dict[str, Any]) -> list[str]:
            return [f"{p.at}: {p.message}" for p in read_draft(d)[1].faults]

        _, d = _part(order="no boss", start=_start(2.0))
        d["schema_version"] = "1.15"
        self.assertIn('/items/1/start: where an item starts is schema 1.16\'s: give the draft\'s "schema_version": '
                      '"1.16"', faults(d))  # fmt: skip
        for wrong in (_start(0.0), {"offset": {"value": 5, "unit": "deg", "from": {"assumed": "so"}}}, {"at": 2},
                      assumed("off", 2.0)):  # fmt: skip
            with self.subTest(start=wrong):
                _, d = _part(order="no boss", start=wrong)
                self.assertTrue(any(f.startswith("/items/1/start") for f in faults(d)), faults(d))

    def test_said_in_words(self) -> None:
        from forge_spec.render import render

        b, d = _part(order="no boss", start=_start(2.0))
        self.assertIn("into the +z face of plate, centred along X (assumed), centred along Y (assumed), its mouth 2 mm "
                      "(assumed) out of it", render(check_draft(b, read_answer(d)), b).text())  # fmt: skip
        b, d = _part(order="no hole", boss={"start": _start(-2.0), "second": assumed("on", 10.0)})
        self.assertIn("its foot 2 mm (assumed) into it, going on 10 mm (assumed) behind it",
                      render(check_draft(b, read_answer(d)), b).text())  # fmt: skip


class ABodyPlaced(unittest.TestCase):
    def _body(self, **fields: Any) -> tuple[Any, dict[str, Any]]:
        return _part(order="no hole", boss=fields)

    def test_sunk_and_through(self) -> None:
        b, d = self._body(start=_start(-2.0), second=assumed("on", 10.0))  # from z -4 to 16
        self.assertEqual(_problems(b, d), [])
        (boss,) = _placed(d, "boss")
        self.assertEqual((boss.origin[2], boss.lo[2], boss.hi[2]), (8.0, -4.0, 16.0))
        b, d = self._body(start=_start(3.0), second=assumed("back", 3.0))  # its far end behind on the face: z 8 to 21
        self.assertEqual(_problems(b, d), [])
        (boss,) = _placed(d, "boss")
        self.assertEqual((boss.lo[2], boss.hi[2]), (8.0, 21.0))

    def test_what_is_asked_or_can_t_be(self) -> None:
        cases = (
            ({"start": _start(3.0)}, "cant", "boss's foot is 3 mm out of its face, and nothing of it goes back to it: "
             "it meets nothing made before it, and the part would come apart"),
            ({"start": _start(3.0), "second": assumed("back", 2.0)}, "cant", "boss's foot is 3 mm out of its face, and "
             "it goes on only 2 mm back towards it"),
            ({"start": _start(-2.0)}, "question", "boss goes on 2 mm into its face, all within the 8 mm of material "
             "under it, which it changes nothing in: should it come out of the far side, or start at the face?"),
            ({"start": _start(3.0), "second": assumed("back", 5.0)}, "question", "boss goes on 2 mm into its face"),
            ({"start": _start(-12.0)}, "question", "boss is sunk 12 mm into its face, deeper than it is long (10 mm)"),
        )  # fmt: skip
        for fields, kind, said_ in cases:
            with self.subTest(fields=fields):
                b, d = self._body(**fields)
                # Each rests on an assumed value, which the writer chose: a fault, its to settle.
                self.assertTrue(any(k == "fault" and m.startswith(said_) for k, m in _problems(b, d)), _problems(b, d))
                b2 = number_words(BRIEFS["no hole"] + " Its foot is 3 mm up, 2 mm back, 5 mm, 12 mm.")
                d2 = copy.deepcopy(d)
                d2["items"][1]["start"]["offset"] = mm(b2, fields["start"]["offset"]["value"],
                                                       f"{abs(fields['start']['offset']['value']):g} mm")  # fmt: skip
                if "second" in fields:
                    d2["items"][1]["second"] = mm(b2, fields["second"]["value"], f"{fields['second']['value']:g} mm")
                found = [(k, m) for k, m in _problems(b2, d2) if m.startswith(said_)]
                self.assertTrue(found and found[0][0] == kind, _problems(b2, d2))

    def test_faults_and_not_yet(self) -> None:
        b, d = _part(order="no hole")
        d["items"][0]["start"] = _start(2.0)
        self.assertIn(("fault", "plate is the first body, which sits on the origin: it starts at no face"),
                      _problems(b, d))  # fmt: skip
        b, d = _part(order="no hole")
        d["items"][1] = {"id": "rod", "kind": "cylinder", "words": d["items"][1]["words"],
                         "diameter": d["items"][1]["diameter"], "length": d["items"][1]["height"],
                         "at": {"x": assumed("x", 0.0), "y": assumed("y", 0.0), "z": assumed("z", 4.0)},
                         "start": _start(2.0)}  # fmt: skip
        self.assertIn(("fault", "rod is at its own place: its point is where it starts; move its point"),
                      _problems(b, d))  # fmt: skip
        b, d = self._body(start=_start(-2.0), second=assumed("on", 10.0), tilt=assumed("lean", 10.0, "deg"),
                          tilt_towards={"choose": "+x", "from": {"assumed": "so"}})  # fmt: skip
        self.assertTrue(any(k == "unable" and "or a start off its face, of a body standing square" in m
                            for k, m in _problems(b, d)), _problems(b, d))  # fmt: skip


class ACutPlaced(unittest.TestCase):
    def test_from_out_of_its_face(self) -> None:
        for fields, out in (({"start": _start(3.0), "depth": assumed("from its mouth", 7.0)}, 3.0),
                            ({"start": _start(2.0), "depth": "through"}, 2.0)):  # fmt: skip
            with self.subTest(fields=fields):
                b, d = _part(order="no boss", **fields)
                self.assertEqual(_problems(b, d), [])
                (hole,) = _placed(d, "hole")
                self.assertEqual(hole.out, out)
        from forge_spec.draft import read_draft
        from forge_spec.ends import Blind, end_of

        _, d = _part(order="no boss", start=_start(3.0), depth=assumed("from its mouth", 7.0))
        spec, _ = read_draft(d)
        assert spec is not None
        end = end_of(spec.items[1])
        assert isinstance(end, Blind)
        self.assertEqual(end.depth.made_in("mm"), 4.0)  # into the face: its depth less its offset

    def test_through_the_boss_over_it(self) -> None:
        b, d = _part(start=_start(3.0), second=assumed("on", 7.0), depth=assumed("from its mouth", 7.0))
        self.assertEqual(_problems(b, d), [])  # out 10 mm, flush with the boss's top
        (hole,) = _placed(d, "hole")
        self.assertEqual(hole.out, 10.0)
        b, d = _part(start=_start(3.0), depth=assumed("from its mouth", 7.0))
        self.assertIn(("fault", "hole copy 1 goes on 3 mm out of its face and ends within boss copy 1, closing it "
                       "there: should it go on out of it (10 mm), or stop short of it?"), _problems(b, d))  # fmt: skip

    def test_what_is_asked_or_not_made_yet(self) -> None:
        b, d = _part(order="no boss", start=_start(-1.0))
        self.assertIn(("fault", "hole's mouth is 1 mm into its face, inside the material, which closes it: should it "
                       "start at its face, or out of it?"), _problems(b, d))  # fmt: skip
        _, d = _part(order="no boss", start=_start(5.0))
        self.assertIn(("fault", "hole starts 5 mm out of its face and goes in no further than that: it doesn't reach "
                       "its face. Should it be deeper, or start nearer it?"), _problems(b, d))  # fmt: skip
        _, d = _part(order="no boss", start=_start(2.0),
                     counterbore={"diameter": assumed("wide", 8.0), "depth": assumed("deep", 1.0)})  # fmt: skip
        self.assertTrue(any(k == "unable" and "or from off it" in m for k, m in _problems(b, d)), _problems(b, d))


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

    def test_a_pin_sunk_into_a_plate(self) -> None:
        plate = 60.0 * 60.0 * 8.0
        pin = math.pi * 100.0
        b, d = _part(order="no hole", boss={"start": _start(-2.0), "second": assumed("on", 10.0)})
        self._passes(b, d, plate + pin * 12.0)  # z -4 to 16: 4 below the plate, 8 above it
        b, d = _part(order="no hole", boss={"start": _start(3.0), "second": assumed("back", 3.0)})
        self._passes(b, d, plate + pin * 13.0)  # z 8 to 21

    def test_holes_from_out_of_the_face(self) -> None:
        plate = 60.0 * 60.0 * 8.0
        hole = math.pi * 9.0
        self._passes(*_part(order="no boss", start=_start(3.0), depth=assumed("from its mouth", 7.0)), plate - hole * 4.0)
        self._passes(*_part(order="no boss", start=_start(2.0), depth="through"), plate - hole * 8.0)
        whole = plate + math.pi * 100.0 * 10.0
        self._passes(*_part(start=_start(3.0), second=assumed("on", 7.0), depth=assumed("from its mouth", 7.0)),
                     whole - hole * 14.0)  # 4 into the plate, out of the boss's top  # fmt: skip
        symmetric = {"symmetric": True, "from": {"assumed": "both ways"}}  # 7 each way from 3 mm out: 4 in, 10 out
        self._passes(*_part(start=_start(3.0), second=symmetric, depth=assumed("both ways", 14.0)), whole - hole * 14.0)


class TheGenerator(unittest.TestCase):
    #: A hole 0.717 mm into its face, its mouth 2.724 mm out of it; a pin sunk 2.673 mm into a plate, on through it.
    SEEDS = (4, 198)

    def test_draws_a_hole_from_out_of_its_face_and_a_sunk_pin_now_and_then(self) -> None:
        from forge_eval.generator import _draw, draft_of, generate

        for seed, sunk in zip(self.SEEDS, (False, True), strict=True):
            with self.subTest(seed=seed):
                case = generate(seed)
                started = [f for f in case.plan if f.start is not None]
                self.assertEqual([_draw(f.kind).stands(f) and f.start < 0 for f in started if f.start is not None],
                                 [sunk])  # fmt: skip
                found = draft_of(case.items)
                self.assertGreaterEqual(tuple(map(int, found["schema_version"].split("."))), (1, 16))
                report = check_draft(number_words(case.brief), read_answer(found))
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

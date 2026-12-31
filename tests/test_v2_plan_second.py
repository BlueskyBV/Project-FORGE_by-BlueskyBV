"""V2: a body's second direction and mid-plane (schema 1.14; V2-stage4b-0c.md 3.5, revision 22; frame.md, "Through
what it stands on").

- **Read and written:** ``second``, a size, or ``{"symmetric": true}``, on a
  block, a cylinder, a tube, a cone, an extrusion, a boss or a post; a fault
  below 1.14, or not true, or not more than 0; the wire writes it back.
- **Placed:** standing on a flat face, from its far end behind the face to
  its far face, its length so much more (symmetric: moved back by half of
  it); only its far face takes anything, the material under it its own
  length and, where the host is deeper, the host's past it. A first body's,
  one at its own place given a size, one round a side: faults; a cone whose
  side would meet its axis behind its foot, a fault; leaning, turned or
  hollowed, UNABLE for now, as rounding or threading it is. Gone on wholly
  within the material under it, it changes nothing: asked. A cut made before
  it where it goes on behind its face, filled or closed: asked.
- **Built and judged:** a pin through a plate, sticking out below it (a
  cylinder, a boss, a post, a cone, a tube), one centred on its face, three
  rods crossing at their centres at their own places; each passes its own
  spec's judge and the second kernel, and one built with its second
  direction 2 mm less fails the judge.
- **The generator** draws a pin through a plate now and then.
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

BRIEF = "A 60 mm square PLA plate 8 mm thick with a 6 mm pin 20 mm long standing on it, going on 12 mm through it."


def _part(second: Any, kind: str = "cylinder", *, extra: tuple[dict[str, Any], ...] = (),
          **fields: Any) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """The plate, 8 mm thick from z 0 to 8, and the pin standing on its middle, 20 mm out of it: a ``kind`` of its
    sizes (6 mm across), going on ``second`` behind its foot."""
    b = number_words(BRIEF)
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 60 mm square PLA plate 8 mm thick"),
             "length": mm(b, 60, "60 mm square"), "width": mm(b, 60, "60 mm square"), "height": mm(b, 8, "8 mm thick")}
    long = mm(b, 20, "20 mm long")
    sizes: dict[str, Any] = {
        "cylinder": {"diameter": mm(b, 6, "6 mm pin"), "length": long},
        "boss": {"diameter": mm(b, 6, "6 mm pin"), "height": long},
        "post": {"length": mm(b, 6, "6 mm pin"), "width": assumed("square", 6.0), "height": long},
        "tube": {"outer_diameter": mm(b, 6, "6 mm pin"), "inner_diameter": assumed("a bore", 3.0), "length": long},
        "cone": {"base_diameter": mm(b, 6, "6 mm pin"), "top_diameter": assumed("a point", 2.0), "length": long},
    }[kind]
    pin = {"id": "pin", "kind": kind, "words": cite(b, "a 6 mm pin 20 mm long standing on it"), **sizes,
           "on": {"item": "plate", "face": "+z"}, "second": second,
           "place": {"x": {"centred": {"assumed": "middle"}}, "y": {"centred": {"assumed": "middle"}}}, **fields}
    found = draft("pin", [plate, pin, *extra], material=made_of(b, "PLA"))
    found["schema_version"] = "1.14"
    return b, found


def _size(b: Any) -> dict[str, Any]:
    return mm(b, 12, "going on 12 mm through it")


def _symmetric(b: Any) -> dict[str, Any]:
    return {"symmetric": True, "from": said(b, "going on 12 mm through it")}


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(p.kind, p.at, p.message.split(" (it rests")[0])
            for p in check_draft(b, read_answer(copy.deepcopy(d)), strict=False).problems
            if not p.message.endswith("nothing in the spec uses it")]  # fmt: skip


def _layout(d: dict[str, Any]) -> Any:
    from forge_spec.draft import read_draft
    from forge_spec.placement import solve

    spec, _ = read_draft(copy.deepcopy(d))
    assert spec is not None
    return solve(spec)


class ReadAndWritten(unittest.TestCase):
    def test_its_two_forms_and_what_isnt_one(self) -> None:
        from forge_spec.draft import Symmetric, read_draft
        from forge_spec.values import Value
        from forge_spec.wire import to_wire

        b = number_words(BRIEF)
        for second, kind in ((_size(b), Value), (_symmetric(b), Symmetric)):
            _, d = _part(second)
            spec, problems = read_draft(copy.deepcopy(d))
            assert spec is not None, problems.faults
            self.assertIsInstance(spec.items[1].get("second"), kind)
            self.assertEqual(to_wire(spec)["items"][1]["second"], second)  # the wire writes it back

        def faults(second: Any, version: str = "1.14") -> list[str]:
            _, d = _part(second)
            d["schema_version"] = version
            return [f"{p.at}: {p.message}" for p in read_draft(d)[1].faults]

        self.assertIn('/items/1/second: a body\'s second direction is schema 1.14\'s: give the draft\'s '
                      '"schema_version": "1.14"', faults(_size(b), "1.13"))  # fmt: skip
        self.assertTrue(any("write \"symmetric\": true" in f for f in faults({"symmetric": False, "from": said(b, "it")})))
        self.assertTrue(any("more than 0" in f for f in faults(assumed("none", 0.0))))


class Placed(unittest.TestCase):
    def test_through_a_plate_and_out_below_it(self) -> None:
        from forge_spec.geometry import disc, least_material_under

        b = number_words(BRIEF)
        for second, low, high, under in ((_size(b), -4.0, 28.0, 32.0), (_symmetric(b), -2.0, 18.0, 20.0)):
            with self.subTest(next(iter(second))):
                _, d = _part(second)
                self.assertEqual(_problems(b, d), [])
                layout = _layout(d)
                (pin,) = layout.instances["pin"]
                self.assertEqual((pin.origin, pin.lo, pin.hi), ((0.0, 0.0, 8.0), (-3.0, -3.0, low), (3.0, 3.0, high)))
                self.assertEqual(layout.behind[("pin", 0)], ((-3.0, -3.0, low), (3.0, 3.0, 8.0)))
                # Its far face: its own length under it, the plate's 8 mm within it.
                far = layout.faces[("pin", 0)]["+end"]
                self.assertEqual(least_material_under(far, (disc(1.0),), 0.0, 0.0), under)
                self.assertEqual(set(layout.faces[("pin", 0)]), {"+end"})
                self.assertEqual(layout.closed[("pin", 0)]["side"][0], "unable")

    def test_a_thick_host_s_material_past_it(self) -> None:
        # A boss going on 5 mm into the plate standing on a block 30 mm deep: under its far face, its own 25 mm and the
        # block's past it.
        from forge_spec.geometry import disc, least_material_under

        b = number_words(BRIEF)
        _, d = _part(_size(b), "boss")
        d["items"][0]["height"] = assumed("deep", 30.0)
        d["items"][1]["second"] = assumed("into it", 5.0)
        layout = _layout(d)
        self.assertIn("all within the 30 mm of material under it", " ".join(i.message for i in layout.issues))
        d["items"][0]["height"] = assumed("deep", 3.0)  # 3 mm: it comes out 2 mm below
        far = _layout(d).faces[("pin", 0)]["+end"]
        self.assertEqual(least_material_under(far, (disc(1.0),), 0.0, 0.0), 25.0)

    def test_what_is_asked_said_or_not_made_yet(self) -> None:
        b = number_words(BRIEF)
        _, d = _part(assumed("into it", 5.0))  # all within the plate's 8 mm
        self.assertIn(("fault", "/items/1/second", "pin goes on 5 mm behind its foot, all within the 8 mm of material "
                       "under it, which it changes nothing in: should it come out of the far side, or stop at the "
                       "face?"), _problems(b, d))  # fmt: skip
        _, d = _part(_size(b), "cone")
        d["items"][1]["second"] = assumed("far", 12.0)
        d["items"][1]["top_diameter"] = assumed("wider", 18.0)  # wider at its top: narrower behind, to nothing at 10
        self.assertIn(("fault", "/items/1/second", "pin's side meets its axis 10 mm behind its foot, short of its "
                       "second direction (12 mm)"), _problems(b, d))  # fmt: skip
        _, d = _part(_size(b))
        d["items"][0]["second"] = assumed("behind", 2.0)
        self.assertTrue(any("is the first body" in m for _, _, m in _problems(b, d)))
        _, d = _part(_size(b), tilt=assumed("leaning", 10.0, "deg"),
                     tilt_towards={"choose": "+x", "from": {"assumed": "so"}})  # fmt: skip
        self.assertTrue(any(k == "unable" and "leaning" in m for k, _, m in _problems(b, d)), _problems(b, d))
        # A hole through the plate made before the pin, where it goes on behind its face: asked.
        hole = {"id": "hole", "kind": "hole", "words": cite(b, "plate"), "on": {"item": "plate", "face": "+z"},
                "diameter": assumed("across", 4.0), "depth": {"through": True, "from": {"assumed": "through"}},
                "place": {"x": {"offset": assumed("off", 4.0)}, "y": {"centred": {"assumed": "middle"}}}}
        b, d = _part(_size(b))
        d["items"].insert(1, hole)
        self.assertTrue(any("going on behind its face and made after hole, fills where hole copy 1 is cut" in m
                            for _, _, m in _problems(b, d)), _problems(b, d))  # fmt: skip
        # Rounding it, for now: UNABLE.
        b, d = _part(_size(b))
        d["items"].append({"id": "round", "kind": "fillet", "words": cite(b, "pin"), "radius": assumed("small", 1.0),
                           "edges": {"of": "pin", "which": "top"}})  # fmt: skip
        self.assertTrue(any(k == "unable" and "rounds, chamfers and threads such an item" in m
                            for k, _, m in _problems(b, d)), _problems(b, d))  # fmt: skip

    def test_said_in_words_and_shown(self) -> None:
        from forge_spec.render import render
        from forge_spec.render_views import render_views

        b = number_words(BRIEF)
        for second, words in ((_size(b), "going on 12 mm"), (_symmetric(b), "its length half each way from it")):
            report = check_draft(b, read_answer(_part(second)[1]))
            self.assertIn(words, render(report, b).text())
            self.assertIn("second", render_views(report).shown("pin"))


def _confirmed(b: Any, d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    report = check_draft(b, read_answer(copy.deepcopy(d)), strict=False)
    assert not [p for p in report.problems if not p.message.endswith("nothing in the spec uses it")], report.problems
    d = copy.deepcopy(d)
    d["not_modelled"] = [{"words": cite(b, "going on 12 mm through it"), "reason": "a test's"}] \
        if any(p.message.endswith("nothing in the spec uses it") for p in report.problems) else []  # fmt: skip
    if not d["not_modelled"]:
        del d["not_modelled"]
    return lock(check_draft(b, read_answer(d), strict=False), b, by="draft", strict=False)


def _rods() -> tuple[Any, dict[str, Any]]:
    """A jack: a rod along z, and two at their own places along x and y, each centred on the origin."""
    text = "A jack of three PLA rods 6 mm across and 30 mm long, crossing at their centres."
    b = number_words(text)
    rods = []
    for k, about in enumerate(("", "y", "x")):
        rod: dict[str, Any] = {"id": f"rod{k}", "kind": "cylinder", "words": cite(b, "three PLA rods"),
                               "diameter": mm(b, 6, "6 mm across"), "length": mm(b, 30, "30 mm long")}
        if about:
            rod.update(at={}, second={"symmetric": True, "from": said(b, "crossing at their centres")},
                       orientation={"turns": [{"about": {"choose": about, "from": {"assumed": "so"}},
                                               "angle": assumed("across", 90.0, "deg")}]})  # fmt: skip
        rods.append(rod)
    rods[0]["place"] = None
    del rods[0]["place"]
    found = draft("jack", rods, material=made_of(b, "PLA"))
    found["schema_version"] = "1.14"
    return b, found


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def _passes(self, b: Any, d: dict[str, Any], volume: float | None = None) -> Any:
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
        if volume is not None:
            found = BrepView(made.result.shape).volume()
            self.assertAlmostEqual((found.lo + found.hi) / 2, volume, delta=0.05)
        report = agree(planned.document(made.choice), "part", exact=made.result)
        self.assertTrue(report.holds, (report.disagreements, report.notes))
        return confirmed

    def test_a_pin_through_a_plate(self) -> None:
        b = number_words(BRIEF)
        plate = 60.0 * 60.0 * 8.0
        rod = math.pi * 9.0
        self._passes(*_part(_size(b)), plate + rod * 24.0)  # 20 above it, 4 below
        self._passes(*_part(_symmetric(b)), plate + rod * 12.0)  # 10 above, 2 below
        self._passes(*_part(_size(b), "boss"), plate + rod * 24.0)
        self._passes(*_part(_size(b), "post"), plate + 36.0 * 24.0)
        # A tube's bore is its own: fused with the plate it goes through, the plate stays whole within it.
        self._passes(*_part(_size(b), "tube"), plate + (rod - math.pi * 2.25) * 24.0)
        # A cone 6 mm across at its foot, 2 at its top 20 mm up: 12 mm behind, 8.4 mm across.
        self._passes(*_part(_size(b), "cone"))

    def test_three_rods_crossing_at_their_centres(self) -> None:
        # The first along z from 0 to 30; the others centred on the origin, each half out of the first's end.
        self._passes(*_rods())

    def test_built_with_less_it_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        b = number_words(BRIEF)
        confirmed = _confirmed(*_part(_size(b)))
        b, less = _part(assumed("less", 10.0))
        built = build_plan(plan(_confirmed(b, less)))
        assert built.result is not None
        self.assertIsNotNone(Judge.of(confirmed.spec).first_failure(ViewProxy(BrepView(built.result.shape)), 1))


class TheGenerator(unittest.TestCase):
    SEED = 1088  # a post standing on the body's -z face, going on 30.739 mm behind it, through it and out of +z

    def test_draws_a_pin_through_a_plate_now_and_then(self) -> None:
        from forge_eval.generator import draft_of, generate

        case = generate(self.SEED)
        pins = [f for f in case.plan if f.second is not None]
        self.assertTrue(pins)
        found = draft_of(case.items)
        self.assertEqual(found["schema_version"], "1.14")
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

"""V2: the whole part turned (schema 1.12; V2-stage4b-0c.md 3.3, revision 17; frame.md, "The part turned").

- **Read and written**: the first body's ``orientation``, one to three
  turns about the part's axes; what isn't one is a fault (below 1.12, on a
  body standing on a face, a turn of nothing or past a whole turn, two in a
  row about one axis, four).
- **Said**: the words and the views say how it is turned, and where its
  own top then points.
- **A dome the brief has sit another way** is drafted turned so, or it is a
  fault: right, up and sideways read, the wrong way said.
- **Built and judged**: made as drafted, then turned; the judge asks each
  view moved back, and the brief's limits of the part as turned. A dome
  flat side to the right, a bar tilted 45 degrees with a hole through it,
  a hollow dome flat side up; the part made upright, or turned 8 degrees
  more, fails; a limit is of the part as turned.
- **The preview** finds how deep a cut through the next face goes on the
  part as drafted.
- **The generator** turns the part now and then: its brief says so, its
  draft is 1.12, its truth is graded moved back, and its mutants move an
  angle and change an axis.
- **The second kernel** is held to the part as drafted, the turns left
  out of both.
- **Two drafts turned otherwise** are a difference the person is asked.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forge_roles.spec_writer import read_answer
from forge_spec import number_words
from forge_spec.checks import check_draft
from forge_spec.draft import read_draft
from forge_spec.wire import to_wire
from v2_drafts import cite, draft, made_of, mm, said
from v2_occ import needs_occ

DOME = "A PLA dome 40 mm in diameter, sitting flat side to the right."
BAR = "A 60 x 10 x 10 mm PLA bar with a 4 mm hole through its top, rotated 45 degrees about its width axis."


def _turn(b: Any, about: str, degrees: float, about_words: str | None = None,
          angle_words: str | None = None) -> dict[str, Any]:  # fmt: skip
    """One turn: its axis and its angle, cited where the brief says them, else assumed."""
    return {"about": {"choose": about, "from": said(b, about_words) if about_words else {"assumed": "a test's turn"}},
            "angle": ({"value": degrees, "unit": "deg", "from": said(b, angle_words)} if angle_words
                      else {"value": degrees, "unit": "deg", "from": {"assumed": "a test's turn"}})}  # fmt: skip


def _dome(degrees: float | None = -90.0, about: str = "y", brief: str = DOME, *, hollow: bool = False) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    b = number_words(brief)
    dome: dict[str, Any] = {"id": "dome", "kind": "sphere", "words": cite(b, "dome"),
                            "diameter": mm(b, 40, "40 mm in diameter"),
                            "portion": {"choose": "upper_half", "from": said(b, "dome")}}  # fmt: skip
    if degrees is not None:
        dome["orientation"] = {"turns": [_turn(b, about, degrees)]}
    items = [dome]
    if hollow:
        items.append({"id": "wall", "kind": "shell", "words": cite(b, "hollow"), "of": "dome",
                      "thickness": mm(b, 3, "3 mm walls"),
                      "open": {"faces": [], "from": said(b, "hollow")}})  # fmt: skip
    return b, draft("dome", items, material=made_of(b, "PLA"))


def _bar(degrees: float | None = None) -> tuple[Any, dict[str, Any]]:
    """The bar the brief says, turned 45 degrees as it says; or, for ``degrees``, a bar the brief doesn't say turned,
    turned that much (None: not at all)."""
    b = number_words(BAR if degrees is None else BAR.split(", rotated")[0] + ".")
    bar: dict[str, Any] = {"id": "bar", "kind": "block", "words": cite(b, "bar"), "length": mm(b, 60, "60"),
                           "width": mm(b, 10, "10", 1), "height": mm(b, 10, "10 mm", 1)}  # fmt: skip
    if degrees is None:
        bar["orientation"] = {"turns": [_turn(b, "y", 45.0, "width axis", "45 degrees")]}
    elif degrees:
        bar["orientation"] = {"turns": [_turn(b, "y", degrees)]}
    return b, draft("bar", [bar,
        {"id": "hole", "kind": "hole", "words": cite(b, "hole through its top"), "on": {"item": "bar", "face": "+z"},
         "diameter": mm(b, 4, "4 mm"), "depth": {"through": True, "from": said(b, "through")}},
    ], material=made_of(b, "PLA"))  # fmt: skip


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(p.kind, p.at, p.message) for p in check_draft(b, read_answer(copy.deepcopy(d))).problems]


class ReadAndWritten(unittest.TestCase):
    def test_round_trip(self) -> None:
        b, d = _bar()
        d["items"][0]["orientation"]["turns"].append(_turn(b, "z", 30.0))
        spec, problems = read_draft(copy.deepcopy(d))
        self.assertEqual(problems.faults, [])
        assert spec is not None
        again = to_wire(spec)["items"][0]["orientation"]
        self.assertEqual([(t["about"]["choose"], t["angle"]["value"]) for t in again["turns"]], [("y", 45.0), ("z", 30.0)])
        self.assertEqual(read_draft(to_wire(spec))[0], spec)

    def test_what_is_a_fault(self) -> None:
        b, d = _bar()

        def faults(change: Any) -> list[str]:
            changed = copy.deepcopy(d)
            change(changed)
            return [f"{p.at}: {p.message}" for p in read_draft(changed)[1].faults]

        turns = "/items/0/orientation/turns"
        self.assertIn('/items/0/orientation: the part turned is schema 1.12\'s: give the draft\'s "schema_version": '
                      '"1.12"', faults(lambda x: x.update(schema_version="1.11")))  # fmt: skip
        for degrees in (0.0, 360.0, -400.0):
            with self.subTest(degrees=degrees):
                found = faults(lambda x, a=degrees: x["items"][0]["orientation"]["turns"][0]["angle"].update(value=a))
                self.assertTrue(any(f.startswith(f"{turns}/0/angle") for f in found), found)
        twice = faults(lambda x: x["items"][0]["orientation"]["turns"].append(_turn(b, "y", 10.0)))
        self.assertIn(f"{turns}/1/about: two turns in a row about y: give them as one, by the angle they come to", twice)
        four = faults(lambda x: x["items"][0]["orientation"]["turns"].extend(
            [_turn(b, "x", 10.0), _turn(b, "z", 10.0), _turn(b, "x", 10.0)]))
        self.assertIn(f"{turns}: one to 3 turns, each about one of the part's axes", four)
        bad_axis = faults(lambda x: x["items"][0]["orientation"]["turns"][0]["about"].update(choose="w"))
        self.assertTrue(any(f.startswith(f"{turns}/0/about/choose") for f in bad_axis), bad_axis)
        # Standing on a face, a body turns and leans there.
        standing = copy.deepcopy(d)
        standing["items"][1] = {"id": "peg", "kind": "cylinder", "words": cite(b, "hole"), "diameter": mm(b, 4, "4 mm"),
                                "length": mm(b, 10, "10", 1), "on": {"item": "bar", "face": "+z"},
                                "orientation": {"turns": [_turn(b, "x", 90.0)]}}  # fmt: skip
        self.assertIn("/items/1/orientation: a cylinder's orientation applies only when it has no on: standing on a "
                      "face, an item turns and leans there (place.turn, tilt)",
                      [f"{p.at}: {p.message}" for p in read_draft(standing)[1].faults])  # fmt: skip

    def test_said_in_words_and_under_the_views(self) -> None:
        from forge_spec.render import render
        from forge_spec.render_views import render_views

        b, d = _bar()
        report = check_draft(b, read_answer(d))
        self.assertIn("at the origin; the whole part, as drafted here, is then turned 45 deg about Y  [exact]",
                      render(report, b).text())  # fmt: skip
        words = [w.text for w in render_views(report).words if w.item == "bar"]
        self.assertEqual(words, ["The views draw the part as drafted; it is then turned 45 degrees about y"])
        b, d = _dome()
        words = [w.text for w in render_views(check_draft(b, read_answer(d))).words]
        self.assertEqual(words, ["The views draw the part as drafted; it is then turned -90 degrees about y: its own "
                                 "+z points along -x"])  # fmt: skip


class ADomeTheBriefHasSitAnotherWay(unittest.TestCase):
    def test_turned_so(self) -> None:
        self.assertEqual(_problems(*_dome()), [])
        self.assertEqual(_problems(*_dome(180.0, "x", DOME.replace("to the right", "up"))), [])
        for degrees, about in ((90.0, "y"), (-90.0, "y"), (90.0, "x"), (-90.0, "x")):
            with self.subTest(degrees=degrees, about=about):
                self.assertEqual(_problems(*_dome(degrees, about, DOME.replace("to the right", "sideways"))), [])

    def test_or_a_fault(self) -> None:
        self.assertIn(("fault", "/items/0/orientation", "turned so, dome's flat side faces -x; the brief has it sit "
                       "'flat side to the right' (+x)"), _problems(*_dome(90.0)))  # fmt: skip
        self.assertIn(("fault", "/items/0", "dome's flat side faces down as drafted, and the brief has it sit 'flat "
                       "side to the right': turn the part so (its orientation), or say in unable that Forge can't"),
                      _problems(*_dome(None)))  # fmt: skip
        self.assertIn(("fault", "/items/0/orientation", "turned so, dome's flat side faces +x; the brief has it sit "
                       "'flat side down' (-z)"), _problems(*_dome(-90.0, "y", DOME.replace("to the right", "down"))))  # fmt: skip


def _built(b: Any, d: dict[str, Any]) -> tuple[Any, Any]:
    from forge_checks.judge import Judge
    from forge_occ.planned import build_plan
    from forge_plan import plan
    from forge_spec.lock import lock

    confirmed = lock(check_draft(b, read_answer(copy.deepcopy(d))), b, by="draft", strict=False)
    built = build_plan(plan(confirmed))
    assert built.result is not None
    return Judge.of(confirmed.spec), built.result.shape


def _held(judge: Any, shape: Any) -> dict[str, list[str]]:
    """What holds the part on its B-rep and on its STL, written and read back as forge build writes them."""
    from forge_checks.mesh import Mesh
    from forge_checks.readers import read_stl
    from forge_checks.view import ViewProxy
    from forge_cli.build import export_tolerance
    from forge_occ.export import check_mesh_file, file_view, mesh_part, stl_bytes
    from forge_occ.view import BrepView

    tolerance = export_tolerance(judge.suite, judge.as_turned)
    meshed = mesh_part(shape, tolerance)
    data = stl_bytes(meshed.mesh)
    check_mesh_file(data, shape, meshed, tolerance)
    stl = ViewProxy(file_view(Mesh.from_triangles(read_stl(data).triangles), tolerance))
    found = {"B-rep": judge.view(ViewProxy(BrepView(shape)), "B-rep", 1), "STL": judge.view(stl, "STL", 1)}
    return {name: [f"{h.detector}: {h.what}" for h in judged.held] for name, judged in found.items()}


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_a_dome_flat_side_to_the_right(self) -> None:
        from forge_occ.view import BrepView

        judge, shape = _built(*_dome())
        self.assertEqual(_held(judge, shape), {"B-rep": [], "STL": []})
        box = BrepView(shape).bounds()
        # Its flat face at x = 0, facing +x; its top 20 mm along -x.
        self.assertAlmostEqual(box.hi[0], 0.0, delta=1e-5)
        self.assertAlmostEqual(box.lo[0], -20.0, delta=1e-5)

    def test_a_bar_tilted_with_a_hole_through_it(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        judge, shape = _built(*_bar())
        self.assertEqual(_held(judge, shape), {"B-rep": [], "STL": []})
        # Made upright, or turned 8 degrees more, it fails.
        _, upright = _built(*_bar(0.0))
        self.assertIsNotNone(judge.first_failure(ViewProxy(BrepView(upright)), 1))
        _, more = _built(*_bar(53.0))
        self.assertIsNotNone(judge.first_failure(ViewProxy(BrepView(more)), 1))

    def test_a_hollow_dome_flat_side_up(self) -> None:
        brief = "A hollow PLA dome 40 mm in diameter with 3 mm walls, sitting flat side up."
        judge, shape = _built(*_dome(180.0, "x", brief, hollow=True))
        self.assertEqual(_held(judge, shape), {"B-rep": [], "STL": []})

    def test_a_limit_is_of_the_part_as_turned(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        for most, verdict in ((50.0, "pass"), (45.0, "fail")):  # 49.5 mm tall turned; 10 mm as drafted
            with self.subTest(most=most):
                brief = BAR + f" The part is at most {most:g} mm tall."
                b, d = _bar()
                b = number_words(brief)  # the bar's words are numbered as before: the limit's sentence is after them
                d["requirements"]["limits"] = [{"of": {"choose": "z", "from": said(b, "tall")},
                                                "at_most": mm(b, most, f"{most:g} mm tall")}]  # fmt: skip
                judge, shape = _built(b, d)
                judged = judge.view(ViewProxy(BrepView(shape)), "B-rep", 1)
                self.assertEqual(judged.limits[0].verdict.value, verdict)

    def test_the_plan_turns_the_whole_part_last(self) -> None:
        from forge_plan import plan
        from forge_spec.lock import lock

        b, d = _bar()
        steps = plan(lock(check_draft(b, read_answer(d)), b, by="draft", strict=False)).written().chain.steps
        self.assertEqual((steps[-1]["id"], steps[-1]["op"]), ("bar.part_turned.0", "transform"))


@needs_occ
class ThePreview(unittest.TestCase):
    def test_finds_how_deep_on_the_part_as_drafted(self) -> None:
        from forge_occ.resolve import resolve_draft

        b, d = _bar()
        d["items"][1]["depth"] = {"through_next": True, "from": said(b, "through")}
        found = resolve_draft(d).draft["items"][1]["depth"]["reaches"]
        self.assertAlmostEqual(found, 10.0, places=5)


class TheGenerator(unittest.TestCase):
    def test_turns_the_part_now_and_then(self) -> None:
        from forge_eval.generator import draft_of, generate, mutants

        case = generate(15)
        self.assertEqual(case.plan[0].turns, (("y", 90.0),))
        self.assertIn("the whole part then turned 90 degrees about y", case.brief)
        # 1.16: the seed also crosses its body with a bar at its own place (1.13, test_v2_plan_at), and starts a hole
        # out of its face (test_v2_plan_start).
        self.assertEqual(draft_of(case.items)["schema_version"], "1.16")
        assert case.truth is not None and case.truth.turned is not None
        self.assertEqual(case.truth.turned, ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
        report = check_draft(number_words(case.brief), read_answer(draft_of(case.items)))
        self.assertEqual([p.message for p in report.problems if p.kind != "note"], [])
        leaves = {leaf for (item, leaf), _ in mutants(case) if item == case.plan[0].id}
        self.assertTrue({"orientation.turns.0.angle", "orientation.turns.0.about"} <= leaves, leaves)
        # A seed the stream doesn't turn is as it was drawn.
        self.assertEqual(generate(16).plan[0].turns, ())

    @needs_occ
    def test_its_part_graded_moved_back(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_eval.generator import draft_of, generate
        from forge_eval.grade import grade
        from forge_occ.resolve import resolve_draft
        from forge_occ.view import BrepView

        case = generate(15)
        b = number_words(case.brief)
        judge, shape = _built(b, resolve_draft(draft_of(case.items)).draft)
        assert case.truth is not None
        self.assertEqual(grade(case.truth, ViewProxy(BrepView(shape))).problems(), [])
        self.assertEqual(judge.first_failure(ViewProxy(BrepView(shape)), 1), None)


@needs_occ
class TheSecondKernel(unittest.TestCase):
    def test_holds_the_part_as_drafted(self) -> None:
        # A rigid turn changes neither kernel's part; the implicit kernel's grid runs along the part's axes, and a
        # pocket's edge turned 68.5 degrees put one point of 66,392 on its other side (generated part 7080): forge
        # build holds the two together on the part as drafted.
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan
        from forge_spec.lock import lock

        b, d = _bar()
        planned = plan(lock(check_draft(b, read_answer(d)), b, by="draft", strict=False))
        built = build_plan(planned)
        assert built.result is not None
        upright = planned.upright()
        self.assertTrue(planned.turns)
        self.assertEqual(upright.turns, ())
        self.assertIn("part_turned", planned.document(built.choice).to_json())
        self.assertNotIn("part_turned", upright.document(built.choice).to_json())
        self.assertTrue(agree(upright.document(built.choice), "part").holds)


class TwoDraftsTurnedOtherwise(unittest.TestCase):
    def test_are_asked_about(self) -> None:
        from forge_spec.compare import differences

        b, d = _bar()
        one = check_draft(b, read_answer(d))
        self.assertEqual(differences(one, check_draft(b, read_answer(copy.deepcopy(d)))), ())
        other = copy.deepcopy(d)
        other["items"][0]["orientation"]["turns"][0] = _turn(b, "y", 30.0, "width axis")
        found = differences(one, check_draft(b, read_answer(other)))
        self.assertIn("the part is turned 45 degrees about y here, turned 30 degrees about y in the second draft",
                      [f.message for f in found])  # fmt: skip


if __name__ == "__main__":
    unittest.main()

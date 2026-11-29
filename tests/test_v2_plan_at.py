"""V2: a body at its own place (schema 1.13; V2-stage4b-0c.md 3.3, revision 18; frame.md, "A body at its own place").

- **Read and written**: a body other than the first may take ``at``, its
  own origin's point in the part as drafted, signed, an axis not given 0
  (assumed, and said so); what isn't one is a fault (below 1.13, on the
  first body, with an ``on``, a body with neither).
- **Said**: the words and the views say where it is and how it is turned.
  A dome at its own place the brief has sit another way is turned so, or
  it is a fault.
- **Placed**: it must meet what is made before it, or the part can't be
  made; a cut made before it where it is would be filled, and one over
  whose mouth, or where it comes out, it is would be closed: each is asked
  about. A cut made after it, where it is, goes through it.
- **Built and judged**: a plus sign's second bar turned a quarter turn, or
  30 degrees, with a hole on its own face; balls in a row, one of them a
  millimetre out failing; a rod through a plate, cross-drilled by its
  hole.
- **Two drafts placing it otherwise** are a difference the person is asked.
- **The generator** crosses its first body now and then with a block or a
  rod at its own place: its brief says so, its draft is 1.13, its part is
  graded and judged, and its mutants move its point.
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
from forge_spec.draft import At, read_draft
from forge_spec.wire import to_wire
from v2_drafts import cite, draft, made_of, mm, said
from v2_occ import needs_occ

PLUS = ("A PLA plus sign: two bars 60 mm long, 10 mm wide and 10 mm thick crossing at their middles, a 4 mm hole "
        "through the second bar 20 mm from its middle.")  # fmt: skip
BALLS = "Three 20 mm PLA balls in a row, fused into one piece, each 15 mm higher than the ball before it."
APART = "Two 20 mm PLA balls, fused into one piece, the second 40 mm higher than the first."
PLATE = ("A 40 mm square PLA plate 10 mm thick with a 4 mm hole through its middle, and a 6 mm rod 60 mm long fused "
         "upright through the hole, 20 mm of it below the plate.")  # fmt: skip


def _assumed(value: float, unit: str = "mm") -> dict[str, Any]:
    return {"value": value, "unit": unit, "from": {"assumed": "a test's place"}}


def _plus(degrees: float = 90.0, *, hole: bool = True) -> tuple[Any, dict[str, Any]]:
    """Two bars crossing at their middles, the second at its own place turned ``degrees`` about z, a hole through it."""
    b = number_words(PLUS)

    def bar(id_: str) -> dict[str, Any]:
        return {"id": id_, "kind": "block", "words": cite(b, "two bars"), "length": mm(b, 60, "60 mm long"),
                "width": mm(b, 10, "10 mm wide"), "height": mm(b, 10, "10 mm thick")}  # fmt: skip

    second = bar("bar2")
    second["at"] = {}
    second["orientation"] = {"turns": [{"about": {"choose": "z", "from": {"assumed": "crossing: square to the first"}},
                                        "angle": _assumed(degrees, "deg")}]}  # fmt: skip
    items = [bar("bar1"), second]
    if hole:
        items.append({"id": "hole", "kind": "hole", "words": cite(b, "a 4 mm hole through the second bar 20 mm from its middle"),
                      "diameter": mm(b, 4, "4 mm hole"), "depth": {"through": True, "from": said(b, "through the second bar")},
                      "on": {"item": "bar2", "face": "+z"},
                      "place": {"u": {"offset": mm(b, 20, "20 mm from its middle")},
                                "v": {"centred": {"assumed": "on its middle line"}}}})  # fmt: skip
    return b, draft("plus", items, material=made_of(b, "PLA"))


def _balls(z2: float = 15.0, z3: float = 30.0) -> tuple[Any, dict[str, Any]]:
    """Three balls up z, the second and third each at its own place, as the brief says (else assumed)."""
    b = number_words(BALLS)

    def ball(i: int) -> dict[str, Any]:
        return {"id": f"ball{i}", "kind": "sphere", "words": cite(b, "Three 20 mm PLA balls"),
                "diameter": mm(b, 20, "20 mm"), "portion": {"choose": "whole", "from": said(b, "balls")}}  # fmt: skip

    first, second, third = ball(1), ball(2), ball(3)
    first["words"] = sorted({*first["words"], *cite(b, "fused into one piece")})
    second["at"] = {"z": mm(b, 15, "15 mm higher") if z2 == 15.0 else _assumed(z2)}
    third["at"] = {"z": ({"value": 30.0, "unit": "mm", "from": {"formula": "2 * 15 mm", "words": cite(b, "15 mm higher")}}
                         if z3 == 30.0 else _assumed(z3))}  # fmt: skip
    return b, draft("balls", [first, second, third], material=made_of(b, "PLA"))


def _apart() -> tuple[Any, dict[str, Any]]:
    """Two balls the brief puts apart: the second's own place meets nothing."""
    b = number_words(APART)

    def ball(i: int) -> dict[str, Any]:
        return {"id": f"ball{i}", "kind": "sphere", "words": cite(b, "Two 20 mm PLA balls"),
                "diameter": mm(b, 20, "20 mm"), "portion": {"choose": "whole", "from": said(b, "balls")}}  # fmt: skip

    first, second = ball(1), ball(2)
    first["words"] = sorted({*first["words"], *cite(b, "fused into one piece")})
    second["at"] = {"z": mm(b, 40, "40 mm higher")}
    return b, draft("balls", [first, second], material=made_of(b, "PLA"))


def _plate(rod_first: bool = False, x: float = 0.0, z: float = -20.0, *, across: bool = False) -> tuple[Any, dict[str, Any]]:
    """A plate with a hole through its middle, and a rod at its own place crossing it, upright through the hole as the
    brief says (else assumed), or ``across`` the plate through its middle: made after the hole, or before."""
    if across:
        return _across(rod_first)
    b = number_words(PLATE)
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 40 mm square PLA plate 10 mm thick"),
             "length": mm(b, 40, "40 mm square"), "width": mm(b, 40, "40 mm square"), "height": mm(b, 10, "10 mm thick")}
    hole = {"id": "hole", "kind": "hole", "words": cite(b, "a 4 mm hole through its middle"), "diameter": mm(b, 4, "4 mm hole"),
            "depth": {"through": True, "from": said(b, "through its middle")}, "on": {"item": "plate", "face": "+z"},
            "place": {"x": {"centred": {"assumed": "its middle"}}, "y": {"centred": {"assumed": "its middle"}}}}
    rod = {"id": "rod", "kind": "cylinder", "words": cite(b, "a 6 mm rod 60 mm long fused upright through the hole"),
           "diameter": mm(b, 6, "6 mm rod"), "length": mm(b, 60, "60 mm long"),
           "at": {**({"x": _assumed(x)} if x else {}),
                  "z": ({"value": -20.0, "unit": "mm", "from": {"formula": "-20 mm", "words": cite(b, "20 mm of it below")}}
                        if z == -20.0 else _assumed(z))},
           "axis": {"choose": "z", "from": said(b, "upright")}}  # fmt: skip
    return b, draft("plate", [plate, rod, hole] if rod_first else [plate, hole, rod], material=made_of(b, "PLA"))  # fmt: skip


ACROSS = ("A 40 mm square PLA plate 10 mm thick with a 4 mm hole through its middle, and a 6 mm rod 60 mm long fused "
          "lying across it through the middle of its thickness, as long either side of it.")  # fmt: skip


def _across(rod_first: bool) -> tuple[Any, dict[str, Any]]:
    """The plate, and a rod lying along x through the middle of its thickness: cross-drilled by the hole made after it."""
    b = number_words(ACROSS)
    plate = {"id": "plate", "kind": "block", "words": cite(b, "A 40 mm square PLA plate 10 mm thick"),
             "length": mm(b, 40, "40 mm square"), "width": mm(b, 40, "40 mm square"), "height": mm(b, 10, "10 mm thick")}
    hole = {"id": "hole", "kind": "hole", "words": cite(b, "a 4 mm hole through its middle"), "diameter": mm(b, 4, "4 mm hole"),
            "depth": {"through": True, "from": said(b, "through its middle")}, "on": {"item": "plate", "face": "+z"},
            "place": {"x": {"centred": {"assumed": "its middle"}}, "y": {"centred": {"assumed": "its middle"}}}}
    rod = {"id": "rod", "kind": "cylinder", "words": cite(b, "a 6 mm rod 60 mm long fused lying across it"),
           "diameter": mm(b, 6, "6 mm rod"), "length": mm(b, 60, "60 mm long"),
           "at": {"x": {"value": -30.0, "unit": "mm", "from": {"formula": "-60 mm / 2", "words": cite(b, "60 mm long")
                                                                + cite(b, "as long either side of it")}},
                  "z": {"value": 5.0, "unit": "mm", "from": {"formula": "10 mm / 2", "words": cite(b, "10 mm thick")
                                                              + cite(b, "through the middle of its thickness")}}},
           "axis": {"choose": "x", "from": said(b, "lying across it")}}  # fmt: skip
    return b, draft("plate", [plate, rod, hole] if rod_first else [plate, hole, rod], material=made_of(b, "PLA"))  # fmt: skip


ASSUMED = " (it rests on an assumed value: choose one that fits)"


def _problems(b: Any, d: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(p.kind, p.at, p.message) for p in check_draft(b, read_answer(copy.deepcopy(d))).problems]


class ReadAndWritten(unittest.TestCase):
    def test_round_trip(self) -> None:
        _, d = _balls()
        spec, problems = read_draft(copy.deepcopy(d))
        self.assertEqual(problems.faults, [])
        assert spec is not None
        found = spec.items[1].get("at")
        assert isinstance(found, At)
        self.assertEqual([(axis, None if v is None else v.made_in("mm")) for axis, v in found.axes()],
                         [("x", None), ("y", None), ("z", 15.0)])  # fmt: skip
        self.assertEqual(to_wire(spec)["items"][1]["at"]["z"]["value"], 15.0)
        self.assertEqual(read_draft(to_wire(spec))[0], spec)
        # At the origin: every axis 0.
        _, d = _plus()
        spec, problems = read_draft(copy.deepcopy(d))
        self.assertEqual(problems.faults, [])
        assert spec is not None
        self.assertEqual(read_draft(to_wire(spec))[0], spec)

    def test_what_is_a_fault(self) -> None:
        _, d = _balls()

        def faults(change: Any) -> list[str]:
            changed = copy.deepcopy(d)
            change(changed)
            return [f"{p.at}: {p.message}" for p in read_draft(changed)[1].faults]

        self.assertIn('/items/1/at: a body at its own place is schema 1.13\'s: give the draft\'s "schema_version": '
                      '"1.13"', faults(lambda x: x.update(schema_version="1.12")))  # fmt: skip
        self.assertTrue(any(f.startswith("/items/1/at") for f in faults(
            lambda x: x["items"][1].update(on={"item": "ball1", "face": "surface"}))))
        self.assertTrue(any(f.startswith("/items/1/at") for f in faults(lambda x: x["items"][1]["at"].update(w=_assumed(1)))))

    def test_where_the_solver_says_it_is_a_fault(self) -> None:
        b, d = _balls()
        first = copy.deepcopy(d)
        first["items"][0]["at"] = {"z": _assumed(5)}
        self.assertIn(("fault", "/items/0/at", "ball1 is the first body, which sits on the origin: leave out its at"),
                      _problems(b, first))  # fmt: skip
        neither = copy.deepcopy(d)
        del neither["items"][2]["at"]
        self.assertIn(("fault", "/items/2/on", "only the first body sits on the origin; say what ball3 stands on, or "
                                               "where it is (at)"), _problems(b, neither))  # fmt: skip

    def test_an_axis_not_given_is_assumed_and_said(self) -> None:
        b, d = _balls()
        report = check_draft(b, read_answer(copy.deepcopy(d)))
        self.assertEqual([p.message for p in report.problems], [])
        said_ = [a.message for a in report.assumptions]
        for item in ("ball2", "ball3"):
            for axis in ("x", "y"):
                self.assertIn(f"{item} is at 0 along {axis}; the brief doesn't say", said_)


class Said(unittest.TestCase):
    def test_in_the_words_and_the_views(self) -> None:
        from forge_spec.render import render
        from forge_spec.render_views import render_views

        b, d = _balls()
        report = check_draft(b, read_answer(d))
        text = render(report, b).text()
        self.assertIn("Ball ball2 (whole): Ø20 mm, its lowest point at x 0 (assumed), y 0 (assumed), z 15 mm, fused with "
                      "what is there", text)  # fmt: skip
        self.assertIn("at", render_views(report).shown("ball2"))
        b, d = _plus(hole=False)
        text = render(check_draft(b, read_answer(d)), b).text()
        self.assertIn("at its own place, its origin at x 0 (assumed), y 0 (assumed), z 0 (assumed), turned 90 deg "
                      "(assumed) about Z (assumed) about that point, fused with what is there", text)  # fmt: skip

    def test_the_writer_is_told(self) -> None:
        from forge_spec.guide import instructions

        said_ = instructions()
        self.assertIn("A body other than the first may stand at its own place instead of on a face", said_)
        self.assertIn("A plus sign's second bar is at {}, turned", said_)


class Placed(unittest.TestCase):
    def test_it_must_meet_what_is_made_before_it(self) -> None:
        self.assertIn(("cant", "/items/1/at", "ball2 meets nothing made before it where it is: the part would come apart"),
                      _problems(*_apart()))  # fmt: skip
        # Where the writer assumed its place, the writer places it again.
        self.assertIn(("fault", "/items/2/at", "ball3 meets nothing made before it where it is: the part would come apart"
                       + ASSUMED), _problems(*_balls(z3=60.0)))  # fmt: skip

    def test_filling_or_closing_a_cut_is_asked(self) -> None:
        b, d = _plate()
        self.assertEqual([(k, m) for k, _, m in _problems(b, d)],
                         [("question", "rod copy 1, at its own place and made after hole, fills where hole copy 1 is "
                                       "cut: should hole be made after it (and cut it too), or rod stand clear of it?")])  # fmt: skip
        # Made before it, upright through the plate: the hole is cut through the plate's material only, the rod above
        # and below it left whole over its mouth and where it comes out.
        self.assertEqual([(k, m) for k, _, m in _problems(*_plate(rod_first=True))],
                         [("question", "rod copy 1, at its own place, covers the mouth of hole copy 1, closing it: "
                                       "should rod stand clear of it, or hole be cut into rod's own face?")])  # fmt: skip
        b, d = _plate(rod_first=True, z=-50.0)  # its top flush with the plate's; assumed, the writer's to place again
        self.assertEqual([(k, m) for k, _, m in _problems(b, d) if not m.endswith("nothing in the spec uses it")],
                         [("fault", "rod copy 1, at its own place, covers where hole copy 1 comes out, closing it: "
                                    "should rod stand clear of it, or hole go through everything, made after it?"
                                    + ASSUMED)])  # fmt: skip
        # Clear of it, or made before it and within the plate (the hole is cut through it), nothing is asked.
        self.assertEqual(_problems(*_plate(x=12.0)), [])
        self.assertEqual(_problems(*_plate(rod_first=True, across=True)), [])


DOME = "A 40 mm PLA block 10 mm thick. A 20 mm dome on its end, sitting flat side to the right."


class ADomeTheBriefHasSitAnotherWay(unittest.TestCase):
    def test_is_turned_so_at_its_own_place_or_a_fault(self) -> None:
        b = number_words(DOME)
        block = {"id": "block", "kind": "block", "words": cite(b, "A 40 mm PLA block 10 mm thick"),
                 "length": mm(b, 40, "40 mm"), "width": mm(b, 40, "40 mm"), "height": mm(b, 10, "10 mm thick")}

        def found(degrees: float | None) -> list[tuple[str, str, str]]:
            dome: dict[str, Any] = {"id": "dome", "kind": "sphere",
                                    "words": cite(b, "A 20 mm dome on its end sitting flat side to the right"),
                                    "diameter": mm(b, 20, "20 mm dome"),
                                    "portion": {"choose": "upper_half", "from": said(b, "dome")},
                                    "at": {"x": _assumed(20), "z": _assumed(5)}}  # fmt: skip
            if degrees is not None:
                dome["orientation"] = {"turns": [{"about": {"choose": "y", "from": {"assumed": "a test's turn"}},
                                                  "angle": _assumed(degrees, "deg")}]}  # fmt: skip
            return [p for p in _problems(b, draft("p", [block, dome], material=made_of(b, "PLA")))
                    if p[0] != "assumption"]  # fmt: skip

        self.assertEqual(found(-90.0), [])
        self.assertEqual(found(None), [("fault", "/items/1", "dome's flat side faces down as drafted, and the brief has "
                                        "it sit 'flat side to the right': turn it so (its orientation), or say in "
                                        "unable that Forge can't")])  # fmt: skip
        self.assertEqual(found(90.0), [("fault", "/items/1/orientation", "turned so, dome's flat side faces -x; the "
                                        "brief has it sit 'flat side to the right' (+x)")])  # fmt: skip


def _built(b: Any, d: dict[str, Any]) -> tuple[Any, Any]:
    from forge_checks.judge import Judge
    from forge_occ.planned import build_plan
    from forge_plan import plan
    from forge_spec.lock import lock

    confirmed = lock(check_draft(b, read_answer(copy.deepcopy(d))), b, by="draft", strict=False)
    built = build_plan(plan(confirmed))
    assert built.result is not None, built.gap
    return Judge.of(confirmed.spec), built.result.shape


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def _passes(self, b: Any, d: dict[str, Any], volume: float) -> Any:
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        judge, shape = _built(b, d)
        view = BrepView(shape)
        found = view.volume()
        self.assertAlmostEqual((found.lo + found.hi) / 2, volume, delta=0.05)
        self.assertEqual(judge.unchecked, ())
        self.assertEqual(judge.view(ViewProxy(view), "B-rep", 1).held, ())
        return judge

    def test_a_plus_sign_with_a_hole_through_its_second_bar(self) -> None:
        import math

        hole = math.pi * 4 * 10
        self._passes(*_plus(), 2 * 6000 - 1000 - hole)
        self._passes(*_plus(30.0), 2 * 6000 - 10 * 10 * 10 / 0.5 - hole)  # crossing at 30 degrees: a rhombus 200 mm2

    def test_balls_in_a_row_and_one_a_millimetre_out(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_occ.view import BrepView

        judge = self._passes(*_balls(), 11846.4)
        _, shape = _built(*_balls(z2=16.0))
        self.assertIsNotNone(judge.first_failure(ViewProxy(BrepView(shape)), 1))

    def test_a_rod_made_before_the_hole_is_cut_through_too(self) -> None:
        import math

        # A rod along x through the plate's middle, cross-drilled by the hole.
        self._passes(*_plate(rod_first=True, across=True),
                     16000 + math.pi * 9 * (60 - 40) - math.pi * 4 * 10)


class TwoDraftsPlacingItOtherwise(unittest.TestCase):
    def test_are_asked_about(self) -> None:
        from forge_spec.compare import differences

        one = check_draft(*_with_answer(*_balls()))
        self.assertEqual(differences(one, check_draft(*_with_answer(*_balls()))), ())
        found = differences(one, check_draft(*_with_answer(*_balls(z2=16.0))))
        self.assertEqual([(f.at, f.message) for f in found],
                         [("/items/1", "ball2 sits elsewhere, or points another way, in the second draft: check where "
                                       "the brief puts it")])  # fmt: skip


def _with_answer(b: Any, d: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    return b, read_answer(d)


class TheGenerator(unittest.TestCase):
    SEED = 66  # a block crossed by a rod upright at its own place

    def test_crosses_its_first_body_now_and_then(self) -> None:
        from forge_eval.generator import draft_of, generate, mutants

        case = generate(self.SEED)
        crossing = [f for f in case.plan if f.at is not None]
        self.assertEqual(len(crossing), 1)
        self.assertEqual(crossing[0], case.plan[-1])  # made last, crossing the first body alone
        self.assertIn("crossing the body, its own origin (where it would sit as the first body) at x -4 mm, y -12 mm "
                      "and z 4 mm, fused to it", case.brief)  # fmt: skip
        self.assertEqual(draft_of(case.items)["schema_version"], "1.13")
        report = check_draft(number_words(case.brief), read_answer(draft_of(case.items)))
        self.assertEqual([p.message for p in report.problems if p.kind != "note"], [])
        leaves = {leaf for (item, leaf), _ in mutants(case) if item == crossing[0].id}
        self.assertTrue({"at.x", "at.y", "at.z"} <= leaves, leaves)
        # A seed the stream doesn't draw for is as it was drawn.
        self.assertEqual([f for f in generate(16).plan if f.at is not None], [])

    @needs_occ
    def test_its_part_graded_and_judged(self) -> None:
        from forge_checks.view import ViewProxy
        from forge_eval.generator import draft_of, generate
        from forge_eval.grade import grade
        from forge_occ.resolve import resolve_draft
        from forge_occ.view import BrepView

        for seed in (self.SEED, 15):  # upright; turned, in a part turned too
            with self.subTest(seed=seed):
                case = generate(seed)
                judge, shape = _built(number_words(case.brief), resolve_draft(draft_of(case.items)).draft)
                assert case.truth is not None
                self.assertEqual(grade(case.truth, ViewProxy(BrepView(shape))).problems(), [])
                self.assertEqual(judge.first_failure(ViewProxy(BrepView(shape)), 1), None)


if __name__ == "__main__":
    unittest.main()

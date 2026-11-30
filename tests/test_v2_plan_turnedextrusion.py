"""V2: an extrusion turned in its face's plane, or standing on a turned item's face (V2-stage4b-0c.md 3.5, revision 26,
item 7; place.md, "Turned in the face's plane"; extrusion.md).

An L (12 by 9, its arms 3 thick) pushed 5 mm out of a plate 8 thick, its point 10 mm along x from the plate's middle,
turned 30 degrees about it; a D (8 by 8, its round end an arc 4 across) turned -50 degrees at the plate's middle; the
L on a block 40 by 30 and 20 tall turned 30 degrees on the plate, on its top or its +x side, and turned 20 degrees
more there, or on a post leaning 20 degrees; the L turned 110 degrees, measured to its turned outline's edges. A hole 2 across goes into each L's far end where its arms meet (1.5 mm along each from its corner), or
right through it and what it stands on; a boss stands there.

- **Placed:** the solver and the judge each put each copy, and its far end,
  where the other does: the L's far end its outline turned with it, the
  middle of the box round it 6 and 4.5 mm along its turned axes from its
  point (the judge compared an outline's end on a turned item's side read
  from where it is upright against the solver's where it is moved to: it
  reads both where it is moved to).
- **Said:** a turn on an extrusion was a fault, and an extrusion on a
  turned face a later step; turned so that it runs off its face, it is
  asked about.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; turned a degree more, it fails it.
- **The generator draws it:** generated part 273 has a T turned 181.5
  degrees on its body's top, two holes in its far end; 365, a stadium
  turned 354.5 degrees on its body's -x side, an extrusion and a hole on
  its far end: the solver places each where the generator drew it.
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
from v2_drafts import assumed, draft
from v2_occ import needs_occ

BRIEF = number_words("A plate with an L or a D turned on it, or on a block turned on it, a hole or a boss on its end.")
MIDDLE = {"centred": {"assumed": "middle"}}
THROUGH = {"through": True, "from": {"assumed": "through"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _outline(start: list[float], *segments: dict[str, Any]) -> dict[str, Any]:
    return {"start": start, "segments": list(segments), "from": {"assumed": "so"}}


L = _outline([0.0, 0.0], {"line_to": [12.0, 0.0]}, {"line_to": [12.0, 3.0]}, {"line_to": [3.0, 3.0]},
             {"line_to": [3.0, 9.0]}, {"line_to": [0.0, 9.0]}, {"line_to": [0.0, 0.0]})  # fmt: skip
D = _outline([-5.0, -4.0], {"line_to": [3.0, -4.0]}, {"arc_to": [3.0, 4.0], "centre": [3.0, 0.0], "clockwise": False},
             {"line_to": [-5.0, 4.0]}, {"line_to": [-5.0, -4.0]})  # fmt: skip
PLATE = {"id": "plate", "kind": "block", "words": [0], "length": _a(100), "width": _a(60), "height": _a(8)}
TURNED = {"id": "k", "kind": "block", "words": [0], "length": _a(40), "width": _a(30), "height": _a(20),
          "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE, "turn": _a(30, "deg")}}  # fmt: skip


def _pushed(profile: dict[str, Any], on: str, face: str, place: dict[str, Any]) -> dict[str, Any]:
    return {"id": "r", "kind": "extrusion", "words": [0], "profile": profile, "length": _a(5),
            "on": {"item": on, "face": face}, "place": place}  # fmt: skip


def _on_end(kind: str = "hole", depth: dict[str, Any] | None = None, u: float = -4.5, v: float = -3.0) -> dict[str, Any]:
    # From the middle of the box round the L (6, 4.5 in its own coordinates): 1.5 mm along each arm from its corner.
    sizes = {"diameter": _a(2), "depth": depth or _a(4)} if kind == "hole" else {"diameter": _a(2.5), "height": _a(3)}
    return {"id": "h", "kind": kind, "words": [0], **sizes, "on": {"item": "r", "face": "+end"},
            "place": {"u": {"offset": _a(u)}, "v": {"offset": _a(v)}}}  # fmt: skip


def _part(*items: dict[str, Any]) -> dict[str, Any]:
    found = draft("p", [copy.deepcopy(PLATE), *copy.deepcopy(list(items))])
    found["schema_version"] = "1.16"
    return found


ON_PLATE = _pushed(L, "plate", "+z", {"x": {"offset": _a(10)}, "y": MIDDLE, "turn": _a(30, "deg")})
D_TURNED = _pushed(D, "plate", "+z", {"x": MIDDLE, "y": MIDDLE, "turn": _a(-50, "deg")})
ON_TOP = _pushed(L, "k", "+z", {"u": {"offset": _a(-4)}, "v": MIDDLE})
ON_TOP_TURNED = _pushed(L, "k", "+z", {"u": {"offset": _a(-4)}, "v": MIDDLE, "turn": _a(20, "deg")})
ON_SIDE = _pushed(L, "k", "+x", {"u": MIDDLE, "v": MIDDLE})
ON_SIDE_TURNED = _pushed(L, "k", "+x", {"u": MIDDLE, "v": MIDDLE, "turn": _a(20, "deg")})
LEANING = {"id": "k", "kind": "post", "words": [0], "length": _a(30), "width": _a(24), "height": _a(12),
           "on": {"item": "plate", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}, "tilt": _a(20, "deg"),
           "tilt_towards": {"choose": "+x", "from": {"assumed": "that way"}}}  # fmt: skip
ON_LEANING = _pushed(L, "k", "+z", {"u": {"offset": _a(-3)}, "v": MIDDLE, "turn": _a(20, "deg")})
#: Turned 110 degrees, 4 mm from the plate's -x side and 3 from its +y to its turned outline's farthest points.
TO_EDGES = _pushed(L, "plate", "+z", {"x": {"side": "-x", "distance": _a(4), "to": "edge"},
                                      "y": {"side": "+y", "distance": _a(3), "to": "edge"}, "turn": _a(110, "deg")})  # fmt: skip

CASES: dict[str, dict[str, Any]] = {
    "an L turned 30 degrees on the plate, a hole in its end": _part(ON_PLATE, _on_end()),
    "so, a hole right through": _part(ON_PLATE, _on_end(depth=THROUGH)),
    "so, a boss on its end": _part(ON_PLATE, _on_end("boss")),
    "a D turned -50 degrees, a hole right through": _part(D_TURNED, _on_end(depth=THROUGH, u=2.0, v=0.0)),
    "an L on a turned block's top, a hole right through": _part(TURNED, ON_TOP, _on_end(depth=THROUGH)),
    "an L turned 20 degrees there, a hole in its end": _part(TURNED, ON_TOP_TURNED, _on_end()),
    "an L on a turned block's side, a hole in its end": _part(TURNED, ON_SIDE, _on_end()),
    "an L turned 20 degrees there": _part(TURNED, ON_SIDE_TURNED),
    "an L turned 20 degrees on a leaning post's top, a hole in its end": _part(LEANING, ON_LEANING, _on_end()),
    "an L turned 110 degrees, measured to its edges": _part(TO_EDGES, _on_end()),
}


def _report(d: dict[str, Any]) -> Any:
    return check_draft(BRIEF, read_answer(copy.deepcopy(d)), strict=False)


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, d in CASES.items():
            with self.subTest(name):
                report = _report(d)
                self.assertEqual([p.message for p in report.problems], [])
                assert report.spec is not None
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_its_far_end_turned_with_it(self) -> None:
        # The middle of the box round the L, (6, 4.5) along its own axes, turned 30 degrees about its point (10, 0):
        # (10 + 6 cos 30 - 4.5 sin 30, 6 sin 30 + 4.5 cos 30), 5 mm up off the plate's top; the box round it turned,
        # its corners (12, 0) and (-4.5, 7.794) at its ends along x, (3, 9) at its far side along y.
        import math

        report = _report(CASES["an L turned 30 degrees on the plate, a hole in its end"])
        end = report.layout.faces[("r", 0)]["+end"]
        c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
        for got, want in zip(end.centre, (10 + 6 * c - 4.5 * s, 6 * s + 4.5 * c, 13.0), strict=True):
            self.assertAlmostEqual(got, want, places=9)
        self.assertEqual((end.turn, end.shape), (30.0, "profile"))
        (copy_,) = report.layout.instances["r"]
        assert copy_.lo is not None and copy_.hi is not None
        for got, want in zip((*copy_.lo, *copy_.hi), (10 - 9 * s, 0.0, 8.0, 10 + 12 * c, 3 * s + 9 * c, 13.0), strict=True):
            self.assertAlmostEqual(got, want, places=9)

    def test_measured_to_its_turned_edges(self) -> None:
        # Turned 110 degrees, the L reaches back along x to its corner (3, 9) turned, 3 cos 110 - 9 sin 110, and on along
        # y to its corner (12, 0) turned, 12 sin 110: its point 4 mm in from x = -50 by that, 3 mm in from y = 30 by this.
        import math

        report = _report(CASES["an L turned 110 degrees, measured to its edges"])
        (copy_,) = report.layout.instances["r"]
        c, s = math.cos(math.radians(110)), math.sin(math.radians(110))
        self.assertAlmostEqual(copy_.origin[0], -50.0 + 4.0 - (3 * c - 9 * s), places=9)
        self.assertAlmostEqual(copy_.origin[1], 30.0 - 3.0 - 12 * s, places=9)


class Said(unittest.TestCase):
    def test_turned_off_its_face_is_asked(self) -> None:
        near = _pushed(L, "plate", "+z", {"x": {"offset": _a(-44)}, "y": MIDDLE, "turn": _a(150, "deg")})
        said = [p.message for p in _report(_part(near)).problems]
        self.assertTrue(any("turned 150°, runs off face +z" in m for m in said), said)


def _confirmed(d: dict[str, Any]) -> Any:
    from forge_spec.lock import lock

    return lock(_report(d), BRIEF, by="draft", strict=False)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, d in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(d)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a D turned -50 degrees, a hole right through", "an L turned 20 degrees there, a hole in its end"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))

    def test_turned_a_degree_more_fails(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.view import ViewProxy
        from forge_occ.planned import build_plan
        from forge_occ.view import BrepView
        from forge_plan import plan

        for name in ("an L turned 30 degrees on the plate, a hole in its end", "an L turned 20 degrees there"):
            with self.subTest(name):
                d = CASES[name]
                more = copy.deepcopy(d)
                pushed = next(i for i in more["items"] if i["id"] == "r")
                pushed["place"]["turn"]["value"] += 1
                built = build_plan(plan(_confirmed(more)))
                assert built.result is not None
                judge = Judge.of(_confirmed(d).spec)
                self.assertIsNotNone(judge.first_failure(ViewProxy(BrepView(built.result.shape)), 1))


class TheGeneratorDrawsIt(unittest.TestCase):
    def test_where_the_solver_places_it(self) -> None:
        from forge_eval.generator import generate
        from test_v2_plan_leanround import solved_like_drawn

        for seed, drawn in ((273, ("i2", "i3", "i5")), (365, ("i0", "i1", "i3"))):
            case = generate(seed)
            found = {f.id: f for f in case.plan}
            self.assertEqual(found[drawn[0]].kind, "extrusion")
            self.assertIsNotNone(found[drawn[0]].turn)
            for f in drawn:
                with self.subTest(seed=seed, item=f):
                    solved_like_drawn(self, case, found[f])


if __name__ == "__main__":
    unittest.main()

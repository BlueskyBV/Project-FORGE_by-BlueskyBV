"""V2: the inside, and an open end's rim, of a body hollowed round a side, on a ball's or a dome's surface and on a
cone's side take things (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-sixth part; shell.md; place.md).

The parts of test_v2_plan_curvedhollow.py: a cylinder 8 across and 7 long, or a block 8 by 6 by 6, on a dome 50
across at latitude 50, 30 degrees round, round a rod 30 across halfway along at 30 or 90 degrees, or on a cone 50
across its base at 200 degrees, hollowed 1 thick, its far end open or not. Into its floor a hole 1 across and 0.5
deep at its middle, a boss 1 across and 1 high on it; into its inside wall a hole 1 across and 0.5 deep, 45 degrees
round its axis; into its open end's rim a hole 0.5 across and 1 deep, 3.5 off its axis: placed as on a body hollowed
on a flat face, as with it standing upright, then moved with it.

- **Placed:** the solver and the judge each put each copy where the other
  does (it was UNABLE): those, a hole into a closed one's floor, into a
  block's floor round a rod at 90 degrees, and through everything from a
  cup's floor, on through its foot and what it stands on.
- **The material:** under its floor its wall alone, 1; under its rim its
  own length and what it stands on's, as under its far end unhollowed.
- **Said:** right through its floor (its foot, carried below it, is solid:
  it would end in it), in both programs; deeper than its floor.
- **Built and judged:** each passes its own spec's judge, the second
  kernel agreeing; through the next face from its floor round the rod,
  the preview finding 31 (its floor, its foot and the rod), built as
  found.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_v2_plan_curvedhollow import (
    CONE,
    DOME,
    MIDDLE,
    ROD,
    _a,
    _box,
    _confirmed,
    _cup,
    _report,
    _shell,
)
from v2_occ import needs_occ

MID = {"u": MIDDLE, "v": MIDDLE}


def _into(face: str, depth: float | str | None = 0.5, across: float = 1.0, place: dict[str, Any] | None = None
          ) -> dict[str, Any]:  # fmt: skip
    found = ({"through": True, "from": {"assumed": "so"}} if depth is None
             else {"through_all": True, "from": {"assumed": "so"}} if depth == "all"
             else {"through_next": True, "from": {"assumed": "so"}} if depth == "next" else _a(float(depth)))  # fmt: skip
    return {"id": "h", "kind": "hole", "words": [0], "diameter": _a(across), "depth": found,
            "on": {"item": "r", "face": face}, "place": place or MID}  # fmt: skip


BOSS = {"id": "h", "kind": "boss", "words": [0], "diameter": _a(1), "height": _a(1), "on": {"item": "r", "face": "inner -end"},
        "place": MID}  # fmt: skip
WALL = _into("inner side", 0.5, 1.0, {"angle": _a(45, "deg"), "x": {"offset": _a(0.5)}})
RIM = _into("+end", 1.0, 0.5, {"u": {"offset": _a(3.5)}, "v": MIDDLE})

CASES: dict[str, list[dict[str, Any]]] = {
    "a hole into its floor on a dome": [DOME, _cup(), _shell("+end"), _into("inner -end")],
    "a hole into its floor round a rod": [ROD, _cup("side"), _shell("+end"), _into("inner -end")],
    "a hole into its floor round a rod at 90 degrees": [ROD, _cup("side", 90.0), _shell("+end"), _into("inner -end")],
    "a hole into its floor on a cone": [CONE, _cup("side", 200.0), _shell("+end"), _into("inner -end")],
    "a boss on its floor on a dome": [DOME, _cup(), _shell("+end"), BOSS],
    "a hole into its inside wall round a rod": [ROD, _cup("side"), _shell("+end"), WALL],
    "a hole into its open end's rim on a dome": [DOME, _cup(), _shell("+end"), RIM],
    "a hole into a closed one's floor on a dome": [DOME, _cup(), _shell(), _into("inner -end")],
    "a hole into a block's floor round a rod at 90 degrees": [ROD, _box("side", 90.0), _shell("+z"), _into("inner -z")],
    "a hole through everything from its floor on a dome": [DOME, _cup(), _shell("+end"), _into("inner -end", "all")],
}


class Placed(unittest.TestCase):
    def test_where_each_program_has_it(self) -> None:
        from forge_checks.place import compare_layouts, place
        from forge_spec.placement import solve

        for name, items in CASES.items():
            with self.subTest(name):
                report = _report(items)
                self.assertEqual([p.message for p in report.problems], [])
                self.assertEqual(compare_layouts(place(report.spec), solve(report.spec)), ())

    def test_the_material(self) -> None:
        # Under its floor its wall alone; under its rim its own 7 and what it stands on's, as under its far end
        # unhollowed (the dome's 25, its radius: 32; the rod's 30 across: 37).
        from forge_spec.geometry import material_at
        from forge_spec.placement import FlatFace, solve

        for name, floor, rim in (("a hole into its floor on a dome", 1.0, 32.0),
                                 ("a hole into its floor round a rod", 1.0, 37.0)):  # fmt: skip
            with self.subTest(name):
                spec = _report(CASES[name]).spec
                assert spec is not None
                faces = solve(spec).faces[("r", 0)]
                inner, far = faces["inner -end"], faces["+end"]
                assert isinstance(inner, FlatFace) and isinstance(far, FlatFace)
                self.assertEqual(inner.depth_below, floor)
                self.assertAlmostEqual(material_at(far, 0.0, 0.0, 0.0), rim)

    def test_what_is_said(self) -> None:
        from forge_checks.place import PlaceError, place

        for items in ([DOME, _cup(), _shell("+end"), _into("inner -end", None)],
                      [ROD, _cup("side"), _shell("+end"), _into("inner -end", None)]):  # fmt: skip
            with self.subTest(items[0]["kind"]):
                report = _report(items)
                said = [(p.kind, p.message) for p in report.problems]
                self.assertTrue(any(k == "unable" and "goes right through the floor of r" in m for k, m in said), said)
                with self.assertRaisesRegex(PlaceError, "right through the floor of r"):
                    place(report.spec)
        said = [(p.kind, p.message) for p in _report([DOME, _cup(), _shell("+end"), _into("inner -end", 1.5)]).problems]
        self.assertTrue(any(k in ("question", "fault") and "1.5 mm deep in 1 mm of material" in m for k, m in said), said)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, items in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])

    def test_through_the_next_face_from_its_floor(self) -> None:
        # Its floor's 1, its solid foot and the rod's 30 across: the preview finds 31, built as found.
        from forge_checks.classes import Verdict
        from forge_checks.place import place
        from forge_occ.resolve import resolve_draft
        from forge_plan import plan
        from forge_roles.spec_writer import read_answer
        from forge_spec.checks import check_draft
        from forge_spec.lock import lock
        from test_v2_plan_build import judged_plan
        from test_v2_plan_curvedhollow import BRIEF
        from v2_drafts import draft

        found = draft("d", [ROD, _cup("side"), _shell("+end"), _into("inner -end", "next")])
        found["schema_version"] = "1.16"
        resolved = resolve_draft(found)
        self.assertEqual(resolved.notes, ())
        report = check_draft(BRIEF, read_answer(resolved.draft), strict=False)
        self.assertEqual([p.message for p in report.problems], [])
        assert report.spec is not None
        (hole,) = place(report.spec).copies["h"]
        assert hole.span is not None
        self.assertAlmostEqual(hole.span[1], 31.0, places=5)
        confirmed = lock(report, BRIEF, by="draft", strict=False)
        built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
        self.assertIsNone(built.gap, built.refusals)
        self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
        self.assertEqual(failed, [])

    def test_the_second_kernel_agrees(self) -> None:
        from forge_occ.agreement import agree
        from forge_occ.planned import build_plan
        from forge_plan import plan

        for name in ("a hole into its floor round a rod", "a boss on its floor on a dome"):
            with self.subTest(name):
                planned = plan(_confirmed(CASES[name]))
                made = build_plan(planned)
                assert made.result is not None
                report = agree(planned.document(made.choice), "part", exact=made.result)
                self.assertTrue(report.holds, (report.disagreements, report.notes))


if __name__ == "__main__":
    unittest.main()

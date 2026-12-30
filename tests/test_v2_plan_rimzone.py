"""V2: a cut round a side, on a ball or on a cone, its rim rounded: measured past its rim's rounding's zone, never
failed for it (V2-stage4b-0c.md 3.5, revision 28, step 4; edges.md, "Round a side").

The oracle bounds a rounding of a cut's rim round a side, on a ball's surface or on a cone's side by a zone (within
four times its size of the face, near the mouth), not a surface of its own: the spec says nothing of the part there.
A keyway, a hole or a pocket shallow enough that its sides lie wholly within that zone failed its own checks, the
built part correct (no built face was where the spec could say it was); a pocket's floor's edge rounded round a side
was taken for its rim. A shaft 20 across: a keyway 6 wide and 20 long, 3.5 or 1.5 deep, its rim rounded 0.5; a hole 6
across, 4 or 1.5 deep, its rim chamfered 0.5; a pocket 8 round and 12 along, 5 deep, its rim rounded 0.5, or 2 deep,
its floor's edge rounded 0.4; a round one 6 across, its floor's edge rounded; a dome 40 across, a hole 5 across and
1.5 deep at its pole, its rim rounded 0.5.

- **Measured past the zone:** each part passes its own spec's judge; where
  enough of its side lies past the zone (half a millimetre), its sizes and
  where it is are measured there, else told by the part's shape with them a
  little more or less (its rim's rounding's zone), not failed; turned five degrees round the side, the
  deeper keyway still fails.
- **The zone:** ``sqrt((R - t)^2 + u^2)`` from the rod's axis is past it
  once that is ``R - 4s``.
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

BRIEF = number_words("A shaft with a keyway, a hole or a pocket in its side, or a dome with a hole in it, rims rounded.")


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


SHAFT = {"id": "shaft", "kind": "cylinder", "words": [0], "length": _a(60), "diameter": _a(20)}
DOME = {"id": "shaft", "kind": "sphere", "words": [0], "diameter": _a(40),
        "portion": {"choose": "upper_half", "from": {"assumed": "so"}}}  # fmt: skip
AT = {"angle": _a(30, "deg"), "z": {"offset": _a(10)}}


def _keyway(depth: float) -> dict[str, Any]:
    return {"id": "c", "kind": "slot", "words": [0], "on": {"item": "shaft", "face": "side"}, "width": _a(6),
            "length": _a(20), "along": {"choose": "z", "from": {"assumed": "along"}},
            "ends": {"choose": "round", "from": {"assumed": "milled"}}, "depth": _a(depth), "place": AT}  # fmt: skip


def _hole(depth: float, on: str = "side", place: dict[str, Any] | None = None, diameter: float = 6.0) -> dict[str, Any]:
    return {"id": "c", "kind": "hole", "words": [0], "diameter": _a(diameter), "depth": _a(depth),
            "on": {"item": "shaft", "face": on}, "place": place or AT}  # fmt: skip


def _pocket(depth: float, shape: str = "rectangle") -> dict[str, Any]:
    found = {"id": "c", "kind": "pocket", "words": [0], "on": {"item": "shaft", "face": "side"},
             "shape": {"choose": shape, "from": {"assumed": "so"}}, "depth": _a(depth), "place": AT}  # fmt: skip
    if shape == "circle":
        found["diameter"] = _a(6)
    else:
        found.update(length=_a(8), width=_a(12), corner_radius=_a(1))
    return found


def _rounded(which: str, size: float, kind: str = "fillet") -> dict[str, Any]:
    return {"id": "r", "kind": kind, "words": [0], "edges": {"of": "c", "which": which},
            ("radius" if kind == "fillet" else "size"): _a(size)}  # fmt: skip


#: Each part; what of the cut is measured (None: its sizes not measured, its rim's rounding's zone).
CASES: dict[str, tuple[list[dict[str, Any]], tuple[str, ...] | None]] = {
    "a keyway 3.5 deep": ([SHAFT, _keyway(3.5), _rounded("top", 0.5)], ("width", "length", "place.angle")),
    "a keyway 1.5 deep": ([SHAFT, _keyway(1.5), _rounded("top", 0.5)], None),
    "a hole 4 deep": ([SHAFT, _hole(4.0), _rounded("top", 0.5, "chamfer")], ("diameter", "place.angle")),
    "a hole 1.5 deep": ([SHAFT, _hole(1.5), _rounded("top", 0.5, "chamfer")], None),
    "a pocket 5 deep": ([SHAFT, _pocket(5.0), _rounded("top", 0.5)], ("length", "width", "place.angle")),
    "a pocket, its floor's edge rounded": ([SHAFT, _pocket(2.0), _rounded("bottom", 0.4)],
                                           ("length", "width", "corner_radius", "depth", "place.angle")),
    "a round pocket, so": ([SHAFT, _pocket(2.0, "circle"), _rounded("bottom", 0.4)], ("diameter", "depth")),
    "a hole on a dome, 1.5 deep": ([DOME, _hole(1.5, "surface", {"latitude": _a(90, "deg")}, 5.0), _rounded("top", 0.5)],
                                   None),
}


def _confirmed(items: list[dict[str, Any]]) -> Any:
    from forge_spec.lock import lock

    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    report = check_draft(BRIEF, read_answer(found), strict=False)
    assert not report.problems, [p.message for p in report.problems]
    return lock(report, BRIEF, by="draft", strict=False)


def _suite(confirmed: Any) -> Any:
    from forge_checks.compiler import compile_checks
    from forge_checks.oracle import oracle
    from forge_checks.place import place

    placed = place(confirmed.spec)
    return compile_checks(confirmed.spec, placed, oracle(confirmed.spec, placed))


class TheZone(unittest.TestCase):
    def test_past_it(self) -> None:
        from forge_checks.compiler import _Compiler
        from forge_checks.oracle import oracle
        from forge_checks.place import place

        for name, across, want in (("a keyway 3.5 deep", 3.0, 10.0 - math.sqrt(8.0**2 - 3.0**2)),
                                   ("a hole 4 deep", 3.0, 10.0 - math.sqrt(8.0**2 - 3.0**2)),
                                   ("a hole 4 deep", 8.5, math.inf)):  # fmt: skip
            with self.subTest(name, across=across):
                confirmed = _confirmed(CASES[name][0])
                placed = place(confirmed.spec)
                compiler = _Compiler(confirmed.spec, placed, oracle(confirmed.spec, placed))
                (cut,) = placed.copies["c"]
                self.assertAlmostEqual(compiler.rim_zone(confirmed.spec.item("c"), cut, across), want, places=9)
        # Unrounded, nothing is in a zone.
        bare = _confirmed([SHAFT, _keyway(3.5)])
        placed = place(bare.spec)
        compiler = _Compiler(bare.spec, placed, oracle(bare.spec, placed))
        self.assertEqual(compiler.rim_zone(bare.spec.item("c"), placed.copies["c"][0], 3.0), 0.0)


@needs_occ
class MeasuredPastTheZone(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_checks.items.compile._common import IN_ITS_RIM
        from forge_plan import plan
        from test_v2_plan_build import judged_plan

        for name, (items, measured) in CASES.items():
            with self.subTest(name):
                confirmed = _confirmed(items)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])
                suite = _suite(confirmed)
                checked = {c.id.split("/")[1] for c in suite.checks if c.id.startswith("c/") and c.kind != "told"}
                zoned = {u.field for u in suite.unchecked if u.item == "c" and u.why.startswith(IN_ITS_RIM)}
                if measured is None:
                    self.assertTrue(zoned, [str(u) for u in suite.unchecked if u.item == "c"])
                    self.assertFalse({"width", "length", "diameter"} & checked, checked)
                else:
                    self.assertLessEqual(set(measured), checked)
                    self.assertEqual(zoned, set())

    def test_turned_five_degrees_still_fails(self) -> None:
        from unittest import mock

        import forge_plan.items.plan.slot as plan_slot
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.frames import Rigid
        from test_v2_plan_build import judged_plan

        real_frame = plan_slot.keyway_frame

        def turned(face: Any, copy_: Any) -> Any:
            out, w, turn = real_frame(face, copy_)
            more = Rigid.turn_about(face.frame.origin, face.frame.n, math.cos(math.radians(5)),
                                    math.sin(math.radians(5)))  # fmt: skip
            rows = tuple(tuple(sum(more.rows[i][k] * turn.rows[k][j] for k in range(3)) for j in range(3))
                         for i in range(3))  # fmt: skip
            return out, w, Rigid(rows, more.point(turn.shift))  # type: ignore[arg-type]

        with mock.patch.object(plan_slot, "keyway_frame", turned):
            confirmed = _confirmed(CASES["a keyway 3.5 deep"][0])
            built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
        self.assertIsNone(built.gap)
        self.assertTrue(accounting.verdict is Verdict.FAIL or failed, failed)


if __name__ == "__main__":
    unittest.main()

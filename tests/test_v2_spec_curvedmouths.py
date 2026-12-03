"""V2: a cut's mouth on a ball's surface or a cone's side under what stands there, made before it, and a hole right
through a whole ball or a cone's side coming out under what stands on it across (V2-stage4b-0c.md 3.5, revision 28,
step 4's fifty-fifth part; placement._check_curved_mouths, _check_whole_ball_exit, _cone_far_exit;
forge_plan.tools._eighth; forge_spec.items.checks._common._curved_rim).

A cut on a ball's surface or a cone's side is cut from the plane touching it at
its point, flush with it there only: round its mouth it takes what stands
there too, between that plane and the surface. A broad fuzz of the solver and
the judge found five holes round a ball, one under a boss's edge, accepted and
refused (OpenCascade's subtract warned, every way): it would take a sliver off
the boss's foot. Asked now: the hole made first (the boss standing over it, as
on a flat face), or the two apart. Round a rod's side the surface falls away
across it only, and the sliver is built and judged. A hole beside a boss on a
cone's side crashed the planner, the boss's construction with its round tools
turned writing two steps of one name. And a hole right through a whole ball or
a cone's side, coming out under a boss across it, was built ending in it, or
its depth unjudged: asked, as on any face across. And a hole's rim on a ball,
bevelled, a boss made after it within the bevel's band: OpenCascade's bevel
made an invalid solid; asked, as on a flat face. So is a hole up through a dome
from its flat face coming out by a hole's rim on its surface, rounded
(OpenCascade's round made an invalid solid: the fifty-seventh part;
placement.curved_exits).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A ball, a cone or a rod with a boss on it and holes in it."
SO = {"assumed": "so"}


def _ball(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "sphere", "words": cite(b, "ball"), "diameter": assumed("across", 41.16),
            "portion": {"choose": "whole", "from": SO}}  # fmt: skip


def _cone(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("base", 50.0),
            "top_diameter": assumed("top", 20.0), "length": assumed("long", 40.0)}  # fmt: skip


def _rod(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 41.16),
            "length": assumed("long", 40.0)}  # fmt: skip


def _boss(b: Any, face: str, **place: Any) -> dict[str, Any]:
    return {"id": "o", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", 7.06),
            "height": assumed("high", 7.06), "on": {"item": "b", "face": face},
            "place": {name: assumed("so", value, "deg") for name, value in place.items()}}  # fmt: skip


def _holes(b: Any, face: str, count: int = 1, through: bool = False, z: float | None = None,
           **place: Any) -> dict[str, Any]:  # fmt: skip
    at: dict[str, Any] = {name: assumed("so", value, "deg") for name, value in place.items()}
    if count > 1:
        at["pattern"] = {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}
    if z is not None:
        at["z"] = {"offset": assumed("up", z)}
    return {"id": "h", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", 2.35),
            "depth": {"through": True, "from": SO} if through else assumed("deep", 3.0), "on": {"item": "b", "face": face},
            "place": at}  # fmt: skip


#: Each part, and what is asked about it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "five holes right through round a ball, one under a boss's edge (a fuzz's)": (
        lambda b: [_ball(b), _boss(b, "surface", latitude=59.4, angle=154.9),
                   _holes(b, "surface", 5, True, latitude=69.9, angle=12.8)],
        "h copy 3's mouth on b's surface runs under o copy 1, made before it, and would take a sliver off its foot"),
    "one all under it": (lambda b: [_ball(b), _boss(b, "surface", latitude=59.4, angle=154.9),
                                    _holes(b, "surface", latitude=63.0, angle=154.9)], "runs under o copy 1"),
    "the hole made first, the boss over it": (
        lambda b: [_ball(b), _holes(b, "surface", latitude=69.9, angle=156.8),
                   _boss(b, "surface", latitude=59.4, angle=154.9)], None),
    "clear of it": (lambda b: [_ball(b), _boss(b, "surface", latitude=59.4, angle=154.9),
                               _holes(b, "surface", latitude=59.4, angle=182.6)], None),
    "beside a boss on a cone's side": (
        lambda b: [_cone(b), _boss(b, "side", angle=0.0), _holes(b, "side", angle=9.0)],
        "h copy 1's mouth on b's side runs under o copy 1"),
    "up its slope from it": (lambda b: [_cone(b), _boss(b, "side", angle=0.0), _holes(b, "side", z=4.0, angle=0.0)],
                             "h copy 1's mouth on b's side runs under o copy 1"),
    "clear of it there": (lambda b: [_cone(b), _boss(b, "side", angle=0.0), _holes(b, "side", angle=17.0)], None),
    "beside a boss round a rod's side": (
        lambda b: [_rod(b), _boss(b, "side", angle=0.0), _holes(b, "side", angle=10.0)], None),
    "right through a ball, a boss over where it comes out": (
        lambda b: [_ball(b), _boss(b, "surface", latitude=-66.0, angle=336.8),
                   _holes(b, "surface", through=True, latitude=69.9, angle=156.8)],
        "h copy 1 goes right through b and comes out under o copy 1 on its surface"),
    "right through a cone's side, a boss over where it comes out": (
        lambda b: [_cone(b), _boss(b, "side", angle=0.0), _holes(b, "side", through=True, z=12.0, angle=180.0)],
        "h copy 1 goes right through b's side and comes out across it under o copy 1"),
    "clear of it, lower": (
        lambda b: [_cone(b), _boss(b, "side", angle=0.0), _holes(b, "side", through=True, z=2.0, angle=180.0)], None),
    "a hole's rim bevelled on a ball, a boss made after it within the bevel (a fuzz's)": (
        lambda b: _bevelled_rim(b, 356.9), "o copy 1 on b's surface is within 0.7 mm of the rim of h copy 1, which c "
                                           "bevels 0.7 mm: the bevel, made after it, would run into it"),
    "the boss clear of it": (lambda b: _bevelled_rim(b, 330.0), None),
    "a hole up through a dome from its flat face, coming out by a hole's rim rounded (a fuzz's)": (
        lambda b: _rounded_by_exit(b, 1.1), "g copy 1 coming out on b's surface is within 0.4 mm of the rim of h copy "
                                            "1, which f rounds 0.4 mm: the rounding, made after it, would run into it"),
    "coming out further from it": (lambda b: _rounded_by_exit(b, -1.1), None),
    "right through a ball, coming out by a hole's rim rounded across it": (
        lambda b: [_ball(b), _holes(b, "surface", latitude=-62.0, angle=336.8), _rounded(b, "h", 0.5),
                   {**_holes(b, "surface", through=True, latitude=69.9, angle=156.8), "id": "g"}],
        "g copy 1 coming out on b's surface is within 0.5 mm of the rim of h copy 1"),
}


def _rounded(b: Any, of: str, radius: float) -> dict[str, Any]:
    return {"id": "f", "kind": "fillet", "words": cite(b, "holes"), "radius": assumed("so", radius),
            "edges": {"of": of, "which": "top"}}  # fmt: skip


def _rounded_by_exit(b: Any, v: float) -> list[dict[str, Any]]:
    """A dome 13.02 across, a hole 2.6 across and 1.3 deep on its surface at latitude 59.7, 45.4 degrees round, its
    rim rounded 0.4 mm, and a hole as wide through everything from its flat face ``v`` off its centre (a fuzz's:
    1.1)."""
    dome = {**_ball(b), "diameter": assumed("across", 13.02), "portion": {"choose": "upper_half", "from": SO}}
    hole = {**_holes(b, "surface", latitude=59.7, angle=45.4), "diameter": assumed("across", 2.6),
            "depth": assumed("deep", 1.3)}  # fmt: skip
    up = {"id": "g", "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", 2.6),
          "depth": {"through_all": True, "from": SO}, "on": {"item": "b", "face": "-end"},
          "place": {"u": {"centred": {"assumed": "middle"}}, "v": {"offset": assumed("so", v)}}}  # fmt: skip
    return [dome, hole, _rounded(b, "h", 0.4), up]


def _bevelled_rim(b: Any, boss_at: float) -> list[dict[str, Any]]:
    """A ball 33.91 across, a hole 1.94 across right through it at latitude 42.4, 11.2 degrees round, its rim bevelled
    0.7 mm, and a boss 7.75 across and 5.81 high at latitude 48.7, ``boss_at`` degrees round (a fuzz's: 356.9)."""
    ball = {**_ball(b), "diameter": assumed("across", 33.91)}
    hole = {**_holes(b, "surface", through=True, latitude=42.4, angle=11.2), "diameter": assumed("across", 1.94)}
    bevel = {"id": "c", "kind": "chamfer", "words": cite(b, "holes"), "size": assumed("so", 0.7),
             "edges": {"of": "h", "which": "top"}}  # fmt: skip
    boss = {**_boss(b, "surface", latitude=48.7, angle=boss_at), "diameter": assumed("across", 7.75),
            "height": assumed("high", 5.81)}  # fmt: skip
    return [ball, hole, bevel, boss]


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Asked(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


class Planned(unittest.TestCase):
    def test_a_boss_on_a_cone_with_its_round_tools_turned(self) -> None:
        """Its construction with its round tools turned (5.7) is written (two steps were called the same)."""
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        spec = lock(_report(lambda b: [_cone(b), _boss(b, "side", angle=0.0)]), number_words(_TEXT), by="draft",
                    strict=False)  # fmt: skip
        planned = plan(spec)
        boss = next(found for found in planned.items if found.item == "o")
        names = [c.name for c in boss.constructions]
        planned.written({"o": names.index("flush turned")})


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, said) in CASES.items():
            if said is not None:
                continue
            with self.subTest(name):
                spec = lock(_report(make), number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

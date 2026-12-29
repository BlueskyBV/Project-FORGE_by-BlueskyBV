"""V2: a joint rounded where what stands hangs over the edge of a round face (V2-stage4.md 5.10; V2-stage4b-0c.md
3.5, revision 28, step 4's fifty-seventh part; forge_plan.edges._joint, forge_plan.planner._in_two;
forge_spec.items.checks._common.joint_hangs_over).

A broad fuzz of the solver and the judge found a block on a rod's end,
hanging over its rim, its joint rounded 0.4 mm: the judge rounds the joint
on under the overhang, round the rod's side below its rim, as under one over
a plate's edge; the planner took only a plate's sides for that, and the rod's
side was left square. Taken now, OpenCascade makes no fillet of the joint's
edges all at once there; rounded in two, the joint round the foot first, then
under the overhang, it does, and the judge passes it (and so it does all at
once by Forge's own sections, since they end square where the joint does:
forge_occ.sections, its eighty-third part). What is round (a rod, a
cone) hanging over a face's edge has a joint OpenCascade rounds neither way
(and its bevel never finished): UNABLE, said by the spec; so is a joint over
a cone's end's rim, the side below it slanting (the judge holds the corner
under an overhang square).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A rod, a tube or a plate with a block, a rod or a cone on its end, its joint rounded or bevelled."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _host(b: Any, kind: str) -> dict[str, Any]:
    if kind == "rod":
        return {"id": "h", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 12.67),
                "length": assumed("long", 25.35)}  # fmt: skip
    if kind == "cone":
        return {"id": "h", "kind": "cone", "words": cite(b, "cone"), "base_diameter": assumed("base", 16.0),
                "top_diameter": assumed("top", 10.0), "length": assumed("long", 12.0)}  # fmt: skip
    if kind == "tube":
        return {"id": "h", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 20.0),
                "inner_diameter": assumed("bore", 12.0), "length": assumed("long", 25.35)}  # fmt: skip
    return {"id": "h", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 12.67),
            "width": assumed("wide", 12.67), "height": assumed("high", 25.35)}  # fmt: skip


def _block(b: Any, face: str, v: float, wide: float = 12.17, long: float = 5.07) -> dict[str, Any]:
    return {"id": "s", "kind": "block", "words": cite(b, "block"), "length": assumed("long", long),
            "width": assumed("wide", wide), "height": assumed("high", 6.08), "on": {"item": "h", "face": face},
            "place": {"u": MIDDLE, "v": {"offset": assumed("off", v)}}}  # fmt: skip


def _round(b: Any, kind: str, face: str, v: float) -> dict[str, Any]:
    sizes = ({"diameter": assumed("across", 5.0), "length": assumed("long", 6.08)} if kind == "cylinder" else
             {"base_diameter": assumed("across", 5.0), "top_diameter": assumed("top", 3.0),
              "length": assumed("long", 6.08)})  # fmt: skip
    return {"id": "s", "kind": kind, "words": cite(b, "rod" if kind == "cylinder" else "cone"), **sizes,
            "on": {"item": "h", "face": face}, "place": {"u": MIDDLE, "v": {"offset": assumed("off", v)}}}  # fmt: skip


def _joint(b: Any, bevel: bool = False) -> dict[str, Any]:
    return {"id": "j", "kind": "chamfer" if bevel else "fillet", "words": cite(b, "bevelled" if bevel else "rounded"),
            ("size" if bevel else "radius"): assumed("so", 0.4),
            "edges": {"of": "s", "which": "joint", "where_meets": "h"}}  # fmt: skip


#: Each part, and the construction it is made with, or what is said of it.
CASES: dict[str, tuple[Any, str]] = {
    "a block on a rod's end, over its rim (a fuzz's)": (
        lambda b: [_host(b, "rod"), _block(b, "-end", -2.0), _joint(b)], "in_two"),
    "bevelled": (lambda b: [_host(b, "rod"), _block(b, "-end", -2.0), _joint(b, True)], "in_two"),
    "over its rim both sides": (lambda b: [_host(b, "rod"), _block(b, "-end", 0.0, 14.0), _joint(b)], "in_two"),
    "on a tube's end, over its bore": (
        lambda b: [_host(b, "tube"), _block(b, "+end", 4.0, 6.0, 3.0), _joint(b)], "in_two"),
    "within a rod's end": (lambda b: [_host(b, "rod"), _block(b, "-end", 0.0, 8.0), _joint(b)], "on_the_part"),
    "on a plate, over its edge (made as its regions, 5.6)": (
        lambda b: [_host(b, "plate"), _block(b, "-z", -2.0), _joint(b)], "regions"),
    "a rod on a rod's end, over its rim": (
        lambda b: [_host(b, "rod"), _round(b, "cylinder", "-end", -5.5), _joint(b)],
        "Forge doesn't yet round or bevel the joint of s copy 1 where it hangs over the edge of h's -end face"),
    "bevelled so": (
        lambda b: [_host(b, "rod"), _round(b, "cylinder", "-end", -5.5), _joint(b, True)],
        "Forge doesn't yet round or bevel the joint of s copy 1 where it hangs over the edge of h's -end face"),
    "a cone so": (lambda b: [_host(b, "rod"), _round(b, "cone", "-end", -5.5), _joint(b)],
                  "where it hangs over the edge of h's -end face, its round foot running off it"),
    "a rod over a plate's edge": (lambda b: [_host(b, "plate"), _round(b, "cylinder", "-z", -5.0), _joint(b)],
                                  "where it hangs over the edge of h's -z face"),
    "a rod over a tube's bore": (lambda b: [_host(b, "tube"), _round(b, "cylinder", "+end", 5.5), _joint(b)],
                                 "where it hangs over the edge of h's +end face"),
    "a block over a cone's top's rim": (
        lambda b: [_host(b, "cone"), _block(b, "+end", -4.0, 6.0, 3.0), _joint(b)],
        "where it hangs over the edge of h's +end face, the side below it slanting"),
    "a rod within a rod's end": (lambda b: [_host(b, "rod"), _round(b, "cylinder", "-end", -2.0), _joint(b)],
                                 "on_the_part"),
}

_MADE = ("in_two", "on_the_part", "regions")


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [(p.kind, p.message) for p in _report(make).problems]
                if said in _MADE:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(kind == "unable" and said in m for kind, m in found), found)


class Planned(unittest.TestCase):
    def test_offered_where_it_hangs_over_a_round_edge(self) -> None:
        """Made in two only where it hangs over the edge of a round face: elsewhere it isn't offered."""
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words

        for name, (make, made) in CASES.items():
            if made not in _MADE:
                continue
            with self.subTest(name):
                planned = plan(lock(_report(make), number_words(_TEXT), by="draft", strict=False))
                names = [c.name for c in planned.planned("j").constructions]
                self.assertEqual("in_two" in names, made == "in_two", names)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, made) in CASES.items():
            if made not in _MADE:
                continue
            with self.subTest(name):
                spec = lock(_report(make), number_words(_TEXT), by="draft", strict=False)
                planned = plan(spec)
                names = [c.name for c in planned.planned("j").constructions]
                for choice in (None, *([{"j": names.index(made)}] if made == "in_two" else [])):
                    built, accounting, failed = judged_plan(spec.spec, planned, choice)
                    self.assertIsNone(built.gap, built.refusals)
                    self.assertIn(built.made_by["j"], (made,) if choice is not None else (made, "on_the_part"))
                    self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                    self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

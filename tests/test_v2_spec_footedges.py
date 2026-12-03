"""V2: what stands by the foot of something standing on a face, and the rims and joints round such feet
(V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth and fifty-seventh parts; placement._against_its_foot,
SolveKind.bore_reach, _check_touching_copies; forge_spec.items.checks._common._joint_sides, rim_runs_off,
_curved_joint).

A broad fuzz of the solver and the judge found five parts accepted and not
built as the spec has them:

- a rod on a block's side, as thick as the block is high, the block on a
  rod's end: the rod's side lay along that end's face, a line on which the
  part meets itself (built with the end's face where the spec has none):
  asked how far clear of it, as against a hollow's wall;
- a tube on a cone's top, its bore wider than the top: it met the top
  nowhere, and was built apart from it: asked, as a body that doesn't meet
  its face;
- a tube on a post's side by its foot, the post's joint bevelled: the bevel
  runs up the post's side and would run into it (OpenCascade made none):
  asked, as what is by a foot on the face it stands on;
- a cone on a rib's end, overhanging it to one side, its rims rounded: the
  rim round its foot runs off the rib's end partway, an edge ending at the
  end's edge; and past it all round, leaving its foot at a slant, the round
  runs in over the foot further than its size: Forge doesn't round either
  yet (UNABLE); a rod there, rising square, is rounded where the round
  keeps clear of the rib's end, and asked about where it doesn't;
- a slot on a ball under the edge of a boss's foot, the boss's joint
  rounded: asked, as on a flat face, each held as the cap within its reach;
- six domes in a circle on a rod's end, each just touching the next: the
  part met itself where they touched: asked, apart or overlapping
  (placement._check_touching_copies);
- a post wholly within a block standing round it on the same face, its
  top edges rounded: it is lost in the block: asked (placement._check_buried);
  within a rod so, its middle on the rod's axis, too (a solid round body
  holds its axis: _common.in_rod); in a tube's bore, wider than the bore,
  it isn't (its middle is in the bore).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A rod, a block, a cone, a rib or a ball with a post, a tube, a boss, a slot or domes, rounded or bevelled."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _item(b: Any, ident: str, kind: str, word: str, on: tuple[str, str] | None = None,
          place: dict[str, Any] | None = None, **sizes: float) -> dict[str, Any]:  # fmt: skip
    found: dict[str, Any] = {"id": ident, "kind": kind, "words": cite(b, word),
                             **{name: assumed("so", value) for name, value in sizes.items()}}  # fmt: skip
    if on is not None:
        found["on"] = {"item": on[0], "face": on[1]}
        found["place"] = place if place is not None else {"u": MIDDLE, "v": MIDDLE}
    return found


def _rod_on_a_block(b: Any, across: float) -> list[dict[str, Any]]:
    """A rod 9.42 across on whose -end a block 7.54 by 5.65, 3.77 high, a rod ``across`` and 3.77 long on its +y
    side (a fuzz's: 3.77, as thick as the block is high)."""
    return [_item(b, "r", "cylinder", "rod", diameter=9.42, length=23.55),
            _item(b, "k", "block", "block", ("r", "-end"), length=7.54, width=5.65, height=3.77),
            _item(b, "s", "cylinder", "rod", ("k", "+y"), diameter=across, length=3.77)]  # fmt: skip


def _tube_on_a_cone(b: Any) -> list[dict[str, Any]]:
    """A block, a cone 4.51 across its base and 2.26 at its top on its -y face, a tube 4.51 across with a 3.16 mm bore
    on the cone's top (a fuzz's)."""
    return [_item(b, "k", "block", "block", length=14.1, width=16.92, height=14.1),
            _item(b, "c", "cone", "cone", ("k", "-y"), base_diameter=4.51, top_diameter=2.26, length=5.64),
            _item(b, "t", "tube", "tube", ("c", "+end"), outer_diameter=4.51, inner_diameter=3.16, length=2.26)]  # fmt: skip


def _tube_by_a_foot(b: Any, high: float, u: float | None) -> list[dict[str, Any]]:
    """A block, a post 0.73 by 1.45, ``high`` high, on its +x face, its joint bevelled 0.2 mm, and a tube 1.4 across
    with a 0.6 mm bore, 1 long, on the post's -z side, ``u`` along it from its middle (a fuzz's: 1.45 high, middle)."""
    tube_at = {"u": MIDDLE if u is None else {"offset": assumed("off", u)}, "v": MIDDLE}
    return [_item(b, "k", "block", "block", length=18.15, width=18.15, height=16.34),
            _item(b, "p", "post", "post", ("k", "+x"), length=0.73, width=1.45, height=high),
            {"id": "j", "kind": "chamfer", "words": cite(b, "bevelled"), "size": assumed("so", 0.2),
             "edges": {"of": "p", "which": "joint", "where_meets": "k"}},
            _item(b, "t", "tube", "tube", ("p", "-z"), tube_at, outer_diameter=1.4, inner_diameter=0.6, length=1.0)]  # fmt: skip


def _on_a_rib(b: Any, kind: str, off: float, which: str, radius: float = 0.5) -> list[dict[str, Any]]:
    """A rod 19.84 across, a rib 1.76 long, 0.88 thick and 2.65 high on its -end, and on the rib's end a cone 3.09
    across its base and 1.32 at its top, or a rod 3.09 across, 1.32 long, ``off`` along it, its ``which`` rims rounded
    (a fuzz's: a cone, -1.4, both)."""
    sizes = ({"base_diameter": 3.09, "top_diameter": 1.32} if kind == "cone" else {"diameter": 3.09})
    return [_item(b, "r", "cylinder", "rod", diameter=19.84, length=17.64),
            {**_item(b, "i", "rib", "rib", ("r", "-end"), length=1.76, thickness=0.88, height=2.65),
             "along": {"choose": "u", "from": SO}},
            _item(b, "c", kind, kind if kind == "cone" else "rod", ("i", "-z"),
                  {"u": MIDDLE, "v": {"offset": assumed("off", off)}}, length=1.32, **sizes),
            {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", radius),
             "edges": {"of": "c", "which": which}}]  # fmt: skip


def _slot_by_a_boss(b: Any, boss_at: float, latitude: float = 57.9) -> list[dict[str, Any]]:
    """A ball 13.8 across, a slot 1.38 wide, 2.76 long and deep at latitude 67.9, 358 degrees round, three bosses 4.14
    across round it at ``latitude`` from ``boss_at``, their joint rounded 0.4 mm (a fuzz's: 57.9, 14.3)."""
    slot = {**_item(b, "s", "slot", "slot", ("b", "surface"), {
        "latitude": assumed("up", 67.9, "deg"), "angle": assumed("round", 358.0, "deg")}, width=1.38, length=2.76,
        depth=2.76), "ends": {"choose": "square", "from": SO}, "along": {"choose": "x", "from": SO}}
    bosses = _item(b, "o", "boss", "boss", ("b", "surface"), {
        "latitude": assumed("up", latitude, "deg"), "angle": assumed("round", boss_at, "deg"),
        "pattern": {"circle": {"count": {"count": 3, "from": {"assumed": "evenly"}}}}}, diameter=4.14, height=2.76)
    return [{**_item(b, "b", "sphere", "ball", diameter=13.8), "portion": {"choose": "whole", "from": SO}}, slot,
            bosses, {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", 0.4),
                     "edges": {"of": "o", "which": "joint", "where_meets": "b"}}]  # fmt: skip


def _domes_round(b: Any, across: float) -> list[dict[str, Any]]:
    """A rod 14.85 across, six domes 3.3 across on its -end in a circle ``across`` (a fuzz's: 6.6, each just touching
    the next)."""
    domes = {**_item(b, "d", "sphere", "domes", ("r", "-end"), {
        "u": {"offset": assumed("off", 1.8)}, "v": {"offset": assumed("off", 0.2)},
        "pattern": {"circle": {"count": {"count": 6, "from": {"assumed": "evenly"}},
                               "diameter": assumed("across", across)}}}, diameter=3.3),
        "portion": {"choose": "upper_half", "from": SO}}  # fmt: skip
    return [_item(b, "r", "cylinder", "rod", diameter=14.85, length=13.2), domes]


def _post_in_a_block(b: Any, off: float) -> list[dict[str, Any]]:
    """A block 25.92 by 22.68, 25.92 high; a post 5.18 by 3.89, 5.18 high, in the middle of its -z face, its top edges
    rounded 0.3 mm; a block 12.96 by 7.78, 9.07 high, on that face ``off`` along it, 1.4 across it (a fuzz's: -2.8,
    round the post)."""
    return [_item(b, "k", "block", "block", length=25.92, width=22.68, height=25.92),
            _item(b, "p", "post", "post", ("k", "-z"), length=5.18, width=3.89, height=5.18),
            _item(b, "q", "block", "block", ("k", "-z"), {"u": {"offset": assumed("off", off)},
                                                          "v": {"offset": assumed("off", 1.4)}},
                  length=12.96, width=7.78, height=9.07),
            {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", 0.3),
             "edges": {"of": "p", "which": "top"}}]  # fmt: skip


#: Each part, and what is said of it, or None where it is built and judged.
CASES: dict[str, tuple[Any, str | None]] = {
    "a rod on a block's side along the end the block stands on (a fuzz's)": (
        lambda b: _rod_on_a_block(b, 3.77),
        "s copy 1 touches the edge of face +y of k along its foot, where r's -end face runs on past it"),
    "a thinner rod": (lambda b: _rod_on_a_block(b, 3.0), None),
    "a tube on a cone's top, its bore wider than the top (a fuzz's)": (
        _tube_on_a_cone, "t copy 1 doesn't meet the +end face it stands on"),
    "a tube on a post's side by its foot, the post's joint bevelled (a fuzz's)": (
        lambda b: _tube_by_a_foot(b, 1.45, None), "t copy 1 on p's -z face is within 0.2 mm of the foot of p"),
    "the post taller, the tube clear of its foot": (lambda b: _tube_by_a_foot(b, 4.0, None), None),
    "a cone on a rib's end, overhanging it to one side, its rims rounded (a fuzz's)": (
        lambda b: _on_a_rib(b, "cone", -1.4, "both"),
        "Forge doesn't yet round or bevel the rim round the foot of c copy 1 where it runs off i's -z face partway"),
    "centred over it": (lambda b: _on_a_rib(b, "cone", 0.0, "bottom"),
                        "Forge doesn't yet round or bevel the rim round the foot of c copy 1, past i's -z face all "
                        "round, its side leaving its foot at a slant"),
    "its top rim alone": (lambda b: _on_a_rib(b, "cone", -1.4, "top"), None),
    "a rod centred there, its bottom rim rounded": (lambda b: _on_a_rib(b, "cylinder", 0.0, "bottom"), None),
    "rounded more than keeps clear of the rib's end": (
        lambda b: _on_a_rib(b, "cylinder", 0.0, "bottom", 0.6),
        "the 0.6 mm rounding, running in over its foot, would run into that face"),
    "a slot on a ball under the edge of a boss's foot, its joint rounded (a fuzz's)": (
        lambda b: _slot_by_a_boss(b, 14.3), "s copy 1 on b's surface runs under the foot of o"),
    "the bosses clear of it": (lambda b: _slot_by_a_boss(b, 60.0, 30.0), None),
    "six domes in a circle, each just touching the next (a fuzz's)": (
        lambda b: _domes_round(b, 6.6), "copies 1 and 2 of d just touch, along a line where the part would meet itself"),
    "overlapping": (lambda b: _domes_round(b, 6.0), None),
    "a post wholly within a block standing round it on the same face (a fuzz's)": (
        lambda b: _post_in_a_block(b, -2.8), "p copy 1 stands on k copy 1's -z face all within q copy 1"),
    "the block beside it": (lambda b: _post_in_a_block(b, -9.0), None),
    "a post within a rod standing round it, its middle on the rod's axis": (
        lambda b: _post_in_a_rod(b, "cylinder", diameter=7.0, length=9.0),
        "p copy 1 stands on k copy 1's -z face all within q copy 1"),
    "a post in a tube's bore, wider than the bore (not lost in the tube)": (
        lambda b: _post_in_a_rod(b, "tube", outer_diameter=9.0, inner_diameter=4.0, length=9.0), None),
}


def _post_in_a_rod(b: Any, kind: str, **sizes: float) -> list[dict[str, Any]]:
    """A block 25.92 by 22.68, 25.92 high; a post 4.4 by 1.2, 5.18 high, in the middle of its -z face, and a rod or a
    tube ``sizes`` there too, round it."""
    return [_item(b, "k", "block", "block", length=25.92, width=22.68, height=25.92),
            _item(b, "p", "post", "post", ("k", "-z"), length=4.4, width=1.2, height=5.18),
            _item(b, "q", kind, "rod" if kind == "cylinder" else "tube", ("k", "-z"), None, **sizes)]


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_what_is_said(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)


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

"""V2: what a rounding (a bevel) of a cut's rim runs into, and of a boss's, a post's or a tube's edges (edges.md;
checks._common.rim_reached_into, reached_into; V2-stage4b-0c.md 3.5, revision 28, step 4's fiftieth part).

A cut's rim is rounded after what is cut into the face round it or stands
there (frame.md), its round running out over the face by its size all round
the mouth. A broad fuzz's two holes 1.5 apart in a pattern, their rims
rounded 0.9 mm (each round reaching the other's), and two 0.15 apart rounded
0.8 mm, were accepted and not built: OpenCascade couldn't make the rounding.
Where it made one (a hole 0.5 from a boss, its rim rounded 1 mm), the part
wasn't what the definitions say. Each is asked about now: another copy's
mouth within twice the size, another cut's or what stands there within it
(and further, by a rounding of that one's rim or joint), the face's edge
within it, or where a rounding of the face's edges starts; round a side,
the side unrolled flat, its ends too. A face's edge a mouth lies along (a
pocket flush with it: a step) is no rim's: the round stops there, and is
built.

And a hole near a boss's, a post's or a tube's rounded edges is asked about
as near a block's or a cylinder's (``reached_into``): only those bodies'
were (a hole 0.5 from a tube end's bore, its rim there rounded 1 mm, wasn't
built).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A block with holes, a slot, a pocket, a boss, a post, a rod and a tube, their edges rounded or bevelled."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}
EVENLY = {"from": {"assumed": "evenly"}}


def _at(u: float | None = None, v: float | None = None) -> dict[str, Any]:
    return {"u": {"offset": assumed("off", u)} if u is not None else MIDDLE,
            "v": {"offset": assumed("off", v)} if v is not None else MIDDLE}  # fmt: skip


def _block(b: Any) -> dict[str, Any]:
    return {"id": "b", "kind": "block", "words": cite(b, "block"), "length": assumed("long", 40.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 10.0)}  # fmt: skip


def _rod(b: Any) -> dict[str, Any]:
    return {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 20.0),
            "length": assumed("long", 30.0)}  # fmt: skip


def _hole(b: Any, name: str, d: float, place: dict[str, Any], on: str = "b", face: str = "+z") -> dict[str, Any]:
    return {"id": name, "kind": "hole", "words": cite(b, "holes"), "diameter": assumed("across", d),
            "depth": assumed("deep", 3.0), "on": {"item": on, "face": face}, "place": place}  # fmt: skip


def _round(b: Any, name: str, of: str, size: float, which: str = "top", bevel: bool = False) -> dict[str, Any]:
    return {"id": name, "kind": "chamfer" if bevel else "fillet", "words": cite(b, "rounded"),
            ("size" if bevel else "radius"): assumed("so", size), "edges": {"of": of, "which": which}}  # fmt: skip


def _pair(b: Any, pitch: float) -> dict[str, Any]:
    """Two holes 4 across, ``pitch`` apart along u."""
    return _hole(b, "h", 4.0, {**_at(), "pattern": {"grid": {
        "count_u": {"count": 2, **EVENLY}, "pitch_u": assumed("pitch", pitch),
        "count_v": {"count": 1, **EVENLY}, "pitch_v": assumed("pitch", 1.0)}}})  # fmt: skip


def _boss(b: Any, u: float, d: float = 4.0) -> dict[str, Any]:
    return {"id": "p", "kind": "boss", "words": cite(b, "boss"), "diameter": assumed("across", d),
            "height": assumed("high", 3.0), "on": {"item": "b", "face": "+z"}, "place": _at(u)}  # fmt: skip


def _pocket(b: Any, u: float) -> dict[str, Any]:
    return {"id": "k", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "rectangle", "from": SO},
            "length": assumed("long", 10.0), "width": assumed("wide", 6.0), "depth": assumed("deep", 3.0),
            "on": {"item": "b", "face": "+z"}, "place": _at(u)}  # fmt: skip


def _round_hole(b: Any, name: str, angle: float, along: float | None = None, d: float = 4.0) -> dict[str, Any]:
    place: dict[str, Any] = {"angle": assumed("round", angle, "deg")}
    if along is not None:
        place["z"] = {"offset": assumed("along", along)}
    return _hole(b, name, d, place, on="r", face="side")


#: Each part, and what is asked about it (a piece of the question), or None where nothing is.
CASES: dict[str, tuple[Any, str | None]] = {
    "two copies 1 apart, their rims rounded 0.8": (
        lambda b: [_block(b), _pair(b, 5.0), _round(b, "f", "h", 0.8)],
        "h copy 2 on b's +z face is within 1.6 mm of the rim of h copy 1, which f rounds 0.8 mm (each copy's)"),
    "bevelled 0.6": (
        lambda b: [_block(b), _pair(b, 5.0), _round(b, "f", "h", 0.6, bevel=True)],
        "within 1.2 mm of the rim of h copy 1, which f bevels 0.6 mm (each copy's)"),
    "rounded 0.4": (lambda b: [_block(b), _pair(b, 5.0), _round(b, "f", "h", 0.4)], None),
    "a hole 0.5 from the face's edge, its rim rounded 1": (
        lambda b: [_block(b), _hole(b, "h", 4.0, _at(17.5)), _round(b, "f", "h", 1.0)],
        "the rim of h copy 1 on b's +z face, which f rounds 1 mm, is within 1 mm of the face's edge"),
    "one 1.5 from it": (lambda b: [_block(b), _hole(b, "h", 4.0, _at(16.5)), _round(b, "f", "h", 1.0)], None),
    "one 1.5 from it, the block's top edges rounded 1 too": (
        lambda b: [_block(b), _hole(b, "h", 4.0, _at(16.5)), _round(b, "f", "h", 1.0), _round(b, "g", "b", 1.0)],
        "is within 1 mm of where g's fillet of b's top edges starts on it"),
    "a boss 0.5 from a hole": (
        lambda b: [_block(b), _hole(b, "h", 4.0, _at()), _boss(b, 4.5), _round(b, "f", "h", 1.0)],
        "p copy 1 on b's +z face is within 1 mm of the rim of h copy 1"),
    "another hole 0.5 from it": (
        lambda b: [_block(b), _hole(b, "h", 4.0, _at()), _hole(b, "g", 4.0, _at(4.5)), _round(b, "f", "h", 1.0)],
        "g copy 1 on b's +z face is within 1 mm of the rim of h copy 1"),
    "two holes 1.5 apart, each rim rounded 1": (
        lambda b: [_block(b), _hole(b, "h", 4.0, _at()), _hole(b, "g", 4.0, _at(5.5)), _round(b, "f", "h", 1.0),
                   _round(b, "e", "g", 1.0)],
        "g copy 1 on b's +z face is within 2 mm of the rim of h copy 1, which f rounds 1 mm (with e's 1 mm fillet of "
        "its rim)"),
    "a pocket near the face's edge, its rim rounded 1": (
        lambda b: [_block(b), _pocket(b, 14.5), _round(b, "f", "k", 1.0)],
        "the rim of k copy 1 on b's +z face, which f rounds 1 mm, is within 1 mm of the face's edge"),
    "one flush with it (a step)": (lambda b: [_block(b), _pocket(b, 15.0), _round(b, "f", "k", 1.0)], None),
    "round a rod's side, two holes 0.5 apart along it": (
        lambda b: [_rod(b), _round_hole(b, "h", 0.0, 0.0), _round_hole(b, "g", 0.0, 4.5), _round(b, "f", "h", 1.0)],
        "g copy 1 round r's side is within 1 mm of the rim of h copy 1"),
    "a hole 0.5 from the side's end": (
        lambda b: [_rod(b), _round_hole(b, "h", 0.0, 12.5), _round(b, "f", "h", 1.0)],
        "the rim of h copy 1 round r's side, which f rounds 1 mm, is within 1 mm of the side's end"),
    "one 2.5 from it, the rod's top rim rounded 1 too": (
        lambda b: [_rod(b), _round_hole(b, "h", 0.0, 10.5), _round(b, "f", "h", 1.0), _round(b, "g", "r", 1.0)],
        None),
    "one 1.5 from it, so": (
        lambda b: [_rod(b), _round_hole(b, "h", 0.0, 11.5), _round(b, "f", "h", 1.0), _round(b, "g", "r", 1.0)],
        "is within 2 mm of where g's fillet of its end starts"),
    "six holes 4 across round it, their rims rounded 0.8": (
        lambda b: [_rod(b), {**_round_hole(b, "h", 0.0, d=4.0), "place": {
            "angle": assumed("round", 0.0, "deg"), "pattern": {"circle": {"count": {"count": 6, **EVENLY}}}}},
            _round(b, "f", "h", 0.8)], None),
}

#: A hole 4 across 0.5 from a boss's, a post's or a tube's edge, which a later rounding rounds 1 mm.
NEAR_EDGES: dict[str, Any] = {
    "a boss's rim": lambda b: [
        _block(b), _boss(b, 0.0, 10.0), _hole(b, "h", 4.0, _at(2.5), on="p", face="+end"), _round(b, "g", "p", 1.0)],
    "a post's top edges": lambda b: [
        _block(b), {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 10.0),
                    "width": assumed("wide", 8.0), "height": assumed("high", 6.0), "on": {"item": "b", "face": "+z"},
                    "place": _at()}, _hole(b, "h", 4.0, _at(2.5), on="p", face="+z"), _round(b, "g", "p", 1.0)],
    "a tube end's bore": lambda b: [
        {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 20.0),
         "inner_diameter": assumed("across", 8.0), "length": assumed("long", 10.0)},
        _hole(b, "h", 2.0, _at(5.5), on="t", face="+end"), _round(b, "g", "t", 1.0, which="bore")],
    "a tube end's outer rim": lambda b: [
        {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 20.0),
         "inner_diameter": assumed("across", 8.0), "length": assumed("long", 10.0)},
        _hole(b, "h", 2.0, _at(8.5), on="t", face="+end"), _round(b, "g", "t", 1.0, which="outer")],
}



def _post_on(b: Any, on: str, face: str, place: dict[str, Any]) -> dict[str, Any]:
    return {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 4.0),
            "width": assumed("wide", 4.0), "height": assumed("high", 4.0), "on": {"item": on, "face": face},
            "place": place}  # fmt: skip


def _tube_on_post(b: Any, face: str, across: float) -> dict[str, Any]:
    return {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", across),
            "inner_diameter": assumed("across", across / 2), "length": assumed("long", 3.0),
            "on": {"item": "p", "face": face}, "place": _at()}  # fmt: skip


#: What stands over a post's rounded edge, wider than its side (revision 28, step 4's fifty-second part), or on a
#: post moved with a ball it stands on: asked about, or (None) not.
OVER_EDGES: dict[str, tuple[Any, str | None]] = {
    "a tube on a post's side wider than it, its vertical edges rounded": (
        lambda b: [_block(b), _post_on(b, "b", "+z", _at()), _tube_on_post(b, "+x", 6.0),
                   _round(b, "g", "p", 0.5, which="vertical")],
        "t copy 1 on p's +x face is within 0.5 mm of an edge that g rounds"),
    "its top edges rounded, the tube over them too": (
        lambda b: [_block(b), _post_on(b, "b", "+z", _at()), _tube_on_post(b, "+x", 6.0),
                   _round(b, "g", "p", 0.5)],
        "t copy 1 on p's +x face is within 0.5 mm of an edge that g rounds"),
    "a tube on its top within it, its vertical edges rounded": (
        lambda b: [_block(b), _post_on(b, "b", "+z", _at()), _tube_on_post(b, "+z", 2.0),
                   _round(b, "g", "p", 0.5, which="vertical")], None),
    "a hole near a rounded vertical edge of a post on a ball": (
        lambda b: [{"id": "s", "kind": "sphere", "words": cite(b, "rod"), "diameter": assumed("across", 30.0),
                    "portion": {"choose": "upper_half", "from": SO}},
                   _post_on(b, "s", "surface", {"latitude": assumed("up", 50.0, "deg"),
                                                "angle": assumed("round", 30.0, "deg")}),
                   _hole(b, "h", 1.0, _at(1.2), on="p", face="+x"), _round(b, "g", "p", 0.5, which="vertical")],
        "h copy 1 on p's +x face is within 0.5 mm of an edge that g rounds"),
    # Revision 28, step 4's fifty-third part: what overhangs a round end's rounded rim, and a tube's edge sets that
    # share an edge by other names.
    "rods on a rod's end past its rim, the rim rounded": (
        lambda b: [_rod(b), {"id": "q", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 6.0),
                             "length": assumed("long", 4.0), "on": {"item": "r", "face": "+end"}, "place": _at(8.0)},
                   _round(b, "g", "r", 0.8, which="both")],
        "q copy 1 on r's +end face is within 0.8 mm of an edge that g rounds"),
    "a rod on it within its rim": (
        lambda b: [_rod(b), {"id": "q", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 6.0),
                             "length": assumed("long", 4.0), "on": {"item": "r", "face": "+end"}, "place": _at()},
                   _round(b, "g", "r", 0.8, which="both")], None),
    "a tube's top edges bevelled, then its outer ones": (
        lambda b: [{"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 26.88),
                    "inner_diameter": assumed("across", 13.44), "length": assumed("long", 42.24)},
                   _round(b, "g", "t", 0.9, bevel=True), _round(b, "k", "t", 0.7, which="outer", bevel=True)],
        "k bevels t's edge between +end and side, which g has already"),
    # A joint round a side bevelled, and a pocket round the side under its foot or near it (the side unrolled).
    "a pocket round a tube's side under the foot of a tube there, its joint bevelled": (
        lambda b: _joint_round_a_side(b, 2.7), "k copy 1 round t's side runs under the foot of q, whose joint g bevels"),
    "near it": (lambda b: _joint_round_a_side(b, 6.0),
                "k copy 1 round t's side is within 1 mm of the foot of q, whose joint g bevels"),
    "clear of it": (lambda b: _joint_round_a_side(b, 20.0), None),
}


def _joint_round_a_side(b: Any, angle: float) -> list[dict[str, Any]]:
    """A tube 38.61 across outside, on its side a pocket 6.86 round it and 3.43 along it at ``angle`` degrees round it,
    and a tube 15.44 across at 329.7 degrees, its joint bevelled 1 mm (a fuzz's, at 2.7 degrees)."""
    tube = {"id": "t", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 38.61),
            "inner_diameter": assumed("across", 23.17), "length": assumed("long", 21.45)}  # fmt: skip
    pocket = {"id": "k", "kind": "pocket", "words": cite(b, "pocket"), "shape": {"choose": "rectangle", "from": SO},
              "length": assumed("long", 6.86), "width": assumed("wide", 3.43), "depth": assumed("deep", 5.15),
              "on": {"item": "t", "face": "side"}, "place": {"angle": assumed("round", angle, "deg")}}  # fmt: skip
    standing = {"id": "q", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 15.44),
                "inner_diameter": assumed("across", 7.72), "length": assumed("long", 8.58),
                "on": {"item": "t", "face": "side"}, "place": {"angle": assumed("round", 329.7, "deg")}}  # fmt: skip
    joint = {"id": "g", "kind": "chamfer", "words": cite(b, "rounded"), "size": assumed("so", 1.0),
             "edges": {"of": "q", "which": "joint", "where_meets": "t"}}  # fmt: skip
    return [tube, pocket, standing, joint]

def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    brief = number_words(_TEXT)
    return check_draft(brief, draft("part", make(brief)), strict=False)


class Asked(unittest.TestCase):
    def test_what_a_rims_rounding_runs_into(self) -> None:
        for name, (make, said) in CASES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m and "would run" in m for m in found), found)

    def test_over_a_post_s_rounded_edges(self) -> None:
        for name, (make, said) in OVER_EDGES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertTrue(any(said in m for m in found), found)

    def test_near_a_boss_s_a_post_s_or_a_tube_s_rounded_edges(self) -> None:
        for name, make in NEAR_EDGES.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                self.assertTrue(any("h copy 1 on" in m and "within 1 mm of an edge that g rounds" in m
                                    for m in found), found)  # fmt: skip


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_what_isnt_asked_about_is_built(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, said) in [*CASES.items(), ("a joint round a side clear of a pocket", OVER_EDGES["clear of it"])]:
            if said is not None:
                continue
            with self.subTest(name):
                report = _report(make)
                spec = lock(report, number_words(_TEXT), by="draft", strict=False)
                built, accounting, failed = judged_plan(spec.spec, plan(spec))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

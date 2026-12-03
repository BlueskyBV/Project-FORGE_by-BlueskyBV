"""V2: a copy on another, what is all within one round body standing round it, and what runs along a face's own axis on
copies of a face facing different ways (V2-stage4b-0c.md 3.5, revision 28, step 4's sixtieth and sixty-second parts;
placement._check_hidden, placement._runs_kept).

The fifty-eighth part asked about what stands on a face all within the
others standing there, among three or more, named by all of them. The
random specs the judge's tests draw found six domes in an arc 90 degrees
apart, the first on the fifth, a tab beside them: asked, but named by the
tab too. Named now by what holds it; a copy on another copy, the two at the
same place, is asked about, and so is what stands all within one round body
standing round it, its box's corners out of it (_check_buried holds those
by its box's corners and middles). Held by the points within it on a grid
and by the points just within its surface along the grid's lines, so a dome
wider than a rod standing round it, its foot out of the rod between the
grid's points, isn't.

And the broad fuzz (seeds 12400 to 13199) crashed the solver on a
round-ended tab on the ends of rods standing round a tube's bore, its
thickness along the ends' own u: on one rod's end u is the part's y, on the
next its x, and everything after the solver reads the tab as placed on the
first. A slot along it so was built across the rods past the first. UNABLE
there at first; kept u as placed now, each copy's face's first axis to every
program after the solver, and the judge's measures of a slot so (the
sixty-second part): built and judged. Along their v, the side's axis on
each, it is named so.
Holes off the middle of such ends, along their u and v, are placed so, and
were measured along the first's u on the rest: held by where their faces
are, as the oracle builds them, as a turned copy's place is.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_drafts import assumed, cite, draft
from v2_occ import needs_occ

_TEXT = "A plate, a rod or a tube with domes, a post or pegs on it, and slots, tabs or ribs on the pegs' ends, rounded."
SO = {"assumed": "so"}
MIDDLE = {"centred": {"assumed": "middle"}}


def _plate(b: Any) -> dict[str, Any]:
    return {"id": "h", "kind": "block", "words": cite(b, "plate"), "length": assumed("long", 30.0),
            "width": assumed("wide", 30.0), "height": assumed("high", 5.0)}  # fmt: skip


def _rod_on(b: Any, across: float) -> dict[str, Any]:
    return {"id": "r", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", across),
            "length": assumed("long", 10.0), "on": {"item": "h", "face": "+z"}, "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip


def _domes(b: Any, across: float, pattern: dict[str, Any] | None = None) -> dict[str, Any]:
    place: dict[str, Any] = {"u": MIDDLE, "v": MIDDLE}
    if pattern is not None:
        place["pattern"] = pattern
    return {"id": "d", "kind": "sphere", "words": cite(b, "domes"), "diameter": assumed("across", across),
            "portion": {"choose": "upper_half", "from": SO}, "on": {"item": "h", "face": "+z"}, "place": place}  # fmt: skip


def _arc(count: int, step: float) -> dict[str, Any]:
    return {"arc": {"count": {"count": count, "from": SO}, "diameter": assumed("so", 8.0),
                    "start": assumed("so", 30.0, "deg"), "step": assumed("so", step, "deg")}}  # fmt: skip


def _post(b: Any) -> dict[str, Any]:
    """A post near the arc, holding none of it."""
    return {"id": "p", "kind": "post", "words": cite(b, "post"), "length": assumed("long", 2.0),
            "width": assumed("wide", 2.0), "height": assumed("high", 3.0), "on": {"item": "h", "face": "+z"},
            "place": {"u": {"offset": assumed("off", 8.0)}, "v": MIDDLE}}  # fmt: skip


#: Each part, and what is asked about it, or None where it is built and judged.
LOST: dict[str, tuple[Any, str | None]] = {
    "six domes in an arc 90 degrees apart, a post beside them": (
        lambda b: [_plate(b), _domes(b, 2.0, _arc(6, 90.0)), _post(b)],
        "d copy 1 stands on h copy 1's +z face all within its copy 5, which stands there too: it would be lost in "
        "it, its own surface nowhere on the part"),
    "two, 360 degrees apart": (lambda b: [_plate(b), _domes(b, 2.0, _arc(2, 360.0))],
                               "d copy 1 stands on h copy 1's +z face all within its copy 2, which stands there too"),
    "four, 90 degrees apart": (lambda b: [_plate(b), _domes(b, 2.0, _arc(4, 90.0))], None),
    "a dome in a rod standing round it, its box's corners out of the rod": (
        lambda b: [_plate(b), _rod_on(b, 10.0), _domes(b, 8.0)],
        "d copy 1 stands on h copy 1's +z face all within r copy 1, which stands there too"),
    "a dome wider than the rod, its foot out of it": (lambda b: [_plate(b), _rod_on(b, 10.0), _domes(b, 11.0)], None),
}


def _pegs(b: Any, host: str, angle: float, count: int = 4) -> list[dict[str, Any]]:
    """A rod with ``count`` pegs round its side, or a tube with them in its bore, from ``angle``."""
    if host == "tube":
        body = {"id": "h", "kind": "tube", "words": cite(b, "tube"), "outer_diameter": assumed("across", 60.0),
                "inner_diameter": assumed("bore", 44.0), "length": assumed("long", 30.0)}  # fmt: skip
    else:
        body = {"id": "h", "kind": "cylinder", "words": cite(b, "rod"), "diameter": assumed("across", 20.0),
                "length": assumed("long", 30.0)}  # fmt: skip
    pegs = {"id": "p", "kind": "cylinder", "words": cite(b, "pegs"), "diameter": assumed("across", 8.0),
            "length": assumed("long", 6.0), "on": {"item": "h", "face": "bore" if host == "tube" else "side"},
            "place": {"angle": assumed("so", angle, "deg"),
                      "pattern": {"circle": {"count": {"count": count, "from": {"assumed": "evenly"}}}}}}  # fmt: skip
    return [body, pegs]


def _on_ends(b: Any, kind: str, way: str) -> dict[str, Any]:
    base = {"id": "s", "words": cite(b, kind + "s"), "on": {"item": "p", "face": "+end"},
            "place": {"u": MIDDLE, "v": MIDDLE}}  # fmt: skip
    if kind == "slot":
        return {**base, "kind": "slot", "width": assumed("wide", 1.5), "length": assumed("long", 5.0),
                "depth": assumed("deep", 1.0), "ends": {"choose": "round", "from": SO},
                "along": {"choose": way, "from": SO}}  # fmt: skip
    if kind == "tab":
        return {**base, "kind": "tab", "length": assumed("long", 3.0), "width": assumed("wide", 5.0),
                "thickness": assumed("thick", 1.0), "end": {"choose": "round", "from": SO},
                "thickness_along": {"choose": way, "from": SO}}  # fmt: skip
    return {**base, "kind": "rib", "length": assumed("long", 5.0), "height": assumed("high", 1.5),
            "thickness": assumed("thick", 1.0), "along": {"choose": way, "from": SO}}  # fmt: skip


def _rim(b: Any) -> dict[str, Any]:
    """The rim of what is cut into each peg's end rounded 0.1 mm."""
    return {"id": "f", "kind": "fillet", "words": cite(b, "rounded"), "radius": assumed("so", 0.1),
            "edges": {"of": "s", "which": "top"}}  # fmt: skip


def _holes_off(b: Any) -> dict[str, Any]:
    """A hole off the middle of each peg's end, along its u and its v."""
    return {"id": "s", "kind": "hole", "words": cite(b, "slots"), "diameter": assumed("across", 1.0),
            "depth": assumed("deep", 2.0), "on": {"item": "p", "face": "+end"},
            "place": {"u": {"offset": assumed("off", 2.0)}, "v": {"offset": assumed("off", -1.0)}}}  # fmt: skip


#: Each part, and what is said of it, or None where it is built and judged.
ALIKE: dict[str, tuple[Any, str | None]] = {
    "a round-ended tab on the ends of pegs in a tube's bore, its thickness along u (a fuzz's)": (
        lambda b: [*_pegs(b, "tube", 30.0), _on_ends(b, "tab", "u")], None),
    "a slot along u, pegs round a rod": (lambda b: [*_pegs(b, "rod", 30.0), _on_ends(b, "slot", "u")], None),
    "at frame angles": (lambda b: [*_pegs(b, "rod", 0.0), _on_ends(b, "slot", "u")], None),
    "a rib along u, at frame angles": (lambda b: [*_pegs(b, "rod", 0.0), _on_ends(b, "rib", "u")], None),
    "the tab's thickness along v": (lambda b: [*_pegs(b, "tube", 30.0), _on_ends(b, "tab", "v")], None),
    "the slot along v": (lambda b: [*_pegs(b, "rod", 30.0), _on_ends(b, "slot", "v")], None),
    # Placed along each end's own u and v, and measured so (the judge measured the copies past the first along the
    # first's: forge_checks.compiler.CompileContext._place).
    "holes off the middle of the ends, at frame angles": (lambda b: [*_pegs(b, "rod", 0.0), _holes_off(b)], None),
    # Six round a rod, at frame angles and off them, a slot on each end, its rim rounded: the one at 180 degrees had
    # its rim found where the one at 120 was moved to (forge_plan.edges._cut_rims; a fuzz's).
    "six pegs, a slot along v on each end, its rim rounded (a fuzz's)": (
        lambda b: [*_pegs(b, "rod", 0.0, 6), _on_ends(b, "slot", "v"), _rim(b)], None),
    "along u": (lambda b: [*_pegs(b, "rod", 0.0, 6), _on_ends(b, "slot", "u"), _rim(b)], None),
}


def _report(make: Any) -> Any:
    from forge_spec.checks import check_draft
    from forge_spec.words import number_words

    return check_draft(number_words(_TEXT), draft("part", make(number_words(_TEXT))), strict=False)


class Said(unittest.TestCase):
    def test_a_copy_lost(self) -> None:
        for name, (make, said) in LOST.items():
            with self.subTest(name):
                found = [p.message for p in _report(make).problems]
                if said is None:
                    self.assertEqual(found, [])
                else:
                    self.assertEqual(len(found), 1, found)
                    self.assertIn(said, found[0])
                    self.assertNotIn("p,", found[0])  # the post beside them holds none of it

    def test_running_along_a_face_s_own_axis(self) -> None:
        for name, (make, said) in ALIKE.items():
            with self.subTest(name):
                found = [(p.kind, p.message) for p in _report(make).problems]
                self.assertEqual(found, [] if said is None else [("unable", said)])

    def test_kept_as_the_face_s_own(self) -> None:
        """What runs along u on copies of a face naming it otherwise each is kept u as placed, each copy's face's first
        axis to every program after the solver (placement._runs_kept); along v, the side's axis on each, named so."""
        from forge_spec.placement import solve

        for way, kept in (("u", "u"), ("v", "z")):
            with self.subTest(way):
                report = _report(lambda b, w=way: [*_pegs(b, "rod", 30.0), _on_ends(b, "slot", w)])
                layout = solve(report.spec)
                self.assertEqual(layout.items["s"].get("along").value, kept)


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from forge_spec.words import number_words
        from test_v2_plan_build import judged_plan

        for name, (make, said) in {**LOST, **ALIKE}.items():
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

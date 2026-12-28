"""V2: a rounding or a bevel as big as fits on its edges, taking all of a face beside them (edges.md;
checks._common.check_rounding, each kind's ``rounds_whole``).

A rib 1.4 mm thick, its top edges rounded 0.7 mm (half its thickness), was accepted, as was a tube's top rounded half
its wall, a hole's rim bevelled its whole depth, a dome's rim rounded as big as fits, half its radius, and a boss's joint rounded its
whole height: OpenCascade made none of them, or the part it made failed the judge's reading of a size whose face had
gone. Each is UNABLE now, said before anything is built, but where Forge makes it, each built and judged: a box's
vertical edges rounded half its width (its ends round), a rod's or a cone's end rounded or bevelled whole (a dome, a
point), a round pocket's floor rounded whole (a bowl), a rounded corner's floor rounded by its corner's radius, a
post's or a rib's joint rounded its whole height (a rib's bevelled so, and a boss's, are not). And
within 0.05 mm of as big as fits, a rounding leaves a sliver of a face too narrow for the judge to read a size by (a
rod's end bevelled 2.99 mm of its 3 mm radius: too few of its points): it is said too.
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

BRIEF = number_words("A plate with something on it or in it, its edges rounded.")
MIDDLE = {"centred": {"assumed": "middle"}}


def _a(value: float, unit: str = "mm") -> dict[str, Any]:
    return assumed("so", value, unit)


def _c(value: str) -> dict[str, Any]:
    return {"choose": value, "from": {"assumed": "so"}}


PLATE = {"id": "d", "kind": "block", "words": [0], "length": _a(60), "width": _a(60), "height": _a(10)}
ON = {"on": {"item": "d", "face": "+z"}, "place": {"x": MIDDLE, "y": MIDDLE}}
POST = {"kind": "post", "length": _a(6), "width": _a(4), "height": _a(8)}
RIB = {"kind": "rib", "length": _a(7), "thickness": _a(1.4), "height": _a(5), "along": _c("x")}
TAB = {"kind": "tab", "width": _a(8), "thickness": _a(1.2), "length": _a(5), "thickness_along": _c("x"),
       "end": _c("square")}  # fmt: skip
CYLINDER = {"kind": "cylinder", "diameter": _a(6), "length": _a(8)}
CONE = {"kind": "cone", "base_diameter": _a(10), "top_diameter": _a(6), "length": _a(8)}
TUBE = {"kind": "tube", "outer_diameter": _a(10), "inner_diameter": _a(6), "length": _a(8)}
BOSS = {"kind": "boss", "diameter": _a(6), "height": _a(3)}
HOLE = {"kind": "hole", "diameter": _a(6), "depth": _a(3)}
POCKET = {"kind": "pocket", "length": _a(12), "width": _a(8), "depth": _a(3), "shape": _c("rectangle")}
BOWL = {"kind": "pocket", "diameter": _a(8), "depth": _a(5), "shape": _c("circle")}
CORNERED = {"kind": "pocket", "length": _a(12), "width": _a(8), "depth": _a(5), "corner_radius": _a(2),
            "shape": _c("rectangle")}  # fmt: skip


def _items(what: dict[str, Any], which: str, size: float, bevel: bool = False) -> list[dict[str, Any]]:
    edges: dict[str, Any] = {"of": "r", "which": which}
    if which == "joint":
        edges["where_meets"] = "d"
    rounding = {"id": "f", "kind": "chamfer" if bevel else "fillet", "words": [0],
                "size" if bevel else "radius": _a(size), "edges": edges}  # fmt: skip
    return [PLATE, {"id": "r", "words": [0], **what, **ON}, rounding]


def _report(items: list[dict[str, Any]]) -> Any:
    found = draft(items[0]["id"], copy.deepcopy(items))
    found["schema_version"] = "1.16"
    return check_draft(BRIEF, read_answer(found), strict=False)


DOME = [{"id": "r", "kind": "sphere", "words": [0], "diameter": _a(20), "portion": _c("upper_half")},
        {"id": "f", "kind": "fillet", "words": [0], "radius": _a(5), "edges": {"of": "r", "which": "bottom"}}]  # fmt: skip

#: As big as fits, and not made: each said UNABLE.
WAITS: dict[str, list[dict[str, Any]]] = {
    "a rib's top rounded half its thickness": _items(RIB, "top", 0.7),
    "a tab's top bevelled half its thickness": _items(TAB, "top", 0.6, bevel=True),
    "a post's top rounded half its width": _items(POST, "top", 2.0),
    "a post's vertical edges bevelled half its width": _items(POST, "vertical", 2.0, bevel=True),
    "a tube's top rounded half its wall": _items(TUBE, "top", 1.0),
    "a tube's bore's rim rounded its whole wall": _items(TUBE, "bore", 2.0),
    "a hole's rim bevelled its whole depth": _items(HOLE, "top", 3.0, bevel=True),
    "a pocket's floor rounded its whole depth": _items(POCKET, "bottom", 3.0),
    "a dome's rim rounded as big as fits, half its radius": DOME,
    "a boss's joint rounded its whole height": _items(BOSS, "joint", 3.0),
    "a rib's joint bevelled its whole height": _items({**RIB, "height": _a(2)}, "joint", 2.0, bevel=True),
}

#: As big as fits, and made.
MADE: dict[str, list[dict[str, Any]]] = {
    "a post's vertical edges rounded half its width": _items(POST, "vertical", 2.0),
    "a rib's vertical edges rounded half its thickness": _items(RIB, "vertical", 0.7),
    "a cylinder's top rounded whole": _items(CYLINDER, "top", 3.0),
    "a cylinder's top bevelled whole": _items(CYLINDER, "top", 3.0, bevel=True),
    "a cone's top bevelled whole": _items(CONE, "top", 3.0, bevel=True),
    "a bowl's floor rounded whole": _items(BOWL, "bottom", 4.0),
    "a cornered pocket's floor rounded by its corner's radius": _items(CORNERED, "bottom", 2.0),
    "a post's joint rounded its whole height": _items({**POST, "height": _a(3)}, "joint", 3.0),
    "a rib's joint rounded its whole height": _items({**RIB, "height": _a(2)}, "joint", 2.0),
}

#: Within 0.05 mm of as big as fits: a sliver left, said.
SLIVERS: dict[str, list[dict[str, Any]]] = {
    "a cylinder's top bevelled 2.99 of 3": _items(CYLINDER, "top", 2.99, bevel=True),
    "a rib's top rounded 0.69 of 0.7": _items(RIB, "top", 0.69),
    "a post's joint rounded 7.97 of 8": _items(POST, "joint", 7.97),
}


class Said(unittest.TestCase):
    def test_as_big_as_fits_and_not_made(self) -> None:
        for name, items in WAITS.items():
            with self.subTest(name):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k == "unable" and "as big as fits there, taking all of a face" in m
                                    and "which Forge doesn't make yet" in m for k, m in said), said)  # fmt: skip

    def test_as_big_as_fits_and_made(self) -> None:
        for name, items in MADE.items():
            with self.subTest(name):
                self.assertEqual([p.message for p in _report(items).problems], [])

    def test_a_sliver_left(self) -> None:
        for name, items in SLIVERS.items():
            with self.subTest(name):
                said = [(p.kind, p.message) for p in _report(items).problems]
                self.assertTrue(any(k == "fault" and "leaves a sliver of a face" in m for k, m in said), said)

    def test_a_little_less_is_made(self) -> None:
        for items in (_items(RIB, "top", 0.64), _items(TUBE, "top", 0.94), _items(HOLE, "top", 2.9, bevel=True)):
            with self.subTest(items[-1]["edges"]["which"]):
                self.assertEqual([p.message for p in _report(items).problems], [])


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def test_each_made_passes(self) -> None:
        from forge_checks.classes import Verdict
        from forge_plan import plan
        from forge_spec.lock import lock
        from test_v2_plan_build import judged_plan

        for name, items in {**MADE, "a rib's top rounded 0.64": _items(RIB, "top", 0.64),
                            "a cylinder's top bevelled 2.94": _items(CYLINDER, "top", 2.94, bevel=True)}.items():  # fmt: skip
            with self.subTest(name):
                confirmed = lock(_report(items), BRIEF, by="draft", strict=False)
                built, accounting, failed = judged_plan(confirmed.spec, plan(confirmed))
                self.assertIsNone(built.gap, built.refusals)
                self.assertIs(accounting.verdict, Verdict.PASS, accounting.misses[:3])
                self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()

"""V2: what lies inside a leaning box, or in the wall of a hollowed body turned in its face or leaning on it
(docs/V2-stage4b-0d1.md, 12; placement._inside_body): held to the judge's own shapes, and asked about.

The solver asked about what is on a face lying inside another body, and about a
joint under one, but not where that body was a leaning block or post; and of a
hollowed one it knew the box round its hollow as it stands unturned, so that a
turned one's was read askew.
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v2_short import confirmed, item, said


def _on_a_block(draws: random.Random) -> list[dict[str, Any]]:
    """A block, a post or a rod on a side of a big block, turned or leaning or both, hollowed or not."""
    kind = draws.choice(["block", "post", "cylinder"])
    side, axes = draws.choice([("+z", "xy"), ("+x", "yz"), ("-y", "xz")])
    high = draws.uniform(6.0, 20.0)
    if kind == "cylinder":
        sizes = {"diameter": draws.uniform(3.0, 9.0), "length": high}
    else:
        sizes = {"length": draws.uniform(3.0, 9.0), "width": draws.uniform(3.0, 9.0), "height": high}
    fields: dict[str, Any] = {k: round(x, 2) for k, x in sizes.items()}
    if draws.random() < 0.6:
        fields["place"] = {"turn": round(draws.uniform(-80.0, 80.0), 1)}
    if draws.random() < 0.75:
        fields.update(tilt=round(draws.uniform(5.0, 40.0), 1), tilt_towards=draws.choice("+-") + draws.choice(axes))
    items = [item("a", "block", length=60, width=60, height=60), item("b", kind, on=("a", side), **fields)]
    if kind != "post" and draws.random() < 0.6:
        items.append(item("s", "shell", of="b", thickness=0.6, open=()))
    return items


class InsideTests(unittest.TestCase):
    def as_judged(self, items: list[dict[str, Any]], points: Any, count: int = 800) -> tuple[int, int]:
        """How many points round ``b`` were asked about, each as the judge has it, and how many are in it."""
        from forge_checks.judge import Judge
        from forge_checks.view import Side
        from forge_spec.placement import _inside_body, solve

        spec = confirmed(items).spec
        layout = solve(spec)
        body, copy = next(i for i in spec.items if i.id == "b"), layout.instances["b"][0]
        assert copy.lo is not None and copy.hi is not None
        lo, hi = np.array(copy.lo) - 1.0, np.array(copy.hi) + 1.0
        p = lo + points.random((count, 3)) * (hi - lo)
        if copy.host is not None:  # of what is behind the face, the big block has its own say
            p = p[((p - np.array(copy.origin)) * np.array(copy.normal)).sum(axis=1) > 1e-3]
        sides = Judge.of(spec).part.classify(p)
        mine = np.array([_inside_body(body, copy, (float(x), float(y), float(z)), layout) for x, y, z in p])
        self.assertFalse(np.any(mine & (sides == Side.OUT)), items)
        self.assertFalse(np.any(~mine & (sides == Side.IN)), items)
        return len(p), int(mine.sum())

    def test_as_the_judge_makes_it(self) -> None:
        from forge_spec.lock import LockError

        draws, points = random.Random(3), np.random.default_rng(3)
        asked = held = 0
        for _ in range(30):
            try:
                found = self.as_judged(_on_a_block(draws), points)
            except LockError:  # sizes that don't fit: asked about, not placed
                continue
            asked, held = asked + found[0], held + found[1]
        self.assertGreater(asked, 10000)
        self.assertGreater(held, 1500)

    def test_the_walls_of_a_round_hollow(self) -> None:
        plate, points = item("a", "block", length=80, width=80, height=20), np.random.default_rng(4)
        cone = item("b", "cone", base_diameter=20, top_diameter=8, length=20, on=("a", "+z"))
        dome = item("b", "sphere", diameter=30, portion="upper_half", on=("a", "+z"))
        free = item("b", "sphere", diameter=30, portion="upper_half", turns=(("x", 40.0),))
        for body, opened in ((cone, ()), (cone, ("+end",)), (cone, ("-end",)), (dome, ()), (free, ("-end",)),
                             (item("b", "sphere", diameter=30, portion="whole"), ())):  # fmt: skip
            with self.subTest(body=body, opened=opened):
                shell = item("s", "shell", of="b", thickness=1.5, open=opened)
                _, held = self.as_judged([*([plate] if "on" in body else []), body, shell], points, 2000)
                self.assertGreater(held, 100)

    def test_what_is_on_a_face_inside_one_is_asked_about(self) -> None:
        def stood(tilt: float, u: float) -> list[dict[str, Any]]:
            return [item("a", "block", length=80, width=60, height=10),
                    item("c", "block", length=10, width=10, height=8, on=("a", "+z")),
                    item("b", "block", length=24, width=24, height=30, on=("a", "+z"), place={"u": u}, tilt=tilt,
                         tilt_towards="+u"),
                    item("h", "boss", diameter=3, height=2, on=("c", "+z"))]  # fmt: skip

        asked = "inside b copy 1"
        self.assertTrue(any(asked in line for line in said(stood(15.0, -4.0))), said(stood(15.0, -4.0)))
        # Standing the other way, or farther off, it leans away from it, or past it.
        self.assertFalse(any(asked in line for line in said(stood(15.0, -24.0))))


if __name__ == "__main__":
    unittest.main()

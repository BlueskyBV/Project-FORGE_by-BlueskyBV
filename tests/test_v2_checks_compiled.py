"""V2: the judge's compiled core (``native/forge_numeric_native/src/solids.rs``, ``forge_checks.compiled``) held to the
NumPy code it stands for, bit for bit (V2-stage4b-0d1.md, step 1): which side of a part a point is on, how near its
surface comes, where lines and circles cross it, and the points its surface is covered by, on parts of every solid the
judge has; and the blocks of cells a large surface is looked at in, held to all of them at once.
"""

from __future__ import annotations

import sys
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import forge_checks.oracle as judge
from forge_checks import compiled
from forge_checks.place import place
from forge_checks.view import Resolution
from forge_numeric import vector as fv
from v2_short import THROUGH, confirmed, item, outline

PARTS: dict[str, list[dict[str, Any]]] = {
    "a block bored, rounded and bevelled": [
        item("a", "block", length=40, width=30, height=12),
        item("h", "hole", on=("a", "+z"), diameter=6, countersink=(9, 90), depth=THROUGH, place={"u": 6.0}),
        item("p", "pocket", shape="hexagon", on=("a", "+z"), across_flats=8, depth=5, place={"u": -9.0, "turn": 17.0}),
        item("f", "fillet", radius=2, edges=("a", "vertical")),
        item("c", "chamfer", size=1, edges=("a", "top"))],
    "a ball with what stands on it, and in it": [
        item("a", "sphere", diameter=30, portion="whole"),
        item("b", "boss", diameter=6, height=7, on=("a", "surface"), place={"latitude": 40.0, "angle": 25.0}),
        item("s", "slot", on=("a", "surface"), width=5, length=12, along="y", ends="round", depth=6,
             place={"latitude": -10.0, "angle": 200.0})],
    "a cone and a tube, hollowed and rounded": [
        item("a", "cone", base_diameter=30, top_diameter=16, length=25),
        item("t", "tube", outer_diameter=14, inner_diameter=8, length=20, on=("a", "+end")),
        item("f", "fillet", radius=1.5, edges=("t", "outer")),
        item("s", "shell", of="a", thickness=2, open=("-end",))],
    "outlines pushed and turned": [
        item("a", "extrusion", profile=outline((0.0, 0.0), (20.0, 0.0), (20.0, 10.0, 20.0, 5.0), (0.0, 10.0)), length=8),
        item("r", "revolution", profile=outline((0.0, 0.0), (5.0, 0.0), (5.0, 6.0), (2.0, 9.0), (0.0, 9.0)), on=("a", "+end"),
             place={"u": 3.0})],
    "letters, and a thread": [
        item("a", "cylinder", diameter=16, length=30),
        item("t", "thread", of="a", designation="M16", hand="right", length=12),
        item("x", "text", text="F&8", height=3, depth=0.4, mode="engrave", on=("a", "+end"))],
    "a block leaning, letters raised on it": [
        item("a", "block", length=40, width=40, height=10),
        item("b", "block", length=16, width=12, height=14, on=("a", "+z"), tilt=20, tilt_towards="+u", place={"turn": 30.0}),
        item("x", "text", text="q%", height=4, depth=0.6, mode="emboss", on=("b", "+z"))],
    "a boss leaning, its joint rounded, and a leaning hole's rim": [
        item("a", "block", length=60, width=40, height=12),
        item("b", "boss", diameter=8, height=16, on=("a", "+z"), tilt=25, tilt_towards="+u", place={"u": -14.0}),
        item("h", "hole", on=("a", "+z"), diameter=7, depth=THROUGH, tilt=20, tilt_towards="-v", place={"u": 14.0}),
        item("f", "fillet", radius=1.5, edges=("b", "joint", "a")),
        item("g", "fillet", radius=1, edges=("h", "top"))],
}  # fmt: skip


def _part(items: list[dict[str, Any]]) -> judge.Oracle:
    spec = confirmed(items).spec
    return judge.oracle(spec, place(spec))


@unittest.skipIf(fv.library() is None, "no compiled library here")
class CompiledTests(unittest.TestCase):
    def same(self, ask: Callable[[], Any]) -> Any:
        """The compiled answer, held to NumPy's."""
        found = ask()
        with fv.numpy_twin():
            held = ask()
        for a, b in zip(found if isinstance(found, tuple) else (found,), held if isinstance(held, tuple) else (held,), strict=True):
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
        return found

    def points(self, part: judge.Oracle, rng: np.random.Generator) -> np.ndarray:
        """Points all about a part, and on its steps' surfaces and just off them."""
        found = [rng.uniform(np.asarray(part.lo) - 1.0, np.asarray(part.hi) + 1.0, (2500, 3))]
        for surface in part.surfaces()[:40]:
            u, v = (rng.uniform(0.0, size, 40) for size in surface.patch.size)
            x, n, _ = surface.patch.at(u, v)
            found += [x, x + 1e-6 * n, x - 3e-10 * n, x + 0.01 * n]
        return np.concatenate(found)

    def test_every_answer_is_numpy_s(self) -> None:
        for name, items in PARTS.items():
            with self.subTest(name):
                part = _part(items)
                self.assertIsNotNone(part._compiled)
                rng = np.random.default_rng(7)
                points = self.points(part, rng)
                sides = self.same(lambda part=part, points=points: part._replay(points))
                self.assertIsNotNone(sides)
                for form in (judge.INNER, judge.OUTER):
                    for reach, enough in ((1.0, np.inf), (1e-3, 1e-3), (5.0, 0.5)):
                        self.same(lambda part=part, points=points, form=form, reach=reach, enough=enough:
                                  judge._fold(part, points, form, reach, enough))  # fmt: skip
                ways = np.concatenate([np.repeat(np.eye(3), 20, axis=0), np.asarray(fv.unit(rng.normal(size=(240, 3))))])
                starts, long = points[rng.integers(0, len(points), len(ways))], rng.uniform(0.1, 40.0, len(ways))
                self.same(lambda part=part, starts=starts, ways=ways, long=long: judge._places(part, starts, ways, long))
                for k in range(8):
                    w = ways[60 + k]
                    u = np.asarray(fv.unit(np.cross(w, (0.3, 0.5, 0.7))))
                    v = np.asarray(fv.unit(np.cross(w, u)))
                    centre, radius = points[int(rng.integers(0, len(points)))], float(rng.uniform(0.05, 8.0))
                    self.same(lambda part=part, centre=centre, u=u, v=v, radius=radius: judge._around(part, centre, u, v, radius))

    def test_a_part_covered(self) -> None:
        for name in ("a block bored, rounded and bevelled", "letters, and a thread",
                     "a boss leaning, its joint rounded, and a leaning hole's rim"):  # fmt: skip
            with self.subTest(name):
                part = _part(PARTS[name])

                def covered(part: judge.Oracle = part) -> tuple[Any, ...]:
                    found = judge._coverage(part, Resolution(0.8), 0.1)
                    return found.points, found.normals, found.surface

                self.assertGreater(len(self.same(covered)[0]), 1000)

    def test_a_surface_others_lie_on_or_touch(self) -> None:
        """A cone a post is cut to and whose end is rounded: its side lies on the post's own cone and the rounding's, and
        meets the rounding's torus tangent to it. Only the cells by the post's edges, the end and that line are by
        another surface; every one was, before the cones were told to be one and a torus bounded beside a cell."""
        part = _part([item("a", "cone", base_diameter=80, top_diameter=60, length=80),
                      item("p", "post", length=20, width=15, height=30, on=("a", "side"), place={"angle": 40.0}),
                      item("f", "fillet", radius=24, edges=("a", "bottom"))])  # fmt: skip
        surfaces, n, size = part.surfaces(), 3000, 0.5
        rng, asked = np.random.default_rng(5), 0
        for index, surface in enumerate(surfaces):
            if not isinstance(surface.leaf, judge.Frustum) or type(surface.patch).__name__ != "ConePatch":
                continue
            asked += 1
            u, v = (rng.uniform(size / 2, long - size / 2, n) for long in surface.patch.size)
            wide = np.full(n, size)
            at, normals, _, corners, bend = judge._cells_at(surfaces, np.full(n, index), u, v, wide, wide)
            reach, owners = np.full(n, size / np.sqrt(2.0) + judge.OFF), np.full(n, id(surface.leaf))
            near = self.same(lambda a=(at, corners, normals, reach, owners, bend): judge._near_other(part, *a))
            self.assertLess(float(near.mean()), 0.2)
            self.assertGreater(float(near.mean()), 0.005)
        self.assertGreater(asked, 0)

    def test_shared_among_threads(self) -> None:
        part = _part(PARTS["a ball with what stands on it, and in it"])
        points = np.random.default_rng(3).uniform(-20.0, 40.0, (20_000, 3))
        alone = part._replay(points)
        before = compiled.threads(4)
        try:
            self.assertTrue(np.array_equal(alone, part._replay(points)))
        finally:
            compiled.threads(before)


class BlocksTests(unittest.TestCase):
    def test_blocks_leave_out_only_what_none_keeps(self) -> None:
        # A tube hollowed: its hollow is cut by solids reaching far past it, whose surfaces have many times the cells.
        part = _part(PARTS["a cone and a tube, hollowed and rounded"])
        with mock.patch.object(judge, "_MANY", 64):
            few = judge._coverage(part, Resolution(0.7), 0.1)
        with mock.patch.object(judge, "_MANY", 10**12):
            every = judge._coverage(part, Resolution(0.7), 0.1)
        for a, b in ((few.points, every.points), (few.normals, every.normals), (few.surface, every.surface)):
            self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()

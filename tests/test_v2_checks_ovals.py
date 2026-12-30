"""V2: the judge's ellipse and the pipe round one (`forge_checks.ovals`; V2-stage4b-0d1.md, 6), held to their plain
definitions: the nearest of many points, a sign's change along a line, the ball itself in a leaning rod's corner."""

from __future__ import annotations

import math
import unittest

import numpy as np
from forge_checks.ovals import Oval, Pipe, nearest_on_oval
from forge_checks.shapes import SURFACE, Complement, Frame, Prism, patches
from forge_numeric import vector as fv
from numpy.typing import NDArray

Array = NDArray[np.float64]

SIZES = ((5.0, 3.0), (5.0, 5.0), (40.0, 11.0), (7.0, 6.999999), (1.0, 0.26))


def on_oval(a: float, b: float, n: int) -> Array:
    t = np.arange(n) * (2 * math.pi / n)
    return np.stack([a * np.cos(t), b * np.sin(t)], axis=1)


class NearestOnAnEllipse(unittest.TestCase):
    def test_nearer_than_any_other_point_of_it(self) -> None:
        rng = np.random.default_rng(3)
        for a, b in SIZES:
            with self.subTest(a=a, b=b):
                bent = np.stack([(a * a - b * b) / a * np.cos(np.linspace(0, 6.2, 60)) ** 3,
                                 (b * b - a * a) / b * np.sin(np.linspace(0, 6.2, 60)) ** 3], axis=1)  # fmt: skip
                xy = np.concatenate([rng.uniform(-2 * a, 2 * a, (300, 2)), rng.normal(size=(200, 2)) * 1e-9, bent,
                                     bent * (1 + 1e-13), on_oval(a, b, 90), on_oval(a, b, 90) * (1 + 1e-12),
                                     np.stack([np.linspace(-1.2 * a, 1.2 * a, 41), np.zeros(41)], axis=1),
                                     np.stack([np.linspace(-1.2 * a, 1.2 * a, 41), np.full(41, 1e-200)], axis=1),
                                     np.stack([np.zeros(41), np.linspace(-1.2 * b, 1.2 * b, 41)], axis=1)])  # fmt: skip
                p, q = nearest_on_oval(xy[:, 0], xy[:, 1], a, b)
                self.assertLess(float(np.abs(np.hypot(p / a, q / b) - 1).max()), 4e-16)
                away = np.hypot(xy[:, 0] - p, xy[:, 1] - q)
                for some in np.array_split(on_oval(a, b, 20000), 20):
                    others = np.hypot(xy[:, :1] - some[None, :, 0], xy[:, 1:] - some[None, :, 1]).min(axis=1)
                    self.assertTrue(np.all(away <= others + 4e-15 * a))

    def test_one_no_longer_than_it_is_wide_is_refused(self) -> None:
        for a, b in ((1.0, 2.0), (1.0, 0.0), (math.inf, 1.0)):
            with self.assertRaises(ValueError):
                nearest_on_oval(np.zeros(1), np.zeros(1), a, b)


#: A frame along no axis of the part's.
ASLANT = Frame.along((3.0, -2.0, 1.0), (0.3, -0.5, 0.8))


class SolidsOfAnEllipse(unittest.TestCase):
    solids = (Pipe(ASLANT, 9.0, 6.0, 1.5), Pipe(ASLANT, 4.0, 4.0, 1.0), Prism(ASLANT, Oval(9.0, 6.0), -1.0, 4.0))

    def test_a_line_crosses_where_its_side_changes(self) -> None:
        rng = np.random.default_rng(4)
        for solid in self.solids:
            with self.subTest(solid=solid):
                lo, hi = np.asarray(solid.lo), np.asarray(solid.hi)
                ways = rng.normal(size=(200, 3))
                ways /= np.linalg.norm(ways, axis=1)[:, None]
                origins = rng.uniform(lo, hi, (200, 3)) - 5.0 * ways
                found = solid.crossings(origins, ways)
                steps = np.linspace(-20.0, 40.0, 6001)
                points = origins[:, None] + steps[None, :, None] * ways[:, None]
                held = solid.signed_distance(points.reshape(-1, 3)).reshape(200, -1) < 0
                for i in range(200):
                    mine = np.unique(np.round(found[i][np.isfinite(found[i])], 7))
                    for k in np.flatnonzero(held[i, 1:] != held[i, :-1]):
                        self.assertTrue(np.any((mine >= steps[k] - 1e-6) & (mine <= steps[k + 1] + 1e-6)), (i, steps[k]))
                    on = origins[i] + mine[:, None] * ways[i]
                    self.assertLess(float(np.abs(solid.signed_distance(on)).max(initial=0.0)), 1e-6)

    def test_a_circle_crosses_where_its_side_changes(self) -> None:
        rng = np.random.default_rng(5)
        for solid in self.solids:
            for _ in range(25):
                frame = Frame.along(rng.uniform(solid.lo, solid.hi), rng.normal(size=3))
                centre, u, v = (np.asarray(x) for x in (frame.origin, frame.u, frame.v))
                radius = float(rng.uniform(0.5, 9.0))
                found = solid.circle_crossings(centre, u, v, radius)
                turns = np.linspace(0.0, 2 * math.pi, 8001)
                points = centre + radius * (np.cos(turns)[:, None] * u + np.sin(turns)[:, None] * v)
                held = solid.signed_distance(points) < 0
                for k in np.flatnonzero(held[1:] != held[:-1]):
                    self.assertTrue(np.any((found >= turns[k] - 1e-9) & (found <= turns[k + 1] + 1e-9)), (turns[k], found))
                self.assertTrue(np.all(np.diff(found) > 0))

    def test_its_patches_lie_on_it_and_no_step_goes_farther_than_its_parameters(self) -> None:
        rng = np.random.default_rng(6)
        for solid in (*self.solids, Complement(self.solids[0])):
            for patch in patches(solid, solid.lo, solid.hi):
                with self.subTest(patch=type(patch).__name__):
                    size = np.asarray(patch.size)
                    uv = rng.uniform(0.0, 1.0, (4000, 2)) * size
                    points, normals, on = patch.at(uv[:, 0], uv[:, 1])
                    self.assertLess(float(np.abs(solid.signed_distance(points[on])).max()), 1e-12)
                    _, there = solid.nearest(points[on] + 1e-3 * normals[on])
                    self.assertGreater(float(fv.dot(there, normals[on]).min()), 1 - 1e-6)
                    near = np.clip(uv + rng.normal(size=uv.shape) * 0.3, 0.0, size)
                    beside, _, _ = patch.at(near[:, 0], near[:, 1])
                    self.assertTrue(np.all(np.linalg.norm(beside - points, axis=1) <= np.linalg.norm(near - uv, axis=1) + 1e-12))
                    for k in np.flatnonzero(on)[:20]:
                        self.assertLess(float(np.linalg.norm(patch.foot(points[k]) - points[k])), 1e-9)

    def test_a_pipe_is_one_smooth_facet_and_its_nearest_points_are_its_own(self) -> None:
        pipe = self.solids[0]
        rng = np.random.default_rng(7)
        points = rng.uniform(np.asarray(pipe.lo) - 1, np.asarray(pipe.hi) + 1, (2000, 3))
        at, normal = pipe.nearest(points)
        self.assertLess(float(np.abs(pipe.signed_distance(at)).max()), 1e-12)
        sd = pipe.signed_distance(points)
        self.assertLess(float(np.abs(np.linalg.norm(points - at, axis=1) - np.abs(sd)).max()), 1e-12)
        self.assertLess(float(np.abs(points - at - sd[:, None] * normal).max()), 1e-12)
        local = pipe.locals(at)
        self.assertTrue(np.all(local.where == SURFACE))
        for wide in (4.0, 5.0):
            with self.assertRaises(ValueError):
                Pipe(ASLANT, 9.0, 6.0, wide)


if __name__ == "__main__":
    unittest.main()

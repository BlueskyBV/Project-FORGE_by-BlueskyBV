"""V2: where what leans meets its face, rounded or bevelled (`docs/definitions/edges.md`, "A leaning item's edges";
V2-stage4b-0d1.md, 6): a leaning post's, block's, boss's and cylinder's joint, and a leaning hole's rim.

- What a ball leaves in the corner, held to the ball itself.
- The solver: how big fits, and what it asks about.
- Built, judged, and told from what is nearly it: OpenCascade's own fillet there, 2.5 micrometres off the ball's.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_fuzz
from forge_checks.csg import bound
from forge_checks.ovals import nearest_on_oval
from forge_checks.rounds import CannotMakeError, OvalEdge, make_oval
from v2_occ import needs_occ
from v2_short import THROUGH, confirmed, item

Array = NDArray[np.float64]

PLATE = item("p", "block", length=80, width=60, height=20)


def leaning(kind: str, tilt: float, towards: str = "+u", **fields: Any) -> dict[str, Any]:
    return item("x", kind, on=("p", "+z"), tilt=tilt, tilt_towards=towards, place=fields.pop("place", {}), **fields)


def boss(tilt: float, towards: str = "+u", **more: Any) -> dict[str, Any]:
    return leaning("boss", tilt, towards, **{"diameter": 8, "height": 25, **more})


def post(tilt: float, towards: str = "+u", **more: Any) -> dict[str, Any]:
    return leaning("post", tilt, towards, **{"length": 8, "width": 6, "height": 25, **more})


def hole(tilt: float, towards: str = "+u", **more: Any) -> dict[str, Any]:
    return leaning("hole", tilt, towards, **{"diameter": 8, "depth": 10, **more})


def fillet(radius: float, *of: str) -> dict[str, Any]:
    return item("r", "fillet", radius=radius, edges=of or ("x", "joint", "p"))


def chamfer(size: float, *of: str) -> dict[str, Any]:
    return item("r", "chamfer", size=size, edges=of or ("x", "joint", "p"))


class WhatTheBallLeaves(unittest.TestCase):
    def left_by_the_ball(self, points: Array, edge: OvalEdge, size: float) -> NDArray[np.bool_]:
        """Of points past the face and outside the side: those no ball holds whose centre is at least its radius from
        both. The nearest such centre: straight up, straight out from the axis, or on the edge between the two."""
        lean, across, _, _ = edge.ways()
        n, a, r = np.asarray(edge.normal), np.asarray(edge.axis), edge.radius
        d = points - np.asarray(edge.point)
        z = d @ n

        def from_axis(p: Array) -> tuple[Array, Array]:
            out = p - (p @ a)[:, None] * a
            return np.linalg.norm(out, axis=1), out

        rho, out = from_axis(d)
        raised = d + np.maximum(size - z, 0.0)[:, None] * n
        up = np.where(from_axis(raised)[0] >= r + size, np.maximum(size - z, 0.0), np.inf)
        pushed = d + (np.maximum(r + size - rho, 0.0) / np.maximum(rho, 1e-12))[:, None] * out
        aside = np.where(pushed @ n >= size, np.maximum(r + size - rho, 0.0), np.inf)
        frame, long, short = edge.spine(size)
        x, y = (points - np.asarray(frame.origin)) @ lean, (points - np.asarray(frame.origin)) @ across
        p, q = nearest_on_oval(x, y, long, short)
        ridge = np.hypot(np.hypot(x - p, y - q), z - size)
        return (z > 0) & (rho > r) & (np.minimum(np.minimum(up, aside), ridge) > size)

    def test_the_corner_is_what_no_ball_reaches(self) -> None:
        rng = np.random.default_rng(8)
        for tilt in (4.0, 25.0, 50.0, 70.0):
            for radius, size in ((10.0, 1.0), (5.0, 2.0), (3.0, 1.2)):
                c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
                edge = OvalEdge((3.0, -1.0, 2.0), (0.0, 0.0, 1.0), (0.6 * s, 0.8 * s, c), radius)
                if not edge.fits(size):
                    with self.assertRaises(CannotMakeError):
                        make_oval(edge, size, True, lambda *_: self.fail("asked of the shape"))
                    continue
                with self.subTest(tilt=tilt, radius=radius, size=size):
                    frame, long, short = edge.spine(size)
                    x, y = rng.uniform(-long - size, long + size, 40000), rng.uniform(-short - size, short + size, 40000)
                    points = frame.world(x, y, rng.uniform(-size, 1.2 * size, 40000))
                    left = self.left_by_the_ball(points, edge, size)
                    held = bound(edge.node(size), points) < 0
                    self.assertGreater(int(left.sum()), 200)
                    self.assertTrue(np.array_equal(left, held))

    def test_where_it_rests(self) -> None:
        edge = OvalEdge((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (math.sin(0.5), 0.0, math.cos(0.5)), 4.0)
        frame, long, short = edge.spine(1.5)
        for turn in np.linspace(0.0, 6.0, 13).tolist():
            flat, side = edge.touches(1.5, turn)
            self.assertAlmostEqual(float(flat[2]), 0.0, places=12)
            axis = np.asarray(edge.axis)
            self.assertAlmostEqual(float(np.linalg.norm(side - (side @ axis) * axis)), 4.0, places=12)
            centre = flat + np.array([0.0, 0.0, 1.5])
            self.assertAlmostEqual(float(np.linalg.norm(centre - side)), 1.5, places=12)
            x, y = (float(centre @ np.asarray(w) - np.asarray(frame.origin) @ np.asarray(w)) for w in (frame.u, frame.v))
            self.assertAlmostEqual((x / long) * (x / long) + (y / short) * (y / short), 1.0, places=12)
            self.assertAlmostEqual(float(edge.at(turn)[0][2]), 0.0, places=12)


class TheSolver(unittest.TestCase):
    def said(self, *items: dict[str, Any]) -> str:
        found = v2_fuzz.ends([PLATE, *items], judged=False)
        return " ".join(found["why"]) if found["outcome"] == "said" else found["outcome"]

    def test_how_big_fits(self) -> None:
        # The ball under a boss leaning 45 degrees rests R(1 + sin)/cos further out than its foot: 8 mm to the edge.
        near = boss(45.0, place={"u": 40 - 4 * math.sqrt(2) - 8})
        most = 8 * math.cos(math.radians(45)) / (1 + math.sin(math.radians(45)))
        self.assertIn(f"less than {most:.4g} mm: the face beyond its foot", self.said(near, fillet(most + 0.1)))
        self.assertIn("too narrow to measure", self.said(near, fillet(most - 0.01)))
        # Up its side: (size + (R + size) sin)/cos along its axis, 25 mm of it.
        c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
        self.assertIn(f"less than {(25 * c - 4 * s) / (1 + s):.4g} mm: its side", self.said(boss(30.0), fillet(20.0)))
        # Where its foot bends most the ball rolls no more: size (1 - cos) = R cos.
        steep = math.cos(math.radians(74))
        self.assertIn(f"less than {4 * steep / (1 - steep):.4g} mm: how tightly", self.said(boss(74.0, height=60), fillet(1.6)))
        # A hole's wall, down from its rim.
        deep = (10 * c - 4 * s) / (1 + s)
        self.assertIn(f"less than {deep:.4g} mm: its side", self.said(hole(30.0), fillet(deep + 0.1, "x", "top")))

    def test_what_is_asked_and_what_waits(self) -> None:
        self.assertIn("doesn't bevel it yet", self.said(boss(20.0), chamfer(1.0)))
        self.assertIn("doesn't bevel it yet", self.said(hole(20.0), chamfer(1.0, "x", "top")))
        self.assertIn("run into its joint", self.said(post(20.0), item("v", "fillet", radius=1, edges=("x", "vertical")), fillet(1.0)))
        beside = item("h", "hole", on=("p", "+z"), diameter=4, depth=5, place={"u": 9.5})
        self.assertIn("would run into it", self.said(boss(30.0), beside, fillet(2.0)))
        self.assertIn("would run into it", self.said(hole(30.0, "-u"), item("k", "hole", on=("p", "+z"), diameter=4, depth=5,
                                                                          place={"u": 9.5}), fillet(2.0, "x", "top")))  # fmt: skip
        rim = item("e", "chamfer", size=2, edges=("p", "top"))
        self.assertIn("starts on that face", self.said(boss(30.0, place={"u": 30}), fillet(2.0), rim))
        self.assertIn("not all of them at once", self.said(post(20.0), item("r", "fillet", radius=1, edges=("x", "all"))))


@needs_occ
class BuiltAndJudged(unittest.TestCase):
    def passes(self, *items: dict[str, Any], files: bool = False) -> None:
        found = v2_fuzz.ends([PLATE, *items], files=files)
        self.assertEqual((found["outcome"], found.get("why", [])), ("passed", []))

    def test_a_joint_named_from_either_side(self) -> None:
        for of in (("x", "joint", "p"), ("p", "joint", "x")):
            with self.subTest(of=of):
                self.passes(boss(25.0), fillet(1.5, *of))

    def test_boxes(self) -> None:
        self.passes(post(35.0, place={"turn": 25.0}), fillet(1.5))
        self.passes(post(65.0, "-v"), chamfer(1.0))
        self.passes(leaning("block", 12.0, "-u", length=7, width=10, height=25), chamfer(1.5))

    def test_round_ones_and_their_files(self) -> None:
        self.passes(boss(20.0), fillet(1.5), files=True)
        self.passes(leaning("cylinder", 60.0, "-v", diameter=9, length=30), fillet(0.6))

    def test_rims(self) -> None:
        self.passes(hole(20.0), fillet(1.5, "x", "top"), files=True)
        self.passes(hole(40.0, "-v", diameter=6, depth=THROUGH), fillet(1.5, "x", "top"))
        self.passes(hole(20.0, diameter=5, depth=THROUGH, counterbore=(10, 6)), fillet(1.0, "x", "top"))

    def test_the_balls_surface_is_the_pipes_and_opencascades_fillet_is_not_it(self) -> None:
        from forge_checks.judge import Judge
        from forge_checks.ovals import Pipe
        from forge_checks.view import ViewProxy
        from forge_occ.make import _rounder, round_edges
        from forge_occ.occt import edges, is_valid
        from forge_occ.planned import build_plan
        from forge_occ.rolled import aslant, rolled_surface
        from forge_occ.sections import _faces_of, edge_faces
        from forge_occ.view import BrepView
        from forge_plan import plan
        from OCP.TopoDS import TopoDS

        judge = Judge.of(confirmed([PLATE, boss(20.0), fillet(1.5)]).spec)
        part = build_plan(plan(confirmed([PLATE, boss(20.0)]))).result
        assert part is not None
        beside = edge_faces(part.shape)
        corners = [(e, c) for e in edges(part.shape) if (c := aslant(e, _faces_of(TopoDS.Edge(e), beside))) is not None]
        self.assertEqual(len(corners), 1)
        edge, corner = corners[0]
        self.assertTrue(corner.inside)
        oval = OvalEdge(*(tuple(float(x) for x in v) for v in (corner.point, corner.normal, corner.axis)), corner.radius)  # type: ignore[arg-type]
        pipe = Pipe(*oval.spine(1.5), 1.5)
        surface = rolled_surface(corner, 1.5)
        points = np.array([surface.Value(u, v).Coord() for u in np.linspace(0, 4, 81).tolist()
                           for v in np.linspace(0, 1, 9).tolist()])  # fmt: skip
        self.assertLess(float(np.abs(pipe.signed_distance(points)).max()), 1e-13)
        ours = round_edges(part.shape, [edge], 1.5).shape
        theirs = _rounder(part.shape, [edge], [1.5], False, (1e-4, 1e-7, 1e-8, 1e-7, 1e-8, 1e-6)).Shape()
        self.assertTrue(is_valid(ours) and is_valid(theirs))
        for shape, held in ((ours, True), (theirs, False)):
            verdict = judge.view(ViewProxy(BrepView(shape)), "B-rep", 7)
            self.assertEqual(verdict.passed, held)


if __name__ == "__main__":
    unittest.main()

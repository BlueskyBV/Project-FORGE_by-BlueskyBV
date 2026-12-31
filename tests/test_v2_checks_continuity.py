"""V2 stage 4b.0d1, step 6: how a part's faces meet along its edges (forge_checks.continuity; docs/V2-stage4b-0d1.md, 14).

What a STEP file's faces say of each edge: the angle there, inside or outside a corner, and how each face curves going
across it. The judge's word: a part as asked passes, whatever it is made of; a face turned from the spec's, or two that
should run on into each other and meet at an angle, however slight, is held.
"""

from __future__ import annotations

import contextlib
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2_exit4
from forge_checks.capabilities import SOURCES, answers
from forge_checks.classes import Verdict
from forge_checks.continuity import SMOOTH, JoinsCheck, grade, judge_joins
from forge_checks.judge import Judge
from forge_checks.oracle import oracle
from forge_checks.place import place
from forge_checks.stepview import open_step
from forge_checks.view import Capability, Joins, ViewError, ViewProxy
from forge_numeric import vector as fv
from v2_occ import needs_occ
from v2_short import confirmed, item

with contextlib.suppress(ImportError):  # no OpenCascade here: every class that needs it is skipped
    from forge_occ.export import StepPart, write_step
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakePrism,
        BRepPrimAPI_MakeSphere,
    )
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS


def _joins(shape: Any) -> Joins:
    return ViewProxy(open_step(write_step([StepPart("part", shape)]))).joins()


def _built(items: list[dict[str, Any]]) -> tuple[Any, Any]:
    from forge_occ.planned import build_plan
    from forge_plan import plan

    asked = confirmed(items)
    built = build_plan(plan(asked))
    assert built.result is not None, built.gap
    return oracle(asked.spec, place(asked.spec)), built.result.shape


def _turned(joins: Joins, rows: Any, which: int, by: float) -> Joins:
    """The same, one of the faces at some places turned about the way square to its normal and the other's by so many
    radians, away from the other's."""
    normals = np.array(joins.normals)
    for k in np.flatnonzero(rows).tolist():
        n = normals[k, which]
        side = np.cross(n, [0.6, 0.0, 0.8] if abs(n[0]) < 0.5 else [0.0, 0.6, 0.8])
        n = n + math.tan(by) * side / float(fv.norm(side))
        normals[k, which] = n / float(fv.norm(n))
    a, b = normals[:, 0], normals[:, 1]
    turn = 2.0 * fv.arctan2(fv.norm(a - b, axis=1), fv.norm(a + b, axis=1))
    return replace(joins, normals=normals, turn=np.where(joins.turn < 0.0, -turn, turn))


@needs_occ
class WhatAFileSays(unittest.TestCase):
    def test_corners_outside_and_inside(self) -> None:
        box = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 30.0, 20.0, 10.0).Shape()
        joins = _joins(box)
        self.assertEqual(sorted(grade(joins).values()), ["outside"] * 12)
        self.assertLess(float(np.abs(joins.turn - math.pi / 2).max()), 1e-12)
        self.assertEqual(float(np.abs(joins.bends).max()), 0.0)
        rod = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(15.0, 10.0, 10.0), gp_Dir(0.0, 0.0, 1.0)), 4.0, 8.0).Shape()
        found = grade(_joins(BRepAlgoAPI_Fuse(box, rod).Shape()))
        # Its joint in two halves, its rim too, and the two lines its side is cut in halves along.
        self.assertEqual({name: list(found.values()).count(name) for name in ("outside", "inside", "G1", "G2", "both")},
                         {"outside": 14, "inside": 2, "G1": 0, "G2": 2, "both": 0})  # fmt: skip

    def test_smooth_ones_and_how_they_curve(self) -> None:
        box = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 30.0, 20.0, 10.0).Shape()
        round_ = BRepFilletAPI_MakeFillet(box)
        found = TopExp_Explorer(box, TopAbs_EDGE)
        round_.Add(2.5, TopoDS.Edge_s(found.Current()) if hasattr(TopoDS, "Edge_s") else TopoDS.Edge(found.Current()))
        joins = _joins(round_.Shape())
        found = grade(joins)
        self.assertEqual(list(found.values()).count("G1"), 2)
        smooth = np.isin(joins.edge, [e for e, name in found.items() if name == "G1"])
        self.assertLess(float(np.abs(joins.turn[smooth]).max()), 1e-9)
        bends = np.sort(np.array(joins.bends)[smooth], axis=1)
        self.assertLess(float(np.abs(bends - [0.0, 1.0 / 2.5]).max()), 1e-6)
        # A rod's end a half ball: its side runs straight on, the ball curves away at once.
        rod = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 12.0).Shape()
        ball = BRepPrimAPI_MakeSphere(gp_Ax2(gp_Pnt(0.0, 0.0, 12.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 0.0, math.pi / 2).Shape()
        joins = _joins(BRepAlgoAPI_Fuse(rod, ball).Shape())
        rim = [e for e, name in grade(joins).items() if name == "G1"]
        self.assertTrue(rim)
        bends = np.sort(np.array(joins.bends)[np.isin(joins.edge, rim)], axis=1)
        self.assertLess(float(np.abs(bends - [0.0, 0.2]).max()), 1e-6)

    def test_moved_and_held_to_its_contract(self) -> None:
        box = BRepPrimAPI_MakeBox(gp_Pnt(0.0, 0.0, 0.0), 30.0, 20.0, 10.0).Shape()
        view = ViewProxy(open_step(write_step([StepPart("part", box)])))
        joins, moved = view.joins(), view.moved(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), (1.0, 2.0, 3.0)).joins()
        x, y, z = joins.points.T
        self.assertLess(float(np.abs(moved.points - np.stack([1.0 - y, 2.0 + x, 3.0 + z], axis=1)).max()), 1e-12)
        self.assertLess(float(np.abs(moved.normals[:, 0, 0] + joins.normals[:, 0, 1]).max()), 1e-12)
        self.assertEqual(moved.turn.tolist(), joins.turn.tolist())
        with self.assertRaises(ViewError):  # not the angles its normals make
            replace(joins, turn=np.array(joins.turn) + 0.1)
        with self.assertRaises(ViewError):
            replace(joins, normals=np.array(joins.normals) * 1.1)

    def test_only_the_file_as_forge_reads_it_is_asked(self) -> None:
        self.assertEqual([s for s in SOURCES if answers(s, Capability.JOINS)], ["step-text"])


ROUNDED = [item("b", "block", length=30, width=20, height=10), item("f", "fillet", radius=2, edges=("b", "vertical"))]
#: Its joint rounded along the curve where it meets the rod's side: what the spec only bounds.
ON_A_ROD = [
    item("r", "cylinder", diameter=24, length=40),
    item("b", "boss", on=("r", "side"), diameter=8, height=6, place={"angle": 30, "z": 0}),
    item("f", "fillet", radius=1.5, edges=("b", "joint", "r")),
]
TAPERED = [
    item("r", "cylinder", diameter=20, length=30),
    item("c", "cone", on=("r", "+end"), base_diameter=20, top_diameter=19, length=30),
]


@needs_occ
class TheJudge(unittest.TestCase):
    def held(self, found: JoinsCheck, why: str) -> None:
        self.assertIs(found.verdict, Verdict.FAIL)
        self.assertIn(why, found.kinks[0].why)

    def test_a_rounding_s_face_turned_a_little(self) -> None:
        part, shape = _built(ROUNDED)
        joins = _joins(shape)
        found = judge_joins(part, joins)
        self.assertIs(found.verdict, Verdict.PASS)
        self.assertEqual((found.edges["outside"], found.edges["G1"], found.open), (16, 8, 0))
        self.assertLess(found.worst, 1e-6)
        smooth = np.isin(joins.edge, [e for e, name in grade(joins).items() if name == "G1"])
        self.assertIs(judge_joins(part, _turned(joins, smooth, 0, 0.5 * SMOOTH)).verdict, Verdict.PASS)
        self.held(judge_joins(part, _turned(joins, smooth, 0, 3.0 * SMOOTH)), "turned 0.03 degrees from the spec's")

    def test_a_rounding_not_tangent(self) -> None:
        """Every place of it within a millionth of a millimetre of the spec's surface, and folds no one asked for."""
        part, shape = _built(ROUNDED)
        for fold, verdict in ((0.0, Verdict.PASS), (0.04, Verdict.FAIL)):
            with self.subTest(fold):
                # The round's middle nearer the corner than its radius: it crosses each face, not touches it.
                made = _round_cornered(30.0, 20.0, 10.0, 2.0, 2.0 * (1.0 - math.cos(math.radians(fold))))
                view = ViewProxy(open_step(write_step([StepPart("part", made)])))
                judged = Judge.of(confirmed(ROUNDED).spec).view(view, "STEP", 7)
                self.assertEqual([h.detector for h in judged.held], [] if verdict is Verdict.PASS else ["joins"])
                assert judged.joins is not None
                self.assertIs(judged.joins.verdict, verdict)
                self.assertEqual(judged.as_dict()["joins"]["verdict"], verdict.value)
                if fold:
                    self.assertAlmostEqual(judged.joins.kinks[0].angle, fold, places=4)
                    self.held(judged.joins, "where the spec's meet smoothly")
        self.assertIs(judge_joins(part, _joins(shape)).verdict, Verdict.PASS)

    def test_a_rounding_along_a_curve(self) -> None:
        """Its own surface is only bounded: that it meets the two faces it rounds smoothly is held all the same."""
        part, shape = _built(ON_A_ROD)
        joins = _joins(shape)
        found = judge_joins(part, joins)
        self.assertIs(found.verdict, Verdict.PASS, found.kinks)
        self.assertGreater(found.open, 0)
        smooth = np.isin(joins.edge, [e for e, name in grade(joins).items() if name == "G1"])
        self.assertTrue(smooth.any())
        x, y, z = joins.points.T
        across = fv.hypot(x, y)
        # On the rod's side, the edge it ends on there; which of its two faces is the rounding's: not turned as the rod's.
        out = np.stack([x / across, y / across, np.zeros_like(z)], axis=1)
        on = smooth & (np.abs(across - 12.0) < 1e-6)
        self.assertTrue(on.any())
        self.assertLess(float(fv.norm(joins.normals[on, 0] - out[on], axis=1).max()), 1e-3)
        # The rod's own face turned is told by the spec's; the rounding's, by its meeting the rod's at an angle.
        rod = int(np.argmin([float(np.abs(joins.bends[on, k]).mean()) for k in (0, 1)]))
        self.held(judge_joins(part, _turned(joins, on, 1 - rod, math.radians(0.5))), "where the spec's meet smoothly")
        self.held(judge_joins(part, _turned(joins, on, 1 - rod, 3.0 * SMOOTH)), "where the spec's meet smoothly")

    def test_two_that_cross_at_a_slight_angle(self) -> None:
        """A cone a degree off a rod's side on its end: an edge asked for, however slight."""
        part, shape = _built(TAPERED)
        joins = _joins(shape)
        slight = np.degrees(np.abs(joins.turn))
        slight = slight[(slight > 0.5) & (slight < 1.5)]
        self.assertAlmostEqual(float(slight.max()), math.degrees(math.atan(0.5 / 30.0)), places=6)
        self.assertIs(judge_joins(part, joins).verdict, Verdict.PASS)

    def test_generated_parts(self) -> None:
        """Letters whose outlines turn a corner by a fiftieth of a degree (27), a cone's point (28), a thread (45)."""
        from forge_eval.generator import generate

        for seed in (27, 28, 45):
            with self.subTest(seed=seed):
                spec = v2_exit4._spec(generate(seed).items)
                _, built = v2_exit4._built(spec)
                found = judge_joins(oracle(spec, place(spec)), _joins(built.result.shape))
                self.assertIs(found.verdict, Verdict.PASS, found.kinks)
                self.assertGreater(sum(found.edges.values()), 50)


def _round_cornered(length: float, width: float, height: float, r: float, off: float) -> Any:
    """A block whose upright edges are rounded by arcs of this radius, their middles ``off`` too near the corners each
    way, so that each crosses the two faces beside it."""
    x, y, c = length / 2.0, width / 2.0, r - off
    s = math.sqrt(r * r - c * c)  # how far along a face from the middle's foot the arc meets it
    wire = BRepBuilderAPI_MakeWire()
    corners = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]  # anticlockwise
    ends = []
    for a, b in corners:
        middle = gp_Pnt(a * (x - c), b * (y - c), 0.0)
        by_x = gp_Pnt(a * x, b * (y - c + s), 0.0)  # where it meets the face across x
        by_y = gp_Pnt(a * (x - c + s), b * y, 0.0)
        first, last = (by_x, by_y) if a * b > 0.0 else (by_y, by_x)
        circle = gp_Circ(gp_Ax2(middle, gp_Dir(0.0, 0.0, 1.0)), r)
        ends.append((first, last, BRepBuilderAPI_MakeEdge(circle, first, last).Edge()))
    for k, (_, last, arc) in enumerate(ends):
        wire.Add(arc)
        wire.Add(BRepBuilderAPI_MakeEdge(last, ends[(k + 1) % 4][0]).Edge())
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, height)).Shape()


if __name__ == "__main__":
    unittest.main()

"""V2 stage 4b.0d1, step 6: Forge's own reading of a STEP file (forge_checks.part21, stepgeom, stepfile, stepview;
docs/V2-stage4b-0d1.md, 10).

The text: every kind of value, and what isn't a file refused. The geometry:
each curve and surface at parameters and back, its derivatives, its chords.
The view: parts OpenCascade makes and writes, beside OpenCascade's own view of
them, their sides, distances, volume, bounds and points; moved. And a file
altered in each way that matters: refused, or held by the judge.
"""

from __future__ import annotations

import contextlib
import math
import re
import unittest
from typing import Any

import numpy as np
from forge_checks import stepgeom as g
from forge_checks.capabilities import QUESTIONS, admit
from forge_checks.part21 import (
    Derived,
    Enum,
    Ref,
    StepTextError,
    StepUnreadError,
    Typed,
    read,
)
from forge_checks.stepfile import parts
from forge_checks.stepview import open_step
from forge_checks.view import Box, Capability, Side, ViewProxy
from forge_numeric import vector as fv
from v2_occ import needs_occ

with contextlib.suppress(ImportError):  # no OpenCascade here: every class that needs it is skipped
    from forge_occ.export import StepPart, read_step, write_step
    from forge_occ.make import boolean
    from forge_occ.occt import volume
    from forge_occ.view import BrepView
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import (
        BRepPrimAPI_MakeBox,
        BRepPrimAPI_MakeCone,
        BRepPrimAPI_MakeCylinder,
        BRepPrimAPI_MakeSphere,
        BRepPrimAPI_MakeTorus,
    )
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

TILTED = g.Placement.of(np.array([1.0, 2.0, 3.0]), np.array([0.6, 0.0, 0.8]), np.array([0.0, 1.0, 0.0]))


def _file(data: str, schema: str = "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }") -> bytes:
    return (f"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
            f"FILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n{data}\nENDSEC;\nEND-ISO-10303-21;\n").encode("ascii")  # fmt: skip


class TheText(unittest.TestCase):
    def test_every_kind_of_value(self) -> None:
        text = read(_file("#1 = A('it''s; #2 /* no comment */',(1,-2.5E-3,.T.),$,*,#2,LENGTH_MEASURE(3.)); /* one; */\n"
                          "#2=(B(1.) C() D((#1,#1)));"))  # fmt: skip
        self.assertEqual(text.schema, "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF")
        self.assertEqual(text[1].args, ("it's; #2 /* no comment */", (1, -2.5e-3, Enum("T")), None, Derived(), Ref(2),
                                        Typed("LENGTH_MEASURE", (3.0,))))  # fmt: skip
        self.assertEqual(text[2].types, {"B": (1.0,), "C": (), "D": ((Ref(1), Ref(1)),)})
        self.assertEqual([i.number for i in text.of("C")], [2])

    def test_what_isn_t_one_is_refused(self) -> None:
        good = _file("#1 = A(1.);").decode("ascii")
        for why, bad in (
            ("doesn't begin", good.replace("ISO-10303-21;\nHEADER", "HEADER")),
            ("ASCII", good.replace("A(1.)", "A('\u00e9')")),
            ("given twice", good.replace("#1 = A(1.);", "#1 = A(1.);\n#1 = A(2.);")),
            ("not an instance", good.replace("#1 = A(1.);", "A(1.);")),
            ("have no end", good.replace("A(1.)", "A((1.)")),
            ("comma", good.replace("A(1.)", "A(1. 2.)")),
            ("can't read", good.replace("A(1.)", "A(1.,%)")),
            ("more is written", good.replace("A(1.)", "A(1.) B(2.)")),
            ("its data has no end", good.split("ENDSEC;\nEND-")[0]),
            ("doesn't end", good.replace("END-ISO-10303-21;", "")),
            ("names no schema", re.sub(r"FILE_SCHEMA.*\n", "", good)),
            ("brackets in brackets", good.replace("A(1.)", "A(" + "(" * 20 + "1." + ")" * 21)),
        ):
            with self.subTest(why=why):
                with self.assertRaises(StepTextError) as raised:
                    read(bad.encode("utf-8"))[1]
                self.assertIn(why, str(raised.exception))

    def test_a_schema_it_doesn_t_read(self) -> None:
        with self.assertRaises(StepUnreadError):
            parts(_file("#1 = A(1.);", schema="IFC4"))


ARC = g.Spline(2, np.array([0.0, 0, 0, 1, 1, 1]), np.array([[3.0, 0.0, 0.0], [3.0, 0.0, 3.0], [0.0, 0.0, 3.0]]),
               np.array([1.0, math.sqrt(0.5), 1.0]))  # fmt: skip
CUBIC = g.Spline(3, np.array([0.0, 0, 0, 0, 1, 2, 2, 2, 2]),
                 np.array([[0.0, 0, 0], [1, 2, 0], [3, 2, 1], [5, 0, 1], [6, 1, 0]], dtype=np.float64))  # fmt: skip
CURVES: dict[str, tuple[g.Curve, float, float]] = {
    "a line": (g.Line(np.array([1.0, 2.0, 3.0]), np.array([0.0, 3.0, 4.0])), -1.0, 2.0),
    "a circle": (g.Circle(TILTED, 5.0, 5.0), -1.0, 4.0),
    "an ellipse": (g.Circle(TILTED, 5.0, 2.0), 0.5, 5.5),
    "a hyperbola": (g.Hyperbola(TILTED, 1.5, 2.0), -1.2, 1.7),
    "a parabola": (g.Parabola(TILTED, 0.7), -3.0, 2.0),
    "a B-spline": (CUBIC, 0.0, 2.0),
    "a rational one": (ARC, 0.0, 1.0),
}


class TheGeometry(unittest.TestCase):
    def test_each_curve(self) -> None:
        for name, (curve, a, b) in CURVES.items():
            with self.subTest(curve=name):
                t = np.linspace(a, b, 400)
                p, d = curve.along(t)
                h = 1e-6
                inner = t[1:-1]
                slope = (curve.points(inner + h) - curve.points(inner - h)) / (2.0 * h)
                np.testing.assert_allclose(d[1:-1], slope, atol=1e-6)
                back = curve.params(p)
                if curve.period is not None:
                    back = t + (back - t + math.pi) % (2.0 * math.pi) - math.pi
                np.testing.assert_allclose(back, t, atol=1e-9)
                # Its chords stray no farther than they are cut for.
                for off in (1e-3, 1e-5):
                    n = curve.steps(a, b, off)
                    ends = np.linspace(a, b, n + 1)
                    chord = curve.points(ends)
                    middle = curve.points((ends[1:] + ends[:-1]) / 2.0)
                    way = chord[1:] - chord[:-1]
                    side = np.cross(middle - chord[:-1], way) / np.maximum(fv.norm(way, axis=1), 1e-300)[:, None]
                    self.assertLessEqual(float(fv.norm(side, axis=1).max()), off * 1.001)

    def test_the_library_s_and_numpy_s_are_the_same(self) -> None:
        rng = np.random.default_rng(1)
        ways = [np.concatenate([np.zeros(p + 1), np.sort(rng.uniform(0.0, 3.0, n - p - 1)), np.full(p + 1, 3.0)])
                for p, n in ((3, 6), (2, 9))]  # fmt: skip
        poles, weights = rng.normal(size=(6, 9, 3)), rng.uniform(0.5, 2.0, (6, 9))
        surfaces = [g.SplineSurface((3, 2), (ways[0], ways[1]), poles, w) for w in (None, weights)]
        u, v = np.concatenate([rng.uniform(0.0, 3.0, (2, 3000)), np.array([[0.0, 3.0, 1.0], [3.0, 0.0, 3.0]])], axis=1)
        curves = [CUBIC, ARC]
        t = [np.concatenate([rng.uniform(*c.span, 900), c.knots]) for c in curves]
        made = [s.along(u, v) for s in surfaces] + [c.along(x) for c, x in zip(curves, t, strict=True)]
        with fv.numpy_twin():
            twins = [s.along(u, v) for s in surfaces] + [c.along(x) for c, x in zip(curves, t, strict=True)]
        for one, other in zip(made, twins, strict=True):
            for a, b in zip(one, other, strict=True):
                self.assertTrue(np.array_equal(a, b))

    def test_the_nearest_place_of_a_curve_far_from_it(self) -> None:
        """Farther from it than it bends: where taking it flat at each step goes back and forth for good."""
        rng = np.random.default_rng(3)
        for name in ("an ellipse", "a hyperbola", "a parabola", "a B-spline", "a rational one"):
            curve, a, b = CURVES[name]
            with self.subTest(curve=name):
                t = np.linspace(a, b, 40001) if curve.period is None else np.linspace(0.0, curve.period, 40001)
                every = curve.points(t)
                points = every[rng.integers(0, len(every), 200)] + rng.normal(0.0, 3.0, (200, 3))
                least = np.array([float(fv.norm(every - p, axis=1).min()) for p in points])
                found = fv.norm(curve.points(curve.params(points)) - points, axis=1)
                inner = np.array([0 < int(np.argmin(fv.norm(every - p, axis=1))) < len(every) - 1 for p in points])
                # (Of a curve bent round a point, another place may be the nearest of those by it: one in twenty at most.)
                self.assertLess(int((np.abs(found - least)[inner] > 1e-6).sum()), 0.05 * int(inner.sum()) + 1)

    def test_a_foot_by_where_a_curve_closes_on_itself(self) -> None:
        # A round rim's last 0.004 mm an edge of its own (a fuzz's draft 200061): from the end it closes at, its foot is
        # just before the other.
        curve = g.Spline(3, np.array([0.0, 0, 0, 0, 1, 2, 3, 3, 3, 3]),
                         np.array([[1.0, 0, 0], [1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0], [1, 0, 0]]))  # fmt: skip
        t = np.array([0.0, 1e-4, 1e-3, 2.999, 2.9999, 3.0])
        found = curve.params(curve.points(t))
        self.assertLess(float(np.abs(curve.points(found) - curve.points(t)).max()), 1e-12)
        self.assertLess(float(np.abs(found[1:5] - t[1:5]).max()), 1e-9)

    def test_a_curve_that_stands_still_at_its_end(self) -> None:
        """A Bézier curve whose last two poles are one, or its first two (a letter's straight stroke, as its font has it):
        its speed is nought there, and no step leads from there to a place by it."""
        far, near = [10.0, 3.0, 0.0], [4.0, 1.0, 0.0]
        for poles in ([near, far, far], [near, near, far], [near, near, far, far]):
            degree = len(poles) - 1
            curve = g.Spline(degree, np.repeat([0.0, 1.0], degree + 1), np.array(poles))
            t = np.linspace(0.0, 1.0, 2001)
            points = curve.points(t)
            np.testing.assert_allclose(curve.points(curve.params(points)), points, atol=1e-9)
            side = g.Swept(curve, np.array([0.0, 0.0, 2.0]))
            u, v = side.params(points + np.array([0.0, 0.0, 0.5]))
            np.testing.assert_allclose(side.along(u, v)[0], points + np.array([0.0, 0.0, 0.5]), atol=1e-9)
            _, du, dv = side.along(np.array([0.0, 0.5, 1.0]), np.zeros(3))
            normals = np.cross(du, dv)
            normals /= fv.norm(normals, axis=1)[:, None]
            np.testing.assert_allclose(normals, np.broadcast_to(normals[1], (3, 3)), atol=1e-9)

    def test_the_rational_one_is_a_circle(self) -> None:
        p = ARC.points(np.linspace(0.0, 1.0, 50))
        np.testing.assert_allclose(fv.norm(p, axis=1), 3.0, atol=1e-14)

    def test_each_surface(self) -> None:
        net = np.array([[[i, j, 0.3 * i * j - 0.2 * i * i] for j in range(4)] for i in range(5)], dtype=np.float64)
        surfaces: dict[str, tuple[g.Surface, tuple[float, float], tuple[float, float]]] = {
            "a plane": (g.Plane(TILTED), (-3.0, 4.0), (-2.0, 5.0)),
            "a cylinder": (g.Cylinder(TILTED, 3.0), (-3.0, 3.0), (-2.0, 5.0)),
            "a cone": (g.Cone(TILTED, 3.0, 0.4), (-3.0, 3.0), (-2.0, 5.0)),
            "a ball": (g.Sphere(TILTED, 3.0), (-3.0, 3.0), (-1.4, 1.4)),
            "a torus": (g.Torus(TILTED, 5.0, 2.0), (-3.0, 3.0), (-3.0, 3.0)),
            "a B-spline": (g.SplineSurface((3, 2), (np.array([0.0, 0, 0, 0, 1, 2, 2, 2, 2]), np.array([0.0, 0, 0, 1, 2, 2, 2])), net),
                           (0.0, 2.0), (0.0, 2.0)),
            "a curve carried along": (g.Swept(CUBIC, np.array([0.5, 0.0, 2.0])), (0.0, 2.0), (-1.0, 3.0)),
            "an ellipse carried along": (g.Swept(g.Circle(TILTED, 5.0, 2.0), 2.0 * TILTED.z), (-3.0, 3.0), (-1.0, 3.0)),
            "a circle turned": (g.Revolved(np.zeros(3), np.array([0.0, 0.0, 1.0]), ARC), (-3.0, 3.0), (0.01, 0.99)),
        }  # fmt: skip
        for name, (surface, (u0, u1), (v0, v1)) in surfaces.items():
            with self.subTest(surface=name):
                u, v = (w.ravel() for w in np.meshgrid(np.linspace(u0, u1, 23), np.linspace(v0, v1, 19), indexing="ij"))
                p, du, dv = surface.along(u, v)
                inside = (u > u0) & (u < u1) & (v > v0) & (v < v1)
                h = 1e-6
                np.testing.assert_allclose(du[inside], ((surface.along(u + h, v)[0] - surface.along(u - h, v)[0]) / (2 * h))[inside],
                                           atol=1e-6)  # fmt: skip
                np.testing.assert_allclose(dv[inside], ((surface.along(u, v + h)[0] - surface.along(u, v - h)[0]) / (2 * h))[inside],
                                           atol=1e-6)  # fmt: skip
                # The foot of a point off it along its normal is where it was taken from.
                n = np.cross(du, dv)
                n = n / fv.norm(n, axis=1)[:, None]
                feet = surface.along(*surface.params(p + 0.05 * n))[0]
                np.testing.assert_allclose(feet, p, atol=1e-7)

    def test_a_turned_arc_past_its_axis_is_a_spindle_torus(self) -> None:
        """A tube wider than the ring it goes round, as OpenCascade writes one: its circle turned."""
        at = g.Placement.of(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        ring = g.Torus(at, 1.0, 2.0)
        circle = g.Circle(g.Placement.of(np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])), 2.0, 2.0)
        turned = g.Revolved(np.zeros(3), np.array([0.0, 0.0, 1.0]), circle)
        rng = np.random.default_rng(2)
        u, v = rng.uniform(-math.pi, math.pi, (2, 500))
        p = ring.along(u, v)[0]
        np.testing.assert_allclose(turned.along(*turned.params(p))[0], p, atol=1e-9)

    def test_a_tube_across_its_axis_has_a_foot_on_each_skin(self) -> None:
        at = g.Placement.of(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        circle = g.Circle(g.Placement.of(np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])), 2.0, 2.0)
        p = np.array([[0.0, 3.0, 0.4]])  # past both: one 1.04 mm from it, the other 2.03 mm
        for skins in (g.Torus(at, 1.0, 2.0), g.Revolved(np.zeros(3), np.array([0.0, 0.0, 1.0]), circle)):
            feet = [skins.along(u, v)[0] for u, v in skins.feet(p)]
            away = sorted(float(fv.norm(q - p, axis=1)[0]) for q in feet)
            np.testing.assert_allclose(away, [abs(math.hypot(x, 0.4) - 2.0) for x in (2.0, 4.0)], atol=1e-12)

    def test_a_foot_where_a_face_goes(self) -> None:
        """Of a wave, the crest a face holds alone: another's is nearer."""
        knots = np.concatenate([[0.0] * 3, np.arange(9.0), [8.0] * 3])
        poles = np.array([[k, 3.0 * (-1.0) ** k, 0.0] for k in range(11)], dtype=float)
        wave = g.Swept(g.Spline(3, knots, poles), np.array([0.0, 0.0, 1.0]))
        p = np.array([[4.0, 6.0, 0.5]])
        nearest = float(wave.params(p)[0][0])
        there = wave.over(((nearest + 1.2, nearest + 2.8), (0.0, 1.0)))
        found = float(there.params(p)[0][0])
        self.assertGreater(found, nearest + 1.2)
        way, along = p - there.along(np.array([found]), np.array([0.5]))[0], there.along(np.array([found]), np.array([0.5]))[1]
        self.assertAlmostEqual(float(fv.dot(way, along)[0]), 0.0, places=6)

    def test_a_curve_out_of_its_axis_s_plane_isn_t_read(self) -> None:
        with self.assertRaises(StepUnreadError):
            g.Revolved(np.zeros(3), np.array([0.0, 0.0, 1.0]), CUBIC)

    def test_knots_that_don_t_go_with_their_poles(self) -> None:
        with self.assertRaises(ValueError):
            g.Spline(3, np.array([0.0, 0, 0, 1, 1, 1]), CUBIC.poles)


def _lemon() -> Any:
    """An arc turned about an axis past which its middle is: the inner skin of a tube wider than its ring."""
    from OCP.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.GC import GC_MakeArcOfCircle
    from OCP.gp import gp_Ax1

    corners = [gp_Pnt(0, 0, -4), gp_Pnt(5, 0, -4), gp_Pnt(5, 0, 4), gp_Pnt(0, 0, 4)]
    arc = GC_MakeArcOfCircle(corners[1], gp_Pnt(-1.0 + math.sqrt(52.0), 0, 0), corners[2]).Value()
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(corners[0], corners[1]).Edge(), BRepBuilderAPI_MakeEdge(arc).Edge(),
                                   BRepBuilderAPI_MakeEdge(corners[2], corners[3]).Edge(),
                                   BRepBuilderAPI_MakeEdge(corners[3], corners[0]).Edge()).Wire()  # fmt: skip
    return BRepPrimAPI_MakeRevol(BRepBuilderAPI_MakeFace(wire).Face(), gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def _made() -> dict[str, Any]:
    """Solids of every kind of face and edge."""
    up, along = gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)

    def block(x: float, y: float, z: float, a: float, b: float, c: float) -> Any:
        return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), a, b, c).Shape()

    def rod(x: float, y: float, z: float, way: Any, r: float, h: float) -> Any:
        return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), way), r, h).Shape()

    def ball(x: float, y: float, z: float, r: float) -> Any:
        return BRepPrimAPI_MakeSphere(gp_Pnt(x, y, z), r).Shape()

    plate = block(0, 0, 0, 40, 30, 10)
    holed = boolean("subtract", [plate], [rod(10, 10, -1, up, 3, 12), rod(-1, 20, 5, along, 2, 42)]).shape
    cone = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, 0), up), 10.0, 0.0, 14.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(block(0, 0, 0, 20, 15, 10))
    from forge_occ.occt import edges
    from OCP.TopoDS import TopoDS

    for edge in edges(fillet.Shape() if fillet.IsDone() else block(0, 0, 0, 1, 1, 1))[:0]:
        fillet.Add(1.0, TopoDS.Edge(edge))
    rounded = block(0, 0, 0, 20, 15, 10)
    maker = BRepFilletAPI_MakeFillet(rounded)
    for edge in edges(rounded):
        maker.Add(2.0, TopoDS.Edge(edge))
    torus = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), up), 9.0, 3.0).Shape()
    return {
        "a plate with holes": holed,
        "rods across each other": boolean("union", [rod(-10, 0, 0, along, 4, 20)], [rod(0, 0, -9, up, 3, 18)]).shape,
        "a cone cut beside its axis": boolean("subtract", [cone], [block(3, -20, -1, 20, 40, 20)]).shape,  # a hyperbola
        "a cone cut along its side": boolean("intersect", [cone], [rod(4, 0, -1, up, 4, 20)]).shape,
        "a ball with a flat and a bore": boolean("subtract", [ball(1, 2, 3, 10)], [block(-20, -20, 9, 50, 50, 10),
                                                                                 rod(3, 2, -20, up, 2, 50)]).shape,
        "a block rounded all over": maker.Shape(),
        "a part of a ring": boolean("subtract", [torus], [block(-20, 0, -5, 40, 20, 10)]).shape,
        "a hollow ball in a block": boolean("subtract", [block(-12, -12, -12, 24, 24, 24)], [ball(1, 2, 0, 8)]).shape,
        # No place on it is far from an edge, wherever the ball is seen from.
        "a ball with holes all over": boolean("subtract", [ball(0, 0, 0, 10)], [
            rod(*(-20.0 * way for way in ways), gp_Dir(*ways), 3, 40)
            for ways in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.6, 0.8, 0), (-0.8, 0.6, 0))]).shape,
        "a lemon with a flat": boolean("subtract", [_lemon()], [block(-10, 3, -10, 20, 20, 20)]).shape,
    }  # fmt: skip


@needs_occ
class TheView(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.files = {name: write_step([StepPart("part", shape)]) for name, shape in _made().items()}

    def test_beside_open_cascade_s(self) -> None:
        for name, data in self.files.items():
            with self.subTest(part=name):
                mine, shape = open_step(data), read_step(data).parts["part"]
                theirs = BrepView(shape)
                box = theirs.bounds()
                # (How far a turned curve's surface goes is looked for all over it.)
                near = 2e-4 if "lemon" in name else 3e-5
                np.testing.assert_allclose(mine.bounds().lo, box.lo, atol=near)
                np.testing.assert_allclose(mine.bounds().hi, box.hi, atol=near)
                self.assertTrue(mine.volume().contains(volume(shape)))
                self.assertLess(mine.volume().hi - mine.volume().lo, 1e-3 * volume(shape))
                rng = np.random.default_rng(7)
                lo, hi = np.asarray(box.lo), np.asarray(box.hi)
                # In it and by it; and far off, past the middle of what goes round a hole.
                points = np.concatenate([rng.uniform(lo - 2.0, hi + 2.0, (1500, 3)), rng.uniform(lo - 40.0, hi + 40.0, (1000, 3))])
                away = theirs.distance(points)
                np.testing.assert_allclose(mine.distance(points), away, atol=5e-5)
                clear = points[away > 1e-3]
                np.testing.assert_array_equal(mine.classify(clear), theirs.classify(clear))

    def test_its_points_and_open_cascade_s_are_each_other_s(self) -> None:
        for name, data in self.files.items():
            with self.subTest(part=name):
                mine, theirs = open_step(data), BrepView(read_step(data).parts["part"])
                ours, other = mine.coverage(0.6), theirs.coverage(0.6)
                self.assertLess(float((theirs.distance(ours.points[::5]) - ours.tolerance[::5]).max()), 1e-6)
                self.assertTrue(bool(mine.near(other.points, np.full(len(other.points), 1e-6)).all()))
                # None of the surface is left out: every point of theirs has one of ours within the radius, facing its way.
                for p, n in zip(other.points[::37], other.normals[::37], strict=True):
                    far = fv.norm(ours.points - p, axis=1)
                    near = far <= 0.6 + 1e-6
                    self.assertTrue(near.any(), p)
                    self.assertGreater(float(fv.matmul(ours.normals[near], n).max()), 0.5, p)

    def test_beside_the_edge_a_rounding_runs_out_at(self) -> None:
        """A rod's end rounded: the ring's chart is twice as wide at the edge where it runs into the flat as the edge is,
        and a chord strays twice as far from it there. A place 0.00004 mm along the ring from it was in neither face (a
        fuzz's dome's rounded foot)."""
        from forge_occ.backend import OccBackend
        from forge_occ.export import _step_bytes
        from forge_plan import plan
        from v2_short import confirmed, item

        spec = confirmed([item("a", "cylinder", diameter=17.2, length=10),
                          item("f", "fillet", radius=2.25, edges=("a", "top"))])  # fmt: skip
        shape = OccBackend().build(plan(spec).document({}), "part").shape
        view = open_step(_step_bytes([StepPart("part", shape)], (), None, "MM", at_least=1e-7))  # the ring not split in two
        rng = np.random.default_rng(5)
        way = rng.uniform(0.0, 2.0 * math.pi, 4000)
        edge = 6.35 + rng.uniform(-8e-5, 8e-5, 4000)  # the ring and the flat, one another's tangents there
        points = np.stack([edge * fv.cos(way), edge * fv.sin(way), np.full(4000, 10.0)], axis=1)
        self.assertTrue(bool(view.near(points, np.full(4000, 1e-6)).all()))

    def test_within_a_box(self) -> None:
        for name, data in self.files.items():
            with self.subTest(part=name):
                view = open_step(data)
                whole = view.coverage(0.4).points
                middle = np.median(whole, axis=0)
                box = Box(tuple((middle - 4.0).tolist()), tuple((middle + 4.0).tolist()))
                some = view.coverage(0.4, box).points
                inside = whole[fv.in_box(whole, np.asarray(box.lo), np.asarray(box.hi))]
                # (Which of the cells' middles by a loop are left to its own points goes by where the box's cells begin.)
                self.assertAlmostEqual(len(inside), len(fv.in_box(some, np.asarray(box.lo), np.asarray(box.hi))), delta=20)
                self.assertLess(len(some), len(whole))

    def test_moved(self) -> None:
        rows = ((0.36, 0.48, -0.8), (-0.8, 0.6, 0.0), (0.48, 0.64, 0.6))
        shift = (3.0, -5.0, 1.0)
        for name, data in self.files.items():
            with self.subTest(part=name):
                view = open_step(data)
                moved = ViewProxy(view).moved(rows, shift)
                turned = moved.moved(tuple(zip(*rows, strict=True)), tuple(
                    -sum(rows[k][i] * shift[k] for k in range(3)) for i in range(3)))  # type: ignore[arg-type]
                np.testing.assert_allclose(turned.bounds().lo, view.bounds().lo, atol=1e-9)
                np.testing.assert_allclose(turned.bounds().hi, view.bounds().hi, atol=1e-9)
                points = view.coverage(1.0).points[::50] + np.array([0.3, 0.2, 0.5])
                there = fv.matmul(points, np.array(rows).T) + np.array(shift)
                np.testing.assert_array_equal(moved.classify(there), view.classify(points))
                np.testing.assert_allclose(moved.distance(there), view.distance(points), atol=1e-9)
                box = moved.bounds()
                found = moved.coverage(0.5)
                self.assertGreaterEqual(float((found.points - np.asarray(box.lo)).min()), -1e-9)
                self.assertGreaterEqual(float((np.asarray(box.hi) - found.points).min()), -1e-9)
                half = Box(box.lo, tuple(((np.asarray(box.lo) + np.asarray(box.hi)) / 2.0).tolist()))
                some = moved.coverage(0.5, half).points
                self.assertAlmostEqual(len(fv.in_box(found.points, np.asarray(half.lo), np.asarray(half.hi))),
                                       len(fv.in_box(some, np.asarray(half.lo), np.asarray(half.hi))), delta=20)  # fmt: skip

    def test_what_it_answers_is_the_table_s(self) -> None:
        view = ViewProxy(open_step(self.files["a plate with holes"]))
        self.assertEqual(view.capabilities, QUESTIONS["step-text"])
        self.assertEqual(admit(view), ())
        self.assertNotIn(Capability.TOPOLOGY, view.capabilities)

    def test_near_an_edge_no_side_is_said(self) -> None:
        view = open_step(self.files["a plate with holes"])
        sides = view.classify(np.array([[20.0, -1e-5, -1e-5], [20.0, 0.0, 5.0], [20.0, 0.01, 0.01], [20.0, -0.01, 0.01],
                                        [-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]))  # fmt: skip
        self.assertEqual(sides.tolist(), [Side.UNKNOWN, Side.ON, Side.IN, Side.OUT, Side.OUT, Side.IN])


@needs_occ
class AFileAltered(unittest.TestCase):
    """The plate with its holes, its file changed in one place."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = write_step([StepPart("part", _made()["a plate with holes"])]).decode("ascii")

    def refused(self, text: str, why: str) -> None:
        self.assertNotEqual(text, self.text)
        with self.assertRaises(StepTextError) as raised:
            open_step(text.encode("ascii"))
        self.assertIn(why, str(raised.exception))

    def swapped(self, pattern: str, change: Any) -> str:
        found, n = re.subn(pattern, change, self.text, count=1, flags=re.DOTALL)
        self.assertEqual(n, 1, pattern)
        return found

    def test_a_face_missing(self) -> None:
        self.refused(self.swapped(r"(CLOSED_SHELL\('',\()#\d+,", r"\1"), "used 1 times, not once each way")

    def test_a_face_turned_inside_out(self) -> None:
        self.refused(self.swapped(r"(ADVANCED_FACE\([^;]*?),\.T\.\)", r"\1,.F.)"), "the wrong way")

    def test_a_radius_other_than_its_edges_(self) -> None:
        self.refused(self.swapped(r"(CYLINDRICAL_SURFACE\('',#\d+),3\.\)", r"\1,3.001)"), "mm from the cylinder it bounds")

    def test_a_corner_moved(self) -> None:
        corner = re.search(r"VERTEX_POINT\('',#(\d+)\)", self.text)
        assert corner is not None
        self.refused(self.swapped(rf"(#{corner.group(1)}\s*=\s*CARTESIAN_POINT\('',\()([^,]+)", r"\g<1>0.5"), "off its curve's ends")

    def test_other_units(self) -> None:
        self.refused(self.swapped(r"SI_UNIT\(\.MILLI\.,\.METRE\.\)", "SI_UNIT(.CENTI.,.METRE.)"), "aren't in millimetres")
        self.refused(self.swapped(r"SI_UNIT\(\$,\.RADIAN\.\)", "SI_UNIT(.MILLI.,.RADIAN.)"), "aren't in radians")

    def test_an_edge_that_isn_t_there(self) -> None:
        self.refused(self.swapped(r"(EDGE_LOOP\('',\()#\d+,", r"\1"), "don't follow on")

    def test_a_part_of_another_name(self) -> None:
        with self.assertRaises(StepTextError):
            open_step(self.text.encode("ascii"), "another")

    def test_the_file_cut_short(self) -> None:
        self.refused(self.text[: len(self.text) // 2], "")


if __name__ == "__main__":
    unittest.main()

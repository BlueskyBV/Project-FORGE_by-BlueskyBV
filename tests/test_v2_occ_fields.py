"""V2: the second kernel's fields answered by compiled code (forge_occ.fields; docs/V2-stage4b-0d1.md, 9): each of V1's
solids it has a form for beside V1's own evaluation at points in it, by it and far from it, the outlines to the last
bit; what it has none for left to V1; and the solid's bounds, box and class as they were.
"""

from __future__ import annotations

import contextlib
import math
import unittest

import numpy as np
from forge_geom import sdf
from forge_numeric import vector as fv
from v2_occ import needs_occ

with contextlib.suppress(ImportError):  # no OpenCascade here: every class below is skipped
    from forge_occ.fields import Outline, quick

SQUARE = sdf.RectangleProfile((0.5, -1.0), 4.0, 2.5)
ROUNDED = sdf.RectangleProfile((0.5, -1.0), 4.0, 2.5, corner_radius=1.1)
CUT = sdf.RectangleProfile((0.5, -1.0), 4.0, 2.5, corner_chamfer=0.9)
DISC = sdf.CircleProfile((1.0, 2.0), 3.0)
SLOT = sdf.SlotProfile((1.0, 0.0), 9.0, 3.0, rotation=0.4)
STAR = sdf.SketchProfile(tuple(
    ((5.0 if k % 2 else 2.0) * math.cos(k * math.pi / 5), (5.0 if k % 2 else 2.0) * math.sin(k * math.pi / 5))
    for k in range(10)))  # fmt: skip
#: A half outline, for what is turned.
HALF = sdf.SketchProfile(((1.0, 0.0), (4.0, 0.0), (5.0, 3.0), (2.0, 6.0), (1.0, 5.0)))
TILTED = (0.6, 0.0, 0.8)
FRAME = ((1.0, 2.0, 3.0), (0.8, 0.0, -0.6), (0.0, 1.0, 0.0), (0.6, 0.0, 0.8))


def _pushed(profile: sdf.Profile2D, **sizes: float) -> sdf.ExtrusionSDF:
    return sdf.ExtrusionSDF(profile, *FRAME, distance=6.0, offset=-1.0, **sizes)


TURN = (0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6)
BOX = sdf.BoxSDF((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))
BALL = sdf.SphereSDF((2.0, -1.0, 0.0), 4.0)
ROD = sdf.CylinderSDF((0.0, 1.0, -2.0), TILTED, 2.0, 9.0)
CONE = sdf.ConeSDF((0.0, 0.0, 0.0), (0.0, 0.6, 0.8), 4.0, 1.5, 7.0)
SOLIDS: dict[str, sdf.SDF] = {
    "a box": BOX, "a ball": BALL, "a rod": ROD, "a cone": CONE,
    "a pointed cone": sdf.ConeSDF((0.0, 0.0, 0.0), (0.0, 0.0, 2.0), 0.0, 3.0, 5.0),
    "a ring": sdf.TorusSDF((1.0, 0.0, 2.0), TILTED, 5.0, 1.5),
    "a half space": sdf.HalfSpaceSDF((1.0, 2.0, 3.0), (1.0, 1.0, 1.0)),
    **{f"pushed out: {name}": _pushed(profile) for name, profile in (
        ("square", SQUARE), ("rounded", ROUNDED), ("cut", CUT), ("a disc", DISC), ("a slot", SLOT), ("a star", STAR))},
    "its ends rounded": _pushed(ROUNDED, start_round=0.7, end_round=1.0),
    "its ends cut": _pushed(DISC, start_chamfer=0.7, end_chamfer=1.0),
    "one end rounded, the other cut": _pushed(STAR, start_round=0.5, end_chamfer=0.8),
    "drafted": _pushed(SQUARE, taper=0.2),
    "turned": sdf.Revolve(HALF, (1.0, 0.0, 0.0), TILTED, (0.0, 1.0, 0.0)),
    "turned a quarter": sdf.Revolve(HALF, (1.0, 0.0, 0.0), TILTED, (0.0, 1.0, 0.0), angle=1.3),
    "turned most of the way": sdf.Revolve(HALF, (1.0, 0.0, 0.0), TILTED, (0.3, 1.0, 0.0), angle=4.3),
    "moved": sdf.Transform(sdf.Union((BOX, CONE)), TURN, (3.0, -2.0, 1.0)),
    "in common": sdf.Intersection((BOX, BALL, ROD)),
    "a part": sdf.Transform(sdf.Difference(
        sdf.Union((sdf.Difference(sdf.Union((BOX, _pushed(STAR))), (ROD, BALL)), CONE)),
        (sdf.CylinderSDF((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5, 20.0), _pushed(SLOT, end_chamfer=0.4))),
        TURN, (3.0, -2.0, 1.0)),
}  # fmt: skip


def _points(solid: sdf.SDF, n: int = 6000) -> np.ndarray:
    rng = np.random.default_rng(3)
    box = solid.envelope
    lo, hi = (np.clip(np.asarray(c, dtype=np.float64), -12.0, 12.0) for c in (box.lo, box.hi))
    points = rng.uniform(lo - 4.0, hi + 4.0, (n, 3))
    # ... and by its surface: each stepped down the field to where that is nought, near enough.
    near = points[: n // 2]
    return np.concatenate([points, near - solid.gradient(near) * solid(near)[:, None], rng.uniform(-300.0, 300.0, (200, 3))])


@needs_occ
class TheSameAnswers(unittest.TestCase):
    def test_every_solid_is_v1_s_own(self) -> None:
        for name, solid in SOLIDS.items():
            with self.subTest(solid=name):
                made = quick(solid)
                points = _points(solid)
                if fv.library() is not None:
                    self.assertIsNotNone(getattr(made, "_field", None), "the library has a form for it")
                np.testing.assert_allclose(made(points), solid(points), rtol=1e-13, atol=1e-12)
                self.assertIsInstance(made, type(solid))
                self.assertEqual(made.envelope, solid.envelope)
                self.assertEqual(made.lipschitz, solid.lipschitz)
                some = points[:300]
                for a, b in zip(made.bounds((some, some + 0.5)), solid.bounds((some, some + 0.5)), strict=True):
                    np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-12)
                self.assertAlmostEqual(float(made(points[0])), float(solid(points[0])), places=11)

    def test_an_outline_s_to_the_last_bit(self) -> None:
        rng = np.random.default_rng(4)
        for outline in (STAR, HALF, sdf.SketchProfile(sdf.sketch_outline(((0, 0), (9, 0), (9, 6), (3, 7)), corner_radius=1.0))):
            corners = np.array(outline.vertices)
            u, v = rng.uniform(-9.0, 12.0, (2, 20001))
            u, v = np.concatenate([u, corners[:, 0], u[:50]]), np.concatenate([v, corners[:, 1], np.repeat(corners[:1, 1], 50)])
            self.assertTrue(np.array_equal(Outline(outline.vertices).distance(u, v), outline.distance(u, v)))
            grid = u[:12].reshape(3, 4)
            self.assertTrue(np.array_equal(Outline(outline.vertices).distance(grid, 1.0), outline.distance(grid, 1.0)))

    def test_what_it_has_no_form_for_is_v1_s(self) -> None:
        for name, solid in (("a rounded join", sdf.Union((BOX, BALL), blend_radius=1.0)),
                            ("a shell", sdf.Shell(BOX, 1.0)),
                            ("a shell in a part", sdf.Difference(sdf.Shell(BOX, 1.0), (ROD,))),
                            ("turned from its own axis", sdf.Revolve(HALF, (0.0, 0.0, 0.0), TILTED, TILTED, angle=1.0))):  # fmt: skip
            with self.subTest(solid=name):
                made = quick(solid)
                self.assertIsNone(getattr(made, "_field", None))
                points = _points(solid)
                np.testing.assert_allclose(made(points), solid(points), rtol=1e-13, atol=1e-12)

    def test_without_the_library(self) -> None:
        points = _points(SOLIDS["a part"])
        made = quick(SOLIDS["a part"])
        with fv.numpy_twin():
            self.assertIs(quick(BOX), BOX)
            np.testing.assert_array_equal(made(points), SOLIDS["a part"](points))
            np.testing.assert_array_equal(Outline(STAR.vertices).distance(points[:, 0], points[:, 1]),
                                          STAR.distance(points[:, 0], points[:, 1]))  # fmt: skip


if __name__ == "__main__":
    unittest.main()

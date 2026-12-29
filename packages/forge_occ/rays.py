"""Where rays cross a part's faces, many at once (docs/V2-stage4.md 13.2).

OpenCascade casts one ray at a time, a tenth of a millisecond each from
Python: grading a part and holding its fresh probes cast several thousand.
Here each face whose surface is a plane, a cylinder, a cone or a ball and
whose boundary is read (:mod:`~forge_occ.uvclass`) is crossed by every ray
that meets its box at once, in closed form; any other face is asked of
OpenCascade, by the rays that meet its box alone.

A crossing within :data:`EDGE` of the face's boundary (in its parameters)
may be the next face's too, or neither's; one nearly along the face has no
clear side: such a ray is grazed, for whoever cast it to cast another.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_Intersector
from OCP.IntCurveSurface import IntCurveSurface_In, IntCurveSurface_Out
from OCP.TopAbs import TopAbs_ON

from .evaluate import SurfaceAt
from .occt import boundary
from .uvclass import Boundary

__all__ = ["EDGE", "crossings"]

Array = NDArray[np.float64]

#: A crossing so near a face's boundary, in its parameters, is an edge's (a ray meets few by chance).
EDGE = 1e-5
#: A ray this near along a face there (the sine of its angle to it) has no clear side.
_ALONG = 1e-7
#: The surfaces crossed in closed form.
_CLOSED = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere)


def crossings(faces: Sequence[Any], surfaces: Sequence[Any], at: Sequence[SurfaceAt], outlines: Sequence[Boundary | None],
              boxes: Sequence[tuple[Array, Array]], origins: Array, directions: Array, feet: Any, outward: Any) -> tuple[
                  NDArray[np.int64], Array, NDArray[np.bool_], NDArray[np.bool_]]:  # fmt: skip
    """Every crossing ahead of each ray, by ray and then by distance: which ray, how far along it, and whether it goes
    into the material there; and which rays are grazed. Each face with its surface, its points, its outline and a box
    that holds it; ``feet`` a surface's parameters nearest points, ``outward`` a face's normal at its parameters."""
    grazed = np.zeros(len(origins), dtype=bool)
    rays: list[NDArray[np.int64]] = [np.zeros(0, dtype=np.int64)]
    ts: list[Array] = [np.zeros(0)]
    ways_in: list[NDArray[np.bool_]] = [np.zeros(0, dtype=bool)]
    with np.errstate(divide="ignore", invalid="ignore"):
        over = 1.0 / directions
    for face, surface, points_at, outline, (lo, hi) in zip(faces, surfaces, at, outlines, boxes, strict=True):
        some = _meeting(origins, directions, over, lo, hi)
        if not len(some):
            continue
        if surface.GetType() not in _CLOSED or outline is None:
            found = _one_by_one(face, surface, origins, directions, some, grazed, outward)
        else:
            found = _at_once(face, surface, points_at, outline, origins, directions, some, grazed, feet)
        rays.append(found[0])
        ts.append(found[1])
        ways_in.append(found[2])
    ray, t, entering = np.concatenate(rays), np.concatenate(ts), np.concatenate(ways_in)
    order = np.lexsort((t, ray))
    return ray[order], t[order], entering[order], grazed


def _meeting(origins: Array, directions: Array, over: Array, lo: Array, hi: Array) -> NDArray[np.int64]:
    """The rays that meet a box, grown by a micron, ahead of their origins."""
    lo, hi = lo - 1e-3, hi + 1e-3
    near, far = np.zeros(len(origins)), np.full(len(origins), math.inf)
    held = np.ones(len(origins), dtype=bool)
    for k in range(3):
        still = directions[:, k] == 0.0
        held &= ~still | ((origins[:, k] >= lo[k]) & (origins[:, k] <= hi[k]))
        with np.errstate(invalid="ignore"):
            a, b = (lo[k] - origins[:, k]) * over[:, k], (hi[k] - origins[:, k]) * over[:, k]
        near = np.where(still, near, np.maximum(near, np.minimum(a, b)))
        far = np.where(still, far, np.minimum(far, np.maximum(a, b)))
    return np.flatnonzero(held & (near <= far))


def _at_once(face: Any, surface: Any, at: SurfaceAt, outline: Boundary, origins: Array, directions: Array,
             some: NDArray[np.int64], grazed: NDArray[np.bool_], feet: Any) -> tuple[
                 NDArray[np.int64], Array, NDArray[np.bool_]]:  # fmt: skip
    from OCP.TopAbs import TopAbs_REVERSED

    o, d = origins[some], directions[some]
    rows, t = _roots(surface, o, d)
    p = o[rows] + t[:, None] * d[rows]
    foot, u, v = feet(surface, p)
    # On the surface itself, not where a cone runs on past its point.
    real = fv.norm(p - foot, axis=1) <= 1e-7 * (1.0 + np.abs(t))
    rows, t, u, v = rows[real], t[real], u[real], v[real]
    on, edge = outline.points(u, v, margin=EDGE)
    grazed[some[rows[edge]]] = True
    rows, t, u, v = rows[on], t[on], u[on], v[on]
    _, du, dv = at.with_derivatives(u, v)
    cross = np.asarray(np.cross(du, dv))
    long = fv.norm(cross, axis=1)
    along = fv.dot(cross, d[rows]) * (-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0)
    grazed[some[rows[np.abs(along) <= _ALONG * long]]] = True
    return some[rows], t, np.asarray(along < 0.0)


def _roots(surface: Any, o: Array, d: Array) -> tuple[NDArray[np.int64], Array]:
    """Where each line meets the surface carried on past its face, ahead of its start: which, and how far along."""
    kind = surface.GetType()
    if kind == GeomAbs_Plane:
        plane = surface.Plane()
        n, c = _xyz(plane.Axis().Direction()), _xyz(plane.Location())
        rate, gap = fv.matmul(d, n), fv.matmul(c - o, n)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = gap / rate
        good = np.flatnonzero((rate != 0.0) & np.isfinite(t) & (t > 0.0))
        return good, t[good]
    if kind == GeomAbs_Sphere:
        ball = surface.Sphere()
        q = o - _xyz(ball.Location())
        a, b, c = fv.dot(d, d), fv.dot(q, d), fv.dot(q, q) - ball.Radius() * ball.Radius()
    else:
        slope = 0.0
        if kind == GeomAbs_Cylinder:
            axis, r = surface.Cylinder().Axis(), float(surface.Cylinder().Radius())
        else:
            cone = surface.Cone()
            axis, r = cone.Axis(), float(cone.RefRadius())
            slope = _tan(float(cone.SemiAngle()))
        w, q = _xyz(axis.Direction()), o - _xyz(axis.Location())
        # Square to the axis, x² = (r + slope·h)², h the height along it.
        h, dh = fv.matmul(q, w), fv.matmul(d, w)
        x, dx = q - h[:, None] * w, d - dh[:, None] * w
        here, grows = r + slope * h, slope * dh
        a = fv.dot(dx, dx) - grows * grows
        b = fv.dot(x, dx) - here * grows
        c = fv.dot(x, x) - here * here
    inside = b * b - a * c
    real = np.flatnonzero(inside >= 0.0)
    a, b, c = a[real], b[real], c[real]
    far = -(b + np.where(b >= 0.0, 1.0, -1.0) * np.sqrt(inside[real]))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.stack([far / a, c / far], axis=1)
    k, j = np.nonzero(np.isfinite(t) & (t > 0.0))
    return real[k], t[k, j]


def _one_by_one(face: Any, surface: Any, origins: Array, directions: Array, some: NDArray[np.int64],
                grazed: NDArray[np.bool_], outward: Any) -> tuple[NDArray[np.int64], Array, NDArray[np.bool_]]:  # fmt: skip
    """The same of a face OpenCascade is asked of."""
    rays, ts, entering = [], [], []
    with boundary("casting rays"):
        hits = IntCurvesFace_Intersector(face, 1e-9)
        for k in some.tolist():
            way = directions[k]
            hits.Perform(gp_Lin(gp_Pnt(*origins[k].tolist()), gp_Dir(*way.tolist())), 0.0, math.inf)
            for i in range(1, hits.NbPnt() + 1):
                t = float(hits.WParameter(i))
                if t <= 0.0:
                    continue
                along = float(fv.matmul(way, outward(face, surface, hits.UParameter(i), hits.VParameter(i))))
                transition = hits.Transition(i)
                told = transition in (IntCurveSurface_In, IntCurveSurface_Out)
                if hits.State(i) == TopAbs_ON or abs(along) <= 1e-9 or not told \
                        or (transition == IntCurveSurface_In) != (along < 0.0):  # fmt: skip
                    grazed[k] = True
                rays.append(k)
                ts.append(t)
                entering.append(along < 0.0)
    return np.array(rays, dtype=np.int64), np.array(ts, dtype=np.float64), np.array(entering, dtype=bool)


def _xyz(p: Any) -> Array:
    return np.array([p.X(), p.Y(), p.Z()], dtype=np.float64)


def _tan(x: float) -> float:
    from forge_numeric import scalar as fs

    return float(fs.tan(x))

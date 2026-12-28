"""The point of a surface nearest a point, walked to: where no closed form gives it (V2-stage4.md, 13.2).

OpenCascade's fillet of the rim of a hole in a ball is a B-spline surface, and
so are a thread's flanks: each of the 47,000 points a judge asks of such a
face was one of OpenCascade's own distances, 5 ms, 250 s for one small part.
Each is found here from the nearest of a grid of the surface's points by the
Gauss-Newton step in its parameters, kept in the surface's own range, until
it moves no more. Whatever the walk comes to, it is a point of the surface at
the parameters told: a certificate made from it is sound (a walk that ends at
another hollow of a curled surface gives none, and OpenCascade is asked).
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray
from OCP.collections import Array1_double
from OCP.GeomAbs import GeomAbs_CN
from OCP.gp import gp_Pnt, gp_Vec

Array = NDArray[np.float64]

#: The grid the walks start from: so many of the surface's points in each stretch of it no knot is in, in each way, no
#: fewer than the least; and no more in all than the most.
IN_A_STRETCH, LEAST, MOST = 3, 12, 4096

#: A walk ends where its next step is shorter than this (mm), or after so many.
STILL, STEPS = 1e-9, 12

#: A surface whose one end is its other to within this (mm) closes on itself: a rounding's right round, to OpenCascade
#: closed only to within 1e-7, ends where it began. (Only where a walk goes on is decided so: nothing told of a foot.)
CLOSED = 1e-4

#: How many pairs of a point and a grid's are measured at once.
_PAIRS = 2_000_000


class Walk:
    """One face's surface (an OpenCascade adaptor, trimmed to its range), and the grid its walks start from."""

    def __init__(self, surface: Any) -> None:
        self.surface = surface
        u = _ways(surface.NbUIntervals(GeomAbs_CN), surface.UIntervals)
        v = _ways(surface.NbVIntervals(GeomAbs_CN), surface.VIntervals)
        while len(u) * len(v) > MOST:
            u, v = (u[::2], v) if len(u) > len(v) else (u, v[::2])
        self.box = (surface.FirstUParameter(), surface.LastUParameter(), surface.FirstVParameter(),
                    surface.LastVParameter())  # fmt: skip
        self.u, self.v = np.repeat(u, len(v)), np.tile(v, len(u))
        self.points = self._at(self.u, self.v)[0]
        net = self.points.reshape(len(u), len(v), 3)
        self.closed = tuple(
            float(np.max(np.abs(one - other))) <= CLOSED for one, other in ((net[0], net[-1]), (net[:, 0], net[:, -1]))
        )

    def _at(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        """The surface's points at (u, v), and the way each goes with u, and with v."""
        found = np.empty((len(u), 9))
        p, along, across, d1 = gp_Pnt(), gp_Vec(), gp_Vec(), self.surface.D1
        for k, (a, b) in enumerate(zip(u.tolist(), v.tolist(), strict=True)):
            d1(a, b, p, along, across)
            found[k] = (p.X(), p.Y(), p.Z(), along.X(), along.Y(), along.Z(), across.X(), across.Y(), across.Z())
        return found[:, :3], found[:, 3:6], found[:, 6:]

    def _nearest(self, points: Array) -> NDArray[np.int64]:
        """Which of the grid's points is nearest each point."""
        out = np.empty(len(points), dtype=np.int64)
        step = max(1, _PAIRS // len(self.points))
        for k in range(0, len(points), step):
            some = points[k : k + step]
            square = sum(fv.sq(some[:, None, i] - self.points[None, :, i]) for i in range(3))
            out[k : k + step] = np.argmin(square, axis=1)
        return out

    def feet(self, points: Array) -> tuple[Array, Array, Array]:
        """Each point's nearest point of the surface, as far as its walk finds, and its parameters."""
        start = self._nearest(points)
        u, v = self.u[start], self.v[start]
        foot = self.points[start].copy()
        far = fv.norm(points - foot, axis=1)
        nu, nv, going = u.copy(), v.copy(), np.arange(len(points))
        for _ in range(STEPS):
            at, su, sv = self._at(nu, nv)
            d = fv.norm(points[going] - at, axis=1)
            better = d <= far[going]
            rows = going[better]
            foot[rows], far[rows], u[rows], v[rows] = at[better], d[better], nu[better], nv[better]
            nu, nv, on = self._step(points[going] - at, su, sv, nu, nv)
            going, nu, nv = going[on], nu[on], nv[on]
            if not len(going):
                break
        return foot, u, v

    def _step(self, off: Array, su: Array, sv: Array, u: Array, v: Array) -> tuple[Array, Array, NDArray[np.bool_]]:
        """The next parameters of each walk, from what is left to its point (``off``), and whether it moves at all: the
        nearest point of the plane touching the surface where it is; at an end of the surface's range it would leave, the
        nearest along that end; past where the surface closes on itself, on round it."""
        a, b, c = (np.sum(x * y, axis=1) for x, y in ((su, su), (su, sv), (sv, sv)))
        p, q = np.sum(off * su, axis=1), np.sum(off * sv, axis=1)
        det = a * c - b * b
        sound = det > 1e-12 * a * c
        safe = np.where(sound, det, 1.0)
        du, dv = np.where(sound, (c * p - b * q) / safe, 0.0), np.where(sound, (a * q - b * p) / safe, 0.0)
        u0, u1, v0, v1 = self.box
        round_u, round_v = self.closed
        out_u = np.zeros(len(u), dtype=bool) if round_u else (u + du < u0) | (u + du > u1)
        out_v = np.zeros(len(v), dtype=bool) if round_v else (v + dv < v0) | (v + dv > v1)
        to_u = np.where(out_u, np.clip(u + du, u0, u1), u + du)
        dv = np.where(out_u & (c > 0), (q - b * (to_u - u)) / np.where(c > 0, c, 1.0), dv)
        to_v = v + dv if round_v else np.clip(v + dv, v0, v1)
        du = np.where(out_v & ~out_u & (a > 0), (p - b * (to_v - v)) / np.where(a > 0, a, 1.0), to_u - u)
        to_u = u + du if round_u else np.clip(u + du, u0, u1)
        moved = fv.norm((to_u - u)[:, None] * su + (to_v - v)[:, None] * sv, axis=1)
        to_u = u0 + np.mod(to_u - u0, u1 - u0) if round_u else to_u
        to_v = v0 + np.mod(to_v - v0, v1 - v0) if round_v else to_v
        return to_u, to_v, moved > STILL


def _ways(count: int, read: Any) -> Array:
    """The parameters the grid has one way: :data:`IN_A_STRETCH` in each stretch (or as many as make :data:`LEAST`),
    and the end."""
    ends = Array1_double(1, count + 1)
    read(ends, GeomAbs_CN)
    at = [ends.Value(i) for i in range(1, count + 2)]
    each = max(IN_A_STRETCH, -(-LEAST // count))
    found = [a + (b - a) * k / each for a, b in pairwise(at) for k in range(each)]
    return np.array([*found, at[-1]])

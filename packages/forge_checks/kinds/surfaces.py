"""The surfaces the check kinds measure, and how each is found and fitted on a built part.

Each is a surface the spec asks for, placed by the judge's own placement:

- :class:`Plane`: a flat face, through a point, facing out of the material,
  within a reach of the point (a floor or a boss's top is a small part of a
  larger plane);
- :class:`Round`: a round surface (a bore, a boss, a rod, a pocket's
  corner, a fillet along a straight edge);
- :class:`Ball`: a ball's surface (a sphere, a dome);
- :class:`Cone`: a cone (a countersink, a cone's side, a chamfer round a
  round edge);
- :class:`Tube`: an arc of a torus's tube (a fillet round a round edge);
- :class:`Rolled`: a pipe round an ellipse (a fillet of a leaning round
  side's edge with a flat face).

Each is found on the built part as the built points within a width of it
(:class:`~forge_checks.measure.Probe`), and fitted with the uncertainty of
:mod:`forge_checks.measure`. The width is the check's tolerance band both
ways and the view's deflection twice (:func:`width_for`): a surface built
off by more isn't found, and the spec's surface is missing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from ..classes import Tolerance
from ..measure import (
    FEWEST,
    CircleFit,
    ConeFit,
    Probe,
    SphereFit,
    Window,
    basis,
    fit_circle,
    fit_cone,
    fit_offset,
    fit_sphere,
)
from ..ovals import Pipe
from ..rounds import OvalEdge
from ..view import Side

__all__ = [
    "Ball",
    "Cone",
    "FittedBall",
    "FittedCone",
    "FittedRolled",
    "FittedRound",
    "Plane",
    "Rolled",
    "Round",
    "Tube",
    "fitted_ball",
    "fitted_cone",
    "fitted_rolled",
    "fitted_round",
    "fitted_tube",
    "plane_offset",
    "width_for",
]

Vec = tuple[float, float, float]
Array = NDArray[np.float64]


@dataclass(frozen=True)
class Plane:
    """A flat face the spec asks for: through ``point``, facing ``normal`` (out of the material); where the spec has it, within ``reach`` of ``point``, or, given ``half``, within the rectangle round ``point`` whose sides run along ``first`` (``half[0]`` each way) and along ``normal`` x ``first`` (``half[1]``).

    A rectangle is a floor's or a wall's own outline (round its corners), so
    the built points looked for are wherever it is built, however much of it
    something else has cut away, and nothing beside it that lies in its
    plane is.
    """

    point: Vec
    normal: Vec
    reach: float = math.inf
    first: Vec | None = None
    half: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if (self.first is None) != (self.half is None):
            raise ValueError(
                "a plane's rectangle has both its first side and its half sizes"
            )
        if self.first is not None and self.half is not None:
            n = np.asarray(self.normal, dtype=np.float64)
            f = np.asarray(self.first, dtype=np.float64)
            if abs(float(fv.matmul(n, f))) > 1e-9 * float(fv.norm(n) * fv.norm(f)):
                raise ValueError(
                    f"a plane's rectangle lies in it: {self.first} isn't square to {self.normal}"
                )
            if not min(self.half) > 0:
                raise ValueError(f"a plane's rectangle has some size: {self.half}")

    def box(self) -> tuple[Vec, float, float] | None:
        """Its rectangle as :meth:`~forge_checks.measure.Probe.flat` takes it, if it has one."""
        if self.first is None or self.half is None:
            return None
        return self.first, self.half[0], self.half[1]


@dataclass(frozen=True)
class Round:
    """A round surface: ``radius`` about the line through ``centre`` along ``axis``, from ``start`` to ``end`` along it.

    ``inside``: the material is outside it (a bore), so it faces the axis.
    """

    centre: Vec
    axis: Vec
    radius: float
    start: float
    end: float
    inside: bool


@dataclass(frozen=True)
class Ball:
    """A ball's surface: ``radius`` about ``centre`` (where the spec has it: all of it, or a dome's).

    ``inside``: the material is outside it (a hollow ball's inside), so it faces the centre.
    """

    centre: Vec
    radius: float
    inside: bool = False


@dataclass(frozen=True)
class Cone:
    """A cone: about the line through ``centre`` along ``axis``, radius ``radii[0]`` at ``ends[0]`` along it to ``radii[1]`` at ``ends[1]``.

    ``inside``: the material is outside it (a countersink), so it faces the axis.
    """

    centre: Vec
    axis: Vec
    radii: tuple[float, float]
    ends: tuple[float, float]
    inside: bool


@dataclass(frozen=True)
class Tube:
    """An arc of a torus's tube: ``radius`` about the circle of radius ``big`` round the line through ``centre`` along ``axis``, over ``arc`` (radians round the tube, from the way out from the axis towards ``axis``).

    ``inside``: the material is outside the tube (a fillet filling an inside corner).
    """

    centre: Vec
    axis: Vec
    big: float
    radius: float
    arc: tuple[float, float]
    inside: bool


@dataclass(frozen=True)
class Rolled:
    """What a ball rolled round a leaning round side's edge with a flat face leaves (:class:`~forge_checks.rounds.OvalEdge`):
    its surface that of the pipe round the ellipse its centre runs round. ``inside``: the material is outside the pipe (a
    fillet filling the corner)."""

    edge: OvalEdge
    radius: float
    inside: bool

    def pipe(self, radius: float) -> Pipe:
        frame, a, b = self.edge.spine(radius)
        return Pipe(frame, a, b, radius)


def width_for(tolerance: Tolerance, deflection: float) -> float:
    """How far from the spec's surface a built point is looked for: the band both ways, and the deflection twice."""
    return tolerance.band + 2 * deflection + 1e-3


def plane_offset(
    plane: Plane, width: float, probe: Probe
) -> tuple[Window, float, float]:
    """The built points near a spec plane, how far along its normal they lie on average, and how far that may be off (NaN if too few)."""
    window = probe.flat(
        plane.point, plane.normal, width=width, reach=plane.reach, box=plane.box()
    )
    if len(window) < FEWEST:
        return window, math.nan, math.nan
    offset, uncertainty = fit_offset(window, plane.point, plane.normal)
    return window, offset, uncertainty


@dataclass(frozen=True, eq=False)
class FittedRound:
    """A round surface as built: a circle fitted across the spec's axis to the built points near it (``window``)."""

    fit: CircleFit
    centre: Array  # the fitted axis's point in the plane of the spec's centre
    e1: Array
    e2: Array
    axis: Array
    found: int
    window: Window

    def uncertainty_along(self, along: Array, radius: float = 0.0) -> float:
        """How far the fitted axis may be off along a direction; with ``radius``, its place there plus that many times the fitted radius (an edge's: ``radius`` is how far across the axis ``along`` runs, signed)."""
        return self.fit.uncertainty(
            float(fv.matmul(self.e1, along)), float(fv.matmul(self.e2, along)), radius
        )


def _straight(points: Array, deflection: Array, most: float) -> bool:
    """Whether points in a plane lie on a line where an arc of radius up to ``most`` through them would bend away from it measurably.

    An arc over the points' span strays from its chord by its sagitta; a
    circle no bigger than ``most`` would put points (each off by up to its
    deflection) farther from their best line than these are. So the
    surface they are on isn't round, or rounds far more gently than asked.
    """
    centre = points.mean(axis=0)
    rel = points - centre
    # The directions they spread most and next most along (their signs don't matter here).
    _, vectors = fv.eigh(fv.matmul(rel.T, rel))
    along = fv.matmul(rel, vectors[:, -1])
    off = fv.matmul(rel, vectors[:, -2])
    half = float(along.max() - along.min()) / 2
    if half <= 0:
        return False
    sag = most if half >= most else most - math.sqrt(most * most - half * half)
    return sag > 2 * (float(np.abs(off).max()) + float(deflection.max(initial=0.0)))


def _margin(width: float, length: float) -> float:
    """How far short of a surface's ends its points are taken: the width, but no more than a quarter of its length."""
    return min(width, length / 4)


#: Places along a round surface or a cone, and ways round it, the spec's surface is asked to be on the part's at,
#: where a window short of its ends finds no built points (:func:`_kept_stretch`).
_KEPT_ALONG = 32
_KEPT_ROUND = 24


def _kept_stretch(
    probe: Probe, centre: Vec, axis: Vec, radii: tuple[float, float], ends: tuple[float, float]
) -> tuple[float, float] | None:
    """The longest stretch along a spec's round surface or cone that is on the part's surface somewhere round it; None where all of it is, or none of it.

    A window short of each end by the width (:func:`_margin`) finds no built
    point where later steps leave only a short stretch of the surface, at an
    end: generated part 5162, round pockets 4.1 mm deep up into a plate
    5.1 mm thick, a pocket down from its top 4.1 mm deep over them, leaving
    each one's wall 0.99 mm of it. Measured as a pattern, to within 1.46 mm,
    each window began 1.03 mm in, past the wall; its size, to within less,
    was found. Asked where the spec has the surface on the part's, at
    :data:`_KEPT_ALONG` places along it and :data:`_KEPT_ROUND` ways round,
    the stretch kept is where it is measured instead.
    """
    (r0, r1), (s0, s1) = radii, ends
    if not s1 > s0:
        return None
    w, e1, e2 = basis(axis)
    step = (s1 - s0) / _KEPT_ALONG
    along = s0 + step * (np.arange(_KEPT_ALONG) + 0.5)
    turns = np.linspace(0.0, 2 * math.pi, _KEPT_ROUND, endpoint=False)
    a, t = np.meshgrid(along, turns, indexing="ij")
    radius = r0 + (r1 - r0) * (a - s0) / (s1 - s0)
    points = (
        np.asarray(centre, dtype=np.float64)
        + a.reshape(-1, 1) * w
        + radius.reshape(-1, 1) * (fv.cos(t).reshape(-1, 1) * e1 + fv.sin(t).reshape(-1, 1) * e2)
    )
    on = (probe.part.classify(points) == Side.ON).reshape(_KEPT_ALONG, _KEPT_ROUND).any(axis=1)
    if on.all() or not on.any():
        return None
    best, start = (0, 0), None
    for k, kept in enumerate([*on.tolist(), False]):
        if kept and start is None:
            start = k
        elif not kept and start is not None:
            if k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return s0 + best[0] * step, s0 + best[1] * step


def fitted_round(target: Round, width: float, probe: Probe) -> FittedRound | str:
    """The round surface as built, or why it can't be measured ("no built ..." when it isn't there)."""
    margin = _margin(width, target.end - target.start)
    window = probe.round(
        target.centre,
        target.axis,
        target.radius,
        target.start + margin,
        target.end - margin,
        inside=target.inside,
        width=width,
    )
    if len(window) < FEWEST:
        kept = _kept_stretch(probe, target.centre, target.axis, (target.radius, target.radius),
                             (target.start, target.end))  # fmt: skip
        if kept is not None:
            short = _margin(width, kept[1] - kept[0])
            window = probe.round(target.centre, target.axis, target.radius, kept[0] + short, kept[1] - short,
                                 inside=target.inside, width=width)  # fmt: skip
    if len(window) < FEWEST:
        return f"no built round surface within {width:.3g} mm of the spec's"
    w, e1, e2 = basis(target.axis)
    c = np.asarray(target.centre, dtype=np.float64)
    d = window.points - c
    flat = np.stack([fv.matmul(d, e1), fv.matmul(d, e2)], axis=1)
    fit = fit_circle(flat, window.deflection, (0.0, 0.0), target.radius)
    if fit is None:
        if _straight(flat, window.deflection, target.radius + width):
            return "no built round surface: the built points there lie on a line"
        return "the built points don't fix a circle"
    return FittedRound(
        fit,
        c + fit.centre[0] * e1 + fit.centre[1] * e2,
        e1,
        e2,
        w,
        len(window),
        window,
    )


@dataclass(frozen=True, eq=False)
class FittedBall:
    """A ball's surface as built: a sphere fitted to the built points near it (``window``)."""

    fit: SphereFit
    found: int
    window: Window


def fitted_ball(target: Ball, width: float, probe: Probe) -> FittedBall | str:
    """The ball's surface as built, or why it can't be measured ("no built ..." when it isn't there)."""
    window = probe.ball(target.centre, target.radius, width=width, inside=target.inside)
    if len(window) < FEWEST + 1:
        return f"no built ball surface within {width:.3g} mm of the spec's"
    fit = fit_sphere(window.points, window.deflection, target.centre, target.radius)
    if fit is None:
        return "the built points don't fix a sphere"
    return FittedBall(fit, len(window), window)


@dataclass(frozen=True)
class FittedCone:
    """A cone as built: fitted about the spec's axis to the built points near it (``frame``: the axis and the two across it, as the fit's centre is given in)."""

    fit: ConeFit
    found: int
    frame: tuple[Array, Array, Array]
    #: The built points it was fitted to (a hollowed cone's wall is measured on them: wall.py).
    window: Window | None = None


def fitted_cone(target: Cone, width: float, probe: Probe) -> FittedCone | str:
    """The cone as built, or why it can't be measured ("no built ..." when it isn't there)."""
    (r0, r1), (s0, s1) = target.radii, target.ends
    margin = _margin(width, s1 - s0)
    slope = (r1 - r0) / (s1 - s0)
    ends = (s0 + margin, s1 - margin)
    radii = (r0 + slope * margin, r1 - slope * margin)
    window = probe.turned(
        target.centre, target.axis, radii, ends, inside=target.inside, width=width
    )
    w, e1, e2 = basis(target.axis)
    # Too few, or all at one height (all but a sliver of it taken by a rounding of its rim: a fuzz's countersink, 0.2 mm
    # of its 0.83 left): no cone is fixed by those.
    if len(window) < FEWEST + 1 or float(np.ptp(fv.matmul(window.points, w))) < 1e-6:
        kept = _kept_stretch(probe, target.centre, target.axis, (r0, r1), (s0, s1))
        if kept is not None:
            short = _margin(width, kept[1] - kept[0])
            a, b = kept[0] + short, kept[1] - short
            window = probe.turned(target.centre, target.axis, (r0 + slope * (a - s0), r0 + slope * (b - s0)),
                                  (a, b), inside=target.inside, width=width)  # fmt: skip
    if len(window) < FEWEST + 1:
        return f"no built cone within {width:.3g} mm of the spec's"
    d = window.points - np.asarray(target.centre, dtype=np.float64)
    # Fitted about the middle of its stretch, where its points are (ConeFit.at).
    middle = (s0 + s1) / 2
    fit = fit_cone(
        np.stack([fv.matmul(d, e1), fv.matmul(d, e2)], axis=1),
        fv.matmul(d, w) - middle,
        window.deflection,
        r0 + slope * (middle - s0),
        slope,
    )
    if fit is None:
        return "the built points don't fix a cone"
    return FittedCone(replace(fit, at=middle), len(window), (w, e1, e2), window)


@dataclass(frozen=True)
class FittedRolled:
    """A ball's radius, fitted to what it left round a leaning round side's edge: how far it may be off, the worst miss
    of a point, and how many there were."""

    radius: float
    u_radius: float
    worst: float
    found: int


def fitted_rolled(target: Rolled, width: float, probe: Probe) -> FittedRolled | str:
    """The ball as built, or why it can't be measured ("no built ..." when it isn't there): the radius whose ball, resting
    on the spec's two faces, leaves the surface nearest the built points (least squares of their distances from it).

    A point's distance from that surface changes with the radius by nothing
    where the ball rests on a face, and the most half way between; each point
    may be off by its deflection, so the radius by the sum of those times the
    points' weights in the fit, and by what the distances' own curving adds.
    """
    window = probe.pipe(target.pipe(target.radius), inside=target.inside, width=width)
    if len(window) < FEWEST:
        return f"no built rounding within {width:.3g} mm of the spec's"

    def off(radius: float) -> Array:
        return target.pipe(radius).signed_distance(window.points)

    radius, step = target.radius, 1e-4 * target.radius
    most = target.radius + width / 0.2  # farther than any point in the window tells
    for _ in range(30):
        if not target.radius / 2 < radius < min(most, 2 * target.radius) or not target.edge.fits(radius + step):
            return "the built points don't fix a ball that rolls round it"
        gap, slope = off(radius), (off(radius + step) - off(radius - step)) / (2 * step)
        weight = float(fv.dot(slope, slope))
        if weight < 1e-3 * len(window):
            return "the built points don't fix a ball that rolls round it"
        change = float(fv.dot(gap, slope)) / weight
        radius -= change
        if abs(change) <= 1e-12 * target.radius:
            break
    first = float(fv.dot(np.abs(slope), window.deflection)) / weight
    wide = max(first, 1e-3 * target.radius)
    if not target.edge.fits(radius + wide):
        return "the built points don't fix a ball that rolls round it"
    bend = float(np.abs(off(radius + wide) - 2 * gap + off(radius - wide)).max()) / (wide * wide)
    second = bend * fv.sq(2 * first) / 2 * float(np.abs(slope).sum()) / weight
    return FittedRolled(radius, first + second, float(np.abs(off(radius)).max()), len(window))


@dataclass(frozen=True)
class FittedTube:
    """A torus's tube as built: a circle fitted, in the half-plane round the spec's axis, to the built points near it."""

    fit: CircleFit
    found: int


def fitted_tube(target: Tube, width: float, probe: Probe) -> FittedTube | str:
    """The tube as built, or why it can't be measured ("no built ..." when it isn't there)."""
    window = probe.tube(
        target.centre,
        target.axis,
        target.big,
        target.radius,
        target.arc,
        inside=target.inside,
        width=width,
    )
    if len(window) < FEWEST:
        return f"no built rounding within {width:.3g} mm of the spec's"
    w, _, _ = basis(target.axis)
    d = window.points - np.asarray(target.centre, dtype=np.float64)
    along = fv.matmul(d, w)
    radial = d - along[:, None] * w
    rho = np.sqrt(fv.dot(radial, radial))
    section = np.stack([rho, along], axis=1)
    fit = fit_circle(section, window.deflection, (target.big, 0.0), target.radius)
    if fit is None:
        if _straight(section, window.deflection, target.radius + width):
            return "no built rounding: the built points there lie on a line"
        return "the built points don't fix a circle round the tube"

    return FittedTube(fit, len(window))

"""The ``thread`` kind: a built thread held to the ISO 68-1 basic profile, at the turn it starts at (docs/definitions/thread.md).

Where a thread's helix starts round its axis is the build's to say, not the
spec's. So the built thread's points (every built point between the minor
and major cylinders over the threaded length, short of its ends, but those
on what other items make there: a hole across the rod) are each
put on the profile's own coordinate: ``u = (s - hand θ P / 2π - φ) mod P``,
``s`` along the axis and ``θ`` round it, and the turn ``φ`` that puts them
nearest the basic profile ``r(u)`` (a crest flat an eighth of the pitch
wide at the major radius, 60 degree flanks, a root flat a quarter wide at
5/8 of the sharp triangle's height in) is found: tried at every 1/720 of a
turn, then narrowed down.

- :class:`Profile`: how far the farthest built point is from the profile at
  that turn, along the radius. A plain rod, a wrong pitch or a wrong hand
  is far from it; the profile's own tolerance is ISO 2768-m on the thread's
  depth.
- :class:`Pitch`: the pitch that puts the points nearest the profile, found
  as the turn is, round the spec's.
- :class:`Hand`: the spec's hand must fit the profile, and better than the
  other hand.
- :class:`Length`: from the free end to where lines cast down the rod,
  half way into the thread's depth, last enter its material (not on what
  another item cuts away).

**Uncertainty:** the view's deflection, square to a flank, is a little more
along the radius (1/cos 30°); the pitch's, how far the best pitch can move
before the profile's misfit grows by that.

**Mutants and near-misses:** a plain rod, the other hand, a pitch a tenth
out (each must fail); the thread as asked (it must pass).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from numpy.typing import NDArray

from ..classes import Tolerance, Verdict, bracket_mutants
from ..csg import bound
from ..measure import FEWEST, Measurement, Probe, basis
from ..oracle import BOTH, Oracle
from ..view import Crossings

__all__ = [
    "Hand",
    "Helix",
    "Length",
    "Pitch",
    "Profile",
    "measure",
    "mutants",
    "profile_radius",
]

Vec = tuple[float, float, float]
Array = NDArray[np.float64]

#: How many turns of the start are tried before narrowing down.
_TRIES = 720
#: A deflection square to a flank, along the radius.
_FLANK = 1 / fs.cos(math.radians(30))


@dataclass(frozen=True)
class Helix:
    """A thread on the rod whose axis runs through ``centre`` along ``axis`` (towards its free end): ``radius`` its major radius, ``pitch``, ``hand`` (1 right, -1 left), over ``ends`` along the axis.

    ``items``: the thread's own and its rod's; the built points on what any
    other item's steps make (a hole across the rod, its wall among the
    flanks) are not the thread's, and are left out (none, where it is empty).
    """

    centre: Vec
    axis: Vec
    radius: float
    pitch: float
    hand: int
    ends: tuple[float, float]
    items: tuple[str, ...] = ()

    @property
    def depth(self) -> float:
        """The basic profile's depth: 5/8 of the sharp 60 degree triangle's height."""
        return 5 / 8 * math.sqrt(3) / 2 * self.pitch


@dataclass(frozen=True)
class Profile:
    helix: Helix


@dataclass(frozen=True)
class Pitch:
    helix: Helix


@dataclass(frozen=True)
class Hand:
    helix: Helix


@dataclass(frozen=True)
class Length:
    helix: Helix


def profile_radius(u: Array, radius: float, pitch: float) -> Array:
    """The basic profile's radius at ``u`` (0 to the pitch) from the middle of a crest."""
    off = np.minimum(u, pitch - u)
    deep = 5 / 8 * math.sqrt(3) / 2 * pitch
    return np.asarray(
        np.clip(radius - math.sqrt(3) * (off - pitch / 16), radius - deep, radius)
    )


@dataclass(frozen=True)
class _Points:
    s: Array
    theta: Array
    rho: Array
    deflection: float


def _points(helix: Helix, probe: Probe, margin: float, zones: bool = True) -> _Points | None:
    w, e1, e2 = basis(helix.axis)
    reach = 2 * float(probe.deflection.max(initial=0.0)) + 0.1 * helix.depth
    window = probe.band(
        helix.centre,
        helix.axis,
        (helix.radius - helix.depth - reach, helix.radius + reach),
        (helix.ends[0] + margin, helix.ends[1] - margin),
    )
    points = window.points
    if helix.items:
        points = points[~_on_others(helix, probe.part, points, reach, zones=zones)]
    if len(points) < FEWEST * 10:
        return None
    d = points - np.asarray(helix.centre, dtype=np.float64)
    s = fv.matmul(d, w)
    theta = fv.arctan2(fv.matmul(d, e2), fv.matmul(d, e1))
    rho = np.sqrt(fv.sq(fv.matmul(d, e1)) + fv.sq(fv.matmul(d, e2)))
    return _Points(s, theta, rho, float(window.deflection.max(initial=0.0)))


def _on_others(helix: Helix, part: Oracle, points: Array, reach: float, cuts: bool = False,
               zones: bool = True) -> NDArray[np.bool_]:  # fmt: skip
    """Which points are within ``reach`` of the surface of what a step of an item other than the thread's own and its rod's makes (a rod standing in a pocket, all within what the pocket takes away, is not near it); ``cuts``: of what it cuts away alone, its rim's round with it (a line down a rod enters it again in the round of a hole across it: a fuzz's, 0.7 mm past the hole).

    What is cut into the threaded stretch (a hole across the rod, a flat, a
    keyway) or stands there is cut into the thread too: its walls stand
    among the flanks, built points on no thread's profile. They are its
    own, not the thread's (a part fuzzed: an M5 rod a hole 0.97 mm across
    runs through, the hole's wall 0.47 mm off the profile). Where the oracle
    bounds what such a step makes by a zone (a hole's rim rounded on the
    rod's side: in one form of the part alone), all of the zone is its own,
    its surface there being nowhere known (an M8 rod, a hole 2.4 mm across
    through it, its rims rounded 0.4: the rounds 0.29 mm off the profile); not where ``zones`` is off.
    """
    near = np.zeros(len(points), dtype=bool)
    if not len(points):
        return near
    lo, hi = points.min(axis=0) - reach, points.max(axis=0) + reach
    for step in part.steps:
        if step.item in helix.items or (cuts and step.adds) or (step.form != BOTH and not zones):
            continue
        if any(step.lo[i] > hi[i] or step.hi[i] < lo[i] for i in range(3)):
            continue
        gap = bound(step.node, points, reach)
        near |= (gap if step.form != BOTH else np.abs(gap)) <= reach
    return near


def _along(points: _Points, pitch: float, hand: int) -> Array:
    """How far along the axis each point is from where a thread of this pitch and hand has turned as far as it."""
    return np.asarray(points.s - hand * points.theta * pitch / (2 * math.pi))


def _misfit(along: Array, rho: Array, helix: Helix, pitch: float, start: float) -> Array:
    u = np.mod(along - start, pitch)
    return np.asarray(np.abs(rho - profile_radius(u, helix.radius, pitch)))


#: The points the turn and the pitch are searched with, at most (spread evenly through the window).
_SEARCHED = 20000


def _subset(points: _Points) -> _Points:
    if len(points.s) <= _SEARCHED:
        return points
    step = len(points.s) / _SEARCHED
    rows = (np.arange(_SEARCHED) * step).astype(np.int64)
    return _Points(
        points.s[rows], points.theta[rows], points.rho[rows], points.deflection
    )


#: Which bin of the phase each is, shifted by each number of bins.
_SHIFTED = (np.arange(_TRIES)[None, :] - np.arange(_TRIES)[:, None]) % _TRIES


def _coarse_start(along: Array, rho: Array, helix: Helix, pitch: float) -> tuple[float, float]:
    """The turn, to 1/720 of the pitch, that puts the points nearest the profile: each point's phase binned, and every shift of the bins tried at once."""
    bins = np.minimum((np.mod(along, pitch) / pitch * _TRIES).astype(np.int64), _TRIES - 1)
    high = np.full(_TRIES, -np.inf)
    low = np.full(_TRIES, np.inf)
    np.maximum.at(high, bins, rho)
    np.minimum.at(low, bins, rho)
    # The profile at each bin's middle; a bin no point is in is no way off it (less than nothing, whatever the shift).
    profile = profile_radius((np.arange(_TRIES) + 0.5) * pitch / _TRIES, helix.radius, pitch)[_SHIFTED]
    worst = np.maximum(high - profile, profile - low).max(axis=1)
    k = int(np.argmin(worst))
    return k * pitch / _TRIES, float(worst[k])


def _best_start(
    points: _Points, helix: Helix, pitch: float, hand: int
) -> tuple[float, float]:
    """The turn that puts the points nearest the profile, and the farthest point's distance from it then.

    Searched coarsely on a spread of the points (each one's phase binned),
    narrowed down on them by golden section, and the farthest of all the
    points measured at the turn found.
    """
    few = _subset(points)
    along, rho = _along(few, pitch, hand), few.rho
    coarse, _ = _coarse_start(along, rho, helix, pitch)
    step = 2 * pitch / _TRIES
    lo, hi = coarse - step, coarse + step
    # The profile's flanks are as steep as the root of three: turned so little, no point comes nearer to it or farther
    # by more than this. One nearer than the farthest by twice as much is never the farthest.
    off = _misfit(along, rho, helix, pitch, coarse)
    real = off >= float(off.max()) - 2 * (math.sqrt(3) * step + 1e-9)
    along, rho = along[real], rho[real]
    for _ in range(40):  # golden section on the farthest point's distance
        a = hi - (hi - lo) * 0.6180339887498949
        b = lo + (hi - lo) * 0.6180339887498949
        if _misfit(along, rho, helix, pitch, a).max() <= _misfit(along, rho, helix, pitch, b).max():
            hi = b
        else:
            lo = a
    start = (lo + hi) / 2
    return start, float(_misfit(_along(points, pitch, hand), points.rho, helix, pitch, start).max())


def measure(
    target: Profile | Pitch | Hand | Length,
    nominal: float,
    tolerance: Tolerance | None,
    probe: Probe,
) -> Measurement:
    helix = target.helix
    margin = min(helix.pitch, (helix.ends[1] - helix.ends[0]) / 4)
    if isinstance(target, Length):
        return _length(helix, nominal, probe)
    points = _points(helix, probe, margin)
    if points is not None:
        return _measured(target, tolerance, points)
    # All of it where something else's shape is known only within bounds (a boss on a ball whose joint with another ball
    # is rounded 5 mm: what that adds is told only within 20 mm of the joint): held with what is built there, which is the
    # thread's or that one's; on the profile, all of it is the thread's, and off it, some may be the other's.
    points = _points(helix, probe, margin, zones=False)
    if points is None:
        return Measurement(
            None,
            0,
            "no built thread between its minor and major cylinders",
            missing=True,
        )
    found = _measured(target, tolerance, points)
    held = found.verdict is Verdict.PASS or (found.value is not None and tolerance is not None and (
        found.value.lo >= nominal - tolerance.minus and found.value.hi <= nominal + tolerance.plus))  # fmt: skip
    return found if held else Measurement(
        None, found.found, f"within the bounds of another item's shape alone: {found.reason}", missing=False)  # fmt: skip


def _measured(target: Profile | Pitch | Hand, tolerance: Tolerance | None, points: _Points) -> Measurement:
    """A thread's profile, hand or pitch on the points built between its minor and major cylinders."""
    helix = target.helix
    u_radial = points.deflection * _FLANK
    if isinstance(target, Profile):
        _, worst = _best_start(points, helix, helix.pitch, helix.hand)
        return Measurement.of(worst, u_radial, len(points.s),
                              f"{len(points.s)} built points, the farthest {worst:.3g} mm off the profile at its best turn")  # fmt: skip
    if isinstance(target, Hand):
        _, mine = _best_start(points, helix, helix.pitch, helix.hand)
        _, other = _best_start(points, helix, helix.pitch, -helix.hand)
        allowed = tolerance.plus if tolerance is not None else 0.1 * helix.depth
        reason = (
            f"its hand {mine:.3g} mm off the profile at best, the other {other:.3g}"
        )
        if mine + u_radial <= allowed and other > mine:
            verdict = Verdict.PASS
        elif mine - u_radial > allowed or other + u_radial < mine - u_radial:
            verdict = Verdict.FAIL
        else:
            verdict = Verdict.INCONCLUSIVE
        return Measurement(None, len(points.s), reason, verdict=verdict)
    return _pitch(points, helix, u_radial)


def _pitch(points: _Points, helix: Helix, u_radial: float) -> Measurement:
    """The pitch, round the spec's, whose best turn puts the points nearest the profile.

    Every pitch within a tenth of the spec's is tried coarsely; round the
    best, finely, each at its own best turn. The true pitch puts the points
    within their uncertainty of the profile, so it is among the pitches
    whose farthest point is within twice that of the best's: the measurement
    runs over them.
    """
    few = _subset(points)
    coarse = np.linspace(helix.pitch * 0.9, helix.pitch * 1.1, 81)
    rough = np.array(
        [_coarse_start(_along(few, float(p), helix.hand), few.rho, helix, float(p))[1] for p in coarse]
    )
    k = int(np.argmin(rough))
    if k in (0, len(coarse) - 1):
        return Measurement(
            None,
            len(points.s),
            "the best pitch is beyond a tenth of the spec's",
            missing=False,
        )
    step = float(coarse[1] - coarse[0])
    fine = np.linspace(coarse[k] - 2 * step, coarse[k] + 2 * step, 41)
    misfits = np.array([_best_start(few, helix, float(p), helix.hand)[1] for p in fine])
    best = int(np.argmin(misfits))
    good = fine[misfits <= misfits[best] + 2 * u_radial]
    tick = float(fine[1] - fine[0])
    lo, hi = float(good.min()) - tick, float(good.max()) + tick
    return Measurement.of((lo + hi) / 2, (hi - lo) / 2, len(points.s),
                          f"the pitches that fit {len(few.s)} built points within their uncertainty")  # fmt: skip


#: Lines cast along the rod to find where the thread starts.
_LINES = 64


def _length(helix: Helix, nominal: float, probe: Probe) -> Measurement:
    """From the free end to where the thread starts: lines cast down the rod half way into the thread's depth, from beyond its free end.

    Each line passes through teeth and grooves, and where the thread starts,
    into the rod's plain material for good. Where a groove is open there,
    the last time the line enters material is where the thread starts; the
    lines are spread round the rod, so half of them find it. They look two
    pitches past where it should start, but never past the rod's base
    (along the axis from the copy's point, where the rod stands): no thread
    starts there, and what the line meets beyond is the host's (generated
    part 423's boss, threaded all along, stands on a block a hole runs
    across, 1.3 mm past the boss's base: where a line came out of the hole
    into the block again, 2.3 mm past the base, was taken for where the
    thread starts).
    """
    w, e1, e2 = basis(helix.axis)
    whole = helix.ends[1]
    deflection = float(probe.deflection.max(initial=0.0))
    middle = helix.radius - helix.depth / 2
    above = 1.0 + helix.pitch
    u = 2 * deflection * _FLANK + helix.pitch / _LINES
    lowest = max(whole - nominal - 2 * helix.pitch, -u)
    # Turned by eighths of their spacing; where some line of every turn grazes an edge (a fine mesh of a long thread:
    # generated part 7920's truth, each line through some hundreds of its triangles), the turn with the fewest that
    # do, those left out, if three in four are clear: half the lines find where the thread starts.
    fewest: tuple[int, Crossings, Array] | None = None
    for turn in range(8):
        angles = 2 * math.pi * (np.arange(_LINES) + turn / 8) / _LINES
        rings = middle * (fv.cos(angles)[:, None] * e1 + fv.sin(angles)[:, None] * e2)
        origins = (
            np.asarray(helix.centre, dtype=np.float64) + (whole + above) * w + rings
        )
        found = probe.view.crossings(origins, np.tile(-w, (_LINES, 1)))
        grazed = int(found.grazed.sum())
        if not grazed:
            return _started(found, whole, above, lowest, u, np.ones(_LINES, dtype=bool),
                            _cut(helix, probe, found, origins, w, u), helix.pitch)  # fmt: skip
        if fewest is None or grazed < fewest[0]:
            fewest = (grazed, found, origins)
    if fewest is not None and fewest[0] <= _LINES // 4:
        return _started(fewest[1], whole, above, lowest, u, ~fewest[1].grazed,
                        _cut(helix, probe, fewest[1], fewest[2], w, u), helix.pitch)  # fmt: skip
    return Measurement(None, 0, "every line down the rod grazed an edge", missing=False)


def _cut(helix: Helix, probe: Probe, found: Crossings, origins: Array, w: Array, u: float) -> NDArray[np.bool_]:
    """Which crossings are on what another item cuts away (a hole across the rod short of where its thread starts,
    which a line enters the rod again past: no thread starts there; a part fuzzed, an M8 rod threaded 8 mm of 20, a
    hole 2 mm across it 10 mm up)."""
    if not helix.items or not len(found.t):
        return np.zeros(len(found.t), dtype=bool)
    points = origins[found.ray] - found.t[:, None] * w
    return _on_others(helix, probe.part, points, max(u, 2 * float(probe.deflection.max(initial=0.0))), cuts=True)


def starts_bare(helix: Helix, part: Oracle) -> bool:
    """Whether some line down the rod shows where the thread starts: over the last turn of it, on nothing another item cuts
    away, nor in the zone the oracle bounds a rim's rounding by (five holes round an M10 rod where its thread starts,
    their rims rounded: a fuzz's, 0.7 mm between their zones)."""
    if not helix.items:
        return True
    w, e1, e2 = basis(helix.axis)
    angles = 2 * math.pi * np.arange(_LINES) / _LINES
    rings = (helix.radius - helix.depth / 2) * (fv.cos(angles)[:, None] * e1 + fv.sin(angles)[:, None] * e2)
    along = min(helix.ends) + helix.pitch * np.linspace(0.0, 1.1, 12)
    points = np.asarray(helix.centre, dtype=np.float64) + rings[:, None, :] + along[None, :, None] * w
    other = _on_others(helix, part, points.reshape(-1, 3), helix.pitch / _LINES, cuts=True).reshape(_LINES, -1)
    return bool((~other.any(axis=1)).any())


def _started(found: Crossings, whole: float, above: float, lowest: float, u: float, clear: NDArray[np.bool_],
             cut: NDArray[np.bool_], pitch: float) -> Measurement:  # fmt: skip
    """Where the thread starts, as the lines that are ``clear`` find it: the last time any enters material, down the rod, not on what another item cuts away (``cut``)."""
    s = whole + above - found.t
    keep = found.entering & (s >= lowest) & clear[found.ray] & ~cut
    if not keep.any():
        return Measurement(None, 0, "no thread found down the rod")
    starts = np.full(_LINES, np.inf)
    np.minimum.at(starts, found.ray[keep], s[keep])
    # A line that enters the rod again less than a turn farther down, on what another item cuts away, says nothing: the
    # thread may go on there.
    on = np.flatnonzero(found.entering & cut & (s >= lowest))
    hidden = np.zeros(_LINES, dtype=bool)
    below = starts[found.ray[on]] - s[on]
    hidden[found.ray[on[(below > 0.0) & (below < 1.1 * pitch)]]] = True
    if np.isfinite(starts[~hidden]).any():
        starts[hidden] = np.inf
    start = float(starts.min())
    length = whole - start
    return Measurement.of(
        length,
        u,
        int(clear.sum()),
        f"the thread starts {length:.4g} mm down from the free end",
    )


def mutants(
    nominal: float, tolerance: Tolerance | None, uncertainty: float
) -> tuple[tuple[float, Verdict], ...]:
    """A pitch or a length at its brackets; for the profile and the hand, its test builds the plain rod, the other hand and a wrong pitch."""
    if tolerance is None:
        return ()
    return bracket_mutants(nominal, tolerance, uncertainty)

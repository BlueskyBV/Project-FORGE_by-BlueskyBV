"""How the built part's faces meet along its edges, against the spec's (docs/V2-stage4b-0d1.md, 14).

Face accounting holds where every face is, to a ten-thousandth of a
millimetre. How it is turned there it holds only so far as that says: a
rounding whose arc is that much too low meets its face at an angle, 0.6
degrees on a 2 mm round, felt by a finger and seen in a reflection. So, on
the STEP file the part ships as, read by Forge's own code (R11: what a mesh
can't tell), at places along every edge:

- **each of its two faces is turned** as a surface of the spec's that passes
  there is, within :data:`SMOOTH`;
- **they meet smoothly** (within twice that) where the spec's do: where the two
  surfaces they are turned as touch, one running on into the other there (a
  rounding into the face beside it), an angle between them is a **fold** no one
  asked for. Two surfaces that cross at a small angle (a slight taper), or one
  solid's own corner (a letter's), meet at that angle as asked;
- **a rounding along a curved edge**, whose own surface the spec only bounds
  (:mod:`.crossing`), meets the two faces it rounds smoothly.

**Where the spec leaves the shape open** otherwise (a rounding's zone at a
corner, a thread's flanks, a cone's point) nothing is said, and such places
are counted.

**Every edge's class** goes in the record: how many are outside corners,
inside corners, changing from one to the other, or smooth (**G1**), and how
many of those are smooth in how they curve too (**G2**: the two faces curve
alike, going across the edge, within :data:`CURVED`). No kind asks for G2
yet; what does (4b.5, 4b.12) asks it of :func:`grade`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from forge_numeric import vector as fv
from numpy.typing import NDArray

from .classes import Verdict
from .csg import bound
from .oracle import Oracle
from .shapes import Solid
from .view import Joins

__all__ = ["CURVED", "SMOOTH", "JoinsCheck", "Kink", "grade", "judge_joins"]

Array = NDArray[np.float64]

#: How far a built face may be turned from the spec's at an edge (radians: 0.01 degrees). Every file of 800 generated
#: and drawn parts was within 0.0025 degrees wherever the spec's shape is known.
SMOOTH = math.radians(0.01)
#: How differently two faces may curve across an edge and be smooth in that too: this share of the more curved one's, and
#: no less than :data:`FLAT` (1/mm: a radius of 10 m).
CURVED, FLAT = 0.01, 1e-4
#: How near a place a surface of the spec's passes there (mm), and how far round it the spec's shape must be known.
_NEAR, _ROUND = 1e-4, 1e-3
#: Two surfaces of the spec's this near each other (mm) where they are turned alike touch there: an angle two faces on
#: them meet at a little way from there (no more than :data:`_SLIGHT` degrees: more is farther than that) is a fold.
_TOUCH, _SLIGHT = 1e-6, 1.0
#: The most two faces may be turned from each other anywhere along an edge, by a rounding along a curved edge, and be a fold
#: of it (degrees: more is an edge of the part's own beside it, a bevel's end on it).
_ALONG_IT = 20.0
#: How many places of an edge are looked at for a fold: those where its faces are turned the most from each other.
_WORST = 3
_WAYS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if i or j or k], dtype=np.float64)


@dataclass(frozen=True)
class Kink:
    """A place on an edge where a built face isn't turned as the spec's."""

    edge: int
    point: tuple[float, float, float]
    angle: float  # degrees; math.inf where no surface of the spec's passes there
    why: str


@dataclass(frozen=True)
class JoinsCheck:
    """The verdict on how the built faces meet, and what every edge is."""

    verdict: Verdict
    #: How many edges are of each class (:func:`grade`), and how many places along them were looked at.
    edges: dict[str, int]
    places: int
    #: Places where the spec leaves its shape open and the built face isn't one of its surfaces: nothing said there.
    open: int
    #: The farthest a built face is turned from the spec's anywhere it is known (degrees).
    worst: float
    kinks: tuple[Kink, ...]


def grade(joins: Joins) -> dict[int, str]:
    """Each edge's class: ``"outside"`` or ``"inside"`` a corner, ``"both"`` (from the one to the other along it), or smooth,
    ``"G1"`` where its faces are turned alike, ``"G2"`` where they curve alike across it too."""
    found: dict[int, str] = {}
    order = np.argsort(joins.edge, kind="stable")
    ranked = joins.edge[order]
    starts = np.flatnonzero(np.concatenate([[True], ranked[1:] != ranked[:-1]]))
    known = np.all(fv.norm(joins.normals.reshape(-1, 3), axis=1).reshape(-1, 2) > 0.0, axis=1)
    apart = np.abs(joins.bends[:, 0] - joins.bends[:, 1])
    alike = apart <= np.maximum(CURVED * np.abs(joins.bends).max(axis=1), FLAT)
    for a, b in zip(starts, np.append(starts[1:], len(order)), strict=True):
        rows = order[a:b][known[order[a:b]]]
        turn = joins.turn[rows]
        out, inside = bool((turn > 2.0 * SMOOTH).any()), bool((turn < -2.0 * SMOOTH).any())
        if out or inside:
            name = "both" if out and inside else "outside" if out else "inside"
        else:
            name = "G2" if alike[rows].all() else "G1"
        found[int(ranked[a])] = name
    return found


def judge_joins(part: Oracle, joins: Joins, shown: int = 20) -> JoinsCheck:
    """Whether each built face is turned as the spec's along every edge (see the module's docstring)."""
    points = np.repeat(joins.points, 2, axis=0)
    normals = joins.normals.reshape(-1, 3)
    edge = np.repeat(joins.edge, 2)
    off = _turned_from(part, points, normals)
    asked = (off <= SMOOTH).reshape(-1, 2)
    has = fv.norm(normals, axis=1) > 0.0
    points, normals, edge, off = points[has], normals[has], edge[has], off[has]
    wrong = np.flatnonzero(~(off <= SMOOTH))
    is_open = np.zeros(len(points), dtype=bool)
    if len(wrong):
        inner, outer = part.limits((points[wrong, None] + _ROUND * _WAYS[None]).reshape(-1, 3))
        is_open[wrong] = (inner != outer).reshape(len(wrong), -1).any(axis=1)
        for apex in part.apexes:  # a cone's point faces every way
            is_open[wrong] |= fv.norm(points[wrong] - apex, axis=1) <= _NEAR
    kinked = wrong[~is_open[wrong]]
    kinked = kinked[np.argsort(-off[kinked], kind="stable")]
    folds = _folds(part, joins, asked)
    counts = dict.fromkeys(("outside", "inside", "both", "G1", "G2"), 0)
    for name in grade(joins).values():
        counts[name] += 1
    return JoinsCheck(
        Verdict.FAIL if len(kinked) or folds else Verdict.PASS,
        counts,
        len(joins.points),
        int(is_open.sum()),
        math.degrees(float(off[~is_open].max(initial=0.0))),
        (*(_kink(int(edge[k]), points[k], float(off[k])) for k in kinked[:shown].tolist()), *folds[:shown]),
    )


def _kink(edge: int, at: Array, off: float) -> Kink:
    why = ("no surface of the spec's passes there" if math.isinf(off)
           else f"its face is turned {math.degrees(off):.3g} degrees from the spec's there")  # fmt: skip
    return Kink(edge, (float(at[0]), float(at[1]), float(at[2])), math.degrees(off), why)


def _turned_from(part: Oracle, points: Array, normals: Array) -> Array:
    """How far each normal is turned from that of the spec's surface nearest turned so, of those that pass within
    :data:`_NEAR` of its point (radians; math.inf where none does). Which way out of a solid a surface of it faces is
    face accounting's to hold: either is taken."""
    found = np.full(len(points), math.inf)
    if not len(points):
        return found
    solids: dict[int, Solid] = {id(surface.leaf): surface.leaf for surface in part.surfaces()}
    for solid in solids.values():
        some = fv.in_box(points, np.array(solid.lo) - _NEAR, np.array(solid.hi) + _NEAR)
        some = some[found[some] > 0.0]
        if len(some):
            some = some[np.abs(solid.signed_distance(points[some])) <= _NEAR]
        if not len(some):
            continue
        facets = solid.locals(points[some], _NEAR).normals
        n = normals[some, None]
        gap = np.minimum(fv.norm(facets - n, axis=2), fv.norm(facets + n, axis=2))
        least = np.where(np.isnan(gap), 2.0, gap).min(axis=1)
        turned = np.where(least < 2.0, 2.0 * fv.arcsin(np.minimum(least, 2.0) / 2.0), math.inf)
        found[some] = np.minimum(found[some], turned)
    return found


# ----------------------------------------------------------------------
# Folds: two faces meeting at an angle where the spec has them run on into each other
# ----------------------------------------------------------------------
def _folds(part: Oracle, joins: Joins, asked: NDArray[np.bool_]) -> list[Kink]:
    """Where two faces that should meet smoothly don't, the worst of each edge (see the module's docstring); ``asked``:
    which of each place's two faces are turned as a surface of the spec's there."""
    turned = np.degrees(np.abs(joins.turn))
    slight = (turned > 2.0 * math.degrees(SMOOTH)) & (turned <= _ALONG_IT)
    # At an edge's end other edges meet it, and other faces have their say.
    slight &= np.concatenate([[False], joins.edge[1:] == joins.edge[:-1]])
    slight &= np.concatenate([joins.edge[1:] == joins.edge[:-1], [False]])
    rows = np.flatnonzero(slight & np.all(fv.norm(joins.normals.reshape(-1, 3), axis=1).reshape(-1, 2) > 0.0, axis=1))
    if not len(rows):
        return []
    inner, outer = part.limits((joins.points[rows, None] + _ROUND * _WAYS[None]).reshape(-1, 3))
    known = (inner == outer).reshape(len(rows), -1).all(axis=1)
    solids = list({id(surface.leaf): surface.leaf for surface in part.surfaces()}.values())
    found: list[Kink] = []
    for edge in np.unique(joins.edge[rows]).tolist():
        mine = np.flatnonzero(joins.edge[rows] == edge)
        mine = mine[np.argsort(-turned[rows[mine]], kind="stable")][:_WORST]
        for k in mine.tolist():
            row = int(rows[k])
            at, normals = joins.points[row], joins.normals[row]
            if known[k]:
                fold = turned[row] <= _SLIGHT and _touching(solids, at, normals)
            else:
                # (a rounding there has a surface the spec doesn't have: neither a bevel's end nor another item's face)
                fold = (not asked[row].all() and float(turned[joins.edge == edge].max()) <= _ALONG_IT
                        and _by_a_rounding(part, at))  # fmt: skip
            if fold:
                found.append(Kink(edge, (float(at[0]), float(at[1]), float(at[2])), float(turned[row]),
                                  f"its faces meet at {turned[row]:.3g} degrees, where the spec's meet smoothly"))  # fmt: skip
                break
    return found


def _by_a_rounding(part: Oracle, at: Array) -> bool:
    """Whether a place is where a rounding along a curved edge meets one of the two faces it rounds."""
    p = at[None, :]
    for crossed, (lo, hi) in part.crossed:
        if (crossed.fillet and len(fv.in_box(p, np.array(lo), np.array(hi)))
                and min(abs(float(crossed.host.signed_distance(p)[0])), abs(float(bound(crossed.own, p)[0]))) <= _NEAR):  # fmt: skip
            return True
    return False


def _touching(solids: Sequence[Solid], at: Array, normals: Array) -> bool:
    """Whether every two of the spec's surfaces that pass a place and are turned as the two faces there touch by it: none of
    them crosses the other at an angle, nor is a corner of one solid."""
    p = at[None, :]
    turned: list[list[Solid]] = [[], []]
    for solid in solids:
        if abs(float(solid.signed_distance(p)[0])) > _NEAR:
            continue
        facets = solid.locals(p, _NEAR).normals[0]
        facets = facets[~np.isnan(facets[:, 0])]
        as_one = [len(facets) > 0 and float(min(fv.norm(facets - n, axis=1).min(), fv.norm(facets + n, axis=1).min())) <= SMOOTH
                  for n in normals]
        if all(as_one):
            return False  # its own corner, or the one surface both are on
        for k in (0, 1):
            if as_one[k]:
                turned[k].append(solid)
    pairs = [(a, b) for a in turned[0] for b in turned[1]]
    return bool(pairs) and all(_touch(a, b, at, normals) for a, b in pairs)


def _touch(a: Solid, b: Solid, at: Array, normals: Array) -> bool:
    """Whether two solids' surfaces, a little turned from each other at a place, are turned alike a little way across from it,
    and touch there."""

    def way_out(x: Array) -> tuple[Array, float]:
        (p, n), (q, m) = a.nearest(x[None, :]), b.nearest(x[None, :])
        n, m = (w[0] * (1.0 if float(fv.dot(w[0], out)) > 0.0 else -1.0) for w, out in ((n, normals[0]), (m, normals[1])))
        return np.asarray(n - m), abs(float(fv.dot(p[0] - q[0], n)))

    apart, _ = way_out(at)
    size = float(fv.norm(apart))
    if size == 0.0:
        return True
    across = apart / size
    x, step = at, 1e-3
    for _ in range(4):  # how they are turned from each other changes evenly going across: to where they aren't
        now = float(fv.dot(way_out(x)[0], across))
        rate = (float(fv.dot(way_out(x + step * across)[0], across)) - now) / step
        if abs(rate) < 1e-9 or abs(now / rate) > 1.0:
            return False
        x = x - (now / rate) * across
    apart, gap = way_out(x)
    return float(fv.norm(apart)) <= SMOOTH and gap <= _TOUCH

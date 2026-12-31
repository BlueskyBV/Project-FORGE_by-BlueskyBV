"""The built part's topology and volume, against the spec's (docs/V2-stage2.md, 5.5 and 5.6).

**Topology.** The built surface must be sound: closed (no open edges), no
edge on three triangles or twice the same way, every corner's triangles one
fan, no bad triangles, no two triangles meeting where they aren't joined,
and its shells nested as their orientations say. On a sound surface it must
be as many solids as the oracle expects (one), with as many sealed voids,
and as many through-holes, by the Euler number the oracle works out from the
spec's own shape (:mod:`.euler`). What the oracle doesn't count (voids it
couldn't settle, a shape whose number isn't told) is listed as unchecked,
with the reason, and never passed silently.

**Volume** is a cross-check, not part of the guarantee: the oracle's
interval, which holds the spec's volume whatever its shape where it is only
bounded, and the view's, which holds the built part's given how far the view
may be from it (a mesh's deflection over its area), must overlap. A view
whose volume is unbounded (a mesh that isn't sound) can't be cross-checked:
INCONCLUSIVE, which holds the part.

>>> from forge_checks.oracle import ExpectedTopology
>>> from forge_checks.view import Topology
>>> sound = Topology(shells=1, solids=1, voids=0, open_edges=0, bad_edges=0, bad_vertices=0,
...                  bad_triangles=0, self_intersections=0, misnested=0, genus=(0,), handles=0)
>>> judge_topology(ExpectedTopology(1, 0, 1, ()), sound).verdict
<Verdict.PASS: 'pass'>
>>> judge_topology(ExpectedTopology(1, 0, -1, ()), sound).findings
(Finding(what='through-holes', expected='2', found='0'),)
>>> judge_volume(Interval(10.0, 11.0), Interval(12.0, 13.0)).verdict
<Verdict.FAIL: 'fail'>
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from forge_units import Interval

from .classes import Verdict
from .oracle import ExpectedTopology
from .view import Topology

__all__ = ["DEFECTS", "Finding", "TopologyCheck", "VolumeCheck", "judge_topology", "judge_volume"]

#: A sound surface has none of these.
DEFECTS = (
    ("open_edges", "open edges (on one triangle)"),
    ("bad_edges", "edges on three triangles, or on two running the same way"),
    ("bad_vertices", "corners whose triangles don't make one fan"),
    ("bad_triangles", "triangles with a coordinate that isn't finite, a repeated corner or no area"),
    ("self_intersections", "pairs of triangles meeting where they aren't joined"),
)  # fmt: skip


@dataclass(frozen=True)
class Finding:
    """One way the built topology differs from the spec's."""

    what: str
    expected: str
    found: str


@dataclass(frozen=True)
class TopologyCheck:
    """The verdict on the built topology, what differs, and what isn't counted (with why)."""

    verdict: Verdict
    built: Topology
    expected: ExpectedTopology
    findings: tuple[Finding, ...]
    unchecked: tuple[str, ...]


@dataclass(frozen=True)
class VolumeCheck:
    """The volume cross-check: the spec's interval and the built part's."""

    verdict: Verdict
    expected: Interval
    built: Interval


def judge_topology(expected: ExpectedTopology, built: Topology) -> TopologyCheck:
    """The built topology against the oracle's: FAIL on any difference, PASS otherwise (with what isn't counted)."""
    findings: list[Finding] = []
    if built.shells == 0:
        findings.append(Finding("surface", "a closed surface", "no surface at all"))
    for name, what in DEFECTS:
        count = getattr(built, name)
        if count:
            findings.append(Finding(what, "none", str(count)))
    if built.misnested:
        findings.append(
            Finding(
                "shells nested against their orientation", "none", str(built.misnested)
            )
        )
    unchecked = list(expected.unchecked)
    if built.solids is not None and built.solids != expected.solids:
        findings.append(Finding("solids", str(expected.solids), str(built.solids)))
    if expected.voids is None:
        if not any("void" in why for why in unchecked):
            unchecked.append("the oracle didn't count the sealed voids")
    elif built.voids is not None and built.voids != expected.voids:
        findings.append(Finding("sealed voids", str(expected.voids), str(built.voids)))
    if expected.euler is None:
        if not any("through-holes" in why for why in unchecked):
            unchecked.append("the oracle didn't count the through-holes")
    elif built.solids is not None and built.voids is not None and built.handles is not None:
        # As many as its solids and voids leave of the spec's Euler number: a part whose own shape is in pieces has the
        # through-holes its pieces have. (Another count of voids is a finding of its own, and says nothing of these.)
        wanted = built.solids + built.voids - expected.euler
        if built.handles != wanted and expected.voids in (None, built.voids):
            if expected.sure:
                findings.append(Finding("through-holes", str(wanted), str(built.handles)))
            else:
                unchecked.append(f"the through-holes: the part has {built.handles}, and the spec's shape {wanted} without "
                                 "what it is only bounded at (a rounding's corners, a thread's groove)")  # fmt: skip
    verdict = Verdict.FAIL if findings else Verdict.PASS
    return TopologyCheck(verdict, built, expected, tuple(findings), tuple(unchecked))


def judge_volume(expected: Interval, built: Interval) -> VolumeCheck:
    """Whether the built part's volume can be the spec's: their intervals overlap."""
    if not (math.isfinite(built.lo) and math.isfinite(built.hi)):
        return VolumeCheck(Verdict.INCONCLUSIVE, expected, built)
    verdict = Verdict.PASS if expected.overlaps(built) else Verdict.FAIL
    return VolumeCheck(verdict, expected, built)

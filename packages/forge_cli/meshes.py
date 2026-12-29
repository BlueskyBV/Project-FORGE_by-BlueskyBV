"""The STL and the 3MF of a part: as fine as its spec's checks need, written, read back and judged (docs/V2-stage4.md, 9.4 and 13.10).

A mesh strays from the part's surface, and each of its points may be off by
that much: how fine it must be follows from the spec's own checks
(:func:`export_tolerance`). A size fitted to what later steps leave of a
surface (a dome's cap a few degrees across, a rounding a twentieth of a
millimetre in radius) can be far less certain on the file's triangles than
they are close to the part: the few degrees multiply every point's error a
hundredfold. The file is then no worse a copy of the part, only a poor
place to measure that one size, which the exact part was measured for: it is
told by the exact part (:func:`told`), and said not to be cross-checked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "ANGULAR",
    "AROUND",
    "COARSEST",
    "FINEST",
    "SHARE",
    "TOLD",
    "MeshFile",
    "Meshes",
    "export_tolerance",
    "told",
]

#: The STL's and 3MF's deflection: a twentieth of the smallest half-band, within these (mm; 9.4).
FINEST, COARSEST, SHARE = 0.0005, 0.01, 20.0
#: Their angular deflection (radians).
ANGULAR = 0.1
#: Round a check's own surface, the farthest its finer mesh tolerance holds (mm; docs/V2-stage4.md, 13.10).
AROUND = 1.0
#: The finest round a cone alone, whose angle a short one needs so, or what stands round so small a side that its angle
#: does (a tube on the round end of a tab 0.12 mm wide: a fuzz's) (mm): an STL's own numbers are good to 0.000004 mm a
#: hundred millimetres out.
FINEST_THERE = 0.00002
#: How small a share of a size's half-band a file strays from the exact part by, for the exact part to tell the size.
TOLD = 10.0


def export_tolerance(suite: Any, as_turned: Any = None) -> Any:
    """The meshes' tolerance (9.4): a twentieth of the half-band of a size each check holds, and as fine as a cone's angle needs to be measured on them, from 0.0005 to 0.01 mm; 0.1 rad.

    A check measured on its own surface alone (a diameter, a cone's angle)
    asks it there: in the box round that surface, grown by :data:`AROUND`,
    where finer than the rest ask everywhere (docs/V2-stage4.md, 13.10).
    So does the angle round a side, or round the middle of a circle of
    copies, of what is so near it that the exact part couldn't tell it for
    the file (:func:`told`: a pocket's in a rod 1.14 mm across, its walls
    seen 0.29 mm out; three ribs in a circle 0.75 mm across: a fuzz's).
    The suite's boxes are of the part as drafted; the part as it is made is
    turned where its first body says so (schema 1.12), and ``as_turned``
    (the judge's :meth:`~forge_checks.judge.Judge.as_turned`) gives each box
    so.
    """
    from forge_occ.export import ExportTolerance

    everywhere, there = _needs(suite)
    linear = max(min(everywhere), FINEST)
    return ExportTolerance(linear, ANGULAR, tuple(
        (box if as_turned is None else as_turned(box), need) for box, need in there.values() if need < linear))  # fmt: skip


def _needs(suite: Any) -> tuple[list[float], dict[str, tuple[Any, float]]]:
    """How fine the meshes must be (mm): everywhere, and, by check, in the box round what is measured alone."""
    from forge_checks.kinds.angle import mesh_deflection
    from forge_checks.kinds.surfaces import Cone

    everywhere = [COARSEST]
    there: dict[str, tuple[Any, float]] = {}
    for n, c in enumerate(suite.checks):
        if c.tolerance is None:
            continue
        name = getattr(c, "id", str(n))
        if c.kind == "angle" and not isinstance(c.target, Cone):
            box = _round_a_side(c.target)
            if box is not None:
                there[name] = (box, max(_across(c.target, c.tolerance.band / 2) / TOLD, FINEST_THERE))
            continue
        if c.kind == "angle":
            # No finer than the exact part tells it for the file at (:func:`told`): a countersink 0.1 mm deep asked 0.00006
            # mm of its rod's side round it, a million triangles, to be measured on them.
            need = max(mesh_deflection(c.target, c.tolerance), _across(c.target, c.tolerance.band / 2) / TOLD, FINEST_THERE)
        else:
            need = max(c.tolerance.band / 2 / SHARE, FINEST)
        box = _own_surface(c.target, c.tolerance) if c.kind in ("angle", "diameter") else None
        if box is None:
            everywhere.append(need)
        else:
            there[name] = (box, need)
    return everywhere, there


def told(found: Any, suite: Any, exact: Any, deviation: float) -> Any:
    """What judging a mesh file found (a :class:`~forge_checks.judge.ViewJudgement`), each size it was too coarse to
    tell told by the exact part where that settles it: the exact part passed the same check (``exact``, its judgement),
    and the file, measured both ways against it, strays from it by no more than a tenth (:data:`TOLD`) of the size's
    half-band, anywhere (``deviation``) or where that size is measured, held as fine there (:func:`_needs`: three slots
    60 degrees apart round a circle 2.5 mm across, in a part 0.01 mm off elsewhere: a fuzz's). A check failed on the file
    is never told so, nor one of no tolerance."""
    passed = {e.check for e in exact.evidence if e.verdict.value == "pass"}
    bands = {c.id: c.tolerance.band / 2 for c in suite.checks if c.tolerance is not None and c.kind != "angle"}
    # An angle's band is in degrees: its cone's own size, on what the file strays from it by.
    bands |= {c.id: _across(c.target, c.tolerance.band / 2) for c in suite.checks
              if c.tolerance is not None and c.kind == "angle"}  # fmt: skip
    everywhere, there = _needs(suite)
    linear = max(min(everywhere), FINEST)
    settled = {}
    for e in found.evidence:
        if e.verdict.value != "inconclusive" or e.check not in passed:
            continue
        band = bands.get(e.check, 0.0)
        near = min(there[e.check][1], linear) if e.check in there else math.inf
        if deviation * TOLD <= band:
            settled[e.check] = f"told by the exact part, which the file is within {deviation:.2g} mm of everywhere: on it alone, {e.reason}"
        elif near * TOLD <= band * (1.0 + 1e-9):
            settled[e.check] = f"told by the exact part, which the file is within {near:.2g} mm of there: on it alone, {e.reason}"
    return replace(found, told=settled) if settled else found


def _across(target: Any, half: float) -> float:
    """How far (mm) an angle's half-band (degrees) moves what it is measured on: a cone's far end square to its side, a
    copy the way round; 0 where that isn't known."""
    from forge_checks.kinds.surfaces import Cone
    from forge_numeric import scalar as fs

    turn = math.radians(min(half, 60.0))
    if isinstance(target, Cone):
        (r0, r1), (s0, s1) = target.radii, target.ends
        return fs.hypot(r1 - r0, s1 - s0) * fs.tan(turn / 2)
    return float(getattr(target, "reach", 0.0)) * turn


def _round_a_side(target: Any) -> Any:
    """The box round the copies whose angle round a side a check holds, or round the middle of a face's circle of them,
    their walls' (a round one's side) grown by :data:`AROUND`; None for any other."""
    from forge_checks.kinds.position import Centre, Middle, Spot
    from forge_checks.kinds.surfaces import Plane, Round
    from forge_checks.view import Box

    lo, hi = [math.inf] * 3, [-math.inf] * 3
    places = [r for copy in getattr(target, "copies", ())
              for r in ((copy.first, copy.second) if isinstance(copy, Spot) else (copy,))]  # fmt: skip
    for ref in (r for place in places for r in ((place.a, place.b) if isinstance(place, Middle) else (place,))):
        surface = ref.round if isinstance(ref, Centre) else ref
        if isinstance(surface, Plane):
            corners = [[c + sign * AROUND for c in surface.point] for sign in (-1.0, 1.0)]
        elif isinstance(surface, Round):
            box = _own_surface(surface, None)
            corners = [box.lo, box.hi]
        else:
            return None
        for corner in corners:
            lo = [min(a, b) for a, b in zip(lo, corner, strict=True)]
            hi = [max(a, b) for a, b in zip(hi, corner, strict=True)]
    return Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])) if places else None


def _own_surface(target: Any, tolerance: Any) -> Any:
    """The box round the surface a diameter or a cone's angle is measured on, grown by :data:`AROUND`, or, round a cone,
    by no more than its built points are looked for in; None for any other."""
    import numpy as np
    from forge_checks.kinds.angle import cone_reach
    from forge_checks.kinds.diameter import Across
    from forge_checks.kinds.surfaces import Ball, Cone, Round
    from forge_checks.view import Box
    from forge_numeric import vector as fv

    around = AROUND
    if isinstance(target, Across):
        target = target.cone
    if isinstance(target, Ball):
        (x, y, z), reach = target.centre, target.radius + around
        return Box((x - reach, y - reach, z - reach), (x + reach, y + reach, z + reach))
    if isinstance(target, Round):
        ends, radii = (target.start, target.end), (target.radius, target.radius)
    elif isinstance(target, Cone):
        ends, radii = target.ends, target.radii
        around = min(AROUND, 2.0 * cone_reach(target, tolerance))
    else:
        return None
    axis = np.asarray(target.axis, dtype=np.float64)
    axis = axis / fv.norm(axis)
    # A circle of radius r square to the axis reaches r·√(1 - a_k²) along each frame axis k.
    across = np.sqrt(np.maximum(1.0 - axis * axis, 0.0))
    rims = [np.asarray(target.centre) + s * axis for s in ends]
    lo = (
        np.min([c - r * across for c, r in zip(rims, radii, strict=True)], axis=0)
        - around
    )
    hi = (
        np.max([c + r * across for c, r in zip(rims, radii, strict=True)], axis=0)
        + around
    )
    return Box(
        (float(lo[0]), float(lo[1]), float(lo[2])),
        (float(hi[0]), float(hi[1]), float(hi[2])),
    )


@dataclass(frozen=True, eq=False)
class MeshFile:
    """An STL or a 3MF of the part: its bytes, how it was held to the exact part when read back, and what judging it found."""

    data: bytes
    read_back: dict[str, Any]
    found: Any
    #: The tolerance its mesh was made to.
    tolerance: Any


class Meshes:
    """A part's mesh files, from one mesh of it; ``exact`` is what judging the exact part found."""

    def __init__(self, shape: Any, judge: Any, seed: int, exact: Any) -> None:
        self.shape = shape
        self.judge = judge
        self.seed = seed
        self.exact = exact
        self.tolerance = export_tolerance(judge.suite, judge.as_turned)
        self._meshed: Any = None
        #: The last file's triangles, and what judging them found.
        self._judged: tuple[Any, Any] | None = None

    def judged(self, kind: str, stem: str, name: str) -> MeshFile:
        """The file of this ``kind`` (``stl`` or ``3mf``), written, read back, held to the part, and judged as the view ``name``."""
        import numpy as np
        from forge_checks.view import ViewProxy
        from forge_occ.export import (
            check_mesh_file,
            mesh_part,
            plate_shift,
            stl_bytes,
            threemf_bytes,
        )

        if self._meshed is None:
            self._meshed = mesh_part(self.shape, self.tolerance)
        meshed = self._meshed
        if kind == "stl":
            shift = (0.0, 0.0, 0.0)
            data = stl_bytes(meshed.mesh, stem)
        else:
            shift = plate_shift(meshed.mesh)
            data = threemf_bytes(meshed.mesh, stem, shift)
        check = check_mesh_file(data, self.shape, meshed, self.tolerance, shift=shift)
        # Judged where the spec has it: moved back by the shift Forge wrote, never by the file's own word.
        mesh = check.view.mesh
        corners = mesh.vertices[mesh.faces]
        if self._judged is not None and np.array_equal(corners, self._judged[0]):
            found = self._judged[1].named(name)  # the other file's, point for point, already judged
        else:
            found = self.judge.view(ViewProxy(check.view), name, self.seed)
            self._judged = corners, found
        read_back = {"triangles": check.triangles, "deviation": check.deviation, "volume": list(check.volume),
                     "exact_volume": check.exact_volume, "shift": list(shift)}  # fmt: skip
        return MeshFile(data, read_back, told(found, self.judge.suite, self.exact, check.deviation), self.tolerance)

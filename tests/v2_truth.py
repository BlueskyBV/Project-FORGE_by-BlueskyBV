"""Generated parts built as meshes: the generator's truth (forge_eval.truth), made with manifold3d.

Each step's solid is made as a fine polygon whose every vertex lies on the
true surface, as an exporter makes one: every round edge split into as many
sides as keep each side within :data:`SAG` of its arc (a power of two of
them, at least 64), so the whole mesh is within one small deflection of the
true part (:func:`deflection`), whatever the size of its round edges. Each
solid is carried on past its ends as far as its step allows (into air a cut
opens onto, into what a standing item is joined to), so no two solids meet
in one plane, and added or taken away in order. Forge itself never uses
manifold3d: these are reference parts, depending on neither the solver nor
the judge's placement or oracle.

A disc's vertices are half a step round from its axes, and so are a
rounded corner's (its quarter-circle's ends, where it meets the sides
along it, are no vertices: an edge runs from its last one to the next
corner, within the sag of the line it stands for), and a frustum's a
quarter step: with a power of two of sides, no vertex lies at an angle the
generator uses (a whole half degree), nor where a corner's rounding meets
the face a round-ended tab stands on, so no vertex of one solid meets
another's face or edge, which makes no clean mesh.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from forge_eval.truth import (
    QUADRANTS,
    Corner,
    Frustum,
    Kept,
    Letters,
    Outline2,
    OvalRing,
    Prism,
    Pushed,
    RingCorner,
    Step,
    Threaded,
    Truth,
    Turned,
    Wedge,
    line_contours,
)
from numpy.typing import NDArray
from v2_meshes import exported, origins
from v2_reference import OVERLAP, THREAD_DEFLECTION, m3, swept

Array = NDArray[np.float64]

#: How far each side of a round edge's polygon may be from its arc (mm).
SAG = 0.0004


def sides(radius: float, sag: float = SAG) -> int:
    """How many sides a round edge of this radius is split into: a power of two, at least 64, each within ``sag`` of its arc."""
    if radius <= sag:
        return 64
    needed = math.pi / math.acos(1 - sag / radius)
    return max(64, int(2 ** math.ceil(math.log2(needed))))


def _sag(radius: float, sag: float = SAG) -> float:
    return radius * (1 - math.cos(math.pi / sides(radius, sag)))


def _outline(
    prism: Prism, rounded: tuple[bool, ...], sag: float = SAG
) -> list[tuple[float, float]]:
    """The prism's outline in its own plane, counter-clockwise: a rectangle with its ``rounded`` corners rounded (in the order of :data:`~forge_eval.truth.QUADRANTS`), as a polygon whose vertices lie on the true outline."""
    h1, h2 = prism.half
    r = prism.corner
    if r >= h1 and r >= h2 and all(rounded):
        n = sides(r, sag)
        return [
            (
                r * math.cos(2 * math.pi * (k + 0.5) / n),
                r * math.sin(2 * math.pi * (k + 0.5) / n),
            )
            for k in range(n)
        ]
    quarter = sides(r, sag) // 4
    points: list[tuple[float, float]] = []
    for k, ((q1, q2), on) in enumerate(zip(QUADRANTS, rounded, strict=True)):
        if not on or r <= 0:
            p = (q1 * h1, q2 * h2)
            if not points or math.dist(points[-1], p) > 1e-9:
                points.append(p)
            continue
        cx, cy = q1 * (h1 - r), q2 * (h2 - r)
        for j in range(quarter):
            a = math.pi / 2 * (k + (j + 0.5) / quarter)
            points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    if math.dist(points[0], points[-1]) <= 1e-9:
        points.pop()
    return points


def _polygon(outline: Outline2, sag: float = SAG) -> list[tuple[float, float]]:
    """An outline of sides and arcs as a polygon whose vertices lie on it: each arc in as many pieces as keep each within ``sag`` of it (its corners on the arc, as an exporter's)."""
    points: list[tuple[float, float]] = []
    for a, _, centre, r, a0, sweep in outline.pieces():
        points.append(a)
        if centre is None:
            continue
        n = max(2, math.ceil(sides(r, sag) * abs(sweep) / (2 * math.pi)))
        points += [(centre[0] + r * math.cos(a0 + sweep * k / n), centre[1] + r * math.sin(a0 + sweep * k / n))
                   for k in range(1, n)]  # fmt: skip
    return points


def _placed(solid: Any, origin: Array, e1: Array, e2: Array, n: Array) -> Any:
    """A solid made in (e1, e2, n) coordinates, moved into the frame."""
    return solid.transform(np.column_stack([e1, e2, n, origin]))


def _letters(text: str, height: float, sag: float = SAG) -> Any:
    """A line of letters as a cross-section about its box's centre: each contour a polygon whose corners lie on its curves, each quadratic cut into chords within ``sag`` of it (a chord over dt of a quadratic strays |P0 - 2 P1 + P2| dt^2 / 4), the region manifold3d's nonzero one."""
    from forge_spec.font import CAP_HEIGHT

    scale = height / CAP_HEIGHT
    contours, length = line_contours(text)
    rings = []
    for run in contours:
        ring = []
        for a, c, b in run:
            bend = math.hypot(a[0] - 2 * c[0] + b[0], a[1] - 2 * c[1] + b[1]) * scale
            count = max(1, math.ceil(math.sqrt(bend / (4 * sag))))
            for j in range(count):
                t = j / count
                x = (1 - t) ** 2 * a[0] + 2 * (1 - t) * t * c[0] + t * t * b[0]
                y = (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * c[1] + t * t * b[1]
                ring.append(((x - length / 2) * scale, y * scale - height / 2))
        rings.append(ring)
    return m3().CrossSection(rings, fillrule=m3().FillRule.NonZero)


#: How far a rounding's piece runs on behind the two faces it rounds (into the air an outside edge has there, or
#: the material an inside one has): less than what stands on a face runs into it, so no face of one lies in the
#: other's plane.
BEHIND = 0.6 * OVERLAP
#: How far short of a face a rounding's straight run that ends on one stops (a vertical edge's at the face a
#: standing box is joined to): no end of it lies in that face; what it leaves is far within the mesh's deflection.
SHORT = 1e-4


def _corner_section(
    size: float, round_: bool, sag: float = SAG, phase: float = 0.5
) -> list[tuple[float, float]]:
    """A rounding's (or a bevel's) section in a right-angled corner, in (along one face, along the other) from the edge, counter-clockwise: the corner up to the round touching both faces ``size`` back (its vertices on the round), or up to the bevel's line; run on a hair behind both faces (:data:`BEHIND`)."""
    e = BEHIND
    if not round_:
        # The bevel's line carried on behind both faces: no vertex in either.
        return [(-e, -e), (size + e, -e), (-e, size + e)]
    # The round's own vertices, ``phase`` of a step on from where it touches a face: none there (a polygon's side
    # from there would graze the face, and a hair's difference between them makes slivers), and none at the
    # heights another piece's are at; from behind each face straight to the next on the round, which leaves of
    # the corner less than a side's sag.
    n = max(2, sides(size, sag) // 4)
    arc = [(size + size * math.cos(-math.pi / 2 - math.pi / 2 * (k + phase) / n),
            size + size * math.sin(-math.pi / 2 - math.pi / 2 * (k + phase) / n)) for k in range(n)]  # fmt: skip
    return [(-e, -e), (size, -e), *arc, (-e, size)]


def _wedge(c: Wedge, before: float, after: float, sag: float) -> Any:
    """A rounding's (or a bevel's) piece along a straight edge between faces at any angle: its section, as
    :func:`_corner_section`'s, pushed along it."""
    a, b, w = (np.asarray(v, dtype=float) for v in (c.a, c.b, c.along))
    if float(np.dot(np.cross(a, b), w)) < 0:
        a, b = b, a
    up = np.cross(w, a)  # in the section one face runs along (1, 0) from the edge, the other ``turn`` round from it
    turn = math.atan2(float(b @ up), float(b @ a))
    one, two = np.array([1.0, 0.0]), np.array([math.cos(turn), math.sin(turn)])
    under, over = np.array([0.0, -1.0]), np.array([-math.sin(turn), math.cos(turn)])  # behind each
    e = BEHIND
    back = -e / math.tan(turn / 2) * one + e * under  # a hair behind both
    if c.round_:
        phase, n = _phase(c.along), max(2, math.ceil(sides(c.size, sag) * (math.pi - turn) / (2 * math.pi)))
        middle = c.back * one - c.size * under
        arc = [middle + c.size * np.array([math.cos(t), math.sin(t)])
               for t in (-math.pi / 2 - (math.pi - turn) * (k + phase) / n for k in range(n))]  # fmt: skip
        section = [back, c.back * one + e * under, *arc, c.back * two + e * over]
    else:  # its line carried on behind both faces: no vertex in either
        line = (two - one) / float(np.linalg.norm(two - one))
        section = [back, c.size * one - e / float(-line @ under) * line, c.size * two + e / float(line @ over) * line]
    made = m3().Manifold.extrude(m3().CrossSection([[tuple(p) for p in section]]), c.length + before + after)
    return _placed(made, np.asarray(c.start, dtype=float) - before * w, a, up, w)


def _oval_ring(r: OvalRing, sag: float) -> Any:
    """What rounds the corner where a leaning round side meets its face, as one mesh: at each angle round the side's
    axis, the ball's arc from the face to the side about its middle there, closed a hair behind both faces."""
    n, w = np.asarray(r.normal, dtype=float), np.asarray(r.axis, dtype=float)
    over, across = r.ways()
    long = (r.radius + r.size) / r.cosine
    round_it, steps = sides(long + r.size, sag), max(4, sides(r.size, sag) // 4)
    turn = 2 * math.pi * (np.arange(round_it) + 0.25) / round_it
    out = np.cos(turn)[:, None] * over + np.sin(turn)[:, None] * across
    middle = r.middles(turn)
    # From the way down to the face, to the way in to the side.
    down, inward = np.broadcast_to(-n, out.shape), -out
    wide = np.arccos(np.clip(np.sum(down * inward, axis=1), -1.0, 1.0))
    share = (np.arange(steps) + 0.5) / steps
    arc = [middle + r.size * (np.sin((1 - k) * wide)[:, None] * down + np.sin(k * wide)[:, None] * inward)
           / np.sin(wide)[:, None] for k in share]  # fmt: skip
    foot = np.asarray(r.point) + (r.radius - BEHIND) * out  # the side's own, a hair in, at a hair behind the face
    foot = foot + ((-BEHIND - (foot - np.asarray(r.point)) @ n) / r.cosine)[:, None] * w
    rows = np.stack([foot, middle + (r.size + BEHIND) * down, *arc, middle + (r.size + BEHIND) * inward], axis=1)
    return _ringed(rows)


def _ringed(rows: Array) -> Any:
    """A solid ring of the polygons ``rows`` ((round it, corners, 3)), each joined to the next, the last to the first."""
    m, k = rows.shape[:2]
    i, j = (x.ravel() for x in np.meshgrid(np.arange(m), np.arange(k), indexing="ij"))
    i2, j2 = (i + 1) % m, (j + 1) % k
    a, b, c, d = i * k + j, i2 * k + j, i2 * k + j2, i * k + j2
    faces = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    for turned in (faces, faces[:, ::-1]):
        made = m3().Manifold(m3().Mesh64(vert_properties=np.ascontiguousarray(rows.reshape(-1, 3)),
                                         tri_verts=np.ascontiguousarray(turned.astype(np.uint64))))  # fmt: skip
        if made.status() == m3().Error.NoError and made.volume() > 0:
            return made
    raise ValueError(f"a ring came out broken: {made.status()}")


def _phase(way: Any) -> float:
    """Where a piece's round's vertices start (:func:`_corner_section`), by the frame axis it runs along or turns about: so two pieces running different ways, which may meet, have none at one height."""
    return (1 + int(np.argmax(np.abs(np.asarray(way, dtype=float))))) / 4


#: How far past its quarter turn a rounded corner's ring is made, each way (radians): into the straight runs
#: it meets, so it and they overlap rather than meet in a plane; it strays from them by far less than the sag.
_PAST = 1e-3


def _rounding(step: Step, sag: float = SAG) -> Any:
    """A rounding's (or a bevel's) piece: a straight edge's section pushed along it (carried on past its ends as the step allows), or a rim's turned round its axis (a quarter turn of it a hair past each end)."""
    low, high = step.reach
    if isinstance(step.solid, Corner):
        c = step.solid
        a, b, w = (np.asarray(v, dtype=float) for v in (c.a, c.b, c.along))
        if float(np.dot(np.cross(a, b), w)) < 0:
            a, b = (
                b,
                a,
            )  # the section is the same either way round: keep the transform right-handed
        # Carried on past an end as the step allows; where it may not be, stopped just short of it.
        before, after = low or -SHORT, high or -SHORT
        made = m3().Manifold.extrude(
            m3().CrossSection(
                [_corner_section(c.size, c.round_, sag, _phase(c.along))]
            ),
            c.length + before + after,
        )
        return _placed(made, np.asarray(c.start, dtype=float) - before * w, a, b, w)
    if isinstance(step.solid, Wedge):
        return _wedge(step.solid, low or -SHORT, high or -SHORT, sag)
    if isinstance(step.solid, OvalRing):
        return _oval_ring(step.solid, sag)
    r = step.solid
    assert isinstance(r, RingCorner)
    section = [(r.radius + u * r.a[0] + v * r.b[0], r.height + u * r.a[1] + v * r.b[1])
               for u, v in _corner_section(r.size, r.round_, sag, _phase(r.axis))]  # fmt: skip
    area = sum(
        x0 * y1 - x1 * y0
        for (x0, y0), (x1, y1) in zip(section, section[1:] + section[:1], strict=True)
    )
    if area < 0:
        section.reverse()
    w = np.asarray(r.axis, dtype=float)
    count = sides(r.radius + r.size, sag)
    # Its vertices a quarter of its step round: a power of two of them, so none lies at an angle a disc's or a
    # rounded corner's (half a step round, of a power of two of its own) has one at.
    quarter = math.pi / (2 * count)
    if r.first is None:
        helper = (
            np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        first = np.cross(helper, w)
        first /= np.linalg.norm(first)
        start, degrees = quarter, 360.0
    else:
        assert r.turn is not None
        first = np.asarray(r.first, dtype=float)
        start = r.turn[0] - _PAST - quarter
        degrees = math.degrees(r.turn[1] + _PAST - start)
    made = m3().Manifold.revolve(m3().CrossSection([section]), count, degrees)
    u = math.cos(start) * first + math.sin(start) * np.cross(w, first)
    return _placed(made, np.asarray(r.centre, dtype=float), u, np.cross(w, u), w)


#: How far a block added to the part is grown round its sides (mm): a side pressed flush against a wall then
#: overlaps it, where meeting it in one plane would leave a crack of no width along the corner, which
#: manifold3d keeps as surface. Far within the mesh's deflection.
PRESSED = 1e-5


def _solid(step: Step, sag: float = SAG, *, pressed: bool = False) -> Any:
    if isinstance(step.solid, (Corner, RingCorner, Wedge, OvalRing)):
        return _rounding(step, sag)
    low, high = step.reach
    if isinstance(step.solid, Letters):
        line = step.solid
        e1, e2, n = (
            np.asarray(v, dtype=float) for v in (line.right, line.up, line.normal)
        )
        made = m3().Manifold.extrude(
            _letters(line.text, line.height, sag),
            (line.high + high) - (line.low - low),
        )
        return _placed(
            made,
            np.asarray(line.centre, dtype=float) + (line.low - low) * n,
            e1,
            e2,
            n,
        )
    if isinstance(step.solid, Pushed):
        q = step.solid
        e1, e2, n = (np.asarray(v, dtype=float) for v in (q.first, q.second, q.normal))
        points = _polygon(q.outline, sag)
        if float(np.dot(np.cross(e1, e2), n)) < 0:
            # Keep the transform right-handed: the outline mirrored, and followed the other way round so it
            # still runs anticlockwise (a section's inside is where it winds positively).
            e2 = -e2
            points = [(u, -v) for u, v in reversed(points)]
        made = m3().Manifold.extrude(
            m3().CrossSection([points]), (q.high + high) - (q.low - low)
        )
        origin = np.asarray(q.origin, dtype=float) + (q.low - low) * n
        return _placed(made, origin, e1, e2, n)
    if isinstance(step.solid, Turned):
        t = step.solid
        w = np.asarray(t.axis, dtype=float)
        helper = (
            np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        u = np.cross(helper, w)
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        (_, _), (reach, _) = t.outline.box()
        made = m3().Manifold.revolve(
            m3().CrossSection([_polygon(t.outline, sag)]), sides(reach, sag)
        )
        return _placed(made, np.asarray(t.base, dtype=float), u, v, w)
    if isinstance(step.solid, Kept):
        # Its prism (carried on past neither end), cut by its two planes, each carried on as the step allows; a kept
        # rounding (a leaning item's) carried on past its own ends as the step allows, its planes where they are.
        k = step.solid
        own = (0.0, 0.0)
        if isinstance(k.solid, (Corner, RingCorner)):
            own, (low, high) = (low, high), (0.0, 0.0)
        made = _solid(replace(step, solid=k.solid, reach=own), sag, pressed=pressed)
        n = np.asarray(k.normal, dtype=float)
        at = float(np.dot(np.asarray(k.origin, dtype=float), n))
        made = made.trim_by_plane(tuple(n), at + k.low - low)
        return made.trim_by_plane(tuple(-n), -(at + k.high + high))
    if isinstance(step.solid, Prism):
        p = step.solid
        if pressed:
            p = replace(
                p,
                half=(p.half[0] + PRESSED, p.half[1] + PRESSED),
                corner=p.corner + PRESSED if p.corner else 0.0,
            )
        e1, e2, n = (np.asarray(v, dtype=float) for v in (p.first, p.second, p.normal))
        rounded: tuple[bool, ...] = p.rounded
        if float(np.dot(np.cross(e1, e2), n)) < 0:  # keep the transform right-handed
            e2 = -e2
            rounded = rounded[::-1]  # the second direction turned: each corner's mirror
        section = m3().CrossSection([_outline(p, rounded, sag)])
        made = m3().Manifold.extrude(section, (p.high + high) - (p.low - low))
        origin = np.asarray(p.centre, dtype=float) + (p.low - low) * n
        return _placed(made, origin, e1, e2, n)
    f = step.solid
    assert isinstance(f, Frustum)
    r0, r1 = f.radii
    slope = (r1 - r0) / f.length
    start, end = -low, f.length + high
    count = sides(max(r0, r1), sag)
    made = m3().Manifold.cylinder(
        end - start, r0 + slope * start, r0 + slope * end, count
    )
    w = np.asarray(f.axis, dtype=float)
    helper = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    turn = math.pi / (2 * count)  # a quarter step round
    u, v = (
        math.cos(turn) * u + math.sin(turn) * v,
        -math.sin(turn) * u + math.cos(turn) * v,
    )
    return _placed(made, np.asarray(f.base, dtype=float) + start * w, u, v, w)


#: How far in a mesh's thread's crests are from its major radius (mm).
CREST = 0.002


def _slices(radius: float) -> int:
    """How many slices a turn of a thread's twisted mesh is cut into: 72, or as many as keep the helix's chord at the crest within a quarter of :data:`THREAD_DEFLECTION` of it.

    Between slices each triangle runs straight where the true surface winds,
    and the triangles across the profile's corners stray half as far again:
    at 72, an M10's root strayed 0.0057 mm under its minor radius, past the
    0.0052 its mesh declared (generated part 3767). Its radius alone sets
    the chord's stray, so a wider thread is cut into more slices.
    """
    return max(
        72, math.ceil(math.pi / math.acos(1.0 - THREAD_DEFLECTION / (4.0 * radius)))
    )


def _threaded(t: Threaded, threads: set[int] | None = None) -> Any:
    """A thread's stretch of its rod, cut into the ISO 68-1 basic profile (tests/v2_reference.py's ``threaded``, either hand): its section, twisted as it rises.

    Across the axis at height s the section is the one at its start turned
    by hand 2 pi s / pitch: at each angle its radius is the basic profile's
    (a crest flat an eighth of the pitch wide at the major radius, 60 degree
    flanks, a root flat a quarter wide at the minor radius), at the profile's
    coordinate s - hand theta pitch / 2 pi.
    """
    pitch, r = t.pitch, t.radius
    deep = r - t.minor

    def profile(u: Array) -> Array:
        off = np.minimum(u, pitch - u)  # from the nearest crest's middle
        # Its crests 2 microns in (within the mesh's deflection): where the plain rod runs on into the thread,
        # the rod's polygon and the crests' never all but coincide.
        return np.asarray(
            np.clip(r - math.sqrt(3) * (off - pitch / 16), r - deep, r - CREST)
        )

    angles = 2 * math.pi * np.arange(360) / 360
    radius = profile(np.mod(-t.hand * angles * pitch / (2 * math.pi), pitch))
    section = m3().CrossSection(
        [np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1).tolist()]
    )
    # Run on a hair before its start, into the plain rod (or what the rod stands on): no plane of either there.
    length = t.end - t.start + OVERLAP
    turns = length / pitch
    made = m3().Manifold.extrude(
        section, length, math.ceil(turns * _slices(r)), t.hand * 360 * turns
    )
    if threads is not None:
        threads.add(made.original_id())
    w = np.asarray(t.axis, dtype=float)
    helper = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, w)
    u /= np.linalg.norm(u)
    return _placed(
        made,
        np.asarray(t.base, dtype=float) + (t.start - OVERLAP) * w,
        u,
        np.cross(w, u),
        w,
    )


def _rod_stretch(t: Threaded, reach: float, late: float) -> Any:
    """The rod's stretch a thread is cut over, from ``late`` past where it starts to ``reach`` past its end, a little wider than the rod (by ``reach``): what the threaded stretch replaces."""
    w = np.asarray(t.axis, dtype=float)
    helper = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(helper, w)
    u /= np.linalg.norm(u)
    # On past the free end into the air too, so its end is no plane of the rod's.
    made = m3().Manifold.cylinder(
        t.end - t.start - late + reach, t.radius + reach, t.radius + reach, 256
    )
    return _placed(
        made,
        np.asarray(t.base, dtype=float) + (t.start + late) * w,
        u,
        np.cross(w, u),
        w,
    )


#: How far a rounding's straight run stops short of an end in a zone (where it meets another at a corner), in
#: its size: a little more than the size, so no two runs' rounds touch there (their surfaces would be tangent at
#: the corner) and no run's end lies in another's face; what it leaves unrounded is within the zone.
TRIM = 1.1


def _trimmed(step: Step, zones: Sequence[tuple[Any, Any]], most: float = 0.0) -> Step | None:
    """A rounding's straight run, each end that lies in a zone stopped :data:`TRIM` times its size (a :class:`Wedge`'s: times ``most``) short; None when nothing is left of it."""
    c = step.solid
    assert isinstance(c, (Corner, Wedge))
    start, w = np.asarray(c.start, dtype=float), np.asarray(c.along, dtype=float)

    def zoned(p: Array) -> bool:
        return any(bool(np.all((p >= lo) & (p <= hi))) for lo, hi in zones)

    # (a leaning box's foot's: as far as any of the foot's four reaches)
    far = TRIM * (c.size if isinstance(c, Corner) else most)
    first = far if zoned(start) else 0.0
    last = far if zoned(start + c.length * w) else 0.0
    if c.length - first - last <= 1e-9:
        return None
    if not (first or last):
        return step
    low, high = step.reach
    solid = replace(c, start=tuple(start + first * w), length=c.length - first - last)
    return replace(
        step, solid=solid, reach=(0.0 if first else low, 0.0 if last else high)
    )


def _balls(steps: Sequence[Step], sag: float) -> list[Any]:
    """What the ball of one rounding takes from each corner of a box all three of whose edges it rounds (fillet.md): the
    truth leaves a zone there, whose straight runs :func:`_trimmed` stops short, and the judge knows the ball. The
    corner out to where the runs stop, less the hull of the ball's own points and of each run's section (no point of it
    behind a face past where the ball touches that: its sides from there would run on tangent to the ball, far off it:
    0.0074 mm off a ball of 2.326 mm, a reference part's, of 0.0014; what is taken behind the faces is air)."""
    found = []
    runs = [s for s in steps if isinstance(s.solid, Corner) and s.solid.round_ and not s.add]
    ends = [(tuple(np.round(np.asarray(s.solid.start) + t * s.solid.length * np.asarray(s.solid.along), 9) + 0.0), 1 - 2 * t, s)
            for s in runs for t in (0, 1)]  # fmt: skip
    for at in dict.fromkeys(p for p, _, _ in ends):
        meeting = [(way, s) for p, way, s in ends if p == at]
        if len(meeting) != 3 or len({(s.item, s.index, s.solid.size) for _, s in meeting}) != 1:
            continue
        size, far = meeting[0][1].solid.size, TRIM * meeting[0][1].solid.size
        past = far + 4 * BEHIND  # further than the corner taken goes: its end there is no wall of what is kept
        ways = [way * np.asarray(s.solid.along, dtype=float) for way, s in meeting]
        p = np.asarray(at, dtype=float)
        points = []
        for w, (_, s) in zip(ways, meeting, strict=True):
            a, b = np.asarray(s.solid.a, dtype=float), np.asarray(s.solid.b, dtype=float)
            if float(np.dot(np.cross(a, b), np.asarray(s.solid.along, dtype=float))) < 0:
                a, b = b, a
            section = [(size, 0.0), *_corner_section(size, True, sag, _phase(s.solid.along))[2:-1], (0.0, size)]
            points += [p + u * a + v * b + d * w for u, v in section for d in (size, past)]
        count = max(4, sides(size, sag) // 4)
        turns = [(i / count * math.pi / 2, j / count * math.pi / 2) for i in range(1, count) for j in range(1, count)]
        middle = p + size * sum(ways)
        points += [middle - size * (math.sin(i) * math.cos(j) * ways[0] + math.sin(i) * math.sin(j) * ways[1]
                                    + math.cos(i) * ways[2]) for i, j in turns]  # fmt: skip
        points += [p + x * ways[0] + y * ways[1] + z * ways[2] for x in (0.0, past) for y in (0.0, past)
                   for z in (0.0, past) if (x, y, z).count(0.0) < 2]  # fmt: skip
        points += [middle - size * w for w in ways]
        kept = m3().Manifold.hull_points(np.asarray(points))
        whole = _placed(m3().Manifold.cube([far + 2 * BEHIND] * 3), p - BEHIND * sum(ways), *(
            ways if float(np.dot(np.cross(ways[0], ways[1]), ways[2])) > 0 else (ways[1], ways[0], ways[2])))  # fmt: skip
        found.append(whole - kept)
    return found


#: A loop's: its item, copy and whether it fills; and, of a round-ended tab's rim, the way into the tab from its face.
Loop = tuple[str, int, bool, tuple[float, ...]]


def _half(ring: RingCorner) -> bool:
    """Half a ring, a round-ended tab's end's: its rim runs on down both sides to the tab's foot, and ends there."""
    return ring.turn is not None and ring.turn[1] - ring.turn[0] > 2.0


def _loop_of(step: Step, halves: frozenset[tuple[str, int, bool]]) -> Loop:
    key, solid = (step.item, step.index, step.add), _unkept(step).solid
    if key not in halves or not isinstance(solid, (Corner, RingCorner)):
        return (*key, ())
    into = solid.b if isinstance(solid, Corner) else [solid.b[1] * x for x in solid.axis]
    return (*key, tuple(round(x, 6) + 0.0 for x in into))


def _loops(steps: Sequence[Step]) -> dict[Loop, list[Step]]:
    """A rounding's pieces round a loop of straight runs and rounded corners (a quarter of a ring at each), or round a round-ended tab's rim (:func:`_half`): by item, copy and whether they fill, each loop's pieces (a leaning item's kept on its face's open side: :func:`_kept_plane`)."""
    found: dict[Loop, list[Step]] = {}
    halves = _halves(steps)
    for step in steps:
        if isinstance(_unkept(step).solid, (Corner, RingCorner)):
            found.setdefault(_loop_of(step, halves), []).append(step)
    return {
        key: pieces
        for key, pieces in found.items()
        if any(
            isinstance(s, RingCorner) and s.turn is not None
            for s in (_unkept(p).solid for p in pieces)
        )
    }


def _halves(steps: Sequence[Step]) -> frozenset[tuple[str, int, bool]]:
    return frozenset((s.item, s.index, s.add) for s in steps if isinstance(s.solid, RingCorner) and _half(s.solid))


def _unkept(step: Step) -> Step:
    """A step with a kept rounding's own rounding (a leaning item's: kept on its face's open side), else the step."""
    if isinstance(step.solid, Kept) and isinstance(step.solid.solid, (Corner, RingCorner)):
        return replace(step, solid=step.solid.solid)
    return step


def _kept_plane(pieces: Sequence[Step]) -> Kept | None:
    """Of a loop's pieces, a kept one's: the face's plane its rounding stops at (all of a loop's are one item's, on
    one face); None where none is kept."""
    return next((p.solid for p in pieces if isinstance(p.solid, Kept)), None)


def _rim_loop(
    h1: float, h2: float, r: float, count: int
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """A rectangle's outline with its corners rounded by ``r``, anticlockwise, each point with its outward normal: each corner's quarter in ``count`` / 4 steps, an eighth of a step on from where it starts.

    So no point lies at an angle a vertex round the same axis lies at: a
    rounded corner's or a disc's (half a step round), or a rounding's of the
    corner's edge (a quarter, a half or three quarters of a step on, either
    way round: :func:`_phase`), each of a power of two of them.
    """
    quarter = count // 4
    found = []
    for k, (sx, sy) in enumerate(QUADRANTS):
        cx, cy = sx * (h1 - r), sy * (h2 - r)
        for i in range(quarter):
            t = math.pi / 2 * (k + (i + 0.125) / quarter)
            found.append(
                (
                    (cx + r * math.cos(t), cy + r * math.sin(t)),
                    (math.cos(t), math.sin(t)),
                )
            )
    return found


def _swept_loop(pieces: Sequence[Step], sag: float = SAG) -> Any:
    """A loop's pieces made as one mesh: the rounding's section swept once round the loop (the edge, a rectangle with its corners rounded), so no two pieces' round surfaces, one running on into the next, are left to a boolean."""
    rings = [s for s in (_unkept(p).solid for p in pieces) if isinstance(s, RingCorner)]
    first = rings[0]
    n, e1 = np.asarray(first.axis, dtype=float), np.asarray(first.first, dtype=float)
    e2 = np.cross(n, e1)
    corners = [np.asarray(r.centre, dtype=float) + r.height * n for r in rings]
    centre = np.mean(corners, axis=0)
    rc = first.radius
    h1 = max(abs(float((c - centre) @ e1)) for c in corners) + rc
    h2 = max(abs(float((c - centre) @ e2)) for c in corners) + rc
    foot = None
    if _half(first):  # a round-ended tab's rim: round a loop as long again and more past its foot, cut there
        straight = max((s.length for s in (p.solid for p in pieces) if isinstance(s, Corner)), default=0.0)
        foot = float((corners[0] - straight * e2) @ e2) + SHORT
        h2 = straight / 2 + rc + 1.0
        centre = corners[0] - (h2 - rc) * e2
    # In (out from the loop, along its axis): each face's way from the edge, as the corner's ring has it.
    out, up = first.a[0], first.b[1]
    section = [
        (out * u, up * v)
        for u, v in _corner_section(first.size, first.round_, sag, _phase(n))
    ]
    loop = _rim_loop(h1, h2, rc, sides(rc + first.size, sag))
    made = _placed(swept(section, loop, 0.0), centre, e1, e2, n)
    return made if foot is None else made.trim_by_plane(tuple(e2), foot)


def build(truth: Truth, sag: float = SAG, threads: set[int] | None = None) -> Any:
    """The part, as a manifold3d solid, its round edges' sides within ``sag`` of their arcs; a thread cut into its rod's stretch, at the turn this builds it (``threads``: each thread's id as the library made it, for :func:`meshed`)."""
    part = None
    zones = [
        (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
        for lo, hi in truth.zones
    ]
    loops, halves = _loops(truth.steps), _halves(truth.steps)
    for step in truth.steps:
        key = _loop_of(step, halves)
        if key in loops:
            if step is not loops[key][0]:
                continue  # made with the first of its loop
            solid = _swept_loop(loops[key], sag)
            kept = _kept_plane(loops[key])
            if kept is not None:  # a leaning item's: stopped at its face's plane
                n = np.asarray(kept.normal, dtype=float)
                solid = solid.trim_by_plane(tuple(n), float(np.dot(np.asarray(kept.origin, dtype=float), n)))
            part = solid if part is None else part + solid if step.add else part - solid
            continue
        if isinstance(step.solid, (Corner, Wedge)):
            found = _trimmed(step, zones, max((s.solid.back for s in truth.steps if isinstance(s.solid, Wedge)
                                               and (s.item, s.index) == (step.item, step.index)), default=0.0))  # fmt: skip
            if found is None:
                continue
            step = found
        elif isinstance(step.solid, Kept) and isinstance(step.solid.solid, Corner):
            found = _trimmed(_unkept(step), zones)
            if found is None:
                continue
            step = replace(found, solid=replace(step.solid, solid=found.solid))
        if isinstance(step.solid, Threaded):
            assert part is not None
            # The plain rod runs on a hair into the thread (OVERLAP; within the zone the truth leaves unsaid), so
            # its end crosses the thread's helical faces and no plane of one lies in the other's.
            part = (
                part
                - _rod_stretch(step.solid, 0.05, OVERLAP)
                + _threaded(step.solid, threads)
            )
            continue
        solid = _solid(step, sag, pressed=part is not None and step.add)
        if part is None:
            part = solid
        elif step.add:
            part = part + solid
        else:
            part = part - solid
    assert part is not None
    for ball in _balls(truth.steps, sag):
        part = part - ball
    return part


def deflection(truth: Truth, sag: float = SAG, *, threads: bool = True) -> float:
    """How far the part's mesh (built at ``sag``) is from its true surface, honestly and with room: its widest round edge's side's sag, three times, and 0.0002 mm where round surfaces' facets cross (with ``threads``, a thread's twisted mesh too)."""
    worst = 0.0
    for step in truth.steps:
        s = step.solid
        if isinstance(s, Kept):
            s = s.solid  # cut by two planes, no round edge of its own
        if isinstance(s, Letters):
            worst = max(worst, sag)  # each chord within the sag of its curve
            continue
        if isinstance(s, Threaded):
            if threads:
                # its twisted mesh's triangles across the helix
                worst = max(worst, THREAD_DEFLECTION / 3)
            continue
        if isinstance(s, Corner):
            worst = max(worst, _sag(s.size, sag) if s.round_ else 0.0)
            continue
        if isinstance(s, Wedge):
            worst = max(worst, _sag(s.size, sag) if s.round_ else 0.0)
            continue
        if isinstance(s, OvalRing):
            worst = max(worst, _sag((s.radius + s.size) / s.cosine + s.size, sag), _sag(s.size, sag))
            continue
        if isinstance(s, RingCorner):
            worst = max(
                worst,
                _sag(s.radius + s.size, sag),
                _sag(s.size, sag) if s.round_ else 0.0,
            )
            continue
        if isinstance(s, (Pushed, Turned)):
            radii = [r for *_, r, _a0, _sweep in s.outline.pieces() if r > 0]
            if isinstance(s, Turned):
                radii.append(
                    s.outline.box()[1][0]
                )  # turned: its widest circle round the axis
        else:
            radii = [s.corner] if isinstance(s, Prism) else list(s.radii)
        for r in radii:
            if r > 0:
                worst = max(worst, _sag(r, sag))
    return 3 * worst + 2e-4


def meshed(truth: Truth, sag: float = SAG) -> tuple[Any, Any]:
    """The part's mesh as triangles (built at ``sag``), and how far each may be from the true surface.

    A thread's twisted triangles, and every triangle with a corner on one
    (another face's edge where the booleans cut it along the thread's mesh,
    as the thread's end is), as far as :func:`deflection` says the whole
    part may be; the rest, its round edges' sides' deflection alone.
    """
    threads: set[int] = set()
    solid = build(truth, sag, threads)
    vertices, faces = exported(solid)
    on = np.unique(faces[np.isin(origins(solid), sorted(threads))])
    threaded = np.isin(faces, on).any(axis=1)
    every, rest = deflection(truth, sag), deflection(truth, sag, threads=False)
    return vertices[faces], np.where(threaded, every, rest)


def moved(truth: Truth, by: Mapping[tuple[str, int], Sequence[float]]) -> Truth:
    """The part with some copies moved, as a layout that puts them elsewhere would make it: each step's solid, and each copy's point, moved by its copy's ``by`` (item, copy index)."""

    def shift(v: Sequence[float], d: Sequence[float]) -> tuple[float, float, float]:
        return (v[0] + d[0], v[1] + d[1], v[2] + d[2])

    steps = []
    for step in truth.steps:
        d = by.get((step.item, step.index), (0.0, 0.0, 0.0))
        solid = step.solid
        if isinstance(solid, Kept):
            inner = solid.solid
            inner = (replace(inner, start=shift(inner.start, d)) if isinstance(inner, Corner)
                     else replace(inner, centre=shift(inner.centre, d)))  # fmt: skip
            solid = replace(solid, solid=inner, origin=shift(solid.origin, d))
        elif isinstance(solid, (Prism, Letters, RingCorner)):
            solid = replace(solid, centre=shift(solid.centre, d))
        elif isinstance(solid, Pushed):
            solid = replace(solid, origin=shift(solid.origin, d))
        elif isinstance(solid, (Corner, Wedge)):
            solid = replace(solid, start=shift(solid.start, d))
        elif isinstance(solid, OvalRing):
            solid = replace(solid, point=shift(solid.point, d))
        else:
            solid = replace(solid, base=shift(solid.base, d))
        steps.append(replace(step, solid=solid))
    copies = {
        item: tuple(
            replace(c, point=shift(c.point, by.get((item, c.index), (0.0, 0.0, 0.0))))
            for c in found
        )
        for item, found in truth.copies.items()
    }
    return Truth(copies, tuple(steps), truth.zones)

"""What a rounding (a bevel) of a cut's rim takes from the part, as a solid of its own for each copy of the cut
(V2-stage4.md, 5.14): a round cut's section turned round its axis, a sharp-cornered mouth's walls by twos.

Each is taken from the part, all at once or one copy's after another (5.1); or joined to the cut's own tool, before
either is taken (5.5): the same where nothing else comes by it.

A round cut's floor's edge rounded (bevelled) leaves the corner between its wall and its floor filled: that section
turned round its axis, taken from the cut's own tool (:func:`floor_cut`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from forge_numeric import scalar as fs
from forge_spec.draft import Choice, EdgeSet, Item
from forge_spec.geometry import BallFace, FlatFace, SideFace
from forge_spec.outline import Shape
from forge_spec.placement import Instance
from forge_spec.values import Value

from .curvedrims import CurvedFlares, curved_flares
from .items.plan import PLAN
from .rims import Walls, flared_section, mouth_walls, rim_section
from .tools import Context
from .write import (
    DATUMS,
    PLANE_AXES,
    Box,
    Chain,
    Vec,
    add,
    box_round,
    num,
    ring_box,
    scale,
    turned_ring,
    unit,
)

__all__ = ["Mouth", "RimCut", "balls_rim", "floor_cut", "pushed_flare", "rim_cut", "turned_flare"]

#: How far the section filling a floor's corner reaches past the wall and the floor (mm).
_PAST = 0.05


@dataclass(frozen=True)
class Mouth:
    """One copy's: what is taken round it, written with its steps named from a key, and the box round that; how far from
    the cut's point it reaches, and how far from its axis the cut itself does."""

    copy: Instance
    box: Box
    tool: Callable[[Chain, str], str]
    reach: float
    wide: float


@dataclass(frozen=True)
class RimCut:
    """What a rounding of the rim of the cut ``of`` takes, and how it is made (its construction's ``name``)."""

    name: str
    of: str
    mouths: tuple[Mouth, ...]

    def tools(self, chain: Chain) -> list[str]:
        """Every copy's, their boxes noted."""
        for mouth in self.mouths:
            chain.note(mouth.box)
        return [mouth.tool(chain, f"{chain.planning}.{mouth.copy.index}") for mouth in self.mouths]

    def clear(self, chain: Chain) -> bool:
        """Whether nothing added to the part but what each copy is cut into comes by what is taken there."""
        return not any(mouth.box.meets(b) for mouth in self.mouths for b in chain.added
                       if mouth.copy.host is None or (b.item, b.copy) != mouth.copy.host[:2])  # fmt: skip

    def alone(self, chain: Chain, own: str) -> bool:
        """Whether nothing made so far but what each copy is cut into, the cut itself and the rounding (``own``) comes by
        what is taken there: joined to the cut's tool, it then takes what it takes from the part made since. Another
        copy of the cut keeps clear of it where its axis passes far enough off."""
        for mouth in self.mouths:
            host = None if mouth.copy.host is None else mouth.copy.host[0]
            for key, boxes in chain.boxes.items():
                if key not in (host, self.of, own) and any(mouth.box.meets(b) for b in boxes):
                    return False
            if not all(_apart(mouth, other) for other in self.mouths if other is not mouth):
                return False
        return True


def _apart(mouth: Mouth, other: Mouth) -> bool:
    """Whether what is taken round a mouth keeps clear of another copy of the cut, all along its axis: held as the ball
    round the one's point and the cylinder round the other's axis. (Two rims' roundings meeting are asked about.)"""
    way = other.copy.direction or other.copy.normal
    gap = [mouth.copy.origin[k] - other.copy.origin[k] for k in range(3)]
    along = sum(gap[k] * way[k] for k in range(3))
    return fs.hypot(*(gap[k] - along * way[k] for k in range(3))) > mouth.reach + other.wide


def rim_cut(ctx: Context, item: Item) -> RimCut | None:
    """What a rounding of a cut's rim takes, where it is made so; None where not."""
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(edges, EdgeSet) or edges.which != "top" or not isinstance(value, Value):
        return None
    target, size = ctx.items.get(edges.of), value.made_in("mm")
    if target is None or not PLAN[target.kind].rimmed_cut or target.get("start") is not None:
        return None
    copies = ctx.layout.instances.get(target.id, [])
    if not copies:
        return None
    for name, of_one in (("rim_turned", _turned), ("rim_flared", _flared), ("rim_flared", _curved)):
        found = [of_one(ctx, item, target, copy, size, bevel) for copy in copies]
        mouths = tuple(mouth for mouth in found if mouth is not None)
        if len(mouths) == len(copies):
            return RimCut(name, target.id, mouths)
    return None


def floor_cut(ctx: Context, item: Item) -> RimCut | None:
    """What a rounding of a round cut's floor's edge leaves in its corner, turned round the cut's axis; None where it is
    of anything else. OpenCascade's own bevel of a floor as far as fits, to a point on the axis, is no valid solid (a
    fuzz's pocket 1 mm across, its floor bevelled 0.5: V2-stage4b-0c.md 3.5, revision 28, step 4's eightieth part)."""
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(edges, EdgeSet) or edges.which != "bottom" or not isinstance(value, Value):
        return None
    target, size = ctx.items.get(edges.of), value.made_in("mm")
    if target is None or not PLAN[target.kind].floored or target.get("start") is not None:
        return None
    found = []
    for copy in ctx.layout.instances.get(target.id, []):
        mouth = PLAN[target.kind].round_mouth(ctx, target, copy)
        if mouth is None or copy.direction is not None or not math.isfinite(mouth[2]) or size > mouth[0] + 1e-9:
            return None
        radius, _, deep = mouth
        inner = max(radius - size, 0.0)
        points: list[tuple[float, ...]] = [(inner, -deep)]
        if bevel:
            points += [(radius, size - deep), (radius + _PAST, size + _PAST - deep)]
        else:  # its arc from the floor to the wall, about its centre, by its middle
            s, c = fs.sincos(math.radians(45.0))
            points += [(radius, size - deep, inner + size * c, size - deep - size * s), (radius + _PAST, size - deep)]
        points += [(radius + _PAST, -deep - _PAST), (inner, -deep - _PAST)]
        found.append(_left(copy, tuple(points), item.id, radius))
    return RimCut("floor_turned", target.id, tuple(found)) if found else None


def _left(copy: Instance, points: tuple[tuple[float, ...], ...], item: str, radius: float) -> Mouth:
    return Mouth(copy, ring_box(copy, points, item), lambda chain, key: turned_ring(chain, key, copy, points, item),
                 max(fs.hypot(p[0], p[1]) for p in points), radius)  # fmt: skip


def balls_rim(ctx: Context, item: Item) -> bool:
    """Whether a rounding is a bevel of a cut's rim on a ball's surface: the definitions' goes its size round along the
    ball, where OpenCascade's chamfer goes it straight across (0.0004 mm less of 1 mm, on a ball 20 mm across)."""
    edges = item.get("edges")
    return PLAN[item.kind].bevel and isinstance(edges, EdgeSet) and edges.which == "top" and any(
        isinstance(ctx.face(copy), BallFace) for copy in ctx.layout.instances.get(edges.of, ()) if copy.host is not None)  # fmt: skip


def _turned(ctx: Context, item: Item, target: Item, copy: Instance, size: float, bevel: bool) -> Mouth | None:
    """A round cut's rim's on a flat face or a ball's surface: its section turned round the cut's axis."""
    face, mouth = ctx.face(copy), PLAN[target.kind].round_mouth(ctx, target, copy)
    if mouth is None or copy.direction is not None or not isinstance(face, (FlatFace, BallFace)):
        return None
    radius, wall, long = mouth
    points = rim_section(radius, wall, min(long, 1e6), size, bevel, face.radius if isinstance(face, BallFace) else None)
    if points is None:
        return None
    reach = max(fs.hypot(p[0], p[1]) for p in points)
    return Mouth(copy, ring_box(copy, points, item.id), lambda chain, key: turned_ring(chain, key, copy, points, item.id),
                 reach, radius)  # fmt: skip


def _flared(ctx: Context, item: Item, target: Item, copy: Instance, size: float, bevel: bool) -> Mouth | None:
    """The rim's of a cut whose corners are sharp, on a flat face: its mouth's walls by twos (one by itself where none is
    across from it), each two's section pushed along them, where all are. None for one leaning or moved, one whose mouth
    isn't convex, or where it doesn't fit."""
    face, mouth = ctx.face(copy), PLAN[target.kind].sharp_mouth(ctx, target, copy)
    if mouth is None or not isinstance(face, FlatFace) or face.turn != 0.0 or mouth[1] <= size or any(
            x is not None for x in (copy.direction, copy.frame, copy.local)):  # fmt: skip
        return None
    walls = mouth_walls(mouth[0], size)
    if walls is None:
        return None
    up, round_it = unit(face.normal), mouth[0].box()
    lo, hi = [min(-size * c, 0.05 * c) for c in up], [max(-size * c, 0.05 * c) for c in up]
    for n, a in enumerate(face.axes):
        k = "xyz".index(a)
        lo[k], hi[k] = round_it[0][n] - size, round_it[1][n] + size
    o = copy.origin
    box = Box((o[0] + lo[0], o[1] + lo[1], o[2] + lo[2]), (o[0] + hi[0], o[1] + hi[1], o[2] + hi[2]), item.id, -1)

    def tool(chain: Chain, key: str) -> str:
        flares = [_flare(chain, item, copy, face, two, size, bevel, f"{key}.{n}") for n, two in enumerate(walls)]
        made = flares[0]  # one after another: OpenCascade's own of several keeps what is in the first and any other
        for n, flare in enumerate(flares[1:]):
            step = f"{key}.flared" + (f".{n}" if n < len(flares) - 2 else "")
            made = chain.boolean(step, "intersect", [made, flare], item=item.id)
        return made

    far = max(fs.hypot(*p.ends()[0]) for p in mouth[0].pieces)
    return Mouth(copy, box, tool, far + 2.0 * size, far)


def _curved(ctx: Context, item: Item, target: Item, copy: Instance, size: float, bevel: bool) -> Mouth | None:
    """As :func:`_flared`, on a ball's surface or a rod's side (:mod:`forge_plan.curvedrims`): its walls' mouths, two by
    two, each turned about the ball's centre or the rod's axis, or pushed along the rod."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import curved_named, cut_depth, turned_outline

    face, n = ctx.face(copy), copy.normal
    if copy.direction is not None or target.id in ctx.layout.diameters:
        return None
    if isinstance(face, SideFace) and face.outward and face.half is None:
        e2 = face.frame.n  # its axis, where it is
        e1 = (e2[1] * n[2] - e2[2] * n[1], e2[2] * n[0] - e2[0] * n[2], e2[0] * n[1] - e2[1] * n[0])
        runs = target.get("along")
        axes = (runs.value if isinstance(runs, Choice) and runs.value != face.axis else face.reference[0], face.axis)
        named = target
    elif isinstance(face, BallFace) and copy.face_axes is not None and copy.face_axes[0] != copy.face_axes[1]:
        axes = copy.face_axes
        e1, e2 = unit(f"+{axes[0]}"), unit(f"+{axes[1]}")
        if copy.frame is not None:
            e1, e2 = copy.frame.vector(e1), copy.frame.vector(e2)
        named = curved_named(target, axes, face.up[1])
    else:
        return None
    mouth = turned_outline(named, ctx.layout, axes)
    if mouth is None:
        sizes = SOLVE[target.kind].turnable(named, ctx.layout, axes)
        if sizes is None or sizes[2] > 0.0:
            return None
        mouth = Shape.rect((0.0, 0.0), (sizes[0], sizes[1]))
    walls, depth = mouth_walls(mouth, size), cut_depth(target, copy, ctx.layout)
    found = None if walls is None else curved_flares(
        walls, size, bevel, face.radius, isinstance(face, SideFace), depth if depth is not None else math.inf)  # fmt: skip
    if found is None:
        return None
    wide = max(max(abs(r) for r in two.run) for two, _ in (*found.turned, *found.pushed))
    centre = add(copy.origin, n, -face.radius)
    spread = [wide * math.sqrt(max(1.0 - c * c, 0.0)) for c in n]
    lo, hi = box_round([add(centre, n, found.begin), add(centre, n, found.end)])
    box = Box((lo[0] - spread[0], lo[1] - spread[1], lo[2] - spread[2]),
              (hi[0] + spread[0], hi[1] + spread[1], hi[2] + spread[2]), item.id, -1)  # fmt: skip
    far = max(fs.hypot(*p.ends()[0]) for p in mouth.pieces)
    reach = fs.hypot(math.sqrt(2.0) * wide, face.radius - found.begin)  # from the cut's point, to its lowest and farthest
    return Mouth(copy, box, lambda chain, key: _in_all(chain, key, item, centre, n, (e1, e2), wide + size, found),
                 reach, far)  # fmt: skip


def _in_all(chain: Chain, key: str, item: Item, centre: Vec, n: Vec, across: tuple[Vec, Vec], wide: float,
            found: CurvedFlares) -> str:  # fmt: skip
    """What is in every two walls' mouth, over where all of it begins."""
    e1, e2 = across
    made = ""
    if not found.pushed:  # on a ball: the side its mouth is on, over the lowest of its rounds
        made = chain.cylinder(f"{key}.over", add(centre, n, found.begin), n, 4.0 * wide, found.end - found.begin,
                              item=item.id)  # fmt: skip
    for k, (two, points) in enumerate((*found.turned, *found.pushed)):
        way = add(scale(e1, two.normal[0]), scale(e2, two.normal[1]), 1.0)
        if k < len(found.turned):
            flare = turned_flare(chain, f"{key}.{k}", centre, n, way, points, item.id)
        else:
            flare = pushed_flare(chain, f"{key}.{k}", centre, n, way, two.run, points, item.id)
        made = chain.boolean(f"{key}.flared.{k}", "intersect", [made, flare], item=item.id) if made else flare
    return made


def turned_flare(chain: Chain, key: str, centre: Vec, out: Vec, way: Vec, points: Sequence[Sequence[float]],
                  item: str) -> str:  # fmt: skip
    """A section (each point how far from an axis, how far along it) turned about the line along ``way`` through
    ``centre``, its seam across from ``out`` (square to that): in the mouth, OpenCascade kept nothing of two such."""
    from forge_spec.frames import Rigid

    from .moved import transform_params
    from .seams import occ_first_axis

    plane = chain.datum(f"{key}.plane", "z", 0.0, item=item)
    rows = [[num(x) for x in p] for p in points]
    outline = chain.profile(f"{key}.outline", "profile_outline", plane,
                            {"points": {"points": [*rows, rows[0][:2]], "unit": "mm"}}, item=item)  # fmt: skip
    made = chain.revolve(f"{key}.turned", outline, chain.axis(f"{key}.axis", centre, way, item=item), item=item)
    a, b = occ_first_axis(way), scale(out, -1.0)
    s = (way[0] * (a[1] * b[2] - a[2] * b[1]) + way[1] * (a[2] * b[0] - a[0] * b[2]) + way[2] * (a[0] * b[1] - a[1] * b[0]))
    turn = Rigid.turn_about(centre, way, a[0] * b[0] + a[1] * b[1] + a[2] * b[2], s)
    return chain.step(f"{key}.flare", "transform", transform_params(turn), item=item, inputs=(made,))


def pushed_flare(chain: Chain, key: str, centre: Vec, out: Vec, way: Vec, run: tuple[float, float],
                  points: Sequence[Sequence[float]], item: str) -> str:  # fmt: skip
    """A section (each point how far along ``out`` from ``centre``, how far along ``way``) pushed along the way square to
    both, from one end of ``run`` to the other."""
    from forge_spec.frames import Frame, Rigid

    from .moved import transform_params

    plane = chain.datum(f"{key}.plane", "z", run[0], item=item)
    rows = [[num(x) for x in p] for p in points]
    outline = chain.profile(f"{key}.outline", "profile_outline", plane,
                            {"points": {"points": [*rows, rows[0][:2]], "unit": "mm"}}, item=item)  # fmt: skip
    made = chain.extrude(f"{key}.pushed", outline, run[1] - run[0], "normal", item=item)
    along = (out[1] * way[2] - out[2] * way[1], out[2] * way[0] - out[0] * way[2], out[0] * way[1] - out[1] * way[0])
    onto = Rigid.between(Frame((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                         Frame(centre, out, way, along))  # fmt: skip
    return chain.step(f"{key}.flare", "transform", transform_params(onto), item=item, inputs=(made,))


def _flare(chain: Chain, item: Item, copy: Instance, face: FlatFace, two: Walls, size: float, bevel: bool, key: str) -> str:
    """Two walls' section (:func:`flared_section`), drawn across the face's first axis (across its second, where they are
    square to that) and pushed along them; walls square to neither turned round from there, about the way out of the
    face through the cut's point."""
    from forge_spec.frames import Rigid

    from .moved import transform_params

    o, up, n = copy.origin, unit(face.normal), two.normal
    square = next((k for k in (0, 1) if abs(abs(n[k]) - 1.0) < 1e-12), None)
    # Across, along, and which way each goes: a wall's normal is its across's own way, its run from the normal round.
    first = 0 if square is None else square
    i, k = "xyz".index(face.axes[first]), "xyz".index(face.axes[1 - first])
    ways = (1.0, 1.0) if square is None else (n[first], n[0] if first == 0 else -n[1])
    ends = sorted(ways[1] * r for r in two.run)
    axis = face.axes[1 - first]
    base, sign = DATUMS[axis]
    plane = chain.datum(f"{key}.plane", axis, o[k] + ends[0], item=item.id)
    rows = []
    for p in flared_section(two.half, size, bevel, two.one):
        row = []
        for a, h in zip(p[::2], p[1::2], strict=True):
            q = tuple(o[m] + h * up[m] + (ways[0] * (two.middle + a) if m == i else 0.0) for m in range(3))
            row += [num(q["xyz".index(x)]) for x in PLANE_AXES[base]]
        rows.append(row)
    outline = chain.profile(f"{key}.outline", "profile_outline", plane,
                            {"points": {"points": [*rows, rows[0][:2]], "unit": "mm"}}, item=item.id)  # fmt: skip
    made = chain.extrude(f"{key}.flare", outline, ends[1] - ends[0], "normal" if sign > 0 else "reverse", item=item.id)
    if square is not None:
        return made
    e, f = unit(f"+{face.axes[0]}"), unit(f"+{face.axes[1]}")
    about = (e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0])
    turn = Rigid.turn_about(o, about, n[0], n[1])
    return chain.step(f"{key}.turned", "transform", transform_params(turn), item=item.id, inputs=(made,))

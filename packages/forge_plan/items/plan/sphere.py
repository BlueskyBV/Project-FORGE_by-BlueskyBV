"""What the planner writes for a sphere: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
sphere's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from forge_numeric import scalar as fs
from forge_spec.draft import Choice, Faces, Item
from forge_spec.geometry import FlatFace
from forge_spec.outline import farthest
from forge_spec.placement import Instance
from forge_spec.values import Value

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import Queries, _choice, _count, _mm, circle_where
from forge_plan.items.plan._families import BodyPlan
from forge_plan.items.plan._shells import _check_walls, _inner, _open, _round, _span
from forge_plan.items.plan._tools import _id, _span_box, rims_early, ring_clear
from forge_plan.write import (
    Box,
    Chain,
    Hollow,
    Ref,
    Vec,
    add,
    axis_of,
    dot,
    num,
    role_of,
    scale,
    unit,
)

if TYPE_CHECKING:
    from forge_spec.placement import Instance

    from forge_plan.items.plan._edges import Queries
    from forge_plan.tools import Context
    from forge_plan.write import Chain


#: How near a round cut's wall a ball's pole lies for the ball to be made with its poles in the cut instead (mm).
_ON_A_WALL = 0.01


def _pole_on_a_wall(ctx: Context, item: Item, copy: Instance) -> Vec | None:
    """Where a pole the ball (or the dome) is made with lies on the wall of a round cut through it (a hole, a round
    pocket, from its own surface or from another face), the way to where the cut's axis meets the ball there: made
    with its poles in the cut, the pole is cut away with it (5.8). A fuzz's hole 2.08 mm across up through a dome from
    its flat face, 1.04 mm off its middle, its wall through the dome's pole: OpenCascade's cut warned, every way.
    Upright copies only; None where no pole lies so."""
    from forge_spec.items.solve import SOLVE

    if copy.frame is not None:
        return None
    r = _mm(item, "diameter") / 2
    o, u = copy.origin, copy.normal
    if _choice(item, "portion") == "upper_half":
        centre, poles = o, [add(o, u, r)]
    elif copy.lo is not None and copy.hi is not None:
        centre = scale(add(copy.lo, copy.hi), 0.5)
        poles = [add(centre, u, r), add(centre, u, -r), add(centre, (0.0, 0.0, 1.0), r),
                 add(centre, (0.0, 0.0, 1.0), -r)]
    else:
        return None
    for other_id, others in ctx.layout.instances.items():
        other = ctx.items.get(other_id)
        if other is None or not SOLVE[other.kind].cut or SOLVE[other.kind].lettered:
            continue
        parts = SOLVE[other.kind].outline(other, ctx.layout, ("x", "y"))
        if len(parts) != 1 or not parts[0].disc:
            continue
        rho = parts[0].half[0]
        depth = other.get("depth")
        deep = depth.made_in("mm") if isinstance(depth, Value) else None
        for there in others:
            if there.frame is not None:
                continue
            n = there.direction or there.normal
            w = (-n[0], -n[1], -n[2])
            reach = there.depth if there.depth is not None else deep if deep is not None else math.inf
            for pole in poles:
                gap = [pole[k] - there.origin[k] for k in range(3)]
                t = sum(gap[k] * w[k] for k in range(3))
                if not -_ON_A_WALL <= t <= reach + _ON_A_WALL:
                    continue
                off = fs.hypot(*(gap[k] - t * w[k] for k in range(3)))
                if abs(off - rho) > _ON_A_WALL:
                    continue
                # Where the cut's axis meets the ball nearest the pole: |origin + s w - centre| = r.
                a = [there.origin[k] - centre[k] for k in range(3)]
                b = sum(a[k] * w[k] for k in range(3))
                c = sum(a[k] * a[k] for k in range(3)) - r * r
                if b * b - c <= 0.0:
                    continue
                root = math.sqrt(b * b - c)
                s = min((-b - root, -b + root), key=lambda x: abs(x - t))
                way = [a[k] + s * w[k] for k in range(3)]
                size = fs.hypot(*way)
                return (way[0] / size, way[1] / size, way[2] / size)
    return None


def _poles_out(centre: Vec, u: Vec) -> Any:
    """The turn about a ball's centre that puts its poles along ``u`` (OpenCascade makes it about z), its seam's
    half-circle an eighth round from the first axis OpenCascade gives a frame about ``u`` (a rod's seam along it is
    there: V2-stage4.md, 5.8). The plane through its centre square to ``u`` then cuts it along its own equator."""
    from forge_spec.frames import Frame, Rigid

    from forge_plan.seams import occ_first_axis

    a = occ_first_axis(u)
    b = (u[1] * a[2] - u[2] * a[1], u[2] * a[0] - u[0] * a[2], u[0] * a[1] - u[1] * a[0])
    h = 0.7071067811865476
    seam = (h * (a[0] + b[0]), h * (a[1] + b[1]), h * (a[2] + b[2]))
    third = (u[1] * seam[2] - u[2] * seam[1], u[2] * seam[0] - u[0] * seam[2], u[0] * seam[1] - u[1] * seam[0])
    return Rigid.between(Frame(centre, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), Frame(centre, seam, third, u))


def _clear_of_band(ctx: Context, item: Item, copy: Instance, r: float, size: float, joint: bool) -> bool:
    """Whether everything on a copy of a ball keeps clear of a bevel's band round its joint or its rim (5.9): on its
    surface, all of it further round from its equator than the bevel's leg round the ball (the circle round its outline
    at its point, seen from the centre), or, a joint's, below the face it stands on; on a dome's flat face, all of it
    (as it lies there, turned or not) further in than the bevel's leg along it."""
    from forge_spec.items.checks._common import print_shapes
    from forge_spec.items.solve import SOLVE

    o, u = copy.origin, copy.normal
    band = size / r
    for found in ctx.layout.instances.values():
        for inst in found:
            if inst.host is None or inst.host[:2] != (item.id, copy.index):
                continue
            other = ctx.items.get(inst.item)
            if other is None:
                return False
            flat = ctx.layout.faces.get((item.id, copy.index), {}).get(inst.host[2])
            if not joint and isinstance(flat, FlatFace) and inst.host[2] != "surface":
                shapes = print_shapes(other, inst, flat, ctx.layout)
                if not shapes or max(farthest(s, flat.frame.on(o)) for s in shapes) > r - size - 1e-6:
                    return False
                continue
            parts = SOLVE[other.kind].outline(other, ctx.layout, inst.face_axes or ("x", "y"))
            far = max((fs.hypot(*p.centre) + max(p.half) for p in parts), default=r)
            d = (inst.origin[0] - o[0], inst.origin[1] - o[1], inst.origin[2] - o[2])
            up = d[0] * u[0] + d[1] * u[1] + d[2] * u[2]
            if inst.host[2] == "surface":
                lat = fs.asin(max(-1.0, min(1.0, up / r)))
                wide = fs.asin(min(1.0, far / r))
                if lat - wide < band + 1e-6 and (not joint or lat + wide > -1e-6):
                    return False
            else:
                return False
    return True


def _bevelled(ctx: Context, item: Item) -> bool:
    """Whether a bevel names its joint with what it stands on (edges.md, "joint"), made as its section turned round its
    axis (5.9): made about z on a face whose way out isn't z, the face's plane would cut it through its poles, along its
    seam, and the ring joined there (OpenCascade's union warned: a dome on a block's side, its joint bevelled: V2-stage4b-0c.md
    3.5, revision 28, step 4's fifty-third part); made with its poles out, the plane cuts it along its equator."""
    from forge_spec.draft import EdgeSet

    for other in ctx.spec.items:
        edges = other.get("edges")
        if (isinstance(edges, EdgeSet) and edges.which == "joint" and item.id in (edges.of, edges.where_meets)
                and isinstance(other.get("size"), Value)):  # fmt: skip
            return True
    return False


def _dome(
    chain: Chain, item: Item, k: int, o: Vec, u: Vec, r: float, *, cut: bool = False
) -> str:
    """A dome: the ball about its flat face's centre, within the box beyond that face (4.3).

    ``cut`` (5.4): the ball less the box on the other side of the flat face,
    which holds all of the ball outside the first box; the two boxes meet
    only on the flat face's plane, so the ball within the one is the ball
    less the other.
    """
    up = axis_of(u)
    across = {a: r for a in "xyz" if a != up}
    lo, hi = _span_box(o, u, 0.0, r, across)
    # The boxes that take its half are twice the ball across and deep: one only as big as the ball touches it
    # at its rim's four points and its pole, and OpenCascade may leave a sliver there (generated part 492: an
    # edge 1.9e-6 mm long at the rim, its two vertices one within the other's tolerance).
    wide = dict.fromkeys(across, 2 * r)
    made = chain.sphere(_id(item.id, k, "ball"), o, 2 * r, item=item.id)
    ball = chain.seamed(made, (item.id, k), item=item.id)
    if cut:
        behind = _span_box(o, u, -2 * r, 0.0, wide)
        half = chain.box(_id(item.id, k, "behind"), *behind, item=item.id)
        tool = chain.boolean(
            _id(item.id, k, "dome"), "subtract", [ball, half], item=item.id
        )
        facing = (
            "+" if dot(u, unit("+" + up)) > 0 else "-"
        ) + up  # the behind box's face on the flat plane
        chain.name(item.id, k, "-end", Ref(half, role_of(facing)))
    else:
        half = chain.box(
            _id(item.id, k, "half"), *_span_box(o, u, 0.0, 2 * r, wide), item=item.id
        )
        tool = chain.boolean(
            _id(item.id, k, "dome"), "intersect", [ball, half], item=item.id
        )
        flat = ("-" if dot(u, unit("+" + up)) > 0 else "+") + up
        chain.name(item.id, k, "-end", Ref(half, role_of(flat)))
    chain.name(item.id, k, "surface", Ref(made, "surface"))
    chain.add_box(Box(lo, hi, item.id, k))
    return tool


def _dome_edges(chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
          open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
    if which != "bottom" or _choice(target, "portion") != "upper_half":
        raise PlanError(
            "only a dome's rim (bottom) can be rounded on a ball", item=target.id
        )
    key = (target.id, copy.index)
    names = chain.names_of(target.id, copy.index)
    if part == "after" or (part is None and "-end" in open_faces):
        hollow = chain.hollows.get(key)
        inner = names.get("inner surface")
        if hollow is None or inner is None:
            raise PlanError(
                "its flat face is open, and the hollow has no name", item=target.id
            )
        where = circle_where(copy.origin, copy.normal, hollow.radius)
        queries.add(names["-end"], inner, where=where, count=_count(chain, where, key))
    # Its rim round its outside too, before its hollow or, its flat face open, after it with its inside, the rim's
    # outside and inside edges alike (frame.md, "The order": rounded inside only, a fuzz's dome hollowed open at its
    # flat face, its rim rounded, failed: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part).
    where = circle_where(copy.origin, copy.normal, _mm(target, "diameter") / 2)
    queries.add(names["-end"], names["surface"], where=where, count=_count(chain, where, key))
    return frozenset({frozenset({"-end", "surface"})})


def _sphere(chain: Chain, shell: Item, body: Item, copy: Instance) -> str:
    key = (body.id, copy.index)
    t = _mm(shell, "thickness")
    r = _mm(body, "diameter") / 2
    inner = r - t
    o, u = copy.origin, copy.normal
    ball = f"{shell.id}.{copy.index}.ball"
    portion = body.get("portion")
    if not (isinstance(portion, Choice) and portion.value == "upper_half"):
        centre = add(o, u, r) if copy.host is None else o
        tool = chain.seamed(chain.sphere(ball, centre, 2 * inner, item=shell.id), key, item=shell.id)
        chain.name(body.id, copy.index, "inner surface", Ref(ball, "surface"))
        lo = (centre[0] - inner, centre[1] - inner, centre[2] - inner)
        hi = (centre[0] + inner, centre[1] + inner, centre[2] + inner)
        chain.hollows[key] = Hollow(lo, hi, inner)
        chain.cut_box(Box(lo, hi, shell.id, copy.index))
        return tool
    # A dome's floor is its flat face's own wall (shell.md): ``floor`` thick, or ``thickness`` when none is given;
    # none where the flat face is left open. (No face across from it is ever open.)
    given = shell.get("floor")
    floor = (
        0.0
        if "-end" in _open(shell)
        else given.made_in("mm")
        if isinstance(given, Value)
        else t
    )
    walls = {"-end": floor, "surface": t}
    up = axis_of(u)
    flat = ("-" if u["xyz".index(up)] > 0 else "+") + up
    turned = chain.seamed(chain.sphere(ball, o, 2 * inner, item=shell.id), key, item=shell.id)
    lo, hi = _span(o, u, floor, r, {a: r for a in "xyz" if a != up})
    above = f"{shell.id}.{copy.index}.above"
    chain.box(above, lo, hi, item=shell.id)
    tool = chain.boolean(
        f"{shell.id}.{copy.index}.hollow", "intersect", [turned, above], item=shell.id
    )
    chain.name(body.id, copy.index, "inner surface", Ref(ball, "surface"))
    if floor > 0.0:
        chain.name(body.id, copy.index, "inner -end", Ref(above, role_of(flat)))
    for n, earlier in enumerate(chain.rounded.get(key, [])):
        pair = frozenset({"-end", "surface"})
        if pair not in earlier.pairs or not _check_walls(shell, pair, walls):
            continue
        offset = _offset_bevel(chain, shell, copy, tool, earlier.size, r, t, n) if earlier.bevel else None
        if offset is not None:
            tool = offset
            continue
        size = _inner(earlier, t)
        if size <= 1e-9:
            continue
        queries = Queries()
        rim = math.sqrt(max(inner * inner - floor * floor, 0.0))
        queries.add((Ref(above, role_of(flat)),), (Ref(ball, "surface"),),
                    where=circle_where(add(o, u, floor), u, rim), count=(1, 1))  # fmt: skip
        tool = _round(chain, shell, copy, tool, earlier, size, queries, n)
    bevelled = chain.turned_rims.get(key)
    if bevelled is not None and floor == t:  # its rim bevelled turned before it (5.9)
        tool = _offset_bevel(chain, shell, copy, tool, bevelled, r, t, len(chain.rounded.get(key, []))) or tool
    hlo, hhi = _span(o, u, floor, inner, {a: inner for a in "xyz" if a != up})
    chain.hollows[key] = Hollow(hlo, hhi, inner)
    chain.cut_box(Box(hlo, hhi, shell.id, copy.index))
    return tool


def _offset_bevel(chain: Chain, shell: Item, copy: Instance, tool: str, size: float, r: float, t: float,
                  n: int) -> str | None:  # fmt: skip
    """A sealed dome's hollow under its rim bevelled before it (shell.md: the hollow is what the walls' distances
    leave): the dome, bevelled, is convex, so its hollow is the inner ball above the floor where it is ``t`` inside the
    bevel's cone too, the bevel's line (``size`` along the flat face and round the ball, by arc length: chamfer.md)
    moved ``t`` in. Where the hollow's corner, under it, reaches past that, what is past it is taken from the hollow,
    turned round the dome's axis (5.9): OpenCascade's chamfer of the hollow's corner, the walls' offsets at right angles
    (``_inner``), lay off it where the corner isn't one (a fuzz's sealed dome 19.57 across, its rim bevelled 0.9 mm on
    a 0.8 mm wall: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part). None where what would be taken
    reaches its axis (a bevel nearly as big as the dome): made as before."""
    a, b = (r - size, 0.0), (r * fs.cos(size / r), r * fs.sin(size / r))
    span = fs.hypot(b[0] - a[0], b[1] - a[1])
    d = ((b[0] - a[0]) / span, (b[1] - a[1]) / span)
    out = (d[1], -d[0])  # out of the dome, square to the bevel
    inner = r - t
    corner = (math.sqrt(max(inner * inner - t * t, 0.0)), t)
    if out[0] * (corner[0] - a[0]) + out[1] * (corner[1] - a[1]) <= -t + 1e-9:
        return tool  # the hollow's corner is clear of it
    a2, b2 = (a[0] - t * out[0], a[1] - t * out[1]), (b[0] - t * out[0], b[1] - t * out[1])
    far, wide = size + 2 * t, size + 2 * t
    q1 = (a2[0] - far * d[0], a2[1] - far * d[1])
    q2 = (b2[0] + far * d[0], b2[1] + far * d[1])
    points = [q1, q2, (q2[0] + wide * out[0], q2[1] + wide * out[1]), (q1[0] + wide * out[0], q1[1] + wide * out[1])]
    if min(x for x, _ in points) <= 1e-6:
        return None
    key = f"{shell.id}.{copy.index}.offset{n}"
    plane = chain.datum(f"{key}.plane", "z", 0.0, item=shell.id)
    outline = chain.profile(f"{key}.outline", "profile_outline", plane,
                            {"points": {"points": [[num(x), num(y)] for x, y in (*points, points[0])], "unit": "mm"}},
                            item=shell.id)  # fmt: skip
    axis = chain.axis(f"{key}.axis", copy.origin, copy.normal, item=shell.id)
    ring = chain.revolve(f"{key}.ring", outline, axis, item=shell.id)
    return chain.boolean(key, "subtract", [tool, ring], item=shell.id)


class Sphere(BodyPlan):
    key = "sphere"

    round_section = True

    def foot_radius(self, item: Item, depth: float = 0.0) -> float:
        return _mm(item, "diameter") / 2

    def side_prism(self, chain: Chain, item: Item, copy: Instance, reach: float) -> tuple[str, Vec, Vec]:
        """Round a side or on a cone's side: a ball centred on its point, a dome too, its foot following its curve,
        the ball it is half of (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-eighth part: its flat face's rim,
        on the plane touching the side, had touched it along its axis)."""
        return self.round_side_prism(chain, item, copy, reach, whole=True)

    def round_side_prism(
        self, chain: Chain, item: Item, copy: Instance, reach: float, whole: bool = False
    ) -> tuple[str, Vec, Vec]:
        """Standing round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-third
        part): a ball centred on its point (it needs no carrying: its lower half is in what it stands on, or out of its
        far side), or a dome, its flat face's disc carried from ``reach`` behind its point to it, as a boss's foot is
        (but ``whole``, round a side and on a cone's side, the ball it is half of: :meth:`side_prism`). Its surface is
        named (what is joined to it rounds there)."""
        from forge_spec.frames import Frame, Rigid

        from forge_plan.moved import transform_params
        from forge_plan.seams import occ_first_axis

        k, w, u = copy.index, copy.origin, copy.normal
        d = _mm(item, "diameter")
        r = d / 2
        made = chain.sphere(_id(item.id, k, "itself"), w, d, item=item.id)  # "ball" is the one it stands on's
        chain.name(item.id, k, "surface", Ref(made, "surface"))
        # Made with its poles along its way out, its seam a half-circle from pole to pole: what it stands on cuts it
        # across that once, square to it (made about z, the seam can run along that cut, tangent to it: four balls
        # round a rod, the one at 90 degrees held 1.3e-3 mm loosely; see forge_plan.seams).
        ball = made
        # Its poles on the one round thing on it, where a construction makes it so (5.8: :meth:`poles_on`).
        pole = (chain.poling or {}).get((item.id, k), u)
        if pole[2] < 1.0 - 1e-12:  # placed upright (on a ball, on a cone) it is made so already
            seam = occ_first_axis(pole)
            turn = Rigid.between(Frame(w, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                                 Frame(w, seam, (pole[1] * seam[2] - pole[2] * seam[1],
                                                 pole[2] * seam[0] - pole[0] * seam[2],
                                                 pole[0] * seam[1] - pole[1] * seam[0]), pole))  # fmt: skip
            ball = chain.step(f"{made}.up", "transform", transform_params(turn), item=item.id, inputs=(made,))
            # What stands on it is cut by its ball turned alike, and its hollow's inner ball (forge_plan.seams): a
            # fuzz's dome on a ball standing in a tube's bore, its foot cut by a ball made about z, its union with
            # the part made no solid (V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part).
            chain.seams[(item.id, k)] = turn
        if whole or _choice(item, "portion") != "upper_half":
            return ball, (w[0] - r, w[1] - r, w[2] - r), (w[0] + r, w[1] + r, w[2] + r)
        wide = {a: 2 * r for a in "xyz" if a != axis_of(u)}
        half = chain.box(_id(item.id, k, "half"), *_span_box(w, u, 0.0, 2 * r, wide), item=item.id)
        dome = chain.boolean(_id(item.id, k, "dome"), "intersect", [ball, half], item=item.id)
        foot = chain.cylinder(_id(item.id, k, "foot"), add(w, u, -reach), u, d, reach, item=item.id)
        # Its foot's side is a side of it: where it meets what it stands on is its joint (edges.md, "joint").
        chain.name(item.id, k, "side", Ref(foot, "lateral"))
        tool = chain.boolean(_id(item.id, k, "carried"), "union", [dome, foot], item=item.id)
        lo, hi = _span_box(w, u, -reach, r, {a: r for a in "xyz" if a != axis_of(u)})
        return tool, lo, hi

    def body_tool(
        self, chain: Chain, ctx: Context, item: Item, copy: Instance, dome_cut: bool
    ) -> str:
        from forge_plan.seams import ball_motion

        k, o, u = copy.index, copy.origin, copy.normal
        d = _mm(item, "diameter")
        r = d / 2
        pole = (chain.poling or {}).get((item.id, k))  # its poles on the one round thing on it (5.8)
        mine = chain.unturned != item.id  # as OpenCascade makes it, where so constructed
        if _choice(item, "portion") == "upper_half":
            turn = (ball_motion(ctx, item.id, k, o, r, u) if mine else None) if pole is None else _poles_out(o, pole)
            if turn is None and (chain.clearing == item.id or (u[2] < 1.0 - 1e-12 and _bevelled(ctx, item))):
                turn = _poles_out(o, u)
            if turn is not None:
                chain.seams[(item.id, k)] = turn
            return rims_early(chain, item, copy, _dome(chain, item, k, o, u, r, cut=dome_cut))
        assert copy.lo is not None and copy.hi is not None
        centre = scale(add(copy.lo, copy.hi), 0.5)
        turn = ((ball_motion(ctx, item.id, k, centre, r, u if copy.host is not None else None) if mine else None)
                if pole is None else _poles_out(centre, pole))  # fmt: skip
        if turn is None and (chain.clearing == item.id
                             or (copy.host is not None and u[2] < 1.0 - 1e-12 and _bevelled(ctx, item))):  # fmt: skip
            turn = _poles_out(centre, u)
        if turn is not None:
            chain.seams[(item.id, k)] = turn
        made = chain.sphere(_id(item.id, k, "ball"), centre, d, item=item.id)
        tool = chain.seamed(made, (item.id, k), item=item.id)
        chain.name(item.id, k, "surface", Ref(made, "surface"))
        chain.add_box(Box(copy.lo, copy.hi, item.id, k))
        return tool

    def bevel_section(self, ctx: Context, item: Item, copy: Instance, size: float, joint: bool,
                      hollowed: bool = False, clear: bool = True) -> list[list[tuple[float, float]]] | None:  # fmt: skip
        """A ball's joint with the flat face it stands on (its equator there: a whole one is centred on it), or a dome's
        rim, the face square to its axis through its centre: the bevel's legs ``size`` along the face and round the
        ball, by arc length (chamfer.md, "measured along each face"; forge_checks.rounds). A joint's triangle, its
        side from the corner to where it meets the ball a chord within the ball, to be joined; a rim's, carried out
        into the air beyond it, to be taken away, and, the dome hollowed open at its flat face (made after the hollow,
        round the rim's outside and inside edges alike: frame.md, "The order"), the inside edge's too, carried into the
        hollow and under the face. Hollowed sealed, its rim is made before the hollow, as on one not hollowed (a fuzz's
        sealed dome's rim bevelled by OpenCascade, its leg round the ball a chord: V2-stage4b-0c.md 3.5, revision 28,
        step 4's fifty-fifth part). Not where what is on the ball comes within its band round it, or, a rim, what is on
        its flat face within its band there (:func:`_clear_of_band`; asked only where ``clear``: made on its own tool,
        before anything is on it, nothing is there), nor after a hollow otherwise."""
        r = _mm(item, "diameter") / 2
        if not 0.0 < size < r * math.pi / 2 or (clear and not _clear_of_band(ctx, item, copy, r, size, joint)):
            return None
        a = size / r
        t2 = (r * fs.cos(a), r * fs.sin(a))
        if joint:
            return [[(r, 0.0), (r + size, 0.0), t2]]
        if _choice(item, "portion") != "upper_half":
            return None
        # Out round the ball no further up than the line from its centre through the bevel's end: what stands on it clear
        # of the band goes out along such lines, above it (a fuzz's boss at 30 degrees on a dome, its side cut by the
        # ring where that went up past its end: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-ninth part).
        air = min(size, 0.5)
        out, corner = 1.0 + air / r, (r + air) / fs.cos(a / 2.0)
        rings = [[(r - size, 0.0), (r - size, -air), (r + air, -air), (r + air, 0.0),
                  (corner * fs.cos(a / 2.0), corner * fs.sin(a / 2.0)), (t2[0] * out, t2[1] * out), t2]]  # fmt: skip
        shell = ctx.layout.shells.get(item.id) if hollowed else None
        if shell is not None:
            opened = shell.get("open")
            inner = r - _mm(shell, "thickness")
            if not isinstance(opened, Faces) or "-end" not in opened.faces or not size < inner * math.pi / 2:
                return None
            b = size / inner
            t3 = (inner * fs.cos(b), inner * fs.sin(b))
            into = 1.0 - size / inner
            rings.append([(inner + size, 0.0), t3, (t3[0] * into, t3[1] * into), (inner - size, -size),
                          (inner + size, -size)])  # fmt: skip
        # Nor where another body, not standing on it, reaches into a ring: the ring would cut it.
        if clear and any(not ring_clear(ctx, item, copy, ring, standing=False) for ring in rings):
            return None
        return rings

    any_pole = True

    def poles_on(self, ctx: Context, item: Item) -> dict[tuple[str, int], Vec]:
        """Each copy with one round thing alone on its surface (a hole, a boss, a round pocket: square to it there, so
        its axis through its centre), not on its way out: made with its poles on it (5.8), the thing's side meeting it
        along its own circles. A fuzz's hole right through a ball 3.7 across in a moved tube's bore, 22.5 degrees from
        the pole it is made with, its side meeting the ball along a curve OpenCascade held 1.3e-4 mm loosely every way
        (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-first part). The way is as the copy's tool is made: upright,
        where it is moved."""
        from forge_spec.items.solve import SOLVE

        found: dict[tuple[str, int], Vec] = {}
        copies = ctx.layout.instances.get(item.id, [])
        on: dict[int, list[tuple[Item, Instance]]] = {}
        for other_id, others in ctx.layout.instances.items():
            other = ctx.items.get(other_id)
            for there in others:
                if other is not None and there.host is not None and there.host[0] == item.id \
                        and there.host[2] == "surface":  # fmt: skip
                    on.setdefault(there.host[1], []).append((other, there))
        for copy in copies:
            here = on.get(copy.index, [])
            if len(here) != 1:
                through = _pole_on_a_wall(ctx, item, copy)
                if through is not None:
                    found[(item.id, copy.index)] = through
                continue
            other, there = here[0]
            parts = SOLVE[other.kind].outline(other, ctx.layout, ("x", "y"))
            if there.direction is not None or len(parts) != 1 or not parts[0].disc:
                continue
            way, up = there.normal, copy.normal
            if copy.frame is not None:  # made upright, then moved
                way = copy.frame.inverse().vector(way)
                up = copy.local.normal if copy.local is not None else up
            way = (float(way[0]), float(way[1]), float(way[2]))
            if abs(way[0] * up[0] + way[1] * up[1] + way[2] * up[2]) > 1.0 - 1e-9:
                continue  # on its way out: made so already
            found[(item.id, copy.index)] = way
        return found

    def unturns(self, ctx: Context, item: Item) -> bool:
        """A copy its definition makes turned, its seam and poles clear of what is on it (5.8): made as OpenCascade
        makes it last. A fuzz's two slots and a boss on a ball 10.12 mm across, the slots' rims bevelled 0.9 mm: the
        ball turned as clear of them as it goes, OpenCascade's bevel was invalid every way; made unturned, built and
        judged (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-fourth part)."""
        from forge_plan.seams import ball_motion

        dome = _choice(item, "portion") == "upper_half"
        r = _mm(item, "diameter") / 2
        for copy in ctx.layout.instances.get(item.id, []):
            if dome:
                turned = ball_motion(ctx, item.id, copy.index, copy.origin, r, copy.normal)
            elif copy.lo is not None and copy.hi is not None:
                turned = ball_motion(ctx, item.id, copy.index, scale(add(copy.lo, copy.hi), 0.5), r,
                                     copy.normal if copy.host is not None else None)  # fmt: skip
            else:
                continue
            if turned is not None:
                return True
        return False

    def clears(self, ctx: Context, item: Item) -> bool:
        """A ball or a dome, where it isn't moved with what it stands on: made with its poles along its way out, its
        seam an eighth round, last (5.8). OpenCascade makes a ball about z, its seam towards x: a fuzz's slot down
        through a dome, its wall's circle over the dome highest right on the seam, no way to make it built
        (V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part)."""
        return any(copy.frame is None for copy in ctx.layout.instances.get(item.id, []))

    def other_construction(
        self, ctx: Context, item: Item
    ) -> tuple[str, str, Any] | None:
        """A dome made as the ball less the box behind its flat face (5.4)."""
        if _choice(item, "portion") == "upper_half":
            return ("dome_cut", "5.4", None)
        return None

    def hollow_tool(
        self,
        chain: Chain,
        shell: Item,
        body: Item,
        copy: Instance,
        cavity: tuple[Vec, Vec] | None,
    ) -> str:
        return _sphere(chain, shell, body, copy)

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        return _dome_edges(chain, queries, target, copy, which, open_faces, part)


ENTRY = Sphere()

"""What the planner writes for a tab: its entry in the ``plan`` registry.

At stage 4b.0b's step 2 it takes every answer from the protocol, whose
methods call the program's functions as they are; step 3 moves the
tab's branches here (V2-stage4b-0b.md, 7).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from forge_spec.draft import Choice, Item, Place
from forge_spec.items.solve._common import degrees
from forge_spec.outline import Shape
from forge_spec.placement import Instance
from forge_spec.schema import DIRECTIONS

from forge_plan.errors import PlanError
from forge_plan.items.plan._edges import (
    Queries,
    _choice,
    _count,
    _mm,
    _runs,
    box_queries,
    circle_where,
)
from forge_plan.items.plan._families import StandingPlan
from forge_plan.items.plan._tools import (
    _SIDE_PAST,
    _axes,
    _id,
    _into_the_tool,
    _span_box,
    plane_outline,
    turn_of,
    turned_halves,
)
from forge_plan.write import (
    DATUMS,
    PLANE_AXES,
    Box,
    Chain,
    Ref,
    add,
    along,
    axis_of,
    direction,
    dot,
    length,
    num,
    point,
    role_of,
    unit,
)

if TYPE_CHECKING:
    from forge_spec.placement import Instance

    from forge_plan.items.plan._edges import Queries
    from forge_plan.write import Chain

Vec = tuple[float, float, float]


def _round_tab(chain: Chain, item: Item, copy: Instance, halves: Mapping[str, float], height: float,
               below: float, *, record: bool = True) -> str:  # fmt: skip
    """A round-ended tab: a stadium pushed across its thickness, kept beyond the plane its foot is in (4.5).

    Seen along its thickness, a round-ended tab is a rectangle whose far end
    is a half-circle of its width (tab.md). The stadium runs from well behind
    the foot to the tab's far end, its far end that half-circle; the box it
    is kept within reaches past the stadium everywhere but at the plane
    ``below`` behind the foot (0 on a flat face; round a side, the side's
    axis), so no face of the box lies on or touches one of the stadium's.
    """
    k, w, u = copy.index, copy.origin, copy.normal
    thin = _runs(item, "thickness_along", _axes(copy))
    if thin is None:
        raise PlanError("a tab says which way its thickness runs", item=item.id)
    wide = next(a for a in halves if a != thin)
    r, t = halves[wide], halves[thin]
    behind = (
        below + r + _SIDE_PAST
    )  # the stadium's near end, behind where the tab is kept from
    run = height + behind
    middle = add(w, u, (height - behind) / 2)
    plane = chain.datum(_id(item.id, k, "plane"), thin, along(w, thin), item=item.id)
    base, datum_sign = DATUMS[thin]
    first, second = PLANE_AXES[base]
    up = axis_of(u)
    outline = chain.profile(_id(item.id, k, "outline"), "profile_slot", plane, {
        "length": length(run), "width": length(2 * r),
        "rotation": {"magnitude": 0.0 if up == first else 90.0, "unit": "deg"},
        "center_u": length(along(middle, first)), "center_v": length(along(middle, second))},
        item=item.id)  # fmt: skip
    stadium = chain.extrude(
        _id(item.id, k, "stadium"), outline, 2 * t, "symmetric", item=item.id
    )
    roomy = {wide: r + _SIDE_PAST, thin: t + _SIDE_PAST}
    lo_k, hi_k = _span_box(w, u, -below, height + _SIDE_PAST, roomy)
    keep = chain.box(_id(item.id, k, "keep"), lo_k, hi_k, item=item.id)
    tool = chain.boolean(
        _id(item.id, k, "tab"), "intersect", [stadium, keep], item=item.id
    )
    # The stadium's start face is its low end along the datum's normal, which faces against it.
    low = ("-" if datum_sign > 0 else "+") + thin
    for d in DIRECTIONS:
        if d[1] == thin:
            chain.name(
                item.id, k, d, Ref(stadium, "start_face" if d == low else "end_face")
            )
        elif d[1] == wide:
            chain.name(item.id, k, d, Ref(stadium, "side", flat=unit(d)))
        else:  # along its length: its foot is the box's face behind it; its far end the round side
            foot = d != ("+" if dot(u, unit("+" + up)) > 0 else "-") + up
            chain.name(
                item.id, k, d, Ref(keep, role_of(d)) if foot else Ref(stadium, "side", bent=True)
            )
    chain.name(item.id, k, "end", Ref(stadium, "side", bent=True))
    if record:  # round a side, the feature's box is its caller's
        lo, hi = _span_box(w, u, -below, height, halves)
        chain.add_box(Box(lo, hi, item.id, k))
    return tool


def _turned_round_tab(chain: Chain, item: Item, copy: Instance, axes: tuple[str, str], halves: Mapping[str, float],
                      height: float) -> str:  # fmt: skip
    """A round-ended tab turned in its face's plane (1b's first move): its stadium, pushed across its thickness, made
    at its point as it stands unturned and turned about the line through its point square to the face, from the
    face's first axis towards its second (a ``transform``, ForgeIR v2's rigid motion); kept within its foot's box
    turned, from its foot's plane out past its end (each side of that box clear of the stadium's). The box is made
    in place, not moved: its foot's face is where it is built, and is lost on the part as an unturned tab's
    keeping box's is. Its box is the box round its turned foot, its length out. Its faces are named as an unturned
    tab's are (a turn carries its faces' names with them), with the box round it as it stands unturned and the turn
    that moves it onto the part, what its edges are found on as a turned box's are (``_turned_sides``; a fuzz's joint
    round one, bevelled, found nothing to name: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part)."""
    from forge_spec.frames import Rigid

    if _into_the_tool(chain, item):
        raise PlanError("a rounding of a turned item's edges is made early", item=item.id)
    k, w, u = copy.index, copy.origin, copy.normal
    thin = _runs(item, "thickness_along", axes)
    if thin is None:
        raise PlanError("a tab says which way its thickness runs", item=item.id)
    wide = next(a for a in halves if a != thin)
    r, t = halves[wide], halves[thin]
    behind = r + _SIDE_PAST  # the stadium's near end, behind its foot's plane
    run = height + behind
    middle = add(w, u, (height - behind) / 2)
    plane = chain.datum(_id(item.id, k, "plane"), thin, along(w, thin), item=item.id)
    base, datum_sign = DATUMS[thin]
    first, second = PLANE_AXES[base]
    up = axis_of(u)
    outline = chain.profile(_id(item.id, k, "outline"), "profile_slot", plane, {
        "length": length(run), "width": length(2 * r),
        "rotation": {"magnitude": 0.0 if up == first else 90.0, "unit": "deg"},
        "center_u": length(along(middle, first)), "center_v": length(along(middle, second))},
        item=item.id)  # fmt: skip
    stadium = chain.extrude(_id(item.id, k, "stadium"), outline, 2 * t, "symmetric", item=item.id)
    place = item.get("place")
    assert isinstance(place, Place) and place.turn is not None
    a, b = unit("+" + axes[0]), unit("+" + axes[1])
    square = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    turned = chain.step(_id(item.id, k, "turned"), "transform", {
        "rotate_axis": direction(square), "rotate_angle": {"magnitude": num(degrees(place.turn)), "unit": "deg"},
        "rotate_origin": point(w)}, item=item.id, inputs=(stadium,))  # fmt: skip
    turn = turn_of(item)
    assert turn is not None
    roomy = Shape.rect((0.0, 0.0), (halves[axes[0]] + _SIDE_PAST, halves[axes[1]] + _SIDE_PAST)).turned(*turn)
    keep_outline, axis, keep_sign = plane_outline(chain, item, k, axes, w, w, roomy, "keep_")
    mode = "normal" if u["xyz".index(axis)] == keep_sign else "reverse"
    keep = chain.extrude(_id(item.id, k, "keep"), keep_outline, height + _SIDE_PAST, mode, item=item.id)
    tool = chain.boolean(_id(item.id, k, "tab"), "intersect", [turned, keep], item=item.id)
    # Named as an unturned tab's (_round_tab): the stadium's faces, turned with it; its foot, the keeping box's.
    low = ("-" if datum_sign > 0 else "+") + thin
    rises = ("+" if dot(u, unit("+" + up)) > 0 else "-") + up
    motion = Rigid.turn_about(w, square, *turn)
    for d in DIRECTIONS:
        if d[1] == thin:
            chain.name(item.id, k, d, Ref(stadium, "start_face" if d == low else "end_face"))
        elif d[1] == wide:
            chain.name(item.id, k, d, Ref(stadium, "side", flat=motion.vector(unit(d))))
        elif d == rises:
            chain.name(item.id, k, d, Ref(stadium, "side", bent=True))
        else:
            chain.name(item.id, k, d, Ref(keep, "start_face" if mode == "normal" else "end_face"))
    chain.name(item.id, k, "end", Ref(stadium, "side", bent=True))
    foot = Shape.rect((0.0, 0.0), (halves[axes[0]], halves[axes[1]])).turned(*turn)
    h1, h2 = turned_halves(foot)
    chain.add_box(Box(*_span_box(w, u, 0.0, height, {axes[0]: h1, axes[1]: h2}), item.id, k))
    chain.motions[(item.id, k)] = (*_span_box(w, u, 0.0, height, halves), motion)
    return tool


def _round_tab_edges(chain: Chain, queries: Queries, target: Item, copy: Instance,
               which: str) -> frozenset[frozenset[str]]:  # fmt: skip
    """A round-ended tab's rim, by its ``vertical`` or its ``top`` edges, which run on smoothly into each other (tab.md,
    "Edges"): round each broad face, the half-circle where its round end meets it and the two edges below."""
    if which not in ("vertical", "top"):
        raise PlanError(f"a tab has no {which!r} edges", item=target.id)
    key = (target.id, copy.index)
    names = chain.names_of(target.id, copy.index)
    # (by its faces' names: on a ball or a cone it says what it runs along otherwise than as it stands upright)
    thin = next(a for a in _axes(copy) if names["+" + a] != names["end"])
    width, thickness, long = (
        _mm(target, "width"),
        _mm(target, "thickness"),
        _mm(target, "length"),
    )
    r = width / 2
    centre = add(copy.origin, copy.normal, long - r)
    for sign in ("+", "-"):
        face = sign + thin
        at = add(centre, unit(face), thickness / 2)
        where = circle_where(at, unit("+" + thin), r)
        queries.add(
            names[face], names["end"], where=where, count=_count(chain, where, key)
        )
    pairs = [("+" + thin, "end"), ("-" + thin, "end")]
    # Its sides, from its foot (as deep as it is carried) to where its half-circle starts; found as it stands upright
    # where it is moved: its box there is its copy's own.
    own = None if key in chain.motions else next((box for box in chain.added if (box.item, box.copy) == key), None)
    lo, hi = (list(v) for v in ((copy.lo, copy.hi) if own is None else (own.lo, own.hi)))  # type: ignore[arg-type]
    k = "xyz".index(axis_of(copy.normal))
    if copy.normal[k] > 0:
        hi[k] = centre[k]
    else:
        lo[k] = centre[k]
    if hi[k] - lo[k] > 1e-9:
        wide = next(a for a in _axes(copy) if a != thin)
        sides = [(s1 + thin, s2 + wide) for s1 in "+-" for s2 in "+-"]
        box_queries(queries, (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), sides, names, chain.rounded.get(key, []),
                    lambda where: _count(chain, where, key))  # fmt: skip
        pairs += sides
    return frozenset(frozenset(pair) for pair in pairs)


class Tab(StandingPlan):
    key = "tab"

    def box_like(self, item: Item) -> bool:
        end = item.get("end")
        return not (isinstance(end, Choice) and end.value == "round")

    def section(
        self, item: Item, axes: tuple[str, str]
    ) -> tuple[dict[str, float], float]:
        a1, a2 = axes
        thin = _runs(item, "thickness_along", axes) or a2
        wide = a1 if thin == a2 else a2
        return {thin: _mm(item, "thickness") / 2, wide: _mm(item, "width") / 2}, _mm(
            item, "length"
        )

    def standing_tool(
        self, chain: Chain, item: Item, copy: Instance, behind: float
    ) -> str:
        if _choice(item, "end") == "round":
            halves, height = self.section(item, _axes(copy))
            return _round_tab(chain, item, copy, halves, height, 0.0)
        return super().standing_tool(chain, item, copy, behind)

    def turned_tool(self, chain: Chain, item: Item, copy: Instance, axes: tuple[str, str], shape: Shape, height: float,
                    behind: float) -> str:  # fmt: skip
        if _choice(item, "end") != "round":
            return super().turned_tool(chain, item, copy, axes, shape, height, behind)
        return _turned_round_tab(chain, item, copy, axes, self.section(item, axes)[0], height)

    def sinkable(self, item: Item) -> bool:
        return _choice(item, "end") != "round"

    def round_side_prism(
        self, chain: Chain, item: Item, copy: Instance, reach: float
    ) -> tuple[str, Vec, Vec]:
        if _choice(item, "end") != "round":
            return super().round_side_prism(chain, item, copy, reach)
        w, u = copy.origin, copy.normal
        halves, h = self.section(item, _axes(copy))
        prism = _round_tab(chain, item, copy, halves, h, reach, record=False)
        lo, hi = _span_box(w, u, -reach, h, halves)
        return prism, lo, hi

    def own_edges(self, chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
                  open_faces: set[str], part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
        return _round_tab_edges(chain, queries, target, copy, which)


ENTRY = Tab()

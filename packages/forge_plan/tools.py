"""Each kind's tool, from the definitions (docs/V2-stage4.md, sections 4.3 to 4.5).

A tool is one copy of one item as a solid of its own: built from primitives
at the copy's place in the frame, exactly the item's points as its
definition gives them. Bodies and standing features are then joined to the
part; cuts are taken from it (:mod:`forge_plan.planner`). Every number is
the layout's (:class:`forge_spec.placement.Layout`, the solver's) or the
spec's: where a copy is, which way it faces, the material under its face.

Each function writes one copy's steps into the chain, names its faces
there (by the schema's names, worked out from each face's plane: 4.6), puts
its box in the chain's added or cut boxes, and returns the step that is
its tool.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise

from forge_numeric import scalar as fs
from forge_spec.draft import (
    Counterbore,
    Item,
    PartSpec,
    Start,
)
from forge_spec.ends import ThroughEverything, ThroughNext, end_of
from forge_spec.geometry import (
    EPS,
    BallFace,
    ConeFace,
    Dome,
    Face,
    FlatFace,
    Footprint,
    SideFace,
    Taper,
    Turned,
    cone_sag,
    disc,
    far_near,
    in_hollow_past,
    shapes_overlap,
)
from forge_spec.geometry import (
    reach as outline_reach,
)
from forge_spec.items.solve import SOLVE
from forge_spec.outline import Arc, Line, Shape, turned_extremes
from forge_spec.placement import Instance, Layout, curved_named, made_by
from forge_spec.values import Value

from .edges import outline_corners, runs
from .errors import PlanError
from .items.plan import PLAN
from .items.plan._tools import (
    _SIDE_PAST,
    CARRY,
    _along,
    _as_the_face,
    _bounds_of_cylinder,
    _cut_depth,
    _id,
    _mm,
    _on_face,
    _span_box,
    _through,
    _up,
    leaning_cut,
    leaning_standing,
    turn_of,
    turned_cut,
    turned_halves,
    turned_on,
)
from .write import (
    Box,
    Chain,
    Vec,
    add,
    neg,
    unit,
)

__all__ = [
    "CARRY",
    "Context",
    "air_boxes",
    "body_tool",
    "carried_ways",
    "clear_of",
    "cut_tool",
    "early_applies",
    "sink_box",
    "standing_tool",
]

#: How far an edge's own box is shrunk at its ends, and grown across, to find what covers it (5.5).
_TOUCH = 1e-9
#: Boxes that overlap by less than this only touch (mm): every length is written to six places, and no box is known
#: closer. A cut through the next face ends where its mouth has come out all across (2b's third step); slanting out of
#: a face, its end's rim touches the face there, and the box past it overlaps the box of what it came out of by as
#: little as the depth was rounded by (generated part 184: a hole down a leaning boss, out of its plate's floor).
_WRITTEN = 1e-6


@dataclass(frozen=True)
class Context:
    """What every tool reads: the spec's items and the solver's layout."""

    spec: PartSpec
    layout: Layout

    @property
    def items(self) -> Mapping[str, Item]:
        return {item.id: item for item in self.spec.items}

    def face(self, copy: Instance) -> Face:
        """The face a copy stands on or is cut into."""
        if copy.host is None:
            raise PlanError("the first body is on no face", item=copy.item)
        host, index, name = copy.host
        found = self.layout.faces.get((host, index), {}).get(name)
        if found is None:
            raise PlanError(
                f"its face {host}#{index} {name} isn't in the layout", item=copy.item
            )
        if found.local is not None and copy.frame is None:
            return found.upright()  # what is on a turned item's face is built as on it upright (moved.py)
        return found

    def placed(self, item: Item, copy: Instance) -> Instance:
        """A copy as placed on the part: one built upright on a turned or leaning item's face (moved.py) is the copy
        moved there, whose tool is proven carried where it is moved to (:func:`carried_ways`), and not sunk."""
        if copy.frame is None:
            for placed in self.layout.instances.get(item.id, []):
                if placed.local is copy:
                    return placed
        return copy

    # What the families of kinds make their tools with (items/plan/_families.py).
    def carried(self, chain: Chain, item: Item, copy: Instance) -> tuple[bool, bool]:
        return carried_ways(chain, self, item, self.placed(item, copy))

    def sink(self, chain: Chain, item: Item, copy: Instance) -> tuple[Vec, Vec] | None:
        return sink_box(chain, self, item, self.placed(item, copy))

    def cut_tool(
        self, chain: Chain, item: Item, copy: Instance, carry: tuple[bool, bool]
    ) -> list[str]:
        return cut_tool(chain, self, item, copy, carry=carry)

    def standing_tool(
        self, chain: Chain, item: Item, copy: Instance, sink: bool
    ) -> str:
        return standing_tool(chain, self, item, copy, sink=sink)


def early_applies(chain: Chain, item: Item, copies: list[Instance], which: str, size: float, rounding: str,
                  beside: Mapping[int, tuple[str, int]] | None = None) -> bool:  # fmt: skip
    """Whether rounding a box-like item's vertical edges early, on its own tool, makes what the definition makes (5.5).

    Made late the rounding takes ``K``, the corner region between its round
    and each edge; early, it takes ``K`` from the tool alone. The two are
    the same when no other tool added so far meets ``K``'s box (a body
    stacked flush on the item meets it only on a plane: the rounding stops
    there either way) and none covers the edge itself (a post standing flush
    over it: there is no edge to round there, and early would round it).
    Its own earlier roundings must leave its vertical edges as they were.

    ``beside``, by copy: what a copy stands round the side of, on the ball of
    or on the cone of (V2-stage4b-0c.md 3.5, revision 28, step 4's
    thirty-first part). Its tool is its prism less that item's (tools'
    ``_round_side``, ``_on_ball``, ``_on_cone``), outside it all, so ``K`` is
    outside it too: that item's own box is left out, and, the tool made
    upright and moved there, no other tool meets its whole box.
    """
    for copy in copies:
        key = (item.id, copy.index)
        own = next((b for b in chain.added if (b.item, b.copy) == key), None)
        if own is None:
            return False
        earlier = [
            done for done in chain.rounded.get(key, []) if done.rounding != rounding
        ]
        up = _up((copy.local or copy).normal)
        vertical = [frozenset(p) for p in _along(item.kind, which, up)]
        if any(p in done.pairs for done in earlier for p in vertical):
            return False
        host = (beside or {}).get(copy.index)
        others = [b for b in chain.added if (b.item, b.copy) not in (key, host)]
        if host is not None:
            if any(own.meets(b) for b in others):
                return False
            continue
        for f1, f2 in _along(item.kind, which, up):
            region, edge = _corner_region(own, f1, f2, size)
            if any(region.meets(b) or edge.meets(b, by=_TOUCH) for b in others):
                return False
    return True


def unrounded(chain: Chain, item: Item, copies: list[Instance], which: str, rounding: str) -> bool:
    """Whether every copy's edges ``which`` are as its own fields make them: no earlier rounding has made one of them."""
    from forge_spec.items.solve import SOLVE

    for copy in copies:
        # A cut's round a side at an angle has no upright copy: its edges go by names no way out is in.
        n = (copy.local or copy).normal
        up = _up(n) if max(abs(c) for c in n) > 1.0 - 1e-9 else "+z"
        mine = {frozenset(p) for p in SOLVE[item.kind].edges(which, up)}
        corners = outline_corners(item, which)
        done = chain.rounded.get((item.id, copy.index), [])
        # An outline's edges along it, all between one side and the next: told by their corners.
        if any(mine & made.pairs - ({frozenset({"side"})} if made.corners else set()) or corners & made.corners
               for made in done if made.rounding != rounding):  # fmt: skip
            return False
    return True


def clear_early(chain: Chain, item: Item, copies: list[Instance], which: str, rounding: str,
                beside: Mapping[int, tuple[str, int]], cut: tuple[float, bool] | None = None) -> bool:  # fmt: skip
    """Whether rounding an item's edges early, by a fillet's own step on its finished tool, makes what the definition
    makes (5.5): what it takes away is the tool's, within its own box, so where no other tool added so far meets that box
    it takes nothing of theirs; and nothing touches an end whose edges are rounded, so none covers an edge there. What
    it stands round the side of, on the ball of or on the cone of (``beside``) is outside its tool, and left out. Its
    own earlier roundings must leave its edges ``which`` as they were. Its outline's corners rounded in its outline
    (``cut``: how big, and whether a bevel): the box of each corner's region alone, and its edge's, as a box's are
    (:func:`early_applies`), where they are told."""
    if not unrounded(chain, item, copies, which, rounding):
        return False
    for copy in copies:
        key = (item.id, copy.index)
        own = next((b for b in chain.added if (b.item, b.copy) == key), None)
        if own is None:
            return False
        others = [b for b in chain.added if (b.item, b.copy) not in (key, beside.get(copy.index))]
        regions = PLAN[item.kind].corner_boxes(item, copy, which, *cut) if cut is not None and copy.index not in beside else None
        if regions is not None:
            if any(region.meets(b) or edge.meets(b, by=_TOUCH) for region, edge in regions for b in others):
                return False
            continue
        if any(own.meets(b) for b in others):
            return False
        places = runs(which, copies)
        if places == {"along"}:
            continue
        if "foot" not in places:
            k, up = max(enumerate(copy.normal), key=lambda n: abs(n[1]))
            if abs(up) < 1.0 - 1e-9:  # aslant: nothing by it at all
                ends = own
            else:
                lo, hi = list(own.lo), list(own.hi)
                lo[k] = hi[k] = own.hi[k] if up > 0 else own.lo[k]
                ends = Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), own.item, own.copy)
        else:
            ends = own
        if any(ends.meets(b, by=2 * _TOUCH) for b in others):
            return False
    return True


def _corner_region(own: Box, f1: str, f2: str, size: float) -> tuple[Box, Box]:
    """The box of the region a rounding of the edge between faces ``f1`` and ``f2`` of a box takes, and the edge's own box shrunk at its ends."""
    lo, hi = list(own.lo), list(own.hi)
    elo, ehi = list(own.lo), list(own.hi)
    for f in (f1, f2):
        i = "xyz".index(f[1])
        if f[0] == "+":
            lo[i] = own.hi[i] - size
            elo[i] = ehi[i] = own.hi[i]
        else:
            hi[i] = own.lo[i] + size
            elo[i] = ehi[i] = own.lo[i]
    k = 3 - "xyz".index(f1[1]) - "xyz".index(f2[1])
    elo[k] += 2 * _TOUCH
    ehi[k] -= 2 * _TOUCH
    return (Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), own.item, own.copy),
            Box((elo[0], elo[1], elo[2]), (ehi[0], ehi[1], ehi[2]), own.item, own.copy))  # fmt: skip


def clear_of(
    chain: Chain, box: tuple[Vec, Vec], *, but: tuple[str, int] | None = None, nor: tuple[str, int] | None = None
) -> bool:
    """Whether a box meets no tool added so far (its interior meets none of theirs, by more than :data:`_WRITTEN`): all of the part made so far is within those.

    ``but``: an item copy whose own boxes are left out, an exact test standing for them (5.2, a round side's host);
    ``nor``: another, so (a hollowed ball or cone that what a cut is in stands on, its hollow's own test).
    """
    probe = Box(box[0], box[1], "", -1)
    return not any(probe.meets(b, by=-_WRITTEN) for b in chain.added if (b.item, b.copy) not in (but, nor))


def _clear_since(chain: Chain, ctx: Context, item: Item, box: tuple[Vec, Vec]) -> bool:
    """Whether a box past a cut's end is clear of all made since the item it takes the part as of (schema 1.19): what was
    made by then the preview has shown to be. Of all of it, where it takes the part as it is."""
    end = end_of(item)
    if not isinstance(end, ThroughNext) or not end.as_of:
        return True
    then = {*made_by(ctx.layout.order, end.as_of)}
    probe = Box(box[0], box[1], "", -1)
    return not any(probe.meets(b, by=-_WRITTEN) for b in chain.added if b.item not in then)


# ----------------------------------------------------------------------
# Bodies (4.3)
# ----------------------------------------------------------------------
def body_tool(
    chain: Chain, ctx: Context, item: Item, copy: Instance, *, dome_cut: bool = False
) -> str:
    """One copy of a body: block, cylinder, tube, cone or sphere. ``dome_cut``: a dome as the ball less the box behind its flat face (5.4).

    With a second direction (schema 1.14), it is built from behind its foot, so much longer (:func:`from_behind`).
    """
    item, copy = from_behind(item, copy)
    return PLAN[item.kind].body_tool(chain, ctx, item, copy, dome_cut)


def from_behind(item: Item, copy: Instance) -> tuple[Item, Instance]:
    """A body with a second direction (schema 1.14), as the planner builds it: from its far end behind its face (or
    behind its point, symmetric at its own place), its length so much longer, a cone's base so much wider as its side
    goes on at its slope; as it is, with none. Its foot off its face (schema 1.16): so much less behind it, or sunk
    into it. Its box is the solver's, all of it."""
    second = item.get("second")
    start = item.get("start")
    name = "height" if item.get("height") is not None else "length"
    value = item.get(name)
    if (second is None and start is None) or not isinstance(value, Value):
        return item, copy
    length = value.made_in("mm")
    off = start.offset.made_in("mm") if isinstance(start, Start) else 0.0
    if isinstance(second, Value):
        behind = longer = second.made_in("mm")
    elif second is None:
        behind = longer = 0.0
    else:  # symmetric: its length half each way
        behind, longer = length / 2, 0.0
    behind -= off
    fields = dict(item.fields)
    if longer > 0.0:
        from forge_units import Q

        fields[name] = Value(Q(length + longer, "mm"), value.provenance)
        base, top = item.get("base_diameter"), item.get("top_diameter")
        if isinstance(base, Value) and isinstance(top, Value):
            wide = base.made_in("mm") + (base.made_in("mm") - top.made_in("mm")) * longer / length
            fields["base_diameter"] = Value(Q(wide, "mm"), base.provenance)
    origin = add(copy.origin, copy.normal, -behind)
    return replace(item, fields=fields), replace(copy, origin=origin)


def cut_tool(chain: Chain, ctx: Context, item: Item, copy: Instance, *,
             carry: tuple[bool, bool] = (False, False)) -> list[str]:  # fmt: skip
    """One copy of a cut: a hole (with its counterbore or countersink), a slot or a pocket. Its tool's pieces.

    ``carry`` (5.2): the tool carried :data:`CARRY` into the air past its
    mouth, and past its far side (a cut through), where :func:`air_boxes`
    and :func:`clear_of` prove that air. The cut's box is its own either way.
    """
    face = ctx.face(copy)
    mouth, far = (CARRY if c else 0.0 for c in carry)
    if copy.out > 0.0 and isinstance(face, FlatFace):  # a second direction (schema 1.15): from its far end out of it
        tools = _cut_tool(chain, ctx, item, copy, face, mouth + copy.out, far)
        turned = turned_on(ctx.layout, item, face)
        at_mouth = turned_halves(turned) if turned is not None else PLAN[item.kind].air_outline(ctx, item, face)[0]
        a1, a2 = face.axes
        chain.cut_box(Box(*_span_box(copy.origin, neg(copy.normal), -copy.out, 0.0,
                                     {a1: at_mouth[0], a2: at_mouth[1]}), item.id, copy.index))  # fmt: skip
        return tools
    return _cut_tool(chain, ctx, item, copy, face, mouth, far)


def _cut_tool(chain: Chain, ctx: Context, item: Item, copy: Instance, face: Face, mouth: float,
              far: float) -> list[str]:  # fmt: skip
    """One copy of a cut, its mouth carried ``mouth`` out of its face and its far end ``far`` past its floor."""
    if mouth and isinstance(face, SideFace) and not face.outward:
        raise PlanError(
            "a hole into a bore or a hollow starts at its axis: its mouth isn't carried",
            item=item.id,
        )
    if copy.direction is not None:  # leaning on its face (1b's second move)
        assert isinstance(face, FlatFace)
        bore = item.get("counterbore")
        recess = (bore.diameter.made_in("mm") / 2, bore.depth.made_in("mm")) if isinstance(bore, Counterbore) else None
        return [leaning_cut(chain, item, copy, face, ctx.layout.diameters[item.id] / 2, recess)]
    turned = turned_on(ctx.layout, item, face)
    if turned is not None:
        assert isinstance(face, FlatFace)
        return [turned_cut(chain, item, copy, face, turned, mouth, far, PLAN[item.kind].floor_name)]
    return PLAN[item.kind].cut_tool(chain, ctx, item, copy, face, mouth, far)


def air_boxes(
    ctx: Context, item: Item, copy: Instance
) -> tuple[tuple[Vec, Vec] | None, tuple[Vec, Vec] | None]:
    """The regions a cut's tool is carried through past its mouth and past its far side (5.2): None where it isn't offered.

    ``E`` is the cut's widest outline, :data:`CARRY` beyond its face (and,
    for a cut through, beyond its far end). ``P - (T + E) = P - T`` when
    ``E`` meets none of ``P``, which :func:`clear_of` shows from the boxes of the tools
    added so far. On a flat face only: a round side's are :func:`side_air_boxes`.
    """
    face = ctx.face(copy)
    if not isinstance(face, FlatFace) or copy.direction is not None:  # a leaning tool is kept by its face's plane
        return None, None
    w, d = copy.origin, neg(copy.normal)
    a1, a2 = face.axes
    turned = turned_on(ctx.layout, item, face)
    if turned is not None:  # the box round its turned outline, past its mouth and its far side alike
        at_mouth = at_far = turned_halves(turned)
        depth_of: Footprint = turned
    else:
        at_mouth, at_far, depth_of = PLAN[item.kind].air_outline(ctx, item, face)
    # Its mouth out of its face, a second direction's (schema 1.15) its far end there.
    mouth = _span_box(w, d, -copy.out - CARRY, -copy.out, {a1: at_mouth[0], a2: at_mouth[1]})
    if not _through(item):
        return mouth, None
    depth = _cut_depth(item, face, depth_of, copy)
    return mouth, _span_box(w, d, depth, depth + CARRY, {a1: at_far[0], a2: at_far[1]})


def side_air_boxes(
    ctx: Context, item: Item, copy: Instance
) -> tuple[tuple[Vec, Vec] | None, tuple[Vec, Vec] | None]:
    """The boxes of ``E`` past a hole's mouth and past its far side on a round side (5.2): None where it isn't offered.

    Returned only where the side's own radius proves ``E`` clear of its host
    (meeting it only where the tool already does): past a mouth from
    outside, and past a far side that is the plane touching a rod's, a
    boss's or a wall's outside, every point of ``E`` is beyond a plane
    touching the side; past the far side of a tube's or a hollowed
    cylinder's wall from outside, within the bore's radius when the far
    end's centre is more than :data:`CARRY` from the axis, and, in a
    hollow, within its span along the axis. The other added tools' boxes are
    tested against these by :func:`clear_of`, the host's left out.

    On a ball's surface, or a cone's side (item 3b), from outside: past its
    mouth, every point of ``E`` is beyond the plane touching the surface at
    its point, which is beyond the ball or the cone; and past a whole ball's
    far side alike, and past where a hole right through a cone's side is out
    of it all across (each line of it is in the convex cone along one
    stretch, ended by then). Its definition's tool's end touches a ball's surface at
    the mouth's middle, and a cone's along a line, as a round side's does
    (generated part 2947: a hole's tool's end touching a dome at a point,
    OpenCascade made the hole a solid of its own). Right through into a
    hollowed ball's or cone's hollow, where its stretch past is in it still
    (:func:`in_hollow_past`). A pocket's so too, as far round as its outline
    reaches.
    """
    face = ctx.face(copy)
    mouth: tuple[Vec, Vec] | None
    if isinstance(face, (BallFace, ConeFace)) and (PLAN[item.kind].goes_round_side or PLAN[item.kind].flat_round):
        if PLAN[item.kind].goes_round_side:
            radius, widest = PLAN[item.kind].widest(ctx, item)
        else:  # a pocket: as far as its outline reaches round its point, as the solver takes it right through
            assert copy.face_axes is not None
            radius = widest = outline_reach(SOLVE[item.kind].outline(item, ctx.layout, copy.face_axes))
        w, d = copy.origin, neg(copy.normal)
        mouth = _bounds_of_cylinder(add(w, d, -CARRY), d, widest, CARRY)
        if copy.depth is not None and _comes_out(item):  # out of the part all across there (2b's third step)
            return mouth, _bounds_of_cylinder(add(w, d, copy.depth), d, radius, CARRY)
        if not _through(item):
            return mouth, None
        if _hollowed(face) and (copy.depth is not None or isinstance(face, BallFace)):
            # Into a hollowed ball's or cone's hollow all across (revision 28, step 4), as the solver found it: where
            # its stretch past that is in it still.
            depth = copy.depth if copy.depth is not None else face.most_material_under((disc(radius),))
            if not in_hollow_past(face, w, d, radius, depth, CARRY):
                return mouth, None
            return mouth, _bounds_of_cylinder(add(w, d, depth), d, radius, CARRY)
        if copy.depth is not None and (isinstance(face, ConeFace) or (isinstance(face, BallFace) and face.standing)):
            # Right through a cone's side, or a dome standing on a face and on through that (revision 28, step 4):
            # out of it all across there, as the solver found it.
            return mouth, _bounds_of_cylinder(add(w, d, copy.depth), d, radius, CARRY)
        if not isinstance(face, BallFace) or face.dome:
            return mouth, None
        depth = face.most_material_under((disc(radius),))
        return mouth, _bounds_of_cylinder(add(w, d, depth), d, radius, CARRY)
    if isinstance(face, SideFace) and PLAN[item.kind].flat_round:
        return _keyway_air_boxes(item, copy, face)
    if not isinstance(face, SideFace) or not PLAN[item.kind].goes_round_side:
        return None, None
    radius, widest = PLAN[item.kind].widest(ctx, item)
    w, d = copy.origin, neg(copy.normal)
    mouth = None
    if face.outward:  # into a bore or a hollow a hole starts at the axis, in air
        mouth = _bounds_of_cylinder(add(w, d, -CARRY), d, widest, CARRY)
    if copy.depth is not None and _comes_out(item):  # out of the part all across there (2b's third step)
        return mouth, _bounds_of_cylinder(add(w, d, copy.depth), d, radius, CARRY)
    if not _through(item):
        return mouth, None
    if face.half is not None and copy.depth is not None:
        # Right through a tab's round end (revision 28, step 4): out of its far flat side all across there, as the
        # solver found it, and clear of the foot's plane (the tab is convex: past there, out of it).
        return mouth, _bounds_of_cylinder(add(w, d, copy.depth), d, radius, CARRY)
    depth = face.most_material_under((disc(radius),))
    into = face.outward and face.wall < 2 * face.radius - EPS  # a bore or a hollow
    if into:
        inner = face.radius - face.wall
        if inner * inner - radius * radius <= CARRY * CARRY:  # h <= c: past the axis
            return mouth, None
        if not _inside_holds(ctx, copy, face, radius):
            return mouth, None
    return mouth, _bounds_of_cylinder(add(w, d, depth), d, radius, CARRY)


def _hollowed(face: BallFace | ConeFace) -> bool:
    """Whether a ball or a cone is hollowed (its hollow takes what is cut right through it: revision 28, step 4)."""
    return face.inner > 0.0 if isinstance(face, BallFace) else face.hollow is not None


def _into_hollow_past(chain: Chain, ctx: Context, item: Item, copy: Instance, box: tuple[Vec, Vec],
                      standing: tuple[str, int]) -> bool:  # fmt: skip
    """Whether a cut right through the far face of what stands on a hollowed ball or cone, on into its hollow all
    across (the solver's ``_through_curved_far``), may be carried past its far end there (5.2): where its stretch
    :data:`CARRY` past is in the hollow still (:func:`in_hollow_past`, the cut's outline's reach round), and its box
    meets no other tool added so far but the ball's or the cone's (generated part 136 of a fuzz of 4b.0c's newest
    parts: a hole right through a boss's far face on a hollowed cone, cut to just where it is in its hollow all
    across, OpenCascade's cut removed nothing, its end touching the hollow at its rim)."""
    if not _through(item) or copy.depth is None:
        return False
    holder = next((c for c in ctx.layout.instances.get(standing[0], []) if c.index == standing[1]), None)
    if holder is None or holder.host is None:
        return False
    host, index, name = holder.host
    face = ctx.layout.faces.get((host, index), {}).get(name)  # as it is on the part, moved where it is
    if not isinstance(face, (BallFace, ConeFace)) or not _hollowed(face):
        return False
    assert copy.local is not None
    flat = ctx.face(copy.local)
    turned = turned_on(ctx.layout, item, flat)
    if turned is not None:
        radius = fs.hypot(*turned_halves(turned))
    elif isinstance(flat, FlatFace):
        radius = outline_reach(PLAN[item.kind].air_outline(ctx, item, flat)[2])
    else:
        return False
    if not in_hollow_past(face, copy.origin, neg(copy.normal), radius, copy.depth, CARRY):
        return False
    return clear_of(chain, box, but=standing, nor=(host, index))


def _comes_out(item: Item) -> bool:
    """Whether a cut whose copy's depth the solver worked out comes out of the part there: through the next face or
    through everything (2b's third step), not up to a face, whose floor is in the material (its fourth: a hole up to a
    face from a dome's top, its tool carried past its floor, went 0.05 mm too deep)."""
    return isinstance(end_of(item), (ThroughNext, ThroughEverything))


def _keyway_air_boxes(item: Item, copy: Instance, face: SideFace) -> tuple[tuple[Vec, Vec] | None, tuple[Vec, Vec] | None]:
    """The boxes of ``E`` past a keyway's or a pocket's mouth, and past its far side right through a solid rod (5.2;
    slot.md, pocket.md, "Round a side"): from outside, beyond the plane touching the side along the line through its
    point, and beyond the plane touching the far side, which one right through a rod reaches, every point of ``E`` is
    beyond a plane touching the side, as past a hole's. Through a tube's wall its far side isn't carried. Through the
    next face or through everything (revision 28, step 4), past where it comes out, as a hole's. The box round each is
    the box round the cylinder about its axis as wide as its outline's corner reaches."""
    reach = fs.hypot(*PLAN[item.kind].round_halves(item, face.axis))
    w, d = copy.origin, neg(copy.normal)
    if face.half is not None:  # a tab's round end (revision 28, step 4): its section is convex, as a rod's
        mouth = _bounds_of_cylinder(add(w, d, -CARRY), d, reach, CARRY)
        if copy.depth is not None and (_comes_out(item) or _through(item)):  # out of the tab all across there
            return mouth, _bounds_of_cylinder(add(w, d, copy.depth), d, reach, CARRY)
        return mouth, None
    if not face.outward:  # out of a bore: from its axis, in its air; right through, past the plane touching the outside
        if copy.depth is not None and _comes_out(item):
            return None, _bounds_of_cylinder(add(w, d, copy.depth), d, reach, CARRY)
        if not _through(item):
            return None, None
        return None, _bounds_of_cylinder(add(w, d, face.wall), d, reach, CARRY)
    mouth = _bounds_of_cylinder(add(w, d, -CARRY), d, reach, CARRY)
    if copy.depth is not None and _comes_out(item):  # out of the part all across there (revision 28, step 4)
        return mouth, _bounds_of_cylinder(add(w, d, copy.depth), d, reach, CARRY)
    if not _through(item) or face.wall < 2 * face.radius - EPS:
        return mouth, None
    return mouth, _bounds_of_cylinder(add(w, d, 2 * face.radius), d, reach, CARRY)


def _inside_holds(ctx: Context, copy: Instance, face: SideFace, radius: float) -> bool:
    """Whether the air inside a round side runs along its axis over all of a hole's span, ``radius`` each way of its point (5.2).

    A tube's bore runs its whole length, and past its ends there is no tube;
    a hollowed cylinder's hollow is its cavity, which must hold the span
    strictly inside. Any other inside isn't told.
    """
    assert copy.host is not None
    key = (copy.host[0], copy.host[1])
    cavity = ctx.layout.cavities.get(key)
    if cavity is None:
        host = ctx.items.get(copy.host[0])
        return host is not None and PLAN[host.kind].bored
    k = "xyz".index(face.axis)
    at = copy.origin[k]
    return cavity[0][k] + EPS < at - radius and at + radius < cavity[1][k] - EPS


def _out_of_its_slope(ctx: Context, item: Item, copy: Instance, face: FlatFace) -> bool:
    """Whether a cut right through from the end of a body whose side slopes or curves, out of that side or into its
    hollow, is still in the body's air :data:`CARRY` past its far end, all across (5.2), though the box round the body
    has it: its end lies on the side at a point, where it is out all across (a fuzz's holes into the rim of a hollow
    cone wider there, out through its slope: OpenCascade's cut removed nothing, most ways round it). Asked of the
    body's own section, as its end's depth model has it."""
    if not _through(item):
        return False
    turned = turned_on(ctx.layout, item, face)
    outline: Footprint = turned if turned is not None else PLAN[item.kind].air_outline(ctx, item, face)[2]
    depth = _cut_depth(item, face, outline, copy)
    far, near = far_near(outline, *face.frame.on(copy.origin))
    section = _section_down(face)
    return section is not None and not shapes_overlap(Shape(tuple(
        Line(p, q) for p, q in pairwise(((near, depth), (far, depth), (far, depth + CARRY), (near, depth + CARRY), (near, depth))))),
        section)  # fmt: skip


def _section_down(face: FlatFace) -> Shape | None:
    """A body's half section as seen from its end's ``face``: how far from its axis, and how far under the end."""
    model = face.depth_model
    if isinstance(model, Taper):
        corners = [(0.0, 0.0), (model.edge, 0.0), (model.flat, model.own), (0.0, model.own)]
        return Shape(tuple(Line(p, q) for p, q in zip(corners, corners[1:] + corners[:1], strict=True) if p != q))
    if isinstance(model, Dome) and model.cap >= model.radius:
        r = model.radius
        return Shape((Line((0.0, 0.0), (r, 0.0)), Arc((0.0, 0.0), r, 0.0, math.pi / 2), Line((0.0, r), (0.0, 0.0))))
    if isinstance(model, Turned):
        end = turned_extremes(model.shape, model.top)
        if end is None:
            return None
        height, sign = end[0], -1.0 if model.top else 1.0

        def down(p: tuple[float, float]) -> tuple[float, float]:
            return p[0], sign * (p[1] - height)

        return Shape(tuple(Line(down(q.a), down(q.b)) if isinstance(q, Line) else
                           Arc(down(q.centre), q.radius, sign * q.start, sign * q.sweep) for q in model.shape.pieces))  # fmt: skip
    return None


def carried_ways(
    chain: Chain, ctx: Context, item: Item, copy: Instance
) -> tuple[bool, bool]:
    """Whether a cut's tool may be carried into the air past its mouth, and past its far side (5.2), on the part made so far.

    On a turned item's face, or round the side of what stands on one: worked out as it is cut upright, each region then
    moved onto the part with it, where the part made so far is (moved.py). Past the far end of a cut through the next
    face, the preview has shown the air on the part made before it (forge_occ.resolve): under all its mouth, at least
    twice :data:`CARRY` deep past where it first comes out, or it found no depth; of the part as it stood once an item
    was made (schema 1.19), what was made since is asked of its boxes."""
    end = end_of(item)
    found = isinstance(end, ThroughNext) and end.reaches is not None

    def shown(past: tuple[Vec, Vec]) -> bool:
        return found and _clear_since(chain, ctx, item, past)

    if copy.frame is not None:
        assert copy.local is not None
        motion, upright = copy.frame, copy.local
        mouth, far = (air_boxes if isinstance(ctx.face(upright), FlatFace) else side_air_boxes)(ctx, item, upright)
        assert upright.host is not None
        standing = (upright.host[0], upright.host[1])
        return (
            mouth is not None and clear_of(chain, motion.box(*mouth), but=standing),
            far is not None and (shown(motion.box(*far)) or clear_of(chain, motion.box(*far), but=standing)
                                 or _into_hollow_past(chain, ctx, item, copy, motion.box(*far), standing)),
        )
    face = ctx.face(copy)
    host: tuple[str, int] | None
    if isinstance(face, FlatFace):
        mouth, far = air_boxes(ctx, item, copy)
        host = None
        if far is not None and copy.host is not None and _out_of_its_slope(ctx, item, copy, face):
            owner = (copy.host[0], copy.host[1])
            return mouth is not None and clear_of(chain, mouth), shown(far) or clear_of(chain, far, but=owner)
    else:
        mouth, far = side_air_boxes(ctx, item, copy)
        assert copy.host is not None
        host = (copy.host[0], copy.host[1])
    return (
        mouth is not None and clear_of(chain, mouth, but=host),
        far is not None and (shown(far) or clear_of(chain, far, but=host)),
    )


# ----------------------------------------------------------------------
# Standing features (4.5), and bodies standing on faces
# ----------------------------------------------------------------------
def _section(item: Item, axes: tuple[str, str]) -> tuple[dict[str, float], float]:
    """A box-like standing item's half sizes across its direction, by frame axis, and its height."""
    return PLAN[item.kind].section(item, axes)


def standing_tool(
    chain: Chain, ctx: Context, item: Item, copy: Instance, *, sink: bool = False
) -> str:
    """One copy of a standing feature (boss, post, rib, tab), on a flat face or round a side.

    ``sink`` (5.3): carried :data:`CARRY` into what it stands on behind its
    foot, where :func:`sink_box` proves that region is all material.
    """
    face = ctx.face(copy)
    if isinstance(face, SideFace):
        return _round_side(chain, item, copy, face)
    if isinstance(face, BallFace):
        return _on_ball(chain, ctx, item, copy, face, sink)
    if isinstance(face, ConeFace):
        return _on_cone(chain, ctx, item, copy, face)
    if copy.direction is not None:  # leaning on its face (1b's second move)
        sizes = PLAN[item.kind].section(item, face.axes) if PLAN[item.kind].box_like(item) else None
        if sizes is None:
            return leaning_standing(chain, item, copy, face, None, _mm(item, "diameter") / 2, _mm(item, "height"))
        halves, height = sizes
        by = turn_of(item) or (1.0, 0.0)
        cross = Shape.rect((0.0, 0.0), (halves[face.axes[0]], halves[face.axes[1]])).turned(*by)
        return leaning_standing(chain, item, copy, face, cross, 0.0, height)
    if item.get("second") is not None or item.get("start") is not None:  # a second direction (schema 1.14), a start
        item, copy = from_behind(item, copy)  # off its face (1.16): from behind its foot, so much longer
        return PLAN[item.kind].standing_tool(chain, item, copy, 0.0)
    behind = CARRY if sink and sink_box(chain, ctx, item, copy) is not None else 0.0
    turned = turned_on(ctx.layout, item, face)
    if turned is not None:  # turned in its face's plane (1b's first move)
        _, height = PLAN[item.kind].section(item, face.axes)
        return PLAN[item.kind].turned_tool(chain, item, copy, face.axes, turned, height, behind)
    return PLAN[item.kind].standing_tool(chain, item, copy, behind)


def sink_box(
    chain: Chain, ctx: Context, item: Item, copy: Instance
) -> tuple[Vec, Vec] | None:
    """The region a standing feature's tool is sunk into behind its foot (5.3), where it is all material; else None.

    ``E`` is the feature's footprint, :data:`CARRY` deep behind its face.
    ``P + (T + E) = P + T`` when ``E`` is all within ``P``: here when ``E`` lies within its
    host's own box, and clear of its sides by the carry (a foot flush with
    the face's edge, or a boss's tangent to it, would sink a face of the
    tool onto or tangent to the host's side, which no boolean joins
    soundly), the least material under the footprint is more than the carry
    (the face's own depth model, its hollow's wall included), and no cut
    made so far has a box meeting ``E``. A foot round a side, or a
    round-ended tab, is not offered.
    """
    face = ctx.face(copy)
    if isinstance(face, (BallFace, ConeFace)):
        return _curved_sink(chain, item, copy, face)
    if copy.frame is not None:  # on a turned item's face: built as its definition makes it, then moved (moved.py)
        return None
    if not isinstance(face, FlatFace) or copy.host is None or copy.direction is not None:
        return None
    if not PLAN[item.kind].sinkable(item):
        return None
    w, u = copy.origin, copy.normal
    p1, p2 = _on_face(face, w)
    turned = turned_on(ctx.layout, item, face)
    parts: Footprint
    if turned is not None:  # its turned foot, and the box round it
        h1, h2 = turned_halves(turned)
        parts, halves = turned, {face.axes[0]: h1, face.axes[1]: h2}
    else:
        parts, halves = PLAN[item.kind].sink_footprint(item, face, copy)
    if face.material_under(_as_the_face(face, parts), (p1, p2)) <= CARRY:
        return None
    region = _span_box(w, u, -CARRY, 0.0, halves)
    host = next(
        (b for b in chain.added if (b.item, b.copy) == (copy.host[0], copy.host[1])),
        None,
    )
    up = max(range(3), key=lambda i: abs(u[i]))
    if host is None or not all(
        host.lo[i] + margin <= region[0][i] and region[1][i] <= host.hi[i] - margin
        for i, margin in ((i, 0.0 if i == up else CARRY) for i in range(3))
    ):
        return None
    probe = Box(region[0], region[1], "", -1)
    if any(probe.meets(b) for b in chain.cut):
        return None
    return region


def _curved_sink(chain: Chain, item: Item, copy: Instance, face: BallFace | ConeFace) -> tuple[Vec, Vec] | None:
    """On a ball's surface (5.3; V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part): its section carried
    to the plane through the ball's centre, not less the ball. A whole ball, not hollowed, that nothing has been cut
    into, holds all of it behind the surface (convex: what of its section is in it is all ball), so the part with it
    joined is the same, and its foot, made so, has no face along the ball's to meet the ball's as two (coincident
    surfaces, which OpenCascade's union warned of on a cone's side). On a cone's side, not offered. The ball's box,
    else None."""
    if copy.host is None or not isinstance(face, BallFace) or face.dome or face.inner > 0.0:
        return None
    if not PLAN[item.kind].sinkable(item):
        return None
    host = next((b for b in chain.added if (b.item, b.copy) == (copy.host[0], copy.host[1])), None)
    if host is None or any(host.meets(b) for b in chain.cut):
        return None
    return host.lo, host.hi


def _on_ball(chain: Chain, ctx: Context, item: Item, copy: Instance, face: BallFace, sink: bool = False) -> str:
    """A boss or a post on a ball's or a dome's surface (item 3b's second step), as at its pole: its section from the
    plane through the ball's centre out to its height, less the ball (it is joined to it), its foot following its
    curve. The ball it is cut by is the one the part has, seen as from where the item is placed before it is moved
    (:mod:`.moved`): moved with it, its foot lies on the part's own surface, made alike."""
    from forge_spec.frames import Rigid

    from .moved import transform_params

    k = copy.index
    if copy.face_axes is not None:  # what it runs along named by its axes there (revision 28, step 4's 29th part)
        item = curved_named(item, copy.face_axes, face.up[1])
    prism, lo, hi = PLAN[item.kind].round_side_prism(chain, item, copy, face.radius)
    if PLAN[item.kind].round_section:
        # A round section turned an eighth about its own axis: a rod along an axis has its seam where the ball's runs.
        turned = Rigid.turn_about(copy.origin, copy.normal, 0.7071067811865476, 0.7071067811865476)
        prism = chain.step(_eighth(chain, prism), "transform", transform_params(turned), item=item.id, inputs=(prism,))
    if sink and _curved_sink(chain, item, ctx.placed(item, copy), face) is not None:
        # Its section carried into the ball, all ball there (5.3): not less the ball.
        chain.add_box(Box(lo, hi, item.id, k))
        chain.carried.add((item.id, k))
        return prism
    ball = chain.sphere(_id(item.id, k, "ball"), face.centre, 2 * face.radius, item=item.id)
    if copy.host is not None and chain.unseamed != item.id:
        # Turned as the ball it is on is made (forge_plan.seams): its foot on the same surface; or, made so, as before
        # (5.8: the same ball, its seam elsewhere).
        ball = chain.seamed(ball, (copy.host[0], copy.host[1]), item=item.id)
    ball = _back(chain, ctx, item, copy, ball)
    tool = chain.boolean(_id(item.id, k, "on_ball"), "subtract", [prism, ball], item=item.id)
    chain.add_box(Box(lo, hi, item.id, k))
    chain.carried.add((item.id, k))
    return tool


def _eighth(chain: Chain, prism: str) -> str:
    """The step turning a round section an eighth about its own axis on a ball or a cone. Where the construction has
    turned it already (its round tools turned about their axes, 5.7: a boss on a cone's side), the eighth is turned
    after it, its own step: a fuzz's boss on a cone, its definition refused, was planned with two steps called so."""
    return f"{prism}.turned" if prism not in chain.turned else f"{prism}.turned.eighth"


def _back(chain: Chain, ctx: Context, item: Item, copy: Instance, made: str) -> str:
    """The ball or the cone an item standing on it is cut by, made as its face is kept (upright, where what it is on
    is moved: its ``local``), then moved as the part has it, then back to where ``copy`` is placed before it is moved
    (:mod:`.moved`). A ball or a cone moved with what it stands on (a dome on a ball, its surface taking things:
    V2-stage4b-0c.md 3.5, revision 28, step 4's forty-fourth part) was taken back from where it stood upright, not
    from where the part has it: a fuzz's post on a dome on a ball, its foot cut by a ball 3.3 mm off."""
    from .moved import transform_params

    assert copy.host is not None
    host, index, name = copy.host
    local = getattr(ctx.layout.faces.get((host, index), {}).get(name), "local", None)
    placed = ctx.layout.instances.get(item.id, [])
    k = copy.index
    moved = placed[k] if k < len(placed) else None
    if moved is None or moved.frame is None:
        return made if local is None else chain.step(f"{made}.moved", "transform", transform_params(local),
                                                     item=item.id, inputs=(made,))  # fmt: skip
    back = moved.frame.inverse()
    if local is not None:
        back = back.after(local)
    return chain.step(f"{made}.back", "transform", transform_params(back), item=item.id, inputs=(made,))


def _on_cone(chain: Chain, ctx: Context, item: Item, copy: Instance, face: ConeFace) -> str:
    """A boss or a post on a cone's side (item 3b's third step), as at the frame axis at or below its angle, standing
    out along the radius there: its section from as deep as its foot goes (twice as far as the side falls away under
    its farthest reach, at its narrowest: place.md) out to its height, less the cone (it is joined to it). The cone it
    is cut by is the one the part has, seen as from where the item is placed before it is moved (:mod:`.moved`)."""
    from forge_spec.frames import Rigid

    from .moved import transform_params

    k = copy.index
    frame = face.frame
    if copy.face_axes is not None:  # what it runs along named by its axes there (revision 28, step 4's 29th part)
        item = curved_named(item, copy.face_axes, face.axis)
    if not PLAN[item.kind].round_section:  # a post's, a rib's or a tab's box (a round-ended tab's too)
        assert copy.face_axes is not None
        halves, _ = PLAN[item.kind].section(item, copy.face_axes)
        along_half, far = halves[face.axis], fs.hypot(*halves.values())
    else:
        along_half = far = PLAN[item.kind].foot_radius(item)
    lean, _ = face.lean
    at = sum((copy.origin[i] - frame.origin[i]) * frame.n[i] for i in range(3)) - face.length / 2
    narrowest = min(face.radius_at(at - along_half * lean), face.radius_at(at + along_half * lean))
    reach = 2 * cone_sag(face, narrowest, far)
    if PLAN[item.kind].round_section:  # a foot widening down its taper (a cone's: its 37th part), as wide there
        along_half = far = PLAN[item.kind].foot_radius(item, reach)
        narrowest = min(face.radius_at(at - along_half * lean), face.radius_at(at + along_half * lean))
        reach = 2 * cone_sag(face, narrowest, far)
        # Its foot following its taper (a cone's: its 37th part), just past where it meets the side.
        reach = PLAN[item.kind].taper_reach(item, narrowest / lean) or reach
    prism, lo, hi = PLAN[item.kind].side_prism(chain, item, copy, reach)
    if PLAN[item.kind].round_section:
        # A round section turned an eighth about its own axis, its seam off the cone's (as on a ball).
        turned = Rigid.turn_about(copy.origin, copy.normal, 0.7071067811865476, 0.7071067811865476)
        prism = chain.step(_eighth(chain, prism), "transform", transform_params(turned), item=item.id, inputs=(prism,))
    cone = chain.cone(_id(item.id, k, "cone"), frame.origin, frame.n, 2 * face.start_radius, 2 * face.end_radius,
                      face.length, item=item.id)  # fmt: skip
    if copy.host is not None:  # turned as the cone it is on is made (forge_plan.seams): its foot on the same surface
        cone = chain.seamed(cone, (copy.host[0], copy.host[1]), item=item.id)
    cone = _back(chain, ctx, item, copy, cone)
    tool = chain.boolean(_id(item.id, k, "on_cone"), "subtract", [prism, cone], item=item.id)
    chain.add_box(Box(lo, hi, item.id, k))
    chain.carried.add((item.id, k))
    return tool


def widened(face: SideFace) -> float:
    """How far into a bore's wall its side is widened to cut what stands in it (5.11): half the wall, a tenth of a
    millimetre at most."""
    return min(face.wall / 2.0, 0.1)


def _round_side(chain: Chain, item: Item, copy: Instance, face: SideFace) -> str:
    """A standing feature round a side: its section out to its height, on the open side of the side's surface (4.5)."""
    k = copy.index
    radius, side_axis = face.radius, face.axis
    run = unit("+" + side_axis)
    # Outside: from the plane through the side's axis. Inside: from behind the plane that touches
    # the side at its point (every point of the bore is in front of it, so where behind it the
    # prism starts changes nothing, and its face never touches the bore's surface).
    reach = radius if face.outward else _SIDE_PAST
    taper = PLAN[item.kind].taper_reach(item, radius) if face.outward else None
    if taper is not None:  # its foot following its taper, just past where it meets the side (its 37th part)
        reach = taper
    prism, lo, hi = PLAN[item.kind].side_prism(chain, item, copy, reach)
    if not face.outward and chain.widening == item.id:
        # In a bore, cut by its side widened into its wall (5.11): what is past it there is the wall's material, so
        # the part made is the same; its own side no longer lies on the bore's, which OpenCascade couldn't intersect
        # (a fuzz's ball 1.6 across in a moved tube's bore: V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-first
        # part).
        radius += widened(face)
    side = chain.cylinder(_id(item.id, k, "side"), add(face.start, run, -_SIDE_PAST), run, 2 * radius,
                          face.length + 2 * _SIDE_PAST, item=item.id)  # fmt: skip
    if copy.host is not None:  # turned as the rod (the tube) it is on is made (5.8): its foot on the same surface
        side = chain.seamed(side, (copy.host[0], copy.host[1]), item=item.id)
    op = "subtract" if face.outward else "intersect"
    tool = chain.boolean(_id(item.id, k, "on_side"), op, [prism, side], item=item.id)
    chain.add_box(Box(lo, hi, item.id, k))
    chain.carried.add((item.id, k))
    return tool

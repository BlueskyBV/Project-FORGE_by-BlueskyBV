"""The edges a rounding or chamfer names, as references the build resolves (docs/V2-stage4.md 4.7).

Written from docs/definitions/edges.md and each kind's page, on its own: the
solver's ``edges_of`` covers bodies only (for its order) and the judge's
edge sets are the judge's. Each edge of an edge set, on each copy of the
item it rounds, becomes one query:

- **between** the two faces it lies between, each as the chain names it
  (:mod:`forge_plan.write`: the steps that made the face, by its plane);
- held by **where** to the line or circle it lies on (a line's direction and
  a point on it; a circle's axis, centre and radius) and to its **extent**,
  the box of the segment or arc the spec's edge is: a piece the build finds
  there that runs on past it (onto an item joined flush) is an error, never
  quietly taken;
- matching **0 to n** pieces (an edge another item cut across is still one
  edge, every piece of it rounded; one taken away has none), the list as a
  whole at least one.

Where an earlier rounding of the same item has rounded a face's corners,
an edge set running round that face follows its edge as the rounding left
it (edges.md): the arcs or bevels at those corners are named too, so the
tangent closure the build makes adds nothing unnamed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from forge_numeric import scalar as fs
from forge_spec.draft import EdgeRule, EdgeSet, FaceOf, Faces, FoundEdge, Item, PartSpec
from forge_spec.edge_names import by_corners, by_faces, faces_of, one_by_one
from forge_spec.geometry import (
    BallFace,
    ConeFace,
    Face,
    FlatFace,
    SideFace,
    edge_on_face,
)
from forge_spec.outline import Line, Shape
from forge_spec.placement import Instance, Layout
from forge_spec.schema import DIRECTIONS, KINDS

from .errors import GapError, PlanError
from .items.plan import PLAN
from .items.plan._edges import (
    Queries,
    _count,
    _crossing,
    _vec,
    _within,
    box_queries,
    circle_where,
    corner_queries,
    followed,
    opposite,
    rounded_corners,
    taken_whole,
)
from .write import (
    Box,
    Chain,
    Done,
    Early,
    Ref,
    Vec,
    axis_of,
    length,
    ordered,
)

__all__ = [
    "Queries",
    "box_pairs",
    "box_queries",
    "circle_where",
    "edge_reference",
    "followed",
    "opposite",
    "outline_corners",
    "pairs_for",
    "rounded_early",
    "ruled_groups",
    "runs",
    "whole_sets",
]

#: The faces that are round: a cut's rim on one, or a joint on one, is a curve, not in one plane.
_ROUND = ("side", "bore", "inner side", "surface")


# ----------------------------------------------------------------------
# Edge sets of box-like items, by their two faces
# ----------------------------------------------------------------------
def box_pairs(kind: str, which: str, up: str) -> list[tuple[str, str]]:
    """The edges a box-like item's edge set names, each by the two faces it lies between (block.md, post.md, rib.md, tab.md);
    those named one by one (schema 1.17), as they are named."""
    down = opposite(up)
    if by_faces(which):
        return list(faces_of(which))
    sides = [d for d in DIRECTIONS if d[1] != up[1]]
    vertical = [
        (a, b) for n, a in enumerate(sides) for b in sides[n + 1 :] if a[1] != b[1]
    ]
    sets: dict[str, list[tuple[str, str]]] = {
        "vertical": vertical,
        "top": [(up, s) for s in sides],
    }
    if PLAN[kind].bottom_edges:
        sets["bottom"] = [(down, s) for s in sides]
        sets["all"] = sets["vertical"] + sets["top"] + sets["bottom"]
    if which not in sets:
        raise PlanError(f"a {kind} has no {which!r} edges")
    return sets[which]


def outline_corners(item: Item, which: str) -> frozenset[int]:
    """The corners of an item's outline a rounding of its edges ``which`` rounds along it; none for what has no outline."""
    return (rounded_corners(item, which) or frozenset()) if PLAN[item.kind].outline_corners else frozenset()


def runs(which: str, copies: Sequence[Instance]) -> frozenset[str]:
    """Where an item's edges ``which`` are, on each of its copies: ``along`` it, round its ``far`` end, round its
    ``foot``."""
    named = {"vertical": {"along"}, "top": {"far"}, "bottom": {"foot"}, "all": {"along", "far", "foot"}}
    if by_corners(which):  # an outline's, each along it
        return frozenset({"along"})
    if not by_faces(which):  # both ends' ("both", a tube's "outer" and "bore")
        return frozenset(named.get(which, {"far", "foot"}))
    up = _rises(copies[0].local or copies[0])
    return frozenset("far" if up in pair else "foot" if opposite(up) in pair else "along" for pair in faces_of(which))


def whole_sets(spec: PartSpec, layout: Layout) -> PartSpec:
    """The spec with each list of edges (schema 1.17) that is all of one of its item's edge sets by that set's name:
    what is made of the set is made of it (a box's four upright edges, rounded in its section)."""
    kinds = {item.id: item for item in spec.items}
    found = []
    for item in spec.items:
        edges = item.get("edges")
        target = kinds.get(edges.of) if isinstance(edges, EdgeSet) and one_by_one(edges.which) else None
        if target is not None and isinstance(edges, EdgeSet) and by_corners(edges.which):
            if rounded_corners(target, edges.which) == rounded_corners(target, "vertical"):
                item = replace(item, fields={**item.fields, "edges": replace(edges, which="vertical")})
        elif target is not None and isinstance(edges, EdgeSet):
            ups = {_rises(copy.local or copy) for copy in layout.instances.get(target.id, ())}
            mine = {frozenset(pair) for pair in faces_of(edges.which)}
            name = next((name for name in KINDS[target.kind].edges if name != "joint" and ups and all(
                {frozenset(pair) for pair in box_pairs(target.kind, name, up)} == mine for up in ups)), None)  # fmt: skip
            if name is not None:
                item = replace(item, fields={**item.fields, "edges": replace(edges, which=name)})
        found.append(item)
    return replace(spec, items=tuple(found))


# ----------------------------------------------------------------------
# The reference
# ----------------------------------------------------------------------
def pairs_for(item: Item, copy: Instance, which: str) -> list[tuple[str, str]]:
    up = _rises(copy)
    return box_pairs(item.kind, which, up)


def _rises(copy: Instance) -> str:
    axis = axis_of(copy.normal)
    return ("+" if copy.normal["xyz".index(axis)] > 0 else "-") + axis


def edge_reference(chain: Chain, rounding: Item, *, items: Mapping[str, Item],
                   copies: Mapping[str, Sequence[Instance]], shells: Mapping[str, Item],
                   part: str | None,
                   faces: Mapping[tuple[str, int], Mapping[str, Face]] | None = None,
                   layout: Layout | None = None, under: list[dict[str, Any]] | None = None,
                   ) -> tuple[dict[str, Any], dict[tuple[str, int], frozenset[frozenset[str]]]]:  # fmt: skip
    """The reference of a rounding's edges, and on each copy of the item it rounds, which edges (by their faces) it names.

    ``part`` is ``"before"`` or ``"after"`` for a rounding of a hollowed
    body made in two places (frame.md): the edges bordering no open face,
    or those bordering one; None for the rest. Given ``under``, a joint's
    edges under where it hangs over a round face's edge go there, not into
    the reference (a joint rounded in two, V2-stage4.md 5.10).
    """
    edges = rounding.get("edges")
    if not isinstance(edges, EdgeSet):
        raise PlanError("a rounding names its edges", item=rounding.id)
    target = items.get(edges.of)
    if target is None:
        raise PlanError(
            f"it rounds {edges.of!r}, which the spec hasn't", item=rounding.id
        )
    queries = Queries()
    named: dict[tuple[str, int], frozenset[frozenset[str]]] = {}
    if edges.which == "joint":
        meets = items.get(edges.where_meets or "")
        if meets is None:
            raise PlanError("a joint is where the item meets another", item=rounding.id)
        below = None if under is None else Queries(under)
        _joint(chain, queries, target, meets, copies, faces or {}, below)
    elif PLAN[target.kind].rimmed_cut:
        _cut_rims(chain, queries, target, edges.which, copies[target.id], faces or {}, layout)
    else:
        for copy in copies[target.id]:
            pairs = _own(chain, queries, target, copy, edges.which, shells.get(target.id), part)
            named[(target.id, copy.index)] = _off_its_face(target, copy, pairs, faces or {})
    if not queries.found:
        raise PlanError("it names no edge the part has", item=rounding.id)
    return {"queries": queries.found, "at_least": 1}, named


def ruled_groups(chain: Chain, rounding: Item, how: str = "") -> list[list[dict[str, Any]]]:
    """The queries of the edges a rounding's rule comes to (schema 1.18), as the preview found them and the person confirmed:
    each between its two faces, on the line or circle it runs along, no farther than it runs; of one of them, where the
    other is a rounding's made another way, whose faces have no name. All together; or, by ``how``, "apart", in groups that
    meet one another nowhere; or "outside" (or "inside") those that turn so, then the rest."""
    rule = rounding.get("edges")
    if not isinstance(rule, EdgeRule) or not rule.found:
        raise PlanError("a rounding by a rule has the edges it comes to", item=rounding.id)
    made: dict[tuple[str, int], list[Ref]] = {}
    for (_, copy), each in chain.rounded.items():
        for done in each:
            made.setdefault((done.rounding, copy), []).extend(done.refs)
    own = chain.rounds()

    def refs(face: FaceOf) -> Sequence[Ref]:
        named = chain.names_of(face.item, face.copy).get(face.face) or made.get((face.item, face.copy))
        return named or own.get(face.item, [])

    groups: list[tuple[set[object], Queries]] = []
    for edge in rule.found:
        where = _where_it_runs(edge)
        ends: set[object] = {(round(p[0], 6), round(p[1], 6), round(p[2], 6)) for p in edge.ends} if how == "apart" else {
            edge.turn if how else ""}  # fmt: skip
        touching = [g for g in groups if g[0] & ends]
        group = (ends.union(*(g[0] for g in touching)), Queries([q for g in touching for q in g[1].found]))
        one, other = (refs(face) for face in edge.between)
        if one and other:
            group[1].add(one, other, where=where, count=(1, _PIECES))
        elif one or other:
            group[1].of(one or other, where=where, count=(1, _PIECES))
        else:
            raise GapError(f"neither face of the edge between {edge.between[0].item}'s {edge.between[0].face} and "
                           f"{edge.between[1].item}'s {edge.between[1].face} has a name in the part", item=rounding.id)  # fmt: skip
        groups = [g for g in groups if g not in touching] + [group]
    return [g[1].found for g in sorted(groups, key=lambda g: how in ("outside", "inside") and how not in g[0])]


#: In how many pieces an edge a rule comes to may be built (split where a face's own seam comes to it).
_PIECES = 8


def _where_it_runs(edge: FoundEdge) -> dict[str, Any]:
    """The line or the circle an edge a rule comes to lies on, and the box of the stretch of it."""
    if edge.centre is None or edge.axis is None:
        a, b = edge.ends[0], edge.ends[-1]
        run = fs.dist(a, b)
        lo, hi = zip(*((min(p, q), max(p, q)) for p, q in zip(a, b, strict=True)), strict=True)
        return {"kind": "line", "axis": _vec([(q - p) / run for p, q in zip(a, b, strict=True)]), "through": _vec(a),
                "within": _within(lo, hi)}  # fmt: skip
    where = circle_where(edge.centre, edge.axis, edge.radius)
    if edge.ends:
        first = [(p - c) / edge.radius for p, c in zip(edge.ends[0], edge.centre, strict=True)]
        last = [(p - c) / edge.radius for p, c in zip(edge.ends[1], edge.centre, strict=True)]
        w = edge.axis
        side = [w[1] * first[2] - w[2] * first[1], w[2] * first[0] - w[0] * first[2], w[0] * first[1] - w[1] * first[0]]
        turn = fs.atan2(sum(x * y for x, y in zip(last, side, strict=True)),
                        sum(x * y for x, y in zip(last, first, strict=True))) % (2 * math.pi)  # fmt: skip
        at = [edge.ends[0], edge.ends[1]]
        for k in range(3):  # where it reaches farthest along each axis, either way
            high = fs.atan2(side[k], first[k]) % math.pi
            at += [(edge.centre[0] + edge.radius * (fs.cos(t) * first[0] + fs.sin(t) * side[0]),
                    edge.centre[1] + edge.radius * (fs.cos(t) * first[1] + fs.sin(t) * side[1]),
                    edge.centre[2] + edge.radius * (fs.cos(t) * first[2] + fs.sin(t) * side[2]))
                   for t in (high, high + math.pi) if t < turn]  # fmt: skip
        where["within"] = _within([min(p[k] for p in at) for k in range(3)], [max(p[k] for p in at) for k in range(3)])
    return where


def _off_its_face(item: Item, copy: Instance, pairs: frozenset[frozenset[str]],
                  faces: Mapping[tuple[str, int], Mapping[str, Face]]) -> frozenset[frozenset[str]]:  # fmt: skip
    """The edges a rounding rounds of those its edge set names: not a foot's where all of the edge is over the face it
    stands on, joined to it, with no edge there (edges.md). What follows them (its hollow's corners: shell.md) is then
    left square there: a box on a plate, every edge rounded, or a rod, both its rims, then hollowed (V2-stage4b-0c.md
    3.5, revision 28, step 4's eighty-fourth part)."""
    from .items.plan._tools import turn_of

    entry = PLAN[item.kind]
    box_like = entry.box_like(item)
    if copy.host is None or copy.direction is not None or not (box_like or entry.round_section):
        return pairs
    face = faces.get(copy.host[:2], {}).get(copy.host[2])
    here = copy.local or copy
    foot = opposite(_rises(here)) if box_like else "-end"
    if not isinstance(face, FlatFace) or not any(foot in pair for pair in pairs):
        return pairs
    face = face.upright()
    at = face.frame.on(here.origin)
    if not box_like:  # a rod's, a tube's or a cone's rims (a ball's, a turned outline's own ends aren't told so)
        return frozenset(pair for pair in pairs if foot not in pair or not pair <= {foot, "side", "bore"} or not all(
            edge_on_face(face, Shape.disc(at, entry.rim_radius(item, foot, side)).pieces[0]) for side in pair if side != foot))  # fmt: skip
    halves, _ = entry.section(item, face.axes)
    c, s = turn_of(item) or (1.0, 0.0)

    def joined(side: str) -> bool:
        n = face.axes.index(side[1])
        out = halves[side[1]] * (1.0 if side[0] == "+" else -1.0)
        ends = [(out, along) if n == 0 else (along, out) for along in (-halves[face.axes[1 - n]], halves[face.axes[1 - n]])]
        a, b = ((at[0] + c * u - s * v, at[1] + s * u + c * v) for u, v in ends)
        return edge_on_face(face, Line(a, b))

    return frozenset(pair for pair in pairs if foot not in pair or not all(joined(f) for f in pair if f != foot))


def _open_faces(shell: Item | None) -> set[str]:
    if shell is None:
        return set()
    opened = shell.get("open")
    return set(opened.faces) if isinstance(opened, Faces) else set()


def rounded_early(chain: Chain, item: Item, copy: Instance, tool: str, only: Early | None = None) -> str:
    """One copy's finished tool, each rounding of its own edges that is made early (5.5; or ``only`` one) made on it by a
    fillet's (a chamfer's) own step, before it is joined: the edges as they are named on the part, on the tool alone.
    ``only`` one, made late (5.15), names nothing an earlier rounding made on the part, which the tool hasn't."""
    key = (item.id, copy.index)
    for early in chain.early.get(item.id, []) if only is None else [only]:
        if not early.own:
            continue
        queries = Queries()
        pairs: frozenset[frozenset[str]] = frozenset()
        if PLAN[item.kind].rimmed_cut:  # a pocket's floor's edge: its tool's own, which leaves the corner filled
            _cut_rims(chain, queries, item, early.which, [copy], {})
        else:
            earlier = chain.rounded.get(key, [])
            if only is not None and earlier:
                of_it = chain.made_of(tool)
                chain.rounded[key] = [made for made in earlier if made.step in of_it]
            pairs = _own(chain, queries, item, copy, early.which, None, None)
            if earlier:
                chain.rounded[key] = earlier
        if not queries.found:
            raise PlanError("it names no edge the item has", item=early.rounding)
        op, name = ("chamfer", "distance") if early.bevel else ("fillet", "radius")
        planning, chain.planning = chain.planning, early.rounding  # refused, it is the rounding's to make another way
        tool = chain.step(f"{early.rounding}.{copy.index}.early", op,
                          {name: length(early.size), "edges": {"queries": queries.found, "at_least": 1}},
                          item=early.rounding, inputs=(tool,))  # fmt: skip
        chain.planning = planning
        chain.rounded.setdefault(key, []).append(
            Done(tool, early.bevel, early.size, pairs, rounding=early.rounding,
                 corners=outline_corners(item, early.which)))  # fmt: skip
        chain.made_early.add((early.rounding, copy.index))
    return tool


class _Moved(Queries):
    """Queries found on a copy as it stands upright and unturned, each moved onto the part with it (edges.md, "A
    turned item's edges")."""

    def __init__(self, queries: Queries, motion: Any, chain: Chain, key: tuple[str, int]) -> None:
        super().__init__(queries.found)
        self.motion, self.chain, self.key = motion, chain, key

    def add(self, a: Sequence[Ref], b: Sequence[Ref], *, where: Mapping[str, Any], count: tuple[int, int]) -> None:
        from .moved import moved_where

        moved = moved_where(where, self.motion)
        if count == _count(self.chain, where, self.key):  # counted where it stands upright: count it where it is
            count = _count(self.chain, moved, self.key)
        super().add(a, b, where=moved, count=count)


def _own(chain: Chain, queries: Queries, target: Item, copy: Instance, which: str,
         shell: Item | None, part: str | None) -> frozenset[frozenset[str]]:  # fmt: skip
    """An item's own edges (not a joint): a box-like item's, a round item's rims, a dome's, a round tab's; a turned
    one's, or one's on a turned item's face, found as it stands upright and unturned, then moved."""
    names = chain.names_of(target.id, copy.index)
    key = (target.id, copy.index)
    kind = target.kind
    open_faces = _open_faces(shell)
    motion = None
    if key in chain.motions:
        lo, hi, motion = chain.motions[key]
        copy = replace(copy.local or copy, lo=lo, hi=hi)
        queries = _Moved(queries, motion, chain, key)
    if PLAN[kind].box_like(target):
        box = _box(chain, key) if motion is None else Box(copy.lo, copy.hi, target.id, copy.index)  # type: ignore[arg-type]
        pairs = pairs_for(target, copy, which)
        if key in chain.carried:  # its base carried into what it stands on: none of its edges are there
            pairs = [p for p in pairs if opposite(_rises(copy)) not in p]
        if part is not None:
            pairs = [p for p in pairs if bool(open_faces & set(p)) == (part == "after")]
        counted = lambda where: _count(chain, where, key)  # noqa: E731
        box_queries(
            queries, box.lo, box.hi, pairs, names, chain.rounded.get(key, []), counted
        )
        if open_faces and key in chain.hollows:
            _inner_rims(chain, queries, target, copy, pairs, open_faces)
        return frozenset(frozenset(p) for p in pairs)
    return PLAN[kind].own_edges(chain, queries, target, copy, which, open_faces, part)


def _box(chain: Chain, key: tuple[str, int]) -> Box:
    for box in chain.added:
        if (box.item, box.copy) == key:
            return box
    raise PlanError(f"{key[0]}#{key[1]} has no box in the part")


def _inner_rims(chain: Chain, queries: Queries, target: Item, copy: Instance,
                pairs: Sequence[tuple[str, str]], open_faces: set[str]) -> None:  # fmt: skip
    """A rim's inside edges: where an open face's ring meets the hollow's walls, round the hollow's own corners (shell.md, edges.md)."""
    key = (target.id, copy.index)
    names = chain.names_of(target.id, copy.index)
    hollow = chain.hollows.get(key)
    if hollow is None:
        raise PlanError("an open face's rim, and no hollow", item=target.id)
    outer = _box(chain, key)
    for f1, f2 in pairs:
        if {f1, f2} <= open_faces or not open_faces & {f1, f2}:
            continue
        opened, side = (f1, f2) if f1 in open_faces else (f2, f1)
        inner = names.get(f"inner {side}")
        if inner is None:
            raise PlanError(
                f"its {opened} is open, and the hollow's {side} wall has no name",
                item=target.id,
            )
        lo, hi = list(hollow.lo), list(hollow.hi)
        k = "xyz".index(opened[1])
        lo[k] = hi[k] = outer.hi[k] if opened[0] == "+" else outer.lo[k]
        if taken_whole(hollow.lo, hollow.hi, opened, side, hollow.rounded):
            continue
        # Past the hollow's wall at either end, where the rim's inside edge there was rounded (bevelled) before this one:
        # the open face starts as much further out (a fuzz's block hollowed open at a side, its upright edges rounded
        # 1.5 mm, then its bottom's bevelled).
        along = "xyz".index(next(iter({*"xyz"} - {opened[1], side[1]})))
        for end, out in (("-", -1.0), ("+", 1.0)):
            pair = frozenset({opened, end + "xyz"[along]})
            size = max((d.size for d in chain.rounded.get(key, []) if pair in d.pairs), default=0.0)
            if out < 0.0:
                lo[along] -= size
            else:
                hi[along] += size
        box_queries(queries, (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), [(opened, side)],
                    {opened: names[opened], side: inner}, (), lambda w: _count(chain, w, key))  # fmt: skip
    # The hollow's own rounded corners, where its walls meet, round the ring's inside too.
    rims = [
        (f1, f2)
        for f1, f2 in pairs
        if open_faces & {f1, f2} and not {f1, f2} <= open_faces
    ]
    for opened in sorted({f for p in rims for f in p if f in open_faces}):
        lo, hi = list(hollow.lo), list(hollow.hi)
        k = "xyz".index(opened[1])
        lo[k] = hi[k] = outer.hi[k] if opened[0] == "+" else outer.lo[k]
        sides = [f for p in rims if opened in p for f in p if f != opened]
        corners = [(opened, c1, c2, earlier) for earlier in hollow.rounded for c1, c2 in ordered(earlier.pairs)
                   if c1 in sides and c2 in sides and c1[1] != c2[1]]  # fmt: skip
        corner_queries(queries, (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), corners, names,
                       lambda w: _count(chain, w, key))  # fmt: skip
        # Where another open face cuts the ring across, the inside edge its wall has there rounded before this one: that
        # round's arc on the ring (a fuzz's block hollowed open at its bottom and a side: its upright edges, then its
        # bottom's).
        whole = {frozenset(p) for p in pairs}
        for earlier in chain.rounded.get(key, []):
            for a, b in ordered(earlier.pairs):
                across, side = (a, b) if a in open_faces else (b, a)
                if across not in open_faces or side not in sides or frozenset({opened, across}) not in whole:
                    continue
                low, high = list(lo), list(hi)
                i, j = "xyz".index(side[1]), "xyz".index(across[1])
                low[i], high[i] = (hollow.hi[i], outer.hi[i]) if side[0] == "+" else (outer.lo[i], hollow.lo[i])
                low[j], high[j] = outer.lo[j], outer.hi[j]
                corner_queries(queries, (low[0], low[1], low[2]), (high[0], high[1], high[2]),
                               [(opened, opposite(side), across, earlier)], names, lambda w: _count(chain, w, key))  # fmt: skip


# ----------------------------------------------------------------------
# Cuts' rims and pockets' floors
# ----------------------------------------------------------------------
def _cut_rims(chain: Chain, queries: Queries, target: Item, which: str, copies: Iterable[Instance],
              faces: Mapping[tuple[str, int], Mapping[str, Face]], layout: Layout | None = None) -> None:  # fmt: skip
    for copy in copies:
        key = (target.id, copy.index)
        names = chain.names_of(target.id, copy.index)
        box = next((b for b in chain.cut if (b.item, b.copy) == key), None)
        if box is None:
            raise PlanError(
                f"{target.id}#{copy.index} has no box in the part", item=target.id
            )
        motion = None
        found = queries
        if key in chain.motions:  # on a turned item's face: found as it is cut upright, then moved
            lo, hi, motion = chain.motions[key]
            box, copy = Box(lo, hi, target.id, copy.index), copy.local or copy  # type: ignore[arg-type]
            # This copy's alone (the copies after it unmoved: six pegs round a rod, a slot on each end, its rim
            # rounded, the one at 180 degrees found where the one at 120 was moved to, 30 degrees round: V2-stage4b-0c.md
            # 3.5, revision 28, step 4's sixty-second part).
            found = _Moved(queries, motion, chain, key)
        if copy.host is None:
            raise PlanError("a cut is on a face", item=target.id)
        host = chain.names_of(copy.host[0], copy.host[1]).get(copy.host[2], ())
        if which == "top":
            walls = (
                names.get("counterbore_wall")
                or names.get("countersink")
                or names["wall"]
            )
            mouth_lo, mouth_hi = _flat_at(box, copy, faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2]),
                                          target, layout)  # fmt: skip
            where: dict[str, Any] = {"within": _within(mouth_lo, mouth_hi)}
            seen_lo, seen_hi = motion.box(mouth_lo, mouth_hi) if motion else (mouth_lo, mouth_hi)
            crossing = _crossing(chain, seen_lo, seen_hi, key)
            found.add(walls, host, where=where, count=(0, 2 * _pieces(target) + 2 * crossing))
        elif which == "bottom":
            if not PLAN[target.kind].floored:
                raise PlanError(f"a {target.kind} has no bottom edges", item=target.id)
            floor = names.get("bottom", ())
            where = {"within": _within(box.lo, box.hi)}
            seen_lo, seen_hi = motion.box(box.lo, box.hi) if motion else (box.lo, box.hi)
            crossing = _crossing(chain, seen_lo, seen_hi, key)
            found.add(names["wall"], floor, where=where, count=(0, 2 * _pieces(target) + 2 * crossing))
        else:
            raise PlanError(f"a {target.kind} has no {which!r} edges", item=target.id)


def _pieces(cut: Item) -> int:
    """How many lines and arcs a cut's outline is made of (each may be split once more where a seam crosses it)."""
    return PLAN[cut.kind].pieces(cut)


def _least_radius(face: Face | None, origin: Sequence[float], far: float) -> float | None:
    """The least radius a curved face has round the point ``origin`` on it within ``far`` of it: a ball's, a round side's,
    or a cone's, at the narrowest it is there (a slot right through a cone, its far rim within a box twice as wide about
    its near one: a fuzz's, V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part); None for any other."""
    if isinstance(face, (BallFace, SideFace)):
        return face.radius
    if not isinstance(face, ConeFace):
        return None
    face = face.upright()
    along = sum((a - b) * w for a, b, w in zip(origin, face.start, face.frame.n, strict=True)) - face.length / 2
    return face.radius_at(along) - 2 * far * abs(face.slope) / math.sqrt(1.0 + face.slope * face.slope)


def _flat_at(box: Box, copy: Instance, face: Face | None, cut: Item | None = None,
             layout: Layout | None = None) -> tuple[list[float], list[float]]:  # fmt: skip
    """The box flattened to the plane of the face the copy is on, through its point; round a side, on a ball's or a
    cone's surface, or a round-ended tab's end, the box near its point (the curve dips into it, its rim within twice
    as far of its point as its outline reaches: ``cut``'s, where ``layout`` gives it): not where a cut right through comes out of
    the same surface (a hole right through a ball, its rim bevelled, the bevel made round where it came out too: a
    fuzz's, V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part)."""
    lo, hi = list(box.lo), list(box.hi)
    if copy.host is not None and (copy.host[2] in _ROUND or (face is not None and not isinstance(face, FlatFace))):
        if cut is not None and layout is not None:
            from forge_spec.items.solve import SOLVE

            parts = SOLVE[cut.kind].outline(cut, layout, copy.face_axes or ("x", "y"))
            o, n = copy.origin, copy.normal
            far = max((fs.hypot(*p.centre) + (p.half[0] if p.disc else fs.hypot(*p.half)) for p in parts), default=math.inf)
            radius = _least_radius(face, o, far)
            if radius is not None and copy.direction is None and far < radius * (1 - 1e-6):
                # The rim is on the surface, over the cut's outline: no farther across the way in than that reaches,
                # and no farther along it than the surface falls away there (rises, in a bore). A hole 20 mm across
                # right through a ball 35 across, 43 degrees down it: its far rim is within a box twice as wide about
                # its near one (a fuzz's: step 4's seventy-eighth part).
                sag = radius - math.sqrt(radius * radius - far * far)
                sag = -sag if isinstance(face, SideFace) and not face.outward else sag
                spread = [far * math.sqrt(max(1.0 - n[k] * n[k], 0.0)) + 1e-3 for k in range(3)]
                ends = [(o[k], o[k] - sag * n[k]) for k in range(3)]
                lo = [max(lo[k], min(ends[k]) - spread[k]) for k in range(3)]
                hi = [min(hi[k], max(ends[k]) + spread[k]) for k in range(3)]
                return lo, hi
            reach = 2.0 * max((fs.hypot(*p.centre) + max(p.half) for p in parts), default=math.inf)
            lo = [max(lo[k], o[k] - reach) for k in range(3)]
            hi = [min(hi[k], o[k] + reach) for k in range(3)]
        return lo, hi
    k = "xyz".index(axis_of(copy.normal))
    lo[k] = hi[k] = copy.origin[k]
    return lo, hi


# ----------------------------------------------------------------------
# Joints
# ----------------------------------------------------------------------
def _joint(chain: Chain, queries: Queries, target: Item, meets: Item, copies: Mapping[str, Sequence[Instance]],
           faces: Mapping[tuple[str, int], Mapping[str, Face]], under: Queries | None = None) -> None:  # fmt: skip
    """The inside corner where one item stands on the other (edges.md, "joint").

    A side flush with an edge of the face has no corner along it (edges.md):
    it is left out, so the face's own edge on past it is never taken for
    the joint. Under where it hangs over the edge of a round face (a rod's
    end, a tube's), the corner below its underside, round the host's side
    or its bore, goes into ``under`` where it is given.
    """
    standing, host = None, None
    for s, h in ((target, meets), (meets, target)):
        if any(c.host is not None and c.host[0] == h.id for c in copies.get(s.id, ())):
            standing, host = s, h
            break
    if standing is None or host is None:
        raise PlanError(f"{target.id} and {meets.id} don't meet: a joint is where one stands on the other",
                        item=target.id)  # fmt: skip
    for copy in copies[standing.id]:
        if copy.host is None or copy.host[0] != host.id:
            continue
        key = (standing.id, copy.index)
        # Its faces are named as it stands upright: at an angle round a side, or on a ball's surface, as at the quarter
        # turn below or at its pole (place.md).
        upright = copy.local or copy
        names = chain.names_of(standing.id, copy.index)
        face = chain.names_of(copy.host[0], copy.host[1]).get(copy.host[2], ())
        box = _box(chain, key)
        host_face = faces.get((copy.host[0], copy.host[1]), {}).get(copy.host[2])
        found, at, below = queries, copy, under or queries
        if key in chain.motions and isinstance(host_face, FlatFace):
            # On a flat face of what is moved (a pocket's floor on a ball's surface, a boss's end round a side at an
            # angle): its joint found as it stands upright, then moved (V2-stage4b-0c.md 3.5, revision 28, step 4's
            # fifty-fifth part: a fuzz's post's joint so, refused, its way out no frame axis).
            lo, hi, motion = chain.motions[key]
            box, at, found = Box(lo, hi, standing.id, copy.index), upright, _Moved(queries, motion, chain, key)  # type: ignore[arg-type]
            below = _Moved(under or queries, motion, chain, key)
        leans = copy.direction is not None and copy.host[0] == host.id
        if leans:  # aslant to the face: found where it leans, its sides' lines down to it met with its plane
            box, at, found, below = Box(*_leaning_foot(copy, *chain.motions[key]), standing.id, copy.index), copy, queries, under or queries
        flush = _flush_sides(box, host_face) if at is copy and not leans else set()
        sides = [refs for name, refs in names.items()
                 if name in ("side", "surface", *DIRECTIONS) and name not in _ends(upright) and name not in flush]  # fmt: skip
        earlier = [
            Ref(d.step, "bevel" if d.bevel else "round")
            for d in chain.rounded.get(key, [])
        ]
        if not flush:  # one made early, on its own tool: its corners among that's sides (5.5)
            earlier += [ref for d in chain.rounded.get(key, []) for ref in d.refs if ref not in earlier]
        foot_lo, foot_hi = (list(box.lo), list(box.hi)) if leans else _flat_at(box, at, host_face)
        where = {"within": _within(foot_lo, foot_hi)}
        side_refs = tuple(r for refs in sides for r in refs) + tuple(earlier)
        found.add(
            side_refs,
            face,
            where=where,
            count=(0, 8 + 2 * _crossing(chain, foot_lo, foot_hi, key)),
        )
        # Under where it hangs over the face's edge: between its underside and the host's sides (a rod's side round
        # its end: a fuzz's block over a rod's end's rim, its joint rounded there by the judge alone:
        # V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part).
        base = names.get(_base(upright), ()) or names.get("-end", ())  # a box's underside; a round one's foot end
        host_names = chain.names_of(copy.host[0], copy.host[1])
        across = {copy.host[2], "+end", "-end"} if copy.host[2] in ("+end", "-end") else {copy.host[2]}
        if copy.host[2] in DIRECTIONS:
            across.add(opposite(copy.host[2]))
        host_sides = tuple(r for name, refs in host_names.items() if name in DIRECTIONS and name not in across
                           for r in refs)  # fmt: skip
        if base and host_sides:
            found.add(base, host_sides, where=where, count=(0, 8))
        round_sides = tuple(r for name, refs in host_names.items() if name in _AROUND and name not in across
                            for r in refs) if isinstance(host_face, FlatFace) else ()  # fmt: skip
        if base and round_sides:
            below.add(base, round_sides, where=where, count=(0, 8))


def _leaning_foot(copy: Instance, lo: Vec | None, hi: Vec | None, motion: Any) -> tuple[Vec, Vec]:
    """The box round the foot of what leans on a flat face: the four lines along its axis at its upright box's corners,
    leaned with it, met with the face's plane."""
    upright = copy.local or copy
    assert lo is not None and hi is not None and copy.direction is not None
    k = max(range(3), key=lambda n: abs(upright.normal[n]))
    i, j = (n for n in range(3) if n != k)
    n, d, o = copy.normal, copy.direction, copy.origin
    lean = sum(n[m] * d[m] for m in range(3))
    points = []
    for a in (lo[i], hi[i]):
        for b in (lo[j], hi[j]):
            p = [0.0, 0.0, 0.0]
            p[i], p[j], p[k] = a, b, upright.origin[k]
            q = motion.point((p[0], p[1], p[2]))
            t = sum(n[m] * (o[m] - q[m]) for m in range(3)) / lean
            points.append([q[m] + t * d[m] for m in range(3)])
    least, most = (tuple(f(p[m] for p in points) for m in range(3)) for f in (min, max))
    return least, most


#: The faces round a round body's end that what stands on it may hang over (``_joint``).
_AROUND = frozenset({"side", "bore"})


def _flush_sides(box: Box, face: Face | None) -> set[str]:
    """The sides of a box-like item standing on a rectangular face that lie in the planes of the face's edges; round a
    side, in the plane of an end of it (a post on a rod's side, level with the rod's end: a fuzz's)."""
    if isinstance(face, SideFace) and face.local is None and face.half is None:
        k = "xyz".index(face.axis)
        ends = ("-", box.lo[k], face.start[k]), ("+", box.hi[k], face.start[k] + face.length)
        return {sign + face.axis for sign, side, end in ends if abs(side - end) <= 1e-9}
    if not isinstance(face, FlatFace) or face.shape != "rect":
        return set()
    found: set[str] = set()
    for i, axis in enumerate(face.axes):
        k = "xyz".index(axis)
        for sign, side, edge in (("+", box.hi[k], face.centre[k] + face.half[i]),
                                 ("-", box.lo[k], face.centre[k] - face.half[i])):  # fmt: skip
            if abs(side - edge) <= 1e-9:
                found.add(sign + axis)
    return found


def _ends(copy: Instance) -> tuple[str, ...]:
    up = _rises(copy)
    return (up, opposite(up), "+end", "-end")


def _base(copy: Instance) -> str:
    return opposite(_rises(copy))

"""The plan: every item's constructions, in the order the part is made (docs/V2-stage4.md, 4.1).

:func:`plan` takes a confirmed spec; :func:`preview_plan` a draft's report,
for the preview. Each planned item has its constructions in a fixed order,
the first its definition's own (section 4) and the rest proven equal to it
(section 5). :meth:`Plan.written` replays every item's chosen construction
into a fresh chain and gives the document, which is a pure function of the
spec and the choice.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from forge_ir.v2 import DocumentV2
from forge_numeric import scalar as fs
from forge_spec.checks import SpecReport
from forge_spec.draft import Choice, EdgeSet, Item, On, Orientation, PartSpec, UpTo
from forge_spec.ends import ThroughNext, end_of
from forge_spec.geometry import BallFace, ConeFace, FlatFace, SideFace, rect
from forge_spec.lock import ConfirmedSpec
from forge_spec.outline import Point, Shape
from forge_spec.placement import Instance, Layout, placed_spec
from forge_spec.values import Value

from .curvedrims import CurvedFlares, curved_flares
from .edges import edge_reference, rounded_early
from .errors import GapError, PlanError
from .items.plan import PLAN
from .items.plan._tools import turn_of, turned_on
from .letters import letters_step
from .moved import moved_tools
from .regions import (
    Stretch,
    box_like,
    follows_a_rounding,
    joint_stretches,
    made_as_regions,
    on_flat,
    own_stretches,
    region_applies,
)
from .rims import Walls, flared_section, mouth_walls, rim_section
from .shells import hollow_tool
from .threads import thread_step
from .tools import (
    Context,
    clear_early,
    early_applies,
    unrounded,
)
from .write import (
    DATUMS,
    PLANE_AXES,
    Box,
    Chain,
    Done,
    Early,
    Vec,
    add,
    box_round,
    direction,
    length,
    num,
    point,
    ring_box,
    scale,
    turned_ring,
    unit,
)

__all__ = [
    "Construction",
    "Gap",
    "Plan",
    "PlannedItem",
    "Written",
    "plan",
    "preview_plan",
]


@dataclass(frozen=True)
class Construction:
    """One way to make an item: its steps, written into the chain, and the section that proves it equal to the first."""

    name: str
    proof: str
    write: Callable[[Chain], None]
    #: Whether its proof holds on the chain written so far (the definition's always does).
    applies: Callable[[Chain], bool] = field(default=lambda chain: True)
    #: What it asks of the chain before any item is written, when chosen (a rounding made early, 5.5).
    prepare: Callable[[Chain], None] | None = None
    #: Whether, its proof not holding on the chain written so far, it may be tried all the same once OpenCascade has
    #: refused every way whose proof does (5.13): what it makes is then the judge's alone to say.
    last: Callable[[Chain], bool] = field(default=lambda chain: False)
    #: The items it is made right after, before any made since (a rounding made sooner, 5.13); empty: in its own place.
    after: frozenset[str] = frozenset()
    #: Those made since that go there before it, each as it is made anyway (earlier roundings of the same edges' items).
    along: frozenset[str] = frozenset()


@dataclass(frozen=True)
class PlannedItem:
    key: str
    item: str
    kind: str
    constructions: tuple[Construction, ...]


@dataclass(frozen=True)
class Gap:
    """An item no construction is written for, and why; the run ends UNABLE for it."""

    item: str
    reason: str


@dataclass(frozen=True)
class Written:
    """One replay of the plan: the document, the planned item each step builds, the chain's names, and how each item was made."""

    document: DocumentV2
    owners: Mapping[str, str]
    chain: Chain
    #: Each planned item's construction as written, by index: the one chosen, else its first whose proof holds.
    made: Mapping[str, int] = field(default_factory=dict)
    #: The same, by name.
    made_by: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    """Every item's constructions, in the order the part is made, and the gaps."""

    name: str
    document_id: str
    spec_digest: str | None
    items: tuple[PlannedItem, ...]
    gaps: tuple[Gap, ...]
    #: The whole part turned (schema 1.12; frame.md, "The part turned"), the planner's own reading of the first body's
    #: orientation: each turn's axis and angle in degrees, in order, written after everything else as a ``transform``
    #: of the whole part about the origin; and the first body, whose the turns are.
    turns: tuple[tuple[tuple[float, float, float], float], ...] = ()
    turned_by: str = ""

    def planned(self, key: str) -> PlannedItem:
        for found in self.items:
            if found.key == key:
                return found
        raise KeyError(key)

    def chosen(self, choice: Mapping[str, int], key: str) -> Construction:
        """The construction ``choice`` names for a planned item, its first where it names none.

        What is written for an item ``choice`` names none for is its first
        construction whose proof holds (:meth:`written`): the first itself,
        but for a hole into a round side whose carrying doesn't hold.
        """
        planned = self.planned(key)
        index = choice.get(key, 0)
        if not 0 <= index < len(planned.constructions):
            raise PlanError(f"it has no construction {index}", item=planned.item)
        return planned.constructions[index]

    def _replay(
        self, choice: Mapping[str, int], until: str | None = None
    ) -> tuple[Chain, dict[str, int]]:
        """The chain with each item's construction written, up to (not including) ``until``, and which each was.

        An item ``choice`` names is made by that construction, whose proof
        must hold on the part made so far; any other by its first whose proof
        holds there. That is its definition's, but for a hole into a round
        side from outside, whose carried construction goes first where its
        proof holds and its definition's where it doesn't (section 5;
        generated part 4,935: a hole through a tube hung in a closed hollow,
        no air proven clear past it).
        """
        chain = Chain()
        made: dict[str, int] = {}
        order: list[PlannedItem] = []
        for planned in self.items:
            chosen = self.chosen(choice, planned.key)
            if chosen.prepare is not None:
                chosen.prepare(chain)
            # One made sooner goes right after the last of the items it is of, and their earlier roundings before it.
            at = 1 + max(n for n, p in enumerate(order) if p.item in chosen.after) if chosen.after else len(order)
            first = [p for p in order[at:] if p.item in chosen.along]
            order = [*order[:at], *first, planned, *(p for p in order[at:] if p not in first)]
        for planned in order:
            if planned.key == until:
                return chain, made
            if planned.key in choice:
                index = choice[planned.key]
                construction = self.chosen(choice, planned.key)
                if not (construction.applies(chain) or construction.last(chain)):
                    raise PlanError(f"its construction {construction.name!r} doesn't apply here",
                                    item=planned.item)  # fmt: skip
            else:
                index = _first_holding(planned, chain)
                construction = planned.constructions[index]
            made[planned.key] = index
            chain.planning = planned.key
            construction.write(chain)
        if until is not None:
            raise KeyError(until)
        if self.turns and chain.head is not None:  # the whole part, made as drafted, then turned (schema 1.12)
            chain.planning = self.items[0].key
            for k, (way, degrees) in enumerate(self.turns):
                chain.head = chain.step(f"{self.turned_by}.part_turned.{k}", "transform", {
                    "rotate_axis": direction(way), "rotate_angle": {"magnitude": num(degrees), "unit": "deg"},
                    "rotate_origin": point((0.0, 0.0, 0.0))}, item=self.turned_by, inputs=(chain.head,))  # fmt: skip
                chain.parts.append(chain.head)
        return chain, made

    def written(self, choice: Mapping[str, int] | None = None) -> Written:
        """The document with each planned item's chosen construction (by default its first whose proof holds)."""
        chain, made = self._replay(choice or {})
        document = chain.document(document_id=self.document_id, name=self.name)
        names = {
            planned.key: planned.constructions[made[planned.key]].name
            for planned in self.items
        }
        return Written(document, dict(chain.owners), chain, made, names)

    def document(self, choice: Mapping[str, int] | None = None) -> DocumentV2:
        return self.written(choice).document

    def upright(self) -> Plan:
        """The plan of the part as drafted, not turned (schema 1.12): its items as they are, without the whole part's
        turns after them; what the second kernel is held to (forge_occ.agreement), as the judge asks each view moved
        back."""
        return replace(self, turns=(), turned_by="")

    def applying(self, choice: Mapping[str, int], key: str) -> list[int]:
        """Every construction of a planned item whose proof holds on the part made so far with ``choice``, in order."""
        planned = self.planned(key)
        chain, _ = self._replay(choice, until=key)
        return [
            index
            for index, construction in enumerate(planned.constructions)
            if construction.applies(chain)
        ]

    def last_ways(self, choice: Mapping[str, int], key: str) -> list[int]:
        """The constructions of a planned item whose proof doesn't hold on the part made so far with ``choice``, and that
        may be tried all the same as a last resort (5.13), in order."""
        planned = self.planned(key)
        chain, _ = self._replay({k: v for k, v in choice.items() if k != key}, until=key)
        return [index for index, construction in enumerate(planned.constructions)
                if not construction.applies(chain) and construction.last(chain)]  # fmt: skip

    def next_choice(self, choice: Mapping[str, int], key: str) -> int | None:
        """The next construction of a planned item, after the one it is made by with ``choice``, whose proof holds, or None."""
        holding = self.applying(choice, key)
        current = choice.get(key, holding[0] if holding else -1)
        return next((index for index in holding if index > current), None)


def _first_holding(planned: PlannedItem, chain: Chain) -> int:
    """A planned item's first construction whose proof holds on the part made so far."""
    for index, construction in enumerate(planned.constructions):
        if construction.applies(chain):
            return index
    raise PlanError("none of its constructions applies here", item=planned.item)


# ----------------------------------------------------------------------
# Constructions per kind
# ----------------------------------------------------------------------
def _tools(
    ctx: Context, item: Item, how: str
) -> Callable[[Chain, Instance], list[str]]:
    """One copy's tool pieces, made ``how``: as the definition makes it, carried into the air (5.2), sunk (5.3) or a dome cut (5.4)."""

    def made(chain: Chain, copy: Instance) -> list[str]:
        if copy.frame is not None:
            return moved_tools(chain, ctx, item, copy, how)
        pieces = PLAN[item.kind].tool(chain, ctx, item, copy, how)
        if chain.clearing == item.id:  # its seam cleared of what is on it (5.8): each piece turned about its axis
            turn = PLAN[item.kind].seam_turn(ctx, item, copy)
            if turn is not None:
                chain.seams[(item.id, copy.index)] = turn
                pieces = [chain.seamed(piece, (item.id, copy.index), item=item.id) for piece in pieces]
        return pieces

    def rounded(chain: Chain, copy: Instance) -> list[str]:
        pieces = made(chain, copy)
        if any(early.own for early in chain.early.get(item.id, [])):
            if len(pieces) != 1:
                raise PlanError("its tool is several pieces, none of them its own to round", item=item.id)
            return [rounded_early(chain, item, copy, pieces[0])]
        return pieces

    return rounded


def _made(ctx: Context, item: Item, how: str, *, one_by_one: bool, proof: str,
          applies: Callable[[Chain], bool] | None = None) -> Construction:  # fmt: skip
    """Every copy's tool, joined to or taken from the part in one step (4.2), or one copy at a time (5.1)."""
    copies = ctx.layout.instances.get(item.id, [])
    tools = _tools(ctx, item, how)
    taken = PLAN[item.kind].taken

    def write(chain: Chain) -> None:
        key = chain.planning
        if one_by_one:
            for copy in copies:
                found = tools(chain, copy)
                (chain.take if taken else chain.join)(
                    key, found, item=item.id, copy=copy.index
                )
            return
        found = [piece for copy in copies for piece in tools(chain, copy)]
        (chain.take if taken else chain.join)(key, found, item=item.id)

    name = how + (" one by one" if one_by_one else "")
    return Construction(name, proof, write, applies or (lambda chain: True))


def _item_constructions(ctx: Context, item: Item) -> tuple[Construction, ...]:
    """A body's, cut's or standing feature's constructions: its definition's first, then those proven equal (section 5).

    A hole into a round side from outside has the carried construction first
    (5.2): its definition's tool touches the side along a line at its mouth,
    which OpenCascade may refuse or cut wrong without a word; and a cut
    through the next face, whose definition's end touches the face it first
    comes out of (at a point, out of a face at a slant: generated part 4944,
    OpenCascade leaving a face across the hole's end without a word). Where
    carrying doesn't hold on the part made so far, its definition's is made
    instead (:meth:`Plan.written`). A hole's last is its definition's with
    its round tools turned about their axes (5.7).
    """
    several = len(ctx.layout.instances.get(item.id, [])) > 1
    found = [_made(ctx, item, "flush", one_by_one=False, proof="4.2")]
    other: tuple[str, str, Callable[[Chain], bool] | None] | None = PLAN[
        item.kind
    ].other_construction(ctx, item)
    if other is not None:
        found.append(
            _made(
                ctx, item, other[0], one_by_one=False, proof=other[1], applies=other[2]
            )
        )
    if several:
        found.append(_made(ctx, item, "flush", one_by_one=True, proof="5.1"))
        if other is not None:
            found.append(
                _made(
                    ctx,
                    item,
                    other[0],
                    one_by_one=True,
                    proof=f"5.1, {other[1]}",
                    applies=other[2],
                )
            )
    if PLAN[item.kind].into_round_side(ctx, item) or isinstance(end_of(item), ThroughNext):
        # Carried first, the definition's after: each pair of all at once and one by one swapped. Through the next face
        # too: its definition's end touches the face it first comes out of, by what that means.
        found = [found[i ^ 1] for i in range(len(found))]
    if PLAN[item.kind].goes_round_side or (PLAN[item.kind].round_section and _stands_round(ctx, item)) \
            or (PLAN[item.kind].flat_round and _cut_into_curved(ctx, item)):  # fmt: skip
        # A hole, or a round body standing round a side or on a cone's side (V2-stage4b-0c.md 3.5, revision 28, step
        # 4's fortieth part: a socket round a rod at 10.5 degrees, its union warned of a self-intersection), or a
        # pocket cut into a round side, a ball or a cone (its forty-fourth part: a fuzz's round pocket on each of four
        # balls round a tube, OpenCascade holding the part 1.05e-4 mm loosely): its definition's, its round tools
        # turned about their axes, last.
        definition = found[0] if found[0].name == "flush" else found[1]
        found.append(_turned(definition, PLAN[item.kind].turned_by(ctx, item)))
    poles = PLAN[item.kind].poles_on(ctx, item)
    if poles:
        # A ball or a dome with one round thing on its surface (a hole, a boss): made with its poles on it (5.8), the
        # two meeting along its own circles, before its poles out (a fuzz's hole right through a ball in a moved tube's
        # bore, OpenCascade holding the part 1.3e-4 mm loosely every way: V2-stage4b-0c.md 3.5, revision 28, step 4's
        # sixty-first part).
        found.append(_poled(item.id, poles, found[0] if found[0].name == "flush" else found[1]))
    if PLAN[item.kind].clears(ctx, item):
        # A rod, a boss or a tube with its seam cleared of what is on its side, a ball or a dome on a face with its
        # poles along its way out (5.8): its definition's, last.
        found.append(_cleared(item.id, found[0] if found[0].name == "flush" else found[1]))
    if not PLAN[item.kind].taken and any(
            c.host is not None and isinstance(face := ctx.face(c), SideFace) and not face.outward and face.wall > 0.0
            for c in ctx.layout.instances.get(item.id, [])):  # fmt: skip
        # What stands in a bore, cut by its side widened into its wall (5.11): its own side then lies off the bore's
        # (a fuzz's ball in a moved tube's bore, OpenCascade failing to intersect the two, every way).
        found.append(_widened(item.id, found[0] if found[0].name == "flush" else found[1]))
    if PLAN[item.kind].unturns(ctx, item):
        # A ball or a dome its definition makes turned, its seam and poles clear of what is on it (5.8): as
        # OpenCascade makes it, last, where a later item's refusal is how it was made (a fuzz's slots' rims bevelled on
        # a small ball: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-fourth part).
        found.append(_unturned(item.id, found[0] if found[0].name == "flush" else found[1]))
    hosts = {(c.host[0], c.host[1]) for c in ctx.layout.instances.get(item.id, [])
             if c.host is not None and isinstance(ctx.face(c), BallFace)}  # fmt: skip
    if hosts and not PLAN[item.kind].taken:  # what stands there (a cut's tools are its own)
        # On a ball whose seam is turned (standing round a side, or on a ball or a cone: forge_plan.seams), its tools
        # cut by that ball made as before (5.8): a generated part's rods on balls round a tube's side, the part made
        # two solids by their union with the ball turned, every way.
        definition = found[0] if found[0].name == "flush" else found[1]
        found.append(_unseamed(item.id, definition, hosts))
    if PLAN[item.kind].any_pole:
        # A ball or a dome with its poles somewhere else altogether (5.8), last of all: a hole through a dome 0.04 mm
        # off its pole, a ball at a block's corner turned 12 degrees, whose union warned (a fuzz's: V2-stage4b-0c.md
        # 3.5, revision 28, step 4's seventy-ninth part).
        definition = found[0] if found[0].name == "flush" else found[1]
        copies = [(item.id, c.index) for c in ctx.layout.instances.get(item.id, [])]
        for name, way in _ASKEW.items():
            elsewhere = _poled(item.id, dict.fromkeys(copies, way), definition)
            found.append(Construction(f"{definition.name} {name}", elsewhere.proof, elsewhere.write, elsewhere.applies))
    return tuple(found)


#: Where a ball's poles go when nothing better is known of (5.8): out of every way anything is likely to lie along.
_ASKEW: dict[str, Vec] = {name: scale(way, 1.0 / fs.hypot(*way))
                          for name, way in (("askew", (2.0, 3.0, 4.123)), ("aside", (1.5, -1.0, 0.507)))}  # fmt: skip


def _unseamed(item: str, made: Construction, hosts: set[tuple[str, int]]) -> Construction:
    """A construction with the item's tools cut by the ball they stand on made about its own axis, not turned as the
    ball is made (5.8): the same ball, its seam elsewhere. It applies where a ball it stands on is turned."""

    def write(chain: Chain) -> None:
        chain.unseamed = item
        try:
            made.write(chain)
        finally:
            chain.unseamed = None

    return Construction(f"{made.name} unseamed", f"{made.proof}, 5.8", write,
                        lambda chain: made.applies(chain) and any(key in chain.seams for key in hosts))  # fmt: skip


def _stands_round(ctx: Context, item: Item) -> bool:
    """Whether a copy of ``item`` stands round a round side, from its outside, or on a cone's side."""
    for copy in ctx.layout.instances.get(item.id, []):
        if copy.host is None:
            continue
        face = ctx.face(copy)
        if (isinstance(face, SideFace) and face.outward) or isinstance(face, ConeFace):
            return True
    return False


def _cut_into_curved(ctx: Context, item: Item) -> bool:
    """Whether a copy of ``item`` is cut into a round side, a ball's surface or a cone's side."""
    return any(copy.host is not None and isinstance(ctx.face(copy), (SideFace, BallFace, ConeFace))
               for copy in ctx.layout.instances.get(item.id, []))  # fmt: skip


def _turned(made: Construction, turn: tuple[float, float]) -> Construction:
    """A construction with every cylinder and cone it makes turned about its own axis by ``turn`` (its cosine and
    sine: a quarter turn, or an eighth from a round side; 5.7): the same tools, their seams elsewhere."""

    def write(chain: Chain) -> None:
        chain.turning = turn
        try:
            made.write(chain)
        finally:
            chain.turning = None

    return Construction(f"{made.name} turned", f"{made.proof}, 5.7", write, made.applies)


def _poled(item: str, poles: dict[tuple[str, int], Vec], made: Construction) -> Construction:
    """A construction with the item's ball (or dome) made with its poles on the one round thing on its surface (5.8):
    the same ball, turned about its centre; ``poles``, the way to it by copy (:meth:`poles_on`)."""

    def write(chain: Chain) -> None:
        chain.poling = poles
        try:
            made.write(chain)
        finally:
            chain.poling = None

    return Construction(f"{made.name} poled", f"{made.proof}, 5.8", write, made.applies)


def _widened(item: str, made: Construction) -> Construction:
    """A construction with what stands in a bore cut by the bore's side widened into its wall (5.11): the same part,
    the wall's material past it."""

    def write(chain: Chain) -> None:
        chain.widening = item
        try:
            made.write(chain)
        finally:
            chain.widening = None

    return Construction(f"{made.name} widened", f"{made.proof}, 5.11", write, made.applies)


def _cleared(item: str, made: Construction) -> Construction:
    """A construction with the item's round body made with its seam cleared of what is on it, a ball's or a dome's
    poles along its way out (5.8): the same set of points, turned about its axis or its centre."""

    def write(chain: Chain) -> None:
        chain.clearing = item
        try:
            made.write(chain)
        finally:
            chain.clearing = None

    return Construction(f"{made.name} cleared", f"{made.proof}, 5.8", write, made.applies)


def _unturned(item: str, made: Construction) -> Construction:
    """A construction with the item's ball made as OpenCascade makes it, its seam and poles not turned clear of what is
    on it (5.8): the same set of points."""

    def write(chain: Chain) -> None:
        chain.unturned = item
        try:
            made.write(chain)
        finally:
            chain.unturned = None

    return Construction(f"{made.name} unturned", f"{made.proof}, 5.8", write, made.applies)


def _rounding(ctx: Context, item: Item, part: str | None) -> Construction:
    """The definition's own: one fillet or chamfer of every edge it names, on the part made so far (4.7)."""
    bevel = PLAN[item.kind].bevel
    size_field = "size" if bevel else "radius"
    value = item.get(size_field)
    if not isinstance(value, Value):
        raise PlanError(f"its {size_field} is no size", item=item.id)
    mm = value.made_in("mm")
    items = {i.id: i for i in ctx.spec.items}

    def write(chain: Chain) -> None:
        if chain.head is None:
            raise PlanError("a rounding before any body", item=item.id)
        reference, named = edge_reference(chain, item, items=items, copies=ctx.layout.instances,
                                          shells=ctx.layout.shells, part=part, faces=ctx.layout.faces,
                                          layout=ctx.layout)  # fmt: skip
        op, name = ("chamfer", "distance") if bevel else ("fillet", "radius")
        step = chain.step(f"{chain.planning}.{op}", op, {name: length(mm), "edges": reference},
                          item=item.id, inputs=(chain.head,))  # fmt: skip
        chain.head = step
        for key, pairs in named.items():
            chain.rounded.setdefault(key, []).append(
                Done(step, bevel, mm, pairs, rounding=item.id)
            )
        for query in reference["queries"]:
            lo, hi = query["where"]["within"]
            chain.note(Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), item.id, -1))

    return Construction("on_the_part", "4.7", write)


def _sooner(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding made as its definition's, but sooner: right after the last of the items it is of, their earlier
    roundings before it, before what was made since buried its edges or ran into its round (a fuzz's boss on a dome, their joint
    rounded once a tube had covered all of it but a short arc in its bore: OpenCascade made no fillet of what was left).
    A last way only (5.13): what was made since may differ where it meets the round, which the judge alone says."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or part is not None:
        return None
    of = {edges.of} | ({edges.where_meets} if edges.where_meets else set())
    order = ctx.layout.order
    here, last = order.index(item.id), max(order.index(i) for i in of)
    # Not one also of something made later (a boss's joint with a pocket's floor, where the floor's edges are bevelled).
    made_by_then = {None, *order[:last + 1]}
    along = {other.id for other in ctx.spec.items if other.id in order[:here]
             and isinstance(edges_ := other.get("edges"), EdgeSet)
             and {edges_.of, edges_.where_meets} & of and {edges_.of, edges_.where_meets} <= made_by_then}  # fmt: skip
    if set(order[1 + last:here]) <= along:
        return None  # nothing was made since
    made = _rounding(ctx, item, part)
    return Construction("sooner", "5.13", made.write, lambda chain: False, last=lambda chain: True,
                        after=frozenset(of), along=frozenset(along))  # fmt: skip


def _in_two(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A joint's rounding made in two (5.10): round the foot first, then under where it hangs over the edge of a round
    face (a rod's end's rim, a tube's bore's), the corner below its underside; None where not offered. Where it
    hangs over none, it doesn't apply."""
    from forge_spec.placement import _covered

    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or edges.which != "joint" or part is not None:
        return None
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(value, Value):
        return None
    mm = value.made_in("mm")
    items = {i.id: i for i in ctx.spec.items}

    def over(standing: Item, host: str) -> bool:
        for copy in ctx.layout.instances.get(standing.id, []):
            face = ctx.face(copy) if copy.host is not None and copy.host[0] == host else None
            if isinstance(face, FlatFace) and face.shape != "rect" and copy.local is None:
                foot = _covered(standing, ctx.layout, face)
                if foot and not face.holds(foot, face.frame.on(copy.origin)):
                    return True
        return False

    target, meets = items.get(edges.of), items.get(edges.where_meets or "")
    if target is None or meets is None or not (over(target, meets.id) or over(meets, target.id)):
        return None  # it hangs over no round face's edge

    def found(chain: Chain) -> tuple[dict[str, Any], dict[tuple[str, int], frozenset[frozenset[str]]],
                                     list[dict[str, Any]]]:  # fmt: skip
        under: list[dict[str, Any]] = []
        reference, named = edge_reference(chain, item, items=items, copies=ctx.layout.instances,
                                          shells=ctx.layout.shells, part=part, faces=ctx.layout.faces,
                                          layout=ctx.layout, under=under)  # fmt: skip
        return reference, named, under

    def applies(chain: Chain) -> bool:
        if chain.head is None:
            return False
        try:
            return bool(found(chain)[2])
        except PlanError:
            return False

    def write(chain: Chain) -> None:
        if chain.head is None:
            raise PlanError("a rounding before any body", item=item.id)
        reference, named, under = found(chain)
        if not under:
            raise PlanError("it hangs over no round face's edge", item=item.id)
        op, name = ("chamfer", "distance") if bevel else ("fillet", "radius")
        steps = []
        for suffix, queries in (("", reference["queries"]), (".under", under)):
            step = chain.step(f"{chain.planning}.{op}{suffix}", op,
                              {name: length(mm), "edges": {**reference, "queries": queries}},
                              item=item.id, inputs=(chain.head,))  # fmt: skip
            chain.head = step
            steps.append(step)
        for key, pairs in named.items():
            chain.rounded.setdefault(key, []).append(Done(steps[0], bevel, mm, pairs, rounding=item.id))
        for query in (*reference["queries"], *under):
            lo, hi = query["where"]["within"]
            chain.note(Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), item.id, -1))

    return Construction("in_two", "5.10", write, applies)


def _early(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding of a box-like item's vertical edges made early, on its own tool before it is joined (5.5); None where not offered."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or edges.which != "vertical" or part == "after":
        return None
    target = ctx.items.get(edges.of)
    # A hollowed body's, where they are made before its hollow, which follows them (a fuzz's sealed box, its bottom
    # edges rounded 2 mm and then its vertical ones 6.33: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth
    # part).
    if target is None or (target.id in ctx.layout.shells and part != "before"):
        return None
    if not PLAN[target.kind].box_like(target):
        return None
    copies = ctx.layout.instances.get(target.id, [])
    # Round a side, on a ball or on a cone (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-first part), its tool's
    # vertical edges rounded from as deep as its foot is carried: below the surface it stands on, what the rounding
    # takes there is that surface's item's, whose own box early_applies leaves out (``beside``).
    beside: dict[int, tuple[str, int]] = {}
    for copy in copies:
        face = ctx.face(copy) if copy.host is not None else None
        if isinstance(face, (SideFace, BallFace, ConeFace)) and copy.host is not None:
            beside[copy.index] = (copy.host[0], copy.host[1])
        elif face is not None and not isinstance(face, FlatFace):
            return None
    if any(copy.direction is not None for copy in copies):
        return None  # leaning: its tool is made leaned, its long edges rounded on the part (generated part 596)
    if any(isinstance(face, FlatFace) and turned_on(ctx.layout, target, face) is not None
           for face in (ctx.face(copy.local or copy) for copy in copies if copy.host is not None)):  # fmt: skip
        # Turned in its face's plane: its tool is made turned, which takes no rounding early (V2-stage4b-0c.md 3.5,
        # revision 28, step 4's fifty-fifth part: generated part 312's post turned 154.5 degrees, its vertical edges
        # rounded, planned with a construction its tool refuses to write).
        return None
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(value, Value):
        return None
    mm = value.made_in("mm")

    def prepare(chain: Chain) -> None:
        chain.early.setdefault(target.id, []).append(
            Early(item.id, "vertical", bevel, mm)
        )

    def write(chain: Chain) -> None:
        for copy in copies:
            if (item.id, copy.index) not in chain.made_early:
                raise PlanError(
                    f"its rounding of {target.id}#{copy.index} wasn't made early",
                    item=item.id,
                )
            chain.note(
                next(
                    b
                    for b in chain.added
                    if (b.item, b.copy) == (target.id, copy.index)
                )
            )

    return Construction(
        "early",
        "5.5",
        write,
        lambda chain: early_applies(chain, target, copies, mm, item.id, beside),
        prepare,
        lambda chain: unrounded(chain, target, copies, edges.which, item.id),
    )


def _rim_turned(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding (a bevel) of a round cut's rim on a flat face or a ball's surface, its section turned round the cut's
    axis and taken from the part (5.14); None where not offered: any other cut's, or it doesn't fit there. Where what
    was added near it but its host's comes by the ring, it would take from that too: a last way only (5.13)."""
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(edges, EdgeSet) or edges.which != "top" or not isinstance(value, Value):
        return None
    target = ctx.items.get(edges.of)
    if target is None or not PLAN[target.kind].rimmed_cut or target.get("start") is not None:
        return None
    sections = []
    for copy in ctx.layout.instances.get(target.id, []):
        face, mouth = ctx.face(copy), PLAN[target.kind].round_mouth(ctx, target, copy)
        if mouth is None or copy.direction is not None or not isinstance(face, (FlatFace, BallFace)):
            return None
        radius, wall, long = mouth
        ball = face.radius if isinstance(face, BallFace) else None
        found = rim_section(radius, wall, min(long, 1e6), value.made_in("mm"), bevel, ball)
        if found is None:
            return None
        sections.append((copy, found))

    def write(chain: Chain) -> None:
        chain.take(chain.planning, [turned_ring(chain, f"{chain.planning}.{copy.index}", copy, points, item.id)
                                    for copy, points in sections], item=item.id)  # fmt: skip

    def clear(chain: Chain) -> bool:
        # A bevel on a ball is made no other way that is the definition's (:func:`_balls_rim`): first, even where some
        # other item's box comes by the ring's (its own round it, leaning, is far wider than it): its judge says.
        return _balls_rim(ctx, item) or not any(
            ring_box(copy, points, item.id).meets(b) for copy, points in sections for b in chain.added
            if copy.host is None or (b.item, b.copy) != copy.host[:2])  # fmt: skip

    return Construction("rim_turned", "5.14", write, clear, last=lambda chain: True) if sections else None


def _rim_flared(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding (a bevel) of the rim of a cut whose corners are sharp, on a flat face, taken from the part in one: its
    mouth's walls by twos (one by itself where none is across from it), each two's section pushed along them, where all
    are (5.14); None where not offered: any other cut's, one leaning or moved, one whose mouth isn't convex, or it
    doesn't fit there. A last way where something added comes by it, as :func:`_rim_turned`."""
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(edges, EdgeSet) or edges.which != "top" or not isinstance(value, Value):
        return None
    target, size = ctx.items.get(edges.of), value.made_in("mm")
    if target is None or not PLAN[target.kind].rimmed_cut or target.get("start") is not None:
        return None
    mouths = []
    for copy in ctx.layout.instances.get(target.id, []):
        face, mouth = ctx.face(copy), PLAN[target.kind].sharp_mouth(ctx, target, copy)
        if mouth is None or not isinstance(face, FlatFace) or face.turn != 0.0 or mouth[1] <= size or any(
                x is not None for x in (copy.direction, copy.frame, copy.local)):  # fmt: skip
            return None
        walls = mouth_walls(mouth[0], size)
        if walls is None:
            return None
        mouths.append((copy, face, mouth[0].box(), walls))

    def box(copy: Instance, face: FlatFace, round_it: tuple[Point, Point]) -> Box:
        up = unit(face.normal)
        lo, hi = [min(-size * c, 0.05 * c) for c in up], [max(-size * c, 0.05 * c) for c in up]
        for n, a in enumerate(face.axes):
            k = "xyz".index(a)
            lo[k], hi[k] = round_it[0][n] - size, round_it[1][n] + size
        o = copy.origin
        return Box((o[0] + lo[0], o[1] + lo[1], o[2] + lo[2]), (o[0] + hi[0], o[1] + hi[1], o[2] + hi[2]), item.id, -1)

    def write(chain: Chain) -> None:
        tools = []
        for copy, face, round_it, walls in mouths:
            flares = [_flare(chain, item, copy, face, two, size, bevel, f"{chain.planning}.{copy.index}.{n}")
                      for n, two in enumerate(walls)]  # fmt: skip
            made = flares[0]  # one after another: OpenCascade's own of several keeps what is in the first and any other
            for n, flare in enumerate(flares[1:]):
                key = f"{chain.planning}.{copy.index}.flared" + (f".{n}" if n < len(flares) - 2 else "")
                made = chain.boolean(key, "intersect", [made, flare], item=item.id)
            tools.append(made)
            chain.note(box(copy, face, round_it))
        chain.take(chain.planning, tools, item=item.id)

    def clear(chain: Chain) -> bool:
        return not any(box(copy, face, round_it).meets(b) for copy, face, round_it, _ in mouths for b in chain.added
                       if copy.host is None or (b.item, b.copy) != copy.host[:2])  # fmt: skip

    return Construction("rim_flared", "5.14", write, clear, last=lambda chain: True) if mouths else None


def _curved_rim_flared(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """As :func:`_rim_flared`, of the rim of a cut whose corners are sharp on a ball's surface or a rod's side
    (:mod:`forge_plan.curvedrims`): its walls' mouths, two by two, each turned about the ball's centre or the rod's axis,
    or pushed along the rod, taken from the part where all are; None where not offered."""
    from forge_spec.items.solve import SOLVE
    from forge_spec.placement import curved_named, cut_depth, turned_outline

    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(edges, EdgeSet) or edges.which != "top" or not isinstance(value, Value):
        return None
    target, size = ctx.items.get(edges.of), value.made_in("mm")
    if target is None or not PLAN[target.kind].rimmed_cut or target.get("start") is not None \
            or target.id in ctx.layout.diameters:  # fmt: skip
        return None
    mouths = []
    for copy in ctx.layout.instances.get(target.id, []):
        face, n = ctx.face(copy), copy.normal
        if copy.direction is not None:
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
        mouths.append((copy, add(copy.origin, n, -face.radius), e1, e2, wide, found))

    def box(copy: Instance, centre: Vec, wide: float, found: CurvedFlares) -> Box:
        spread = [wide * math.sqrt(max(1.0 - c * c, 0.0)) for c in copy.normal]
        lo, hi = box_round([add(centre, copy.normal, found.begin), add(centre, copy.normal, found.end)])
        return Box((lo[0] - spread[0], lo[1] - spread[1], lo[2] - spread[2]),
                   (hi[0] + spread[0], hi[1] + spread[1], hi[2] + spread[2]), item.id, -1)  # fmt: skip

    def write(chain: Chain) -> None:
        tools = []
        for copy, centre, e1, e2, wide, found in mouths:
            key = f"{chain.planning}.{copy.index}"
            made = ""
            if not found.pushed:  # on a ball: the side its mouth is on, over the lowest of its rounds
                made = chain.cylinder(f"{key}.over", add(centre, copy.normal, found.begin), copy.normal,
                                      4.0 * (wide + size), found.end - found.begin, item=item.id)  # fmt: skip
            for k, (two, points) in enumerate((*found.turned, *found.pushed)):
                way = add(scale(e1, two.normal[0]), scale(e2, two.normal[1]), 1.0)
                if k < len(found.turned):
                    flare = _turned_flare(chain, f"{key}.{k}", centre, copy.normal, way, points, item.id)
                else:
                    flare = _pushed_flare(chain, f"{key}.{k}", centre, copy.normal, way, two.run, points, item.id)
                if made:
                    flare = chain.boolean(f"{key}.flared.{k}", "intersect", [made, flare], item=item.id)
                made = flare
            tools.append(made)
            chain.note(box(copy, centre, wide, found))
        chain.take(chain.planning, tools, item=item.id)

    def clear(chain: Chain) -> bool:
        return not any(box(copy, centre, wide, found).meets(b) for copy, centre, _, _, wide, found in mouths
                       for b in chain.added if copy.host is None or (b.item, b.copy) != copy.host[:2])  # fmt: skip

    return Construction("rim_flared", "5.14", write, clear, last=lambda chain: True) if mouths else None


def _turned_flare(chain: Chain, key: str, centre: Vec, out: Vec, way: Vec, points: Sequence[Sequence[float]],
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


def _pushed_flare(chain: Chain, key: str, centre: Vec, out: Vec, way: Vec, run: tuple[float, float],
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


def _balls_rim(ctx: Context, item: Item) -> bool:
    """Whether a rounding is a bevel of a cut's rim on a ball's surface: the definitions' goes its size round along the
    ball, where OpenCascade's chamfer goes it straight across (0.0004 mm less of 1 mm, on a ball 20 mm across)."""
    edges = item.get("edges")
    return PLAN[item.kind].bevel and isinstance(edges, EdgeSet) and edges.which == "top" and any(
        isinstance(ctx.face(copy), BallFace) for copy in ctx.layout.instances.get(edges.of, ()) if copy.host is not None)  # fmt: skip


def _on_its_tool(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding of an item's own edges made early by a fillet's own step on its finished tool, before it is joined
    (5.5): any kind's, turned, leaning or standing on a curved face; its far end's edges and those along it, or, a body
    at its own place, any of its edge sets. None where not offered."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or edges.which == "joint" or part is not None:
        return None
    target = ctx.items.get(edges.of)
    if target is None or target.id in ctx.layout.shells:
        return None
    copies = ctx.layout.instances.get(target.id, [])
    # A cut's floor's edge: its tool's own, rounded, leaves its corner filled; the same where the corner is material
    # before the cut and no other cut reaches it, which isn't worked out: a last resort (5.13).
    floor = PLAN[target.kind].rimmed_cut
    if floor and (edges.which != "bottom" or not PLAN[target.kind].floored):
        return None
    if not floor and edges.which not in ("vertical", "top") and any(copy.host is not None for copy in copies):
        return None  # its base is joined: only where it overhangs does it have an edge
    beside: dict[int, tuple[str, int]] = {}
    for copy in copies:
        face = ctx.face(copy) if copy.host is not None else None
        if isinstance(face, (SideFace, BallFace, ConeFace)) and copy.host is not None:
            beside[copy.index] = (copy.host[0], copy.host[1])
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(value, Value):
        return None
    mm = value.made_in("mm")
    # An outline's edges along it are its corners: rounded in its outline, not by a fillet's step.
    outline = edges.which == "vertical" and PLAN[target.kind].outline_corners

    def prepare(chain: Chain) -> None:
        chain.early.setdefault(target.id, []).append(Early(item.id, edges.which, bevel, mm, own=not outline))

    def write(chain: Chain) -> None:
        for copy in copies:
            if (item.id, copy.index) not in chain.made_early:
                raise PlanError(f"its rounding of {target.id}#{copy.index} wasn't made early", item=item.id)
            boxes = chain.cut if floor else chain.added
            chain.note(next(b for b in boxes if (b.item, b.copy) == (target.id, copy.index)))

    return Construction("in_its_outline" if outline else "on_its_tool", "5.5", write,
                        lambda chain: not floor and clear_early(chain, target, copies, edges.which, item.id, beside,
                                                                (mm, bevel) if outline else None), prepare,
                        lambda chain: unrounded(chain, target, copies, edges.which, item.id))  # fmt: skip


def _round_its_foot(face: Any, standing: Item, copy: Instance, size: float) -> FlatFace | None:
    """A flat face of any outline (a rod's or a tube's end, an extrusion's) on which a box-like item stands with room for
    its joint's rounding along all its sides, as a rectangular one far wider than it (:func:`joint_stretches`): none of
    the face's edges are near its regions. None where it hasn't."""
    if not isinstance(face, FlatFace) or face.axes != copy.face_axes:
        return None
    halves, _ = PLAN[standing.kind].section(standing, face.axes)
    h1, h2 = halves[face.axes[0]], halves[face.axes[1]]
    if not face.holds((rect(h1 + size, h2), rect(h1, h2 + size)), face.frame.on(copy.origin)):
        return None
    return replace(face, shape="rect", centre=copy.origin, half=(1e6, 1e6), profile=None)


def _regions(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding made as its regions (5.6): of a box-like item's own edges, or of the joint of one standing on a rectangular face; None where not offered."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or part is not None:
        return None
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(value, Value):
        return None
    size = value.made_in("mm")
    target = ctx.items.get(edges.of)
    if target is None:
        return None
    instances = ctx.layout.instances
    if any(copy.direction is not None for copy in instances.get(target.id, ())):
        return None  # leaning: its regions aren't the box round it; rounded on the part
    hollowed = set(ctx.layout.shells)
    pairs: list[tuple[Instance, FlatFace | None]] = []
    if edges.which == "joint":
        meets = ctx.items.get(edges.where_meets or "")
        if meets is None:
            return None
        standing = next((s for s, h in ((target, meets), (meets, target))
                         if any(c.host is not None and c.host[0] == h.id for c in instances.get(s.id, ()))), None)  # fmt: skip
        if (
            standing is None
            or not box_like(standing)
            or {standing.id, meets.id, target.id} & hollowed
            or any(copy.direction is not None for copy in instances.get(standing.id, ()))
        ):
            return None
        host_id = meets.id if standing is target else target.id
        for copy in instances.get(standing.id, []):
            if copy.host is None or copy.host[0] != host_id:
                continue
            face = on_flat(ctx.face(copy)) or _round_its_foot(ctx.face(copy), standing, copy, size)
            if face is None:
                return None
            pairs.append((copy, face))
        target = standing
    else:
        if not box_like(target) or target.id in hollowed:
            return None
        for copy in instances.get(target.id, []):
            if copy.host is not None and not isinstance(ctx.face(copy), FlatFace):
                return None
            pairs.append((copy, None))
    if not pairs:
        return None
    turn = turn_of(target)
    if (turn is not None and min(abs(turn[0]), abs(turn[1])) > 0.0) or any(copy.frame is not None for copy, _ in pairs):
        # Turned in its face's plane (but by quarter turns), or moved with what it is on: its edges aren't those of the
        # box round it, which its regions run along (a fuzz's rib turned 45 degrees, its edges rounded so, and held by
        # the judge: V2-stage4b-0c.md 3.5, revision 28, step 4's seventy-eighth part).
        return None
    which = edges.which
    owner = target

    def stretches(chain: Chain) -> dict[tuple[str, int], list[Stretch]]:
        found: dict[tuple[str, int], list[Stretch]] = {}
        for copy, face in pairs:
            key = (owner.id, copy.index)
            if face is not None:
                found[key] = joint_stretches(chain, owner, copy, face)
            else:
                found[key] = own_stretches(chain, owner, copy, which)
        return found

    def applies(chain: Chain) -> bool:
        found = stretches(chain)
        for copy, face in pairs:
            if face is None and follows_a_rounding(chain, owner, copy, which):
                return False
            host = (
                (copy.host[0], copy.host[1])
                if face is not None and copy.host is not None
                else None
            )
            if not region_applies(
                chain,
                found[(owner.id, copy.index)],
                size,
                own=(owner.id, copy.index),
                host=host,
            ):
                return False
        return True

    def write(chain: Chain) -> None:
        made_as_regions(chain, item, chain.planning, stretches(chain), size, bevel)

    def last(chain: Chain) -> bool:
        # Where another tool comes by a region (a tube standing round a bevelled block's corners, inside all its edges),
        # it is the definition's all the same if each edge is there all along it, which only its judge can say (5.13).
        return not any(face is None and follows_a_rounding(chain, owner, copy, which) for copy, face in pairs)

    return Construction("regions", "5.6", write, applies, last=last)


def _turned_bevel(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A bevel of a ball's joint with the flat face it stands on, or of a dome's rim, made as its section turned round
    the ball's axis, joined to the part or taken from it (5.9); None where not offered: a dome moved with what it
    stands on (its rim; a joint is turned where it is), or made after its hollow but a dome's rim open at its flat face (``part``), or where what is on it
    comes within the bevel's band (the kind's ``bevel_section``), which the ring would run into. Made before its
    hollow, as on one not hollowed."""
    edges, value = item.get("edges"), item.get("size")
    if not PLAN[item.kind].bevel or not isinstance(edges, EdgeSet) or not isinstance(value, Value):
        return None
    size = value.made_in("mm")
    instances = ctx.layout.instances
    target = ctx.items.get(edges.of)
    if target is None:
        return None
    joint = edges.which == "joint"
    if joint:
        meets = ctx.items.get(edges.where_meets or "")
        if meets is None:
            return None
        standing = next((s for s, h in ((target, meets), (meets, target))
                         if any(c.host is not None and c.host[0] == h.id for c in instances.get(s.id, ()))), None)  # fmt: skip
        if standing is None:
            return None
        host_id = meets.id if standing is target else target.id
        copies = [c for c in instances.get(standing.id, []) if c.host is not None and c.host[0] == host_id]
    else:
        standing, copies = target, [c for c in instances.get(target.id, []) if c.host is None]
    hollowed = standing.id in ctx.layout.shells
    if not copies or hollowed != (part is not None):
        return None
    sections = []
    for copy in copies:
        # A joint moved with what its ball stands on is turned about its own axis there (OpenCascade's own bevel, its
        # leg round the ball a chord, isn't the definition's: a fuzz's ball on the end of a turned outline standing on
        # a ball); a rim moved so isn't made so.
        if copy.direction is not None or (not joint and (copy.frame is not None or copy.local is not None)):
            return None
        if joint and not isinstance(ctx.face(copy), FlatFace):
            return None
        found = PLAN[standing.kind].bevel_section(ctx, standing, copy, size, joint, part == "after")
        if found is None:
            return None
        sections.append((copy, found))

    def write(chain: Chain) -> None:
        tools = []
        for (copy, rings), points, ring in ((s, points, k) for s in sections for k, points in enumerate(s[1])):
            key = f"{chain.planning}.{copy.index}" + (f".{ring}" if len(rings) > 1 else "")
            tools.append(turned_ring(chain, key, copy, points, item.id))
        (chain.join if joint else chain.take)(chain.planning, tools, item=item.id)
        if not joint and part == "before":
            for copy, _ in sections:
                chain.turned_rims[(standing.id, copy.index)] = size

    return Construction("turned", "5.9", write)


def _turned_rim(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding (a bevel) of a turned outline's end's rims made as its section turned round its axis and taken from the
    part (5.12); None where not offered: its side straight there (4.7's is what the definitions say), or
    leaning, or something else where the ring runs (the kind's ``rim_sections``). One moved with what it stands on is
    turned about its own axis there."""
    edges = item.get("edges")
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(edges, EdgeSet) or edges.which == "joint" or not isinstance(value, Value) or part is not None:
        return None
    target = ctx.items.get(edges.of)
    copies = ctx.layout.instances.get(edges.of, [])
    if target is None or not copies:
        return None
    sections = []
    for copy in copies:
        if copy.direction is not None:
            return None
        found = PLAN[target.kind].rim_sections(ctx, target, copy, edges.which, value.made_in("mm"), bevel)
        if found is None:
            return None
        sections += [(copy, k, points) for k, points in enumerate(found)]

    def write(chain: Chain) -> None:
        tools = []
        for copy, ring, points in sections:
            tools.append(turned_ring(chain, f"{chain.planning}.{copy.index}.{ring}", copy, points, item.id))
        chain.take(chain.planning, tools, item=item.id)

    return Construction("turned", "5.12", write)


def _turned_early(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A bevel of a dome's rim, or a rounding of a turned outline's, made as its section turned round its axis, as
    :func:`_turned_bevel`'s and :func:`_turned_rim`'s, but taken from the body's own tool before anything is joined to
    it or cut from it (5.9, 5.12): where another body lies over some of the rim, the round runs up to it, as the
    definitions say of an edge that ends there, and no ring runs into it. A fuzz's dome with a block beside it, over a
    third of its rim, the rim bevelled by OpenCascade with its leg round the ball a chord (V2-stage4b-0c.md 3.5,
    revision 28, step 4's seventy-eighth part)."""
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if (not isinstance(edges, EdgeSet) or edges.which == "joint" or not isinstance(value, Value) or part is not None
            or edges.of in ctx.layout.shells):  # fmt: skip
        return None
    size = value.made_in("mm")
    target = ctx.items.get(edges.of)
    copies = ctx.layout.instances.get(edges.of, [])
    if target is None or not copies:
        return None
    rings: set[tuple[tuple[tuple[float, ...], ...], ...]] = set()
    for copy in copies:
        if copy.host is not None or copy.direction is not None:
            return None
        entry = PLAN[target.kind]
        here = copy.local or copy  # a turned body's tool is made upright, its rings taken from it so, then turned
        found: Sequence[Sequence[Sequence[float]]] | None = (
            entry.bevel_section(ctx, target, here, size, False, clear=False) if bevel else None)  # fmt: skip
        found = found or entry.rim_sections(ctx, target, here, edges.which, size, bevel, clear=False)
        if found is None:
            return None
        rings.add(tuple(tuple(tuple(p) for p in points) for points in found))
    if len(rings) != 1:
        return None

    def prepare(chain: Chain) -> None:
        chain.early.setdefault(target.id, []).append(Early(item.id, edges.which, bevel, size, next(iter(rings))))

    def write(chain: Chain) -> None:
        for copy in copies:
            if (item.id, copy.index) not in chain.made_early:
                raise PlanError(f"its bevel of {target.id}#{copy.index} wasn't made early", item=item.id)
            chain.note(next(b for b in chain.added if (b.item, b.copy) == (target.id, copy.index)))

    return Construction("turned early", "5.9", write, prepare=prepare)


def _end(item: Item) -> str | None:
    value = item.get("end")
    return value.value if isinstance(value, Choice) else None


def _shell(ctx: Context, item: Item) -> Construction:
    """The hollow of each copy of its body, taken from the part made so far (4.8)."""
    of = item.get("of")
    body = next((i for i in ctx.spec.items if i.id == of), None)
    if body is None:
        raise PlanError(f"it hollows {of!r}, which the spec hasn't", item=item.id)

    def write(chain: Chain) -> None:
        tools = [hollow_tool(chain, item, body, copy, ctx.layout.cavities.get((body.id, copy.index)))
                 for copy in ctx.layout.instances.get(body.id, [])]  # fmt: skip
        chain.take(chain.planning, tools, item=item.id)

    return Construction("hollow", "4.8", write)


def _letters(ctx: Context, item: Item) -> Construction:
    """Every copy's letters, engraved into or embossed on the part made so far: a ``text`` step each (7.1)."""

    def write(chain: Chain) -> None:
        for copy in ctx.layout.instances.get(item.id, []):
            letters_step(chain, ctx, item, copy)
            assert chain.head is not None
            chain.parts.append(chain.head)  # a letter standing over a cut is no part of it (8)

    return Construction("letters", "7.1", write)


def _thread(ctx: Context, item: Item) -> Construction:
    """The thread on every copy of its rod, cut into the part made so far: a ``thread`` step each (7.2)."""

    def write(chain: Chain) -> None:
        for copy in ctx.layout.instances.get(str(item.get("of")), []):
            thread_step(chain, ctx, item, copy)
            assert chain.head is not None
            chain.parts.append(chain.head)

    return Construction("thread", "7.2", write)


def _constructions(
    ctx: Context, item: Item, part: str | None
) -> tuple[Construction, ...]:
    entry = PLAN[item.kind]
    if entry.made_into_tools:
        return _item_constructions(ctx, item)
    if entry.rounding:
        turned = (_turned_bevel(ctx, item, part) or _turned_rim(ctx, item, part)
                  or _turned_early(ctx, item, part))  # fmt: skip
        rim = _rim_turned(ctx, item, part)
        if turned is None and rim is not None and _balls_rim(ctx, item):
            turned, rim = rim, None
        others = (_early(ctx, item, part) or _on_its_tool(ctx, item, part), _regions(ctx, item, part),
                  _in_two(ctx, item, part), rim, _rim_flared(ctx, item, part), _curved_rim_flared(ctx, item, part), _sooner(ctx, item, part))  # fmt: skip
        edges = item.get("edges")
        target = ctx.items.get(edges.of) if isinstance(edges, EdgeSet) and edges.which == "vertical" else None
        if target is not None and others[0] is not None and PLAN[target.kind].round_corners(target):
            # An arc runs into a corner of its outline: in its outline first, exactly (5.5).
            return (others[0], _rounding(ctx, item, part), *(c for c in others[1:] if c is not None))
        return (*([turned] if turned is not None else []), _rounding(ctx, item, part),
                *(c for c in others if c is not None))  # fmt: skip
    if entry.hollows:
        return (_shell(ctx, item),)
    if entry.lettered:
        return (_letters(ctx, item),)
    if entry.threads:
        return (_thread(ctx, item),)
    raise GapError(f"a {item.kind} isn't compiled yet", item=item.id)


# ----------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------
def _parts(spec: PartSpec, layout: Layout) -> list[tuple[str, str, str | None]]:
    """Each item in the order the part is made, as (key, item, part).

    A rounding of a hollowed body made in two places (frame.md, "The
    order") is two planned items: its edges bordering no open face before
    the hollow (``"before"``), those bordering one after it (``"after"``).
    """
    position = {item_id: n for n, item_id in enumerate(layout.order)}
    seen: dict[str, int] = {}
    found: list[tuple[str, str, str | None]] = []
    items = {item.id: item for item in spec.items}
    for item_id in layout.order:
        seen[item_id] = seen.get(item_id, 0) + 1
        item = items[item_id]
        part: str | None = None
        edges = item.get("edges")
        target = getattr(edges, "of", None)
        if (
            PLAN[item.kind].rounding
            and target in layout.shells
            and getattr(edges, "which", "") != "joint"
        ):
            shell = layout.shells[target].id
            twice = layout.order.count(item_id) == 2
            if twice:
                part = "before" if seen[item_id] == 1 else "after"
            else:
                part = "before" if position[item_id] < position[shell] else "after"
        key = item_id if part is None else f"{item_id}-{part}"
        found.append((key, item_id, part))
    return found


def _plan(
    spec: PartSpec, layout: Layout, *, digest: str | None, gaps: tuple[Gap, ...] = ()
) -> Plan:
    spec = placed_spec(spec, layout)  # each item as placed: along its face's axes as the part names them, turned with it
    items = {item.id: item for item in spec.items}
    ctx = Context(spec, layout)
    skipped = {gap.item: gap.reason for gap in gaps}
    planned: list[PlannedItem] = []
    trial = Chain()
    for key, item_id, part in _parts(spec, layout):
        if item_id in skipped:
            continue
        item = items[item_id]
        # Written once now: an item no construction can be written for is a gap (4.9), and so is
        # one that depends on a gap; any other refusal is the compiler's to report.
        trial.planning = key
        try:
            candidate = PlannedItem(
                key, item_id, item.kind, _constructions(ctx, item, part)
            )
            # One made early asks it of its body before that is written: tried here, the next, made after it, stands
            # for it.
            next(c for c in candidate.constructions if c.prepare is None).write(trial)
        except GapError as why:
            skipped[item_id] = why.message
            continue
        except PlanError as why:
            if skipped and _depends_on(item) & set(skipped):
                skipped[item_id] = (
                    f"it depends on {sorted(_depends_on(item) & set(skipped))[0]}, which isn't built"
                )
                continue
            raise PlanError(why.message, item=why.item or item_id, at=why.at) from None
        planned.append(candidate)
    found = tuple(Gap(item, reason) for item, reason in skipped.items())
    turns, turned_by = _turns(spec)
    return Plan(spec.name, (digest or "draft")[:16], digest, tuple(planned), found, turns, turned_by)


def _turns(spec: PartSpec) -> tuple[tuple[tuple[tuple[float, float, float], float], ...], str]:
    """The first body's orientation, as the planner writes it: each turn's axis (a unit vector along the part's axis it
    names) and its angle in degrees, in order; and the first body's id. None where the part isn't turned."""
    for item in spec.items:  # the first body's, which has no at (a body at its own place turns itself alone)
        orientation = item.get("orientation")
        if isinstance(orientation, Orientation) and item.get("at") is None:
            return tuple((unit(turn.about.value), turn.angle.made_in("deg")) for turn in orientation.turns), item.id
    return (), ""


def plan(confirmed: ConfirmedSpec) -> Plan:
    """The plan of a confirmed spec: locked, its layout settled, every item determinate but its gaps."""
    confirmed.check()
    layout = confirmed.layout
    if layout.issues:
        first = layout.issues[0]
        raise PlanError(f"the layout has an issue left: {first.message}", at=first.at)
    gaps = tuple(Gap(item.id, "a region is designed later, by the construction agent (stage 5)")
                 for item in confirmed.spec.items if not PLAN[item.kind].planned)  # fmt: skip
    return _plan(confirmed.spec, layout, digest=confirmed.digest, gaps=gaps)


def preview_plan(report: SpecReport) -> Plan:
    """A draft's plan, for the preview: an item with an issue, and all that depends on it, is a gap."""
    if report.spec is None or report.layout is None:
        raise PlanError("the draft has no spec or layout to preview")
    spec, layout = report.spec, report.layout
    gaps: dict[str, str] = {}
    for item in spec.items:
        if not PLAN[item.kind].planned:
            gaps[item.id] = "a region is designed later"
        elif item.id in layout.unplaced:
            gaps[item.id] = "not placed"
    for problem in report.problems:
        index = _item_index(problem.at)
        if index is not None and index < len(spec.items):
            gaps.setdefault(spec.items[index].id, problem.message)
    changed = True
    while (
        changed
    ):  # what stands on, is cut into, rounds, hollows or threads a gap is one too
        changed = False
        for item in spec.items:
            if item.id in gaps:
                continue
            # In name order, as _plan's reason: a set's own order is the hash seed's (V2-stage4b-0b.md, 6.1).
            for depends in sorted(_depends_on(item)):
                if depends in gaps:
                    gaps[item.id] = f"it depends on {depends}, which can't be previewed"
                    changed = True
                    break
    return _plan(
        spec, layout, digest=None, gaps=tuple(Gap(i, why) for i, why in gaps.items())
    )


def _item_index(at: str) -> int | None:
    parts = at.strip("/").split("/")
    if len(parts) >= 2 and parts[0] == "items" and parts[1].isdigit():
        return int(parts[1])
    return None


def _depends_on(item: Item) -> set[str]:
    found: set[str] = set()
    on = item.get("on")
    if isinstance(on, On):
        found.add(on.item)
    of = item.get("of")
    if isinstance(of, str):
        found.add(of)
    edges = item.get("edges")
    for name in ("of", "where_meets"):
        value = getattr(edges, name, None)
        if isinstance(value, str):
            found.add(value)
    place = item.get("place")
    concentric = getattr(place, "concentric", None)
    if isinstance(concentric, str):
        found.add(concentric)
    depth = item.get("depth")
    if isinstance(depth, UpTo):  # a cut up to a face goes as deep as that face is (item 2b's first step)
        found.add(depth.face.item)
    return found

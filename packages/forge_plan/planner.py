"""The plan: every item's constructions, in the order the part is made (docs/V2-stage4.md, 4.1).

:func:`plan` takes a confirmed spec; :func:`preview_plan` a draft's report,
for the preview. Each planned item has its constructions in a fixed order,
the first its definition's own (section 4) and the rest proven equal to it
(section 5). :meth:`Plan.written` replays every item's chosen construction
into a fresh chain and gives the document, which is a pure function of the
spec and the choice.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from forge_ir.v2 import DocumentV2
from forge_numeric import scalar as fs
from forge_spec.checks import SpecReport
from forge_spec.draft import (
    Choice,
    EdgeRule,
    EdgeSet,
    Item,
    On,
    Orientation,
    PartSpec,
    UpTo,
)
from forge_spec.edge_names import by_corners
from forge_spec.ends import ThroughNext, end_of
from forge_spec.geometry import BallFace, ConeFace, FlatFace, SideFace, rect
from forge_spec.lock import ConfirmedSpec
from forge_spec.placement import Instance, Layout, placed_spec
from forge_spec.values import Value

from .edges import (
    edge_reference,
    outline_corners,
    rounded_early,
    ruled_groups,
    runs,
    whole_sets,
)
from .errors import GapError, PlanError
from .items.plan import PLAN
from .items.plan._tools import turn_of, turned_on
from .jointcuts import joint_flares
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
from .rimcuts import balls_rim, floor_cut, rim_cut
from .shells import hollow_tool
from .threads import thread_step
from .tools import (
    Context,
    clear_early,
    early_applies,
    unrounded,
)
from .write import (
    Box,
    Chain,
    Done,
    Early,
    Ref,
    Vec,
    direction,
    length,
    num,
    point,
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
    #: The items it is made after, they and it before all else (a rounding made first of all, 5.13); empty: not so.
    first: frozenset[str] = frozenset()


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
            if chosen.first:
                # What is cut into the part before one of those is joined leaves that one's material be.
                for n, p in enumerate(order):
                    late = tuple(q.item for q in order[n + 1 :] if q.item in chosen.first and not PLAN[q.kind].taken)
                    if p.item not in chosen.first and late:
                        chain.spared[p.key] = late
                order = [*(p for p in order if p.item in chosen.first), planned,
                         *(p for p in order if p.item not in chosen.first)]  # fmt: skip
                continue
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
                if not construction.applies(chain):
                    if not construction.last(chain):
                        raise PlanError(f"its construction {construction.name!r} doesn't apply here",
                                        item=planned.item)  # fmt: skip
                    chain.unproven.add(planned.key)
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
        pieces = finished(chain, copy, made(chain, copy))
        chain.own_tools[(item.id, copy.index)] = tuple(pieces)
        return pieces

    def finished(chain: Chain, copy: Instance, pieces: list[str]) -> list[str]:
        if any(early.own for early in chain.early.get(item.id, [])):
            if len(pieces) != 1:
                raise PlanError("its tool is several pieces, none of them its own to round", item=item.id)
            pieces = [rounded_early(chain, item, copy, pieces[0])]
        for early in chain.early.get(item.id, []):
            if early.rim is not None:  # what its rim's rounding takes, joined to what it takes itself (5.14)
                planning, chain.planning = chain.planning, early.rounding  # refused, it is the rounding's
                key = f"{early.rounding}.{copy.index}"
                pieces = [chain.boolean(f"{key}.early", "union", [*pieces, early.rim[copy.index](chain, key)],
                                        item=early.rounding)]  # fmt: skip
                chain.planning = planning
                chain.made_early.add((early.rounding, copy.index))
            if early.floor is not None:  # what its floor's rounding leaves in the corner, taken from it (5.14)
                planning, chain.planning = chain.planning, early.rounding
                key = f"{early.rounding}.{copy.index}"
                pieces = [chain.boolean(f"{key}.early", "subtract", [*pieces, early.floor[copy.index](chain, key)],
                                        item=early.rounding)]  # fmt: skip
                chain.planning = planning
                chain.made_early.add((early.rounding, copy.index))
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
            or (PLAN[item.kind].flat_round and (_cut_into_curved(ctx, item) or any(
                PLAN[item.kind].round_mouth(ctx, item, copy) for copy in ctx.layout.instances.get(item.id, [])))):  # fmt: skip
        # A hole, or a round body standing round a side or on a cone's side (V2-stage4b-0c.md 3.5, revision 28, step
        # 4's fortieth part: a socket round a rod at 10.5 degrees, its union warned of a self-intersection), or a
        # pocket cut into a round side, a ball or a cone (its forty-fourth part: a fuzz's round pocket on each of four
        # balls round a tube, OpenCascade holding the part 1.05e-4 mm loosely), or a round pocket in any face (its
        # eighty-fourth: one in a pocket's floor in a moved tube's side, a shell left open): its definition's, its round
        # tools turned about their axes, last.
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
        edges = item.get("edges")
        assert isinstance(edges, EdgeSet)
        corners = outline_corners(items[edges.of], edges.which)
        for key, pairs in named.items():
            chain.rounded.setdefault(key, []).append(
                Done(step, bevel, mm, pairs, rounding=item.id, corners=corners)
            )
        for query in reference["queries"]:
            lo, hi = query["where"]["within"]
            chain.note(Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), item.id, -1))

    return Construction("on_the_part", "4.7", write)


def _runs(ctx: Context, edges: EdgeSet) -> frozenset[str]:
    """Where the edges a rounding names are, on the item it rounds (:func:`~forge_plan.edges.runs`)."""
    return runs(edges.which, ctx.layout.instances.get(edges.of, ()))


def _by_rule(item: Item, how: str = "") -> Construction:
    """A rounding of the edges its rule comes to (schema 1.18; edges.md, "Edges by a rule"): one fillet or chamfer of them
    all on the part made so far; or one after another, by ``how`` (:func:`~.edges.ruled_groups`): of each group of them
    that meets none of the others ("apart": the same, as no round of one reaches another's), or of those that turn one
    way, then of the rest ("outside", "inside": how they meet at a corner is its zone's)."""
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(value, Value):
        raise PlanError("a rounding has a size", item=item.id)
    mm = value.made_in("mm")
    op, name = ("chamfer", "distance") if bevel else ("fillet", "radius")

    def write(chain: Chain) -> None:
        if chain.head is None:
            raise PlanError("a rounding before any body", item=item.id)
        steps = []
        for n, queries in enumerate(ruled_groups(chain, item, how)):
            step = chain.step(f"{chain.planning}.{op}{n if how else ''}", op,
                              {name: length(mm), "edges": {"queries": queries, "at_least": 1}},
                              item=item.id, inputs=(chain.head,))  # fmt: skip
            chain.head = step
            steps.append(Ref(step, "bevel" if bevel else "round"))
            for query in queries:
                lo, hi = query["where"]["within"]
                chain.note(Box((lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2]), item.id, -1))
        chain.rounded.setdefault((item.id, 0), []).append(
            Done(steps[0].step, bevel, mm, frozenset(), tuple(steps), rounding=item.id))  # fmt: skip

    named = {"": "by_its_rule", "apart": "by_its_rule, apart"}.get(how, f"by_its_rule, {how} first")
    return Construction(named, "4.7", write, lambda chain: not how or len(ruled_groups(chain, item, how)) > 1)


def _sooner(ctx: Context, item: Item, part: str | None, ends: bool = True, joint: bool = True) -> Construction | None:
    """A rounding made as its definition's, but sooner: right after the last of the items it is of, their earlier
    roundings before it, before what was made since buried its edges or ran into its round (a fuzz's boss on a dome, their joint
    rounded once a tube had covered all of it but a short arc in its bore: OpenCascade made no fillet of what was left).
    A last way only (5.13): what was made since may differ where it meets the round, which the judge alone says.

    Not after its ``ends``: before the roundings of the ends' edges of the item whose vertical ones it rounds, too, which
    then run round its rounds: made first, each left its corner's mitre running smoothly on into the vertical edge there,
    and no kernel rounds the one without the other (a fuzz's post on a ball, its top's edges rounded 0.1 mm, its joint
    bevelled, then its vertical ones rounded; the definitions leave how those meet to the corners' zones: 4.7). Or not
    after its ``joint``'s, whose rounds leave the same mitres at its foot, but after its ends' (a fuzz's post on a ball,
    its joint rounded 5.6 mm, its top bevelled 10 mm, which leaves nothing of its upright edges' bevels made first); so
    all its edges at once, its upright ones among them (a box on a cone's side, its joint rounded, then every edge
    bevelled: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-fourth part). A joint's, neither: before the roundings
    of the upright edges that come down to it (such a box's, bevelled first, the joint's bevel held only loosely)."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or part is not None or not (
            (ends and joint) or (edges.which == "joint" if not (ends or joint) else edges.which != "joint" and (
                (places := _runs(ctx, edges)) == {"along"} or ("along" in places and ends)))):  # fmt: skip
        return None
    of = {edges.of} | ({edges.where_meets} if edges.where_meets else set())
    order = ctx.layout.order
    here, last = order.index(item.id), max(order.index(i) for i in of)
    # Not one also of something made later (a boss's joint with a pocket's floor, where the floor's edges are bevelled).
    made_by_then = {None, *order[:last + 1]}
    along = {other.id for other in ctx.spec.items if other.id in order[:here]
             and isinstance(edges_ := other.get("edges"), EdgeSet)
             and {edges_.of, edges_.where_meets} & of and {edges_.of, edges_.where_meets} <= made_by_then}  # fmt: skip
    if not (ends and joint):
        def those(edges_: EdgeSet) -> bool:
            if joint or not ends:
                return edges_.which != "joint" and ("along" in _runs(ctx, edges_)) == (not joint)
            return edges_.which == "joint"

        last_made = {other.id for other in ctx.spec.items if other.id in along
                     and isinstance(edges_ := other.get("edges"), EdgeSet)
                     and edges_.of in (of if not (ends or joint) else {edges.of}) and those(edges_)}  # fmt: skip
        if not last_made:
            return None
        along -= last_made
    elif set(order[1 + last:here]) <= along:
        return None  # nothing was made since
    made = _rounding(ctx, item, part)
    name = "sooner" if ends and joint else "before its ends" if joint else "before its joint" if ends else "before its edges"
    return Construction(name, "5.13", made.write, lambda chain: False, last=lambda chain: True,
                        after=frozenset(of), along=frozenset(along))  # fmt: skip


def _sooner_after_hollow(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """What a rounding of a hollowed body's upright edges makes after the hollow, round its open faces, made before the
    roundings of its ends' edges there, as :func:`_sooner` does of a body that isn't hollowed (a fuzz's block, its bottom's
    edges rounded, hollowed open at the bottom and a side, its upright ones then rounded as much). A last way only."""
    edges = item.get("edges")
    if part != "after" or not isinstance(edges, EdgeSet) or edges.which == "joint" or _runs(ctx, edges) != {"along"}:
        return None
    shell = ctx.layout.shells[edges.of].id
    order = ctx.layout.order
    here = max(n for n, item_id in enumerate(order) if item_id == item.id)
    since = order[order.index(shell) + 1 : here]
    others = {i: e for i in since if isinstance(e := ctx.items[i].get("edges"), EdgeSet) and edges.of in (e.of, e.where_meets)}
    along = frozenset(i for i, e in others.items() if e.which == "joint" or "along" in _runs(ctx, e))
    if len(along) == len(others):
        return None
    made = _rounding(ctx, item, part)
    return Construction("before its ends", "5.13", made.write, lambda chain: False, last=lambda chain: True,
                        after=frozenset({shell}), along=along)  # fmt: skip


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


def _by_what_it_takes(ctx: Context, item: Item, part: str | None, beside: bool = False,
                      alone: bool = False) -> Construction | None:  # fmt: skip
    """A rounding of a body's own edges as what it takes away (5.15): made on the body's own tool, and what that loses
    taken from the part. Where another body comes through the corner rounded, no kernel's fillet runs through it, and the
    definitions take what of it lies in the corner, no more (a fuzz's rod through a dome's side, down into the round of
    its rim). A last way only: where another covers some of the edge itself, that stretch isn't rounded.

    ``beside``: less what the other bodies joined there are: where they bury some of the edge, nothing of theirs is
    taken, and the round ends at their sides (a fuzz's tube in a block as wide as it, its base's rim bevelled where it
    comes out of the block's sides: OpenCascade ran no bevel up to them).

    ``alone``: of its own tool without the earlier roundings of it that were made on the part: what they took is gone
    already, and where one's ends meet this one's the definitions leave the corner open (a post on a ball, its joint
    rounded 7.2 mm, its top bevelled, then its upright edges rounded 1: V2-stage4b-0c.md 3.5, revision 28, step 4's
    eighty-fourth part). Last of all."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or edges.which == "joint" or part is not None:
        return None
    target = ctx.items.get(edges.of)
    if target is None or target.id in ctx.layout.shells or PLAN[target.kind].rimmed_cut:
        return None
    copies = ctx.layout.instances.get(target.id, [])
    if "foot" in _runs(ctx, edges) and any(copy.host is not None for copy in copies):
        return None  # its base is joined: only where it overhangs does it have an edge
    bevel = PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    if not isinstance(value, Value):
        return None
    mm = value.made_in("mm")

    def write(chain: Chain) -> None:
        tools = []
        for copy in copies:
            key = (target.id, copy.index)
            pieces = chain.own_tools.get(key, ())
            if len(pieces) != 1 or (item.id, copy.index) in chain.made_early:
                raise PlanError("its tool is several pieces, none of them its own to round", item=item.id)
            less = rounded_early(chain, target, copy, pieces[0], Early(item.id, edges.which, bevel, mm, own=True))
            taken = chain.boolean(f"{item.id}.{copy.index}.taken", "subtract", [pieces[0], less], item=item.id)
            others = by_it(chain, key) if beside else []
            if others:
                taken = chain.boolean(f"{item.id}.{copy.index}.beside", "subtract", [taken, *others], item=item.id)
            tools.append(taken)
            chain.own_tools[key] = (less,)
            chain.note(next(b for b in chain.added if (b.item, b.copy) == key))
        chain.take(chain.planning, tools, item=item.id)

    def by_it(chain: Chain, key: tuple[str, int]) -> list[str]:
        """The tools of the other bodies joined whose boxes meet a copy's."""
        mine = next((b for b in chain.added if (b.item, b.copy) == key), None)
        return [] if mine is None else [tool for b in chain.added if (b.item, b.copy) != key and b.meets(mine)
                                        for tool in chain.own_tools.get((b.item, b.copy), ())]  # fmt: skip

    def holds(chain: Chain) -> bool:
        if beside and not any(by_it(chain, (target.id, copy.index)) for copy in copies):
            return False
        # Its own tool with every earlier rounding of it: one made on the part isn't in it (a fuzz's block, its top edges
        # bevelled, then its upright ones, then its bottom ones so, of a tool the others weren't made on).
        missing = False
        for copy in copies:
            pieces = chain.own_tools.get((target.id, copy.index), ())
            done = {made.step for made in chain.rounded.get((target.id, copy.index), ())}
            missing = missing or (len(pieces) == 1 and not done <= chain.made_of(pieces[0]))
        return missing == alone and unrounded(chain, target, copies, edges.which, item.id)

    return Construction("what_it_takes" + (" beside" if beside else " alone" if alone else ""), "5.15", write, lambda chain: False,
                        last=holds)  # fmt: skip


def _first_of_all(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding made as its definition's, but on nothing but what it is of and what that stands on (their earlier
    roundings before it), all else made after: a body made before them may bury some of its edges, and no kernel makes a
    round that runs into it (a fuzz's rod on a dome, their joint bevelled where a second dome covers some of it). A last
    way only, as :func:`_sooner` is, where that comes to nothing else."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or part is not None:
        return None
    order, items = ctx.layout.order, {i.id: i for i in ctx.spec.items}
    here = order.index(item.id)
    first = {edges.of} | ({edges.where_meets} if edges.where_meets else set())
    last = max(order.index(i) for i in first)
    while True:  # what those stand on, or are cut into; on a hollow's wall, the hollow too
        hosts = {copy.host for i in first for copy in ctx.layout.instances.get(i, ()) if copy.host is not None}
        on = {host[0] for host in hosts} - first
        on |= {ctx.layout.shells[host[0]].id for host in hosts if host[2].startswith("inner ")} - first
        if not on:
            break
        first |= on
    for other in order[:here]:
        edges_ = items[other].get("edges")
        if isinstance(edges_, EdgeSet) and {edges_.of, *([edges_.where_meets] if edges_.where_meets else [])} <= first:
            first.add(other)
    if set(order[:last]) <= first:
        return None  # nothing else was made before them
    made = _rounding(ctx, item, part)
    return Construction("first of all", "5.13", made.write, lambda chain: False, last=lambda chain: True,
                        first=frozenset(first))  # fmt: skip


def _early(ctx: Context, item: Item, part: str | None) -> Construction | None:
    """A rounding of a box-like item's vertical edges (or of some, named one by one) made early, on its own tool before it
    is joined (5.5); None where not offered."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or edges.which == "joint" or part == "after" or _runs(ctx, edges) != {"along"}:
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
            Early(item.id, edges.which, bevel, mm)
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
        lambda chain: early_applies(chain, target, copies, edges.which, mm, item.id, beside),
        prepare,
        lambda chain: unrounded(chain, target, copies, edges.which, item.id),
    )


def _on_its_tool(ctx: Context, item: Item, part: str | None, only: str | None = None) -> Construction | None:
    """A rounding of an item's own edges made early by a fillet's own step on its finished tool, before it is joined
    (5.5): any kind's, turned, leaning or standing on a curved face; its far end's edges and those along it, or, a body
    at its own place, any of its edge sets. None where not offered.

    ``only``: of both ends' edges, one end's (``top``, ``bottom``), the other's buried in another body and no edges of
    the part (a fuzz's rod, its foot in a ball, both its ends bevelled 12.85 mm of 13.33: OpenCascade made no bevel of
    the one that is there on the part): a last way, which the judge alone says holds (5.13)."""
    edges = item.get("edges")
    if not isinstance(edges, EdgeSet) or edges.which == "joint" or part is not None:
        return None
    if only is not None:
        if edges.which != "both":
            return None
        edges = replace(edges, which=only)
    target = ctx.items.get(edges.of)
    if target is None or target.id in ctx.layout.shells:
        return None
    copies = ctx.layout.instances.get(target.id, [])
    # A cut's floor's edge: its tool's own, rounded, leaves its corner filled; the same where the corner is material
    # before the cut and no other cut reaches it, which isn't worked out: a last resort (5.13).
    floor = PLAN[target.kind].rimmed_cut
    if floor and (edges.which != "bottom" or not PLAN[target.kind].floored):
        return None
    if not floor and "foot" in _runs(ctx, edges) and any(copy.host is not None for copy in copies):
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
    outline = (edges.which == "vertical" or by_corners(edges.which)) and PLAN[target.kind].outline_corners

    def prepare(chain: Chain) -> None:
        chain.early.setdefault(target.id, []).append(Early(item.id, edges.which, bevel, mm, own=not outline))

    def write(chain: Chain) -> None:
        for copy in copies:
            if (item.id, copy.index) not in chain.made_early:
                raise PlanError(f"its rounding of {target.id}#{copy.index} wasn't made early", item=item.id)
            boxes = chain.cut if floor else chain.added
            chain.note(next(b for b in boxes if (b.item, b.copy) == (target.id, copy.index)))

    name = "in_its_outline" if outline else "on_its_tool" if only is None else f"on_its_tool, {only}"
    return Construction(name, "5.5", write,
                        lambda chain: only is None and not floor and clear_early(chain, target, copies, edges.which, item.id, beside,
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
            or PLAN[(meets if standing is target else target).kind].taken  # on a pocket's floor: all round it is the cut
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


def _floor_turned(ctx: Context, item: Item) -> Construction | None:
    """A rounding (a bevel) of a round cut's floor's edge as what it leaves in the corner, turned round the cut's axis
    and taken from the cut's own tool (5.14, 5.5; :func:`~forge_plan.rimcuts.floor_cut`): a last way only (5.13), as a
    floor's rounded on its tool by OpenCascade is (:func:`_on_its_tool`)."""
    floor = floor_cut(ctx, item)
    if floor is None:
        return None
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    assert isinstance(edges, EdgeSet) and isinstance(value, Value)
    size, target = value.made_in("mm"), ctx.items[floor.of]
    copies = [m.copy for m in floor.mouths]

    def prepare(chain: Chain) -> None:
        chain.early.setdefault(floor.of, []).append(
            Early(item.id, edges.which, bevel, size, floor={m.copy.index: m.tool for m in floor.mouths}))  # fmt: skip

    def write(chain: Chain) -> None:
        for mouth in floor.mouths:
            if (item.id, mouth.copy.index) not in chain.made_early:
                raise PlanError(f"its rounding of {floor.of}#{mouth.copy.index} wasn't made early", item=item.id)
            chain.note(mouth.box)

    return Construction(floor.name, "5.14, 5.5", write, lambda chain: False, prepare,
                        lambda chain: unrounded(chain, target, copies, edges.which, item.id))  # fmt: skip


def _joint_flared(ctx: Context, item: Item) -> Construction | None:
    """A bevel of the joint of what stands with sharp corners on a ball or on a rod's side, made of its walls' own
    sections and joined to the part (5.16; :mod:`forge_plan.jointcuts`): where anything but the two comes by its foot,
    a last way only (5.13), for of a cut there it fills what the bevel does."""
    found = joint_flares(ctx, item)
    if found is None:
        return None
    standing, host, feet = found

    def write(chain: Chain) -> None:
        for foot in feet:
            chain.note(foot.box)
        tools = [foot.tool(chain, f"{chain.planning}.{foot.copy.index}", item.id) for foot in feet]
        chain.join(chain.planning, tools, item=item.id)

    def alone(chain: Chain) -> bool:
        return not any(foot.box.meets(box) for foot in feet for key, boxes in chain.boxes.items()
                       if key not in (standing.id, host.id, item.id) for box in boxes)  # fmt: skip

    return Construction("flared", "5.16", write, alone, last=lambda chain: True)


def _rims(ctx: Context, item: Item) -> list[Construction]:
    """A rounding (a bevel) of a cut's rim made as what it takes (5.14; :mod:`forge_plan.rimcuts`): taken from the part;
    joined to the cut's own tool, before that is taken (5.5); and taken one copy's after another (5.1). Where what was
    added near it but its host's comes by it, it would take from that too: each a last way only (5.13)."""
    rim = rim_cut(ctx, item)
    if rim is None:
        return []
    edges, bevel = item.get("edges"), PLAN[item.kind].bevel
    value = item.get("size" if bevel else "radius")
    assert isinstance(edges, EdgeSet) and isinstance(value, Value)
    size = value.made_in("mm")
    first = balls_rim(ctx, item)

    def write(chain: Chain) -> None:
        chain.take(chain.planning, rim.tools(chain), item=item.id)

    def one_by_one(chain: Chain) -> None:
        for n, tool in enumerate(rim.tools(chain)):
            chain.take(f"{chain.planning}.{n}", [tool], item=item.id)

    def clear(chain: Chain) -> bool:
        # A bevel on a ball is made no other way that is the definition's (balls_rim): first, even where some other
        # item's box comes by the ring's (its own round it, leaning, is far wider than it): its judge says.
        return first or rim.clear(chain)

    def prepare(chain: Chain) -> None:
        chain.early.setdefault(rim.of, []).append(
            Early(item.id, edges.which, bevel, size, rim={m.copy.index: m.tool for m in rim.mouths}))  # fmt: skip

    def early(chain: Chain) -> None:
        for mouth in rim.mouths:
            if (item.id, mouth.copy.index) not in chain.made_early:
                raise PlanError(f"its rounding of {rim.of}#{mouth.copy.index} wasn't made early", item=item.id)
            chain.note(mouth.box)

    copies = [m.copy for m in rim.mouths]
    target = ctx.items[rim.of]
    found = [Construction(rim.name, "5.14", write, clear, last=lambda chain: True),
             Construction(f"{rim.name} early", "5.14, 5.5", early, lambda chain: rim.alone(chain, item.id), prepare,
                          lambda chain: unrounded(chain, target, copies, edges.which, item.id))]  # fmt: skip
    if len(rim.mouths) > 1:
        # Four holes' rims round a ball, the holes crossing at its middle: OpenCascade took all at once in 20 to 50
        # seconds a try, and wrong.
        found.append(Construction(f"{rim.name} one by one", "5.14, 5.1", one_by_one, clear, last=lambda chain: True))
    return found


def _turned_bevel(ctx: Context, item: Item, part: str | None, crowded: bool = False) -> Construction | None:
    """A bevel of a ball's joint with the flat face it stands on, or of a dome's rim, made as its section turned round
    the ball's axis, joined to the part or taken from it (5.9); None where not offered: a dome moved with what it
    stands on (its rim; a joint is turned where it is), or made after its hollow but a dome's rim open at its flat face (``part``), or where what is on it
    comes within the bevel's band (the kind's ``bevel_section``), which the ring would run into: there, asked for as
    ``crowded``, a last way (5.13; a joint's ring, joined after a hole by a dome's foot, fills of it what the bevel
    does). Made before its hollow, as on one not hollowed."""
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
    sections, clear = [], True
    if crowded and part is not None:
        return None
    for copy in copies:
        # A joint moved with what its ball stands on is turned about its own axis there (OpenCascade's own bevel, its
        # leg round the ball a chord, isn't the definition's: a fuzz's ball on the end of a turned outline standing on
        # a ball); a rim moved so isn't made so.
        if copy.direction is not None or (not joint and (copy.frame is not None or copy.local is not None)):
            return None
        if joint and not isinstance(ctx.face(copy), FlatFace):
            return None
        found = PLAN[standing.kind].bevel_section(ctx, standing, copy, size, joint, part == "after")
        if found is None and crowded:
            found, clear = PLAN[standing.kind].bevel_section(ctx, standing, copy, size, joint, clear=False), False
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

    if crowded and clear:
        return None
    return Construction("turned", "5.9", write, lambda chain: clear, last=lambda chain: True)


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
    revision 28, step 4's seventy-eighth part). One standing on another has only its far end's rim made so, its near
    end's being its joint (a fuzz's turned outline under a dome, a cone beside it reaching over its bevelled rim)."""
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
        if (copy.host is not None and edges.which != "top") or copy.direction is not None:
            return None
        entry = PLAN[target.kind]
        here = copy.local or copy  # a turned body's tool is made upright, its rings taken from it so, then turned
        found: Sequence[Sequence[Sequence[float]]] | None = (
            entry.bevel_section(ctx, target, here, size, False, clear=False) if bevel and copy.host is None else None)  # fmt: skip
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
    if entry.rounding and isinstance(item.get("edges"), EdgeRule):
        return tuple(_by_rule(item, how) for how in ("", "outside", "inside", "apart"))
    if entry.rounding:
        turned = (_turned_bevel(ctx, item, part) or _turned_rim(ctx, item, part)
                  or _turned_early(ctx, item, part))  # fmt: skip
        rims = _rims(ctx, item)
        if turned is None and rims and balls_rim(ctx, item):
            turned, *rims = rims
        others = (_early(ctx, item, part) or _on_its_tool(ctx, item, part), _floor_turned(ctx, item), _regions(ctx, item, part),
                  _in_two(ctx, item, part), _joint_flared(ctx, item), *rims, _sooner(ctx, item, part),
                  *(_on_its_tool(ctx, item, part, only) for only in ("top", "bottom")),
                  _sooner(ctx, item, part, ends=False), _sooner_after_hollow(ctx, item, part), _sooner(ctx, item, part, joint=False),
                  _sooner(ctx, item, part, ends=False, joint=False), _first_of_all(ctx, item, part), _by_what_it_takes(ctx, item, part),
                  _by_what_it_takes(ctx, item, part, beside=True), _turned_bevel(ctx, item, part, crowded=True),
                  _by_what_it_takes(ctx, item, part, alone=True))  # fmt: skip
        edges = item.get("edges")
        target = ctx.items.get(edges.of) if isinstance(edges, EdgeSet) and (
            edges.which == "vertical" or by_corners(edges.which)) else None  # fmt: skip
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
    # Each item as placed: along its face's axes as the part names them, turned with it.
    spec = whole_sets(placed_spec(spec, layout), layout)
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

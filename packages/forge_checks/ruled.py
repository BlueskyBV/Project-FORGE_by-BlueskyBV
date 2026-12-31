"""Edges by a rule, as the judge reads it (edges.md, "Edges by a rule"; docs/V2-stage4b-0d2.md, 4).

A rounding may name its edges by a rule: every edge of the part, as it is when the rounding is made, that turns one way
and that each narrowing lets through. The preview finds what the rule comes to on the part it builds, and the person
confirms it. The judge asks the rule itself of the spec's own shape, nothing built (:mod:`.edges`), rounds what it comes
to there, and holds what was confirmed to it both ways.

Which item **made** a face is asked of the steps: a step's solid has its own surface where the face is. A shell's hollow
is its body's as well as its own; and where one item's face lies flush with another's and runs on into it, the two are
one face, made by both, as they are on the part.
"""

from __future__ import annotations

import functools
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from forge_numeric import scalar as fs
from forge_numeric import vector as fv
from forge_spec.draft import EdgeRule, FoundEdge, Item
from forge_spec.schema import DIRECTIONS, KINDS
from numpy.typing import NDArray

from . import rounds
from .csg import Node, bound, box, leaves
from .edges import Edge, Edges
from .edges import edges as edges_of
from .euler import NotToldError, _Flat, _Outline, _Ring, _Side, _Sphere, _Turned
from .items.oracle import ORACLE
from .items.place import PLACE
from .moved import upright
from .place import Copy, Face, FlatFace, Hollow, Placed, RoundBall, RoundSide, unit
from .shapes import FlatPatch, Patch, patches

if TYPE_CHECKING:
    from .oracle import Step

__all__ = ["OtherEdgeError", "Ruled", "Shape", "agrees", "chains", "ruled", "unsaid"]

Array = NDArray[Any]
Vec = tuple[float, float, float]

#: How far into a face from an edge's middle it is asked who made it, and how far off either side of it (mm).
_INTO, _OFF = 1e-4, 1e-6
#: Where two faces run on smoothly into each other, how far in the one is told from the other going on: the first that
#: tells of these, by how far off each its surface is asked (mm).
_FARTHER, _FINE = (1e-4, 1e-3, 1e-2, 0.1), 1e-8
#: Where on each piece of a solid's surface it is asked whether it is some of a face, as much of its length each way.
_WITHIN = np.array([0.17, 0.5, 0.83])
#: And how far from there it is asked too, as much of it.
_BESIDE = 0.013
#: Where none of these is, at so many places each way, and along a flat piece's edge, so far within it (mm).
_CLOSER, _BY_IT = 24, 1e-3
#: At how many places between two edges it is asked whether a face goes on from the one to the other.
_ACROSS = 40
#: And how many times the stretch another surface crosses that way in is halved.
_HALVED = 40
#: At how many places round a closed edge a face is looked across from.
_ROUND = 8
#: From how many places of each loop.
_LOOKS = 12
#: How near a face's own surface a place on it is (mm).
_ON = 1e-6
#: Two ways that differ by less than this (their cosine from 1) are one: an edge running on smoothly into another.
_ALONG = 1e-6
#: How near what was confirmed what the rule comes to must run (mm).
_NEAR = 1e-3


class OtherEdgeError(ValueError):
    """An edge a rule comes to that is neither straight nor round a circle, or whose faces aren't all round one line."""


@dataclass(frozen=True, eq=False)
class Ruled:
    """What a rule comes to: the shape's edges, and the numbers of those that are its own."""

    all: Edges
    mine: tuple[int, ...]

    def places(self) -> Array:
        """Places along its own edges, no farther apart than a millimetre."""
        found = [np.zeros((0, 3))]
        for k in self.mine:
            at = _places(self.all.edges[k].points, self.all.edges[k].closed)
            for a, b in pairwise(at):
                many = max(1, math.ceil(float(fv.norm(b - a))))
                found.append(a + (np.arange(many + 1) / many)[:, None] * (b - a))
        return np.concatenate(found)


@dataclass(frozen=True)
class _Seen:
    """One edge as a rule asks of it: its middle, the way it goes there, and by each face the way out of the material and
    the way into the face; and who made each."""

    at: Array
    way: Array
    out: tuple[Array, Array]
    into: tuple[Array, Array]
    by: tuple[Whose, Whose]


#: Whose a face is: items, each by which copy of it.
Whose = frozenset[tuple[str, int]]


class Made(NamedTuple):
    """One of the solids that made a shape: whether it was added or taken away, whose it is, and whether it only rounds
    another's edges."""

    node: Node
    adds: bool
    whose: Whose
    finish: bool = False


Steps = Sequence[Made]


@dataclass(frozen=True, eq=False)
class Shape:
    """The shape a rule is asked of: what is made so far by the spec's own definitions, nothing built."""

    items: Mapping[str, Item]
    placed: Placed
    #: Its solids, in order; and those without what has no edges of a rule's (letters), and that.
    solids: tuple[Made, ...]
    plain: tuple[Made, ...]
    lettered: tuple[Node, ...]
    #: Where it is known only within limits: where roundings meet, and all a thread's groove is within; and that last alone.
    zones: tuple[Node, ...]
    grooves: tuple[Node, ...]
    #: Whether something made since stands over letters: what they left open under it has edges of its own.
    covered: bool = False

    @classmethod
    def of(cls, steps: Iterable[Step], items: Mapping[str, Item], placed: Placed) -> Shape:
        steps = tuple(steps)
        fine = {i.id for i in items.values() if not KINDS[i.kind].ruled_edges}
        # What is only bounded (where roundings meet) as if they met in a mitre: which edges are there is asked of none.
        exact = [replace(step, node=step.drawn or step.node) for step in steps if step.form == "both"]
        bodies = {i.id: str(i.get("of")) for i in items.values() if ORACLE[i.kind].hollows}  # a hollow's faces: its body's too
        solids = tuple(Made(step.node, step.adds, frozenset((name, step.copy) for name in (step.item, bodies.get(step.item)) if name),
                            step.finish) for step in exact)  # fmt: skip
        loose = [step for step in steps if step.form != "both"]
        covered = any(step.item in fine and any(later.adds and _meet(box(step.node), box(later.node)) for later in exact[n + 1 :] if later.item not in fine)
                      for n, step in enumerate(exact))  # fmt: skip
        return cls(items, placed, solids, tuple(one for one, step in zip(solids, exact, strict=True) if step.item not in fine),
                   tuple(step.node for step in exact if step.item in fine),
                   tuple(zone for step in steps for zone in step.zones) + tuple(step.node for step in loose),
                   tuple(step.node for step in loose if step.item in fine), covered)  # fmt: skip

    def bounded(self, points: Array) -> NDArray[np.bool_]:
        """Which places are where the shape is known only within limits."""
        return _within(self.zones, points)

    def along(self, then: Ruled, near: float) -> Ruled:
        """The edges of it that run along those a rule came to on the part as it stood (schema 1.19), turning as they did,
        and those these run on into."""
        found = self._ask(then, self.edges, self.plain)
        if self.covered or _comes_by(found.places(), self.lettered, near):
            return self._ask(then, self.lettered_edges, self.solids)
        return found

    def edges_by(self, rule: EdgeRule, near: float) -> Ruled:
        """The edges it comes to. Letters' own are no rule's: the shape is asked without them first, and with them where
        they come within ``near`` of an edge, or something stands over them."""
        found = self._ask(rule, self.edges, self.plain)
        if self.covered or _comes_by(found.places(), self.lettered, near):
            return self._ask(rule, self.lettered_edges, self.solids)
        return found

    @functools.cached_property
    def edges(self) -> Edges:
        """All its edges, but for letters."""
        return self._edges(self.plain)

    @functools.cached_property
    def lettered_edges(self) -> Edges:
        """And with them."""
        return self._edges(self.solids)

    @functools.cached_property
    def _faces(self) -> dict[int, dict[int, _Seen]]:
        return {}

    def _edges(self, solids: Steps) -> Edges:
        boxes = [box(one.node) for one in self.solids if one.adds]
        lo, hi = (tuple(pick(b[k][j] for b in boxes) for j in range(3)) for k, pick in ((0, min), (1, max)))
        return edges_of([(one.node, one.adds) for one in solids], lo, hi)

    def _ask(self, rule: EdgeRule | Ruled, edges: Edges, solids: Steps) -> Ruled:
        if id(edges) not in self._faces:  # whose each edge's faces are: the same whatever the rule
            self._faces[id(edges)] = _faces_of(edges, solids, self.items, self.placed)
        if isinstance(rule, Ruled):
            return _still(edges, self._faces[id(edges)], self.items, rule)
        return ruled(edges, self._faces[id(edges)], self.items, self.placed, rule, functools.partial(_within, self.grooves))


def _within(nodes: Sequence[Node], points: Array) -> NDArray[np.bool_]:
    held = np.zeros(len(points), dtype=np.bool_)
    for node in nodes:
        held |= bound(node, points) <= 1e-6
    return held


def _meet(a: tuple[Vec, Vec], b: tuple[Vec, Vec]) -> bool:
    """Whether two boxes meet, or touch."""
    return all(a[0][k] <= b[1][k] + _FINE and b[0][k] <= a[1][k] + _FINE for k in range(3))


def _comes_by(points: Array, nodes: Sequence[Node], far: float) -> bool:
    """Whether any of some places is within so far of the box of one of some solids."""
    return any(bool(((points >= np.asarray(lo) - far) & (points <= np.asarray(hi) + far)).all(axis=1).any()) for lo, hi in map(box, nodes))


def _faces_of(shape: Edges, steps: Steps, items: Mapping[str, Item], placed: Placed) -> dict[int, _Seen]:
    """Each of a shape's edges as a rule asks of it, whose each face is of all of it; but for letters' own."""
    plain = [k for k, edge in enumerate(shape.edges) if not any(isinstance(shape.sides[n], _Outline) for n in edge.faces)]
    mouths = {(i.id, copy.index): _Mouth(((copy.lean or copy.direction),)) for i in items.values() if PLACE[i.kind].taken
              for copy in placed.copies.get(i.id, ())}  # fmt: skip
    mouths |= {(hollow.shell, hollow.index): _Mouth(_left_open(hollow, placed), (hollow.item, hollow.index)) for hollow in placed.hollows.values()}
    return _whole(shape, _seen(shape, plain, steps), steps, mouths)


def ruled(shape: Edges, seen: Mapping[int, _Seen], items: Mapping[str, Item], placed: Placed, rule: EdgeRule,
          grooved: Callable[[Array], NDArray[np.bool_]] | None = None) -> Ruled:  # fmt: skip
    """The edges of a shape a rule comes to; ``grooved``: where a thread's groove runs, known only within limits."""
    #: Letters' own edges, and a thread's, are no rule's.
    fine = {i.id for i in items.values() if not KINDS[i.kind].ruled_edges}
    found = []
    round_it = _face_loops(shape, seen, items, placed, rule, grooved) if rule.round is not None else None
    for k, one in seen.items():
        edge = shape.edges[k]
        a, b = ({item for item, _ in by} for by in one.by)
        if edge.turn == "smooth" or (a | b) & fine or (rule.every != "any" and edge.turn != rule.every):
            continue
        if rule.of and not (a | b) & {*rule.of}:
            continue
        if rule.between is not None:
            p, q = rule.between
            if not ((p in a and q in b) or (q in a and p in b)):
                continue
        if (a | b) & {*rule.but_not} or (round_it is not None and k not in round_it):
            continue
        if rule.along and not _runs_along(edge, "xyz".index(rule.along)):
            continue
        found.append(k)
    return Ruled(shape, tuple(sorted(_smoothly_on(shape, seen, found))))


def _seen(shape: Edges, wanted: Sequence[int], steps: Steps) -> dict[int, _Seen]:
    """Each of some edges as a rule asks of it."""
    if not wanted:
        return {}
    edges = [shape.edges[k] for k in wanted]
    count = len(edges)
    middle = [len(edge.points) // 2 for edge in edges]
    # Half way along, on the edge itself to a thousandth of its chord: near enough, a face asked a little way in.
    at = np.array([edge.points[k] for edge, k in zip(edges, middle, strict=True)])
    side = np.array([edge.faces for edge in edges])
    out = np.array([edge.out for edge in edges])
    outs = np.stack([np.where(out[:, j], 1.0, -1.0)[:, None] * _facing(shape, side[:, j], at) for j in (0, 1)], axis=1)
    smooth = np.array([edge.turn == "smooth" for edge in edges])
    chord = np.array([edge.points[min(k + 1, len(edge.points) - 1)] - edge.points[max(k - 1, 0)] for edge, k in zip(edges, middle, strict=True)])
    way = np.where(smooth[:, None], chord, np.cross(outs[:, 0], outs[:, 1]))
    way = way / fv.norm(way, axis=1)[:, None]
    into, step = np.empty((count, 2, 3)), np.full((count, 2), _INTO)
    for j in (0, 1):
        along = np.cross(way, outs[:, j])
        along = along / fv.norm(along, axis=1)[:, None]
        # Into the face: away from the other's way out where the edge is outside, along it where it is inside; where it is
        # smooth, on the side the face is there.
        away = (fv.dot(along, outs[:, 1 - j]) < 0.0) != np.array([edge.turn == "outside" for edge in edges])
        if smooth.any():
            left = np.flatnonzero(smooth)
            for far in _FARTHER:
                on, back = (_there(shape, side[left, j], _on(shape, side[left, j], at[left] + sign * far * along[left]), steps, _FINE)
                            for sign in (1.0, -1.0))
                away[left], step[left, j] = back & ~on, far
                left = left[on == back]
        into[:, j] = np.where(away[:, None], -along, along)
    q = np.concatenate([_on(shape, side[:, j], at + step[:, j : j + 1] * into[:, j]) for j in (0, 1)])
    by = _makers(q, np.concatenate([outs[:, 0], outs[:, 1]]), np.where(np.concatenate([smooth, smooth]), _FINE, _OFF), steps)
    return {k: _Seen(at[i], way[i], (outs[i, 0], outs[i, 1]), (into[i, 0], into[i, 1]), (by[i], by[count + i]))
            for i, k in enumerate(wanted)}  # fmt: skip


def _makers(places: Array, out: Array, off: Array, steps: Steps) -> list[Whose]:
    """Who made the shape's face at each of some places on its surfaces, facing ``out`` there, asked ``off`` either side;
    nobody where it is none."""
    count = len(places)
    by: list[set[tuple[str, int]]] = [set() for _ in range(count)]
    in_air, behind = np.zeros(count, dtype=np.bool_), np.zeros(count, dtype=np.bool_)  # held so far, either side
    ends = np.concatenate([places + off[:, None] * out, places - off[:, None] * out])
    for node, adds, whose, _ in steps:
        inside = bound(node, ends) < 0.0
        air, material = inside[:count], inside[count:]
        # Its own surface there, the way round it has it: what was added is behind the face, what was taken in front of it
        # (a rod's foot in the plane of a floor cut beside it faces the other way: the floor is none of its). And the face
        # is there once it is made: a rib's foot on a plate is no face, nor made one by a hole that ends at it later; nor
        # is a hole's mouth, that a rib then covers.
        own = material & ~air if adds else air & ~material
        in_air, behind = (in_air | air, behind | material) if adds else (in_air & ~air, behind & ~material)
        there = behind & ~in_air
        for k in range(count):
            if not there[k]:
                by[k].clear()
            elif own[k]:
                by[k] |= whose
    return [frozenset(made) for made in by]


def _facing(shape: Edges, sides: Array, places: Array) -> Array:
    """The way each of a shape's surfaces faces at its place."""
    found = np.empty(places.shape)
    for n in np.unique(sides).tolist():
        rows = np.flatnonzero(sides == n)
        found[rows] = shape.facing(n, places[rows])
    return found


def _on(shape: Edges, sides: Array, places: Array) -> Array:
    """Places near a surface of a shape's each, moved onto it."""
    places = places.copy()
    for n in np.unique(sides).tolist():
        rows = np.flatnonzero(sides == n)
        for _ in range(4):
            places[rows] -= shape.sides[n].gap(places[rows])[:, None] * shape.facing(n, places[rows])
    return places


def _there(shape: Edges, sides: Array, places: Array, steps: Steps, off: float = _OFF) -> NDArray[np.bool_]:
    """Whether the shape's own surface is a surface of its at each place on that: material on one side, air on the other."""
    out = _facing(shape, sides, places)
    ends = np.concatenate([places + off * out, places - off * out])
    held = np.zeros(len(ends), dtype=np.bool_)
    for node, adds, *_ in steps:
        inside = bound(node, ends) < 0.0
        held = held | inside if adds else held & ~inside
    return np.asarray(held[: len(places)] != held[len(places) :])


def _runs_along(edge: Edge, k: int) -> bool:
    """Whether an edge is straight, along an axis."""
    p = edge.points
    off = np.delete(p - p[0], k, axis=1)
    return not edge.closed and float(np.abs(off).max()) <= _ON


# ----------------------------------------------------------------------
# Faces whole
# ----------------------------------------------------------------------
class _Mouth(NamedTuple):
    """The ways out of a cut, or of the faces a hollow is open on; and the body it hollows, whose its faces are too."""

    ways: tuple[Vec, ...]
    body: tuple[str, int] | None = None


def _left_open(hollow: Hollow, placed: Placed) -> tuple[Vec, ...]:
    """The way out of each face a shell leaves open, on the part: at its foot, into the face it stands or leans on."""
    placed_so = placed.copies[hollow.item][hollow.index]
    copy, motion = upright(placed_so)
    x, y, z = copy.direction
    ways = []
    for name in sorted(hollow.open):
        way = unit(name) if name in DIRECTIONS else (x, y, z) if name == "+end" else (-x, -y, -z)
        if way == (-x, -y, -z):
            ways.append(tuple(-c for c in placed_so.direction))
        else:
            ways.append(way if motion is None else motion.vector(way))
    return tuple(ways)  # type: ignore[arg-type]


def _still(shape: Edges, seen: Mapping[int, _Seen], items: Mapping[str, Item], then: Ruled) -> Ruled:
    """The edges of a shape that run along those a rule came to on it as it stood, all their length, turning as they did."""
    fine = {i.id for i in items.values() if not KINDS[i.kind].ruled_edges}
    meant = [(edge, _places(edge.points, edge.closed)) for edge in (then.all.edges[k] for k in then.mine)]
    found = []
    for k, one in seen.items():
        edge = shape.edges[k]
        if edge.turn == "smooth" or {item for by in one.by for item, _ in by} & fine:
            continue
        same = [(other, at) for other, at in meant if other.turn == edge.turn]
        if all(any(_runs_by(then.all, other, at, p) for other, at in same) for p in _some(_places(edge.points, edge.closed))):
            found.append(k)
    return Ruled(shape, tuple(sorted(_smoothly_on(shape, seen, found))))


def _whole(shape: Edges, seen: Mapping[int, _Seen], steps: Steps, mouths: Mapping[tuple[str, int], _Mouth]) -> dict[int, _Seen]:
    """What each edge's faces are made by, each face all of it: of the edges round one, joined at their corners or across it,
    all that any of them is by. A round's own face is its round, though: where it ends flush with a face, that face goes on
    (a plate's, past a block that stands on it, its upright edges rounded); and a cut's are its wall and its floor, not its
    mouth (``mouths``: the way out of each), where what stands over it is seen from inside, nor a hollow's what it is open
    on (the plate a cup stands on upside down)."""
    rounds_ = frozenset(who for made in steps if made.finish for who in made.whose)

    def its_own(whose: Whose, out: Array) -> Whose:
        over = {who for who in whose if who in mouths
                and any(float(fv.matmul(out, np.asarray(way))) <= -1.0 + _ALONG for way in mouths[who].ways)}  # fmt: skip
        over |= {body for who in over if (body := mouths[who].body) is not None}
        return whose - rounds_ - over

    into: dict[tuple[int, int], tuple[int, int]] = {(k, j): (k, j) for k in seen for j in (0, 1)}

    def head(at: tuple[int, int]) -> tuple[int, int]:
        while into[at] != at:
            at = into[at]
        return at

    corners: dict[tuple[int, int, bool], tuple[int, int]] = {}
    for k in seen:
        edge = shape.edges[k]
        for j in (0, 1):
            for end in edge.ends or ():
                first = corners.setdefault((end, edge.faces[j], edge.out[j]), (k, j))
                into[head((k, j))] = head(first)
    by: dict[tuple[int, int], Whose] = {}
    own: dict[tuple[int, int], Whose] = {}
    faces: dict[tuple[int, bool], list[tuple[int, int]]] = {}
    for at in into:
        there = seen[at[0]].by[at[1]]
        by[head(at)] = by.get(head(at), frozenset()) | there
        own[head(at)] = own.get(head(at), frozenset()) | its_own(there, seen[at[0]].out[at[1]])
        if head(at) == at:
            faces.setdefault((shape.edges[at[0]].faces[at[1]], shape.edges[at[0]].out[at[1]]), []).append(at)
    round_: dict[tuple[int, int], list[tuple[Array, Array]]] = {}  # by an edge of each loop: places by all of its, and the ways in
    for k, j in into:
        round_.setdefault(head((k, j)), []).extend(_along_it(shape, shape.edges[k], j, seen[k]))
    # And what lies within a face, none of its edges its own (a block's foot in the plane of the wider one's it stands in).
    for m, (side, place, way, there) in enumerate(_spots(shape, {key: frozenset().union(*(by[a] for a in loops)) for key, loops in faces.items()}, steps)):
        spot = (-1 - m, 0)
        into[spot], by[spot], own[spot], round_[spot] = spot, there, its_own(there, way), [(place, np.zeros(3))]
        faces[side].append(spot)
    for (n, _), loops in faces.items():
        apart: set[tuple[int, int]] = set()
        joined = True
        while joined:  # (two by the same are looked at once one of them is found to go on by another)
            joined = False
            for (i, a), (j, b) in combinations(enumerate(loops), 2):
                first, second = head(a), head(b)
                if first == second or by[first] == by[second] or (i, j) in apart:
                    continue
                if not _across_it(shape, n, round_[a], round_[b], steps):
                    apart.add((i, j))
                    continue
                into[first], joined = second, True
                by[second] |= by[first]
                own[second] |= own[first]
    whole = {at: own[head(at)] or by[head(at)] for at in into if at[0] >= 0}
    return {k: replace(one, by=(whole[k, 0], whole[k, 1])) for k, one in seen.items()}


def _spots(shape: Edges, faces: Mapping[tuple[int, bool], Whose], steps: Steps) -> list[tuple[tuple[int, bool], Array, Array, Whose]]:
    """Places within a shape's faces (by surface, and whether each faces its way) on what else made some of them than is
    seen at their edges: the face, the place, the way out there and whose it is."""
    found = []
    for made in steps:
        for leaf in leaves(made.node):
            for patch in patches(leaf, made.node.lo, made.node.hi):
                few, many = _places_on(patch), None
                for n in {n for n, _ in faces}:
                    near = few.near(shape, n)
                    if not len(near):
                        continue
                    for sign in (True, False):
                        if (n, sign) not in faces or made.whose <= faces[n, sign]:
                            continue
                        there = few.whose(shape, n, near, sign, steps)
                        if not any(made.whose <= by for *_, by in there) and isinstance(shape.sides[n], _Flat) == isinstance(patch, FlatPatch):
                            # Its own no more at any of these: looked for closer (what a hollow leaves of a block's foot, a
                            # rim round it 0.67 mm wide).
                            many = many or _places_on(patch, closer=True)
                            there = many.whose(shape, n, many.near(shape, n), sign, steps)
                        found += [((n, sign), place, way, by) for place, way, by in there if by - faces[n, sign]]
    return found


@dataclass(frozen=True, eq=False)
class _Places:
    """Places on a piece of a solid's surface, and the ways out of it there; and one beside each, both ways: a face it only
    touches at a place goes on elsewhere (the top a round as deep as half the block ends in, half way across it)."""

    at: Array
    square: Array
    beside: tuple[Array, Array]

    def near(self, shape: Edges, n: int) -> NDArray[np.intp]:
        """Which are on one of a shape's surfaces, and along it (a rim's place is on the bevel's cone too)."""
        if not len(self.at):
            return np.zeros(0, dtype=np.intp)
        rows = np.flatnonzero(functools.reduce(np.logical_and, (np.abs(shape.sides[n].gap(p)) <= _ON for p in (self.at, *self.beside))))
        return rows[np.abs(fv.dot(shape.facing(n, self.at[rows]), self.square[rows])) > 1.0 - _ALONG] if len(rows) else rows

    def whose(self, shape: Edges, n: int, rows: NDArray[np.intp], sign: bool, steps: Steps) -> list[tuple[Array, Array, Whose]]:
        """Some of them, each with the way out of the shape's face there and whose that is, there and beside: where a round
        starts from a wall, the place is both's, and that wall no face of the round's."""
        if not len(rows):
            return []
        out = [(1.0 if sign else -1.0) * shape.facing(n, p[rows]) for p in (self.at, *self.beside)]
        by = [_makers(p[rows], way, np.full(len(rows), _OFF), steps) for p, way in zip((self.at, *self.beside), out, strict=True)]
        return [(place, way, frozenset.intersection(*each)) for place, way, each in zip(self.at[rows], out[0], zip(*by, strict=True), strict=True)]


def _places_on(patch: Patch, closer: bool = False) -> _Places:
    """A few places on a piece of a solid's surface, spread over it; or many (``closer``), and of a flat one, along its edge."""
    within = (np.arange(_CLOSER) + 0.5) / _CLOSER if closer else _WITHIN
    u, v = (np.repeat(within, len(within)) * patch.size[0], np.tile(within, len(within)) * patch.size[1])
    far = [_BESIDE * size for size in patch.size]
    if closer and isinstance(patch, FlatPatch):
        a, b = patch.shape.lo
        _, ea, eb, na, nb = patch.shape.edge(u + a, v + b)
        u, v = np.concatenate([u, ea - 2.0 * _BY_IT * na - a]), np.concatenate([v, eb - 2.0 * _BY_IT * nb - b])
        far = [_BY_IT, _BY_IT]
    places, square, on = patch.at(u, v)
    return _Places(places[on], square[on], (patch.at(u + far[0], v)[0][on], patch.at(u, v + far[1])[0][on]))


def _along_it(shape: Edges, edge: Edge, j: int, one: _Seen) -> list[tuple[Array, Array]]:
    """Places along an edge, its middle first, each with the way into one of its faces there."""
    found = [(one.at, one.into[j])]
    count = len(edge.points)
    if edge.closed and count >= _ROUND:  # (a little loop's far side is seen past it from its middle alone)
        rows = (count // 2 + np.arange(_ROUND) * count // _ROUND) % count
        along = edge.points[(rows + 1) % count] - edge.points[rows - 1]
        ways = np.cross(shape.facing(edge.faces[j], edge.points[rows]), along)
        ways = ways / fv.norm(ways, axis=1)[:, None]
        sign = 1.0 if float(fv.matmul(ways[0], one.into[j])) > 0.0 else -1.0
        found += [(at, sign * way) for at, way in zip(edge.points[rows[1:]], ways[1:], strict=True)]
    return found


def _few(places: Sequence[tuple[Array, Array]]) -> Sequence[tuple[Array, Array]]:
    """As many of some places as are looked from, spread along them."""
    return places if len(places) <= _LOOKS else [places[k * len(places) // _LOOKS] for k in range(_LOOKS)]


def _across_it(shape: Edges, n: int, some: Sequence[tuple[Array, Array]], others: Sequence[tuple[Array, Array]], steps: Steps) -> bool:
    """Whether a face goes on from by one loop of its edges to by another, straight across from any edge to any."""
    t = ((np.arange(_ACROSS) + 0.5) / _ACROSS)[:, None]
    for at, way in _few(some):
        p = at + _INTO * way
        ends = [(beside + _INTO * back) - p for beside, back in _few(others)]
        places = np.concatenate([p + t * to for to in ends])
        sides = np.full(len(places), n)
        there = _there(shape, sides, _on(shape, sides, places), steps)
        if any(_all_across(shape, n, p, ends[k], steps) for k in np.flatnonzero(there.reshape(len(ends), _ACROSS).all(axis=1))):
            return True
    return False


def _all_across(shape: Edges, n: int, p: Array, to: Array, steps: Steps) -> bool:
    """Whether a face is there all the way straight across from ``p`` by ``to``: between each two places where another
    surface of the shape crosses the way (a wall however thin is between two)."""
    t = np.linspace(0.0, 1.0, _ACROSS + 1)
    cuts = [0.0, 1.0]
    for m, side in enumerate(shape.sides):
        if m == n:
            continue
        gap = side.gap(p + t[:, None] * to)
        for i in np.flatnonzero((gap[:-1] < 0.0) != (gap[1:] < 0.0)):
            lo, hi, below = float(t[i]), float(t[i + 1]), bool(gap[i] < 0.0)
            for _ in range(_HALVED):
                middle = (lo + hi) / 2
                if bool(side.gap((p + middle * to)[None])[0] < 0.0) == below:
                    lo = middle
                else:
                    hi = middle
            cuts.append((lo + hi) / 2)
    cuts.sort()
    middles = np.array([(a + b) / 2 for a, b in pairwise(cuts) if b - a > 1e-9])
    places = p + middles[:, None] * to
    sides = np.full(len(places), n)
    return bool(_there(shape, sides, _on(shape, sides, places), steps).all())


# ----------------------------------------------------------------------
# A face's own edges
# ----------------------------------------------------------------------
def _face_loops(shape: Edges, seen: Mapping[int, _Seen], items: Mapping[str, Item], placed: Placed,
                rule: EdgeRule, grooved: Callable[[Array], NDArray[np.bool_]] | None) -> set[int]:  # fmt: skip
    """The edges of the face a rule names, on every copy of its item: all, or those of its outer boundary, or of the
    boundaries of what is cut into it."""
    assert rule.round is not None
    name, face = rule.round.item, rule.round.face
    #: What hollows it: its inside faces are those the hollow made too.
    hollows = {i.id for i in items.values() if ORACLE[i.kind].hollows and i.get("of") == name}
    found: set[int] = set()
    for index, one in _named(items[name], face, placed):
        if rule.loop and isinstance(one, _Rest):
            raise OtherEdgeError(f"only a flat face has an outer edge and inner ones, not {name}'s {face}")
        mine: dict[int, tuple[Array, Array]] = {}  # each with the way out of the face, and into it (smooth ones close a loop)
        for k, at in seen.items():
            for n, by, out, into in zip(shape.edges[k].faces, at.by, at.out, at.into, strict=True):
                if (name, index) in by and any(item in hollows for item, _ in by) == face.startswith(_INNER) and one.holds(
                        isinstance(shape.sides[n], _Flat), at.at, out):  # fmt: skip
                    mine[k] = (out, into)
        if not rule.loop:
            found |= set(mine)
            continue
        for loop in _loops(shape, mine):
            if any(count % 2 for count in Counter(end for k in loop for end in shape.edges[k].ends or ()).values()):
                raise NotToldError(f"letters run across the edges of {name}'s {face}: which are outer isn't told")
            if grooved is not None and grooved(np.concatenate([shape.edges[k].points for k in loop])).any():
                raise NotToldError(f"a thread's groove runs across the edges of {name}'s {face}: which are outer isn't told")
            area = sum(_swept(shape.edges[k], *mine[k]) for k in loop)
            if (area > 0.0) == (rule.loop == "outer"):
                found |= set(loop)
    return found


#: What the names of a hollowed body's inside faces begin with.
_INNER = "inner "


@dataclass(frozen=True)
class _Plane:
    """One of an item's flat faces as its own solid has it, whether or not anything can be placed on it: which way it
    faces, and a place on it where others of its faces may face that way too."""

    way: Vec
    at: Vec | None

    def holds(self, flat: bool, at: Array, out: Array) -> bool:
        way = np.asarray(self.way)
        return flat and float(fv.matmul(out, way)) > 1.0 - _ALONG and (
            self.at is None or abs(float(fv.matmul(at - np.asarray(self.at), way))) <= _ON)


@dataclass(frozen=True)
class _Rest:
    """The rest of its faces, none of its flat ones: a rod's side, an outline's sides all round, a round-ended tab's end;
    of what is bored, its outside or its bore (``bore``; None: of what isn't); of a hollow, what runs square to its ends
    (``square``: not the bevels and rounds that follow its body's). Nor its foot's underside, where it stands on a round
    ``host``: that follows the host."""

    host: Face | None
    ends: tuple[_Plane, ...]
    axis: tuple[Vec, Vec]
    bore: bool | None
    square: bool

    def holds(self, flat: bool, at: Array, out: Array) -> bool:
        if any(end.holds(flat, at, out) for end in self.ends) or (self.host is not None and _along_host(self.host, at, out)):
            return False
        point, axis = np.asarray(self.axis[0]), np.asarray(self.axis[1])
        if self.square and abs(float(fv.matmul(out, axis))) > _ALONG:
            return False
        if self.bore is None:
            return True
        away = at - point
        return (float(fv.matmul(out, away - float(fv.matmul(away, axis)) * axis)) < 0.0) == self.bore


def _named(item: Item, face: str, placed: Placed) -> list[tuple[int, _Plane | _Rest]]:
    """The face a name says, on each copy of its item. A hollow has none inside where it is open."""
    copies = [copy for copy in placed.copies[item.id]
              if not (hollow := placed.hollows.get((item.id, copy.index))) or face.removeprefix(_INNER) not in hollow.open
              or not face.startswith(_INNER)]  # fmt: skip
    inner = _INNER if face.startswith(_INNER) else ""
    names = [name for name in KINDS[item.kind].faces if name.startswith(_INNER) == bool(inner)]
    found: list[tuple[int, _Plane | _Rest]] = []
    for copy in copies:
        flats = _flats(item, copy, names)
        if face in flats:
            found.append((copy.index, flats[face]))
            continue
        # Its foot's flat end is none of the rest either, though a boss's has no name.
        flats |= _flats(item, copy, (inner + "+end", inner + "-end"))
        up, motion = upright(copy)
        axis = (up.point, up.direction) if motion is None else (motion.point(up.point), motion.vector(up.direction))
        host = placed.faces.get(copy.host[:2], {}).get(copy.host[2]) if copy.host is not None else None
        found.append((copy.index, _Rest(host, tuple(flats.values()), axis, face == "bore" if "bore" in names else None, bool(inner))))
    return found


def _along_host(face: Face, at: Array, out: Array) -> bool:
    """Whether a face there runs along a ball's surface, a rod's side or a cone's: a place on it, and facing square to it."""
    if isinstance(face, FlatFace):
        return False
    frame = face.placed_frame
    away, axis = at - np.asarray(frame.origin), np.asarray(frame.n)
    slope, radius = 0.0, face.radius if isinstance(face, (RoundBall, RoundSide)) else 0.0
    if not isinstance(face, RoundBall):
        high = float(fv.matmul(away, axis))
        away = away - high * axis
        if not isinstance(face, RoundSide):
            slope = (face.end_radius - face.start_radius) / face.length
            radius = face.start_radius + slope * high
    far = float(fv.norm(away))
    way = (away / far - slope * axis) / math.sqrt(1.0 + slope * slope)
    return abs(far - radius) <= _ON * math.sqrt(1.0 + slope * slope) and abs(float(fv.matmul(out, way))) > 1.0 - _ALONG


def _flats(item: Item, copy: Copy, names: Iterable[str]) -> dict[str, _Plane]:
    """A copy's flat faces, of some names."""
    up, motion = upright(copy)
    point, way = up.point, up.direction
    own = PLACE[item.kind]
    named: dict[str, _Plane] = {}
    for name in names:
        plain = name.removeprefix(_INNER)
        height: float | None = None
        if plain in ("+end", "-end"):
            n = way if plain == "+end" else (-way[0], -way[1], -way[2])
            height = own.end_height(item, plain == "+end")
        elif plain == "bottom":
            n = way
        elif plain[0] in "+-":
            n = unit(plain)
            if own.round_ended(item) and n == way:
                continue  # no flat face
        else:
            continue
        if plain != name:  # out of the material: into the hollow
            n = (-n[0], -n[1], -n[2])
        if copy.lean is not None and plain == name and n == (-way[0], -way[1], -way[2]):  # its foot, in the face it leans on
            named[name] = _Plane((-copy.direction[0], -copy.direction[1], -copy.direction[2]), None)
            continue
        at = None if height is None else (point[0] + height * way[0], point[1] + height * way[1], point[2] + height * way[2])
        named[name] = _Plane(n if motion is None else motion.vector(n), at if at is None or motion is None else motion.point(at))
    return named


def _loops(shape: Edges, mine: Mapping[int, tuple[Array, Array]]) -> list[list[int]]:
    """A flat face's edges, each with the way out of the face and into it, in the loops they make: each goes round one
    piece of what isn't the face. Where two touch (a boss as wide as what is left beside the face's edge), the edges on
    either side of the same air are one's: what is round the face's edge is no part of what is round the boss."""
    at: dict[int, list[tuple[int, bool]]] = {}
    for k in mine:
        for end, first in zip(shape.edges[k].ends or (), (True, False), strict=False):
            at.setdefault(end, []).append((k, first))
    beside: dict[tuple[int, bool], list[int]] = {}
    for ends in at.values():
        for one in ends:
            beside[one] = [_over_the_air(shape, mine, ends, one)] if len(ends) > 2 and len(ends) % 2 == 0 else [k for k, _ in ends if k != one[0]]
    left, found = set(mine), []
    while left:
        waiting, loop = [left.pop()], []
        while waiting:
            k = waiting.pop()
            loop.append(k)
            for first in (True, False) if shape.edges[k].ends else ():
                for other in beside[k, first]:
                    if other in left:
                        left.discard(other)
                        waiting.append(other)
        found.append(loop)
    return found


def _over_the_air(shape: Edges, mine: Mapping[int, tuple[Array, Array]], ends: Sequence[tuple[int, bool]], one: tuple[int, bool]) -> int:
    """At a corner where several of a flat face's edges end, the next round it from one on the side the face isn't. The
    ways they leave are held where the nearest place on any of them is: two that leave alike bend apart there."""
    out, into = mine[one[0]]
    near = min(float(fv.norm(p[1] - p[0])) for k, first in ends for p in (shape.edges[k].points[:: 1 if first else -1],))

    def way(end: tuple[int, bool]) -> Array:
        p = shape.edges[end[0]].points[:: 1 if end[1] else -1]
        if len(p) < 3:
            return np.asarray(p[1] - p[0])
        # Along the curve through its first three places, so far from the corner.
        a, b = p[1] - p[0], p[2] - p[0]
        s = float(fv.norm(a))
        t = s + float(fv.norm(p[2] - p[1]))
        return np.asarray(near * (near - t) / (s * (s - t)) * a + near * (near - s) / (t * (t - s)) * b)

    along = way(one)
    along = along / float(fv.norm(along))
    square = np.asarray(np.cross(out, along))
    middle = shape.edges[one[0]]
    step = middle.points[len(middle.points) // 2] - middle.points[len(middle.points) // 2 - 1]
    # The face on its left as it leaves the corner, or on its right: turned the other way from there, the air comes first.
    left = (float(fv.matmul(np.asarray(np.cross(out, step)), into)) > 0.0) == one[1]
    turns = []
    for k, first in ends:
        if (k, first) == one:
            continue
        v = way((k, first))
        turn = fs.atan2(float(fv.matmul(v, square)), float(fv.matmul(v, along))) % (2.0 * math.pi)
        turns.append((2.0 * math.pi - turn if left else turn, k))
    return min(turns)[1]


def _swept(edge: Edge, out: Array, into: Array) -> float:
    """What an edge adds to twice its loop's area, run with its flat face on its left."""
    p = edge.points
    q = np.concatenate([p, p[:1]]) if edge.closed else p
    k = len(p) // 2
    step = q[min(k + 1, len(q) - 1)] - q[min(k + 1, len(q) - 1) - 1]
    way = 1.0 if float(fv.matmul(np.asarray(np.cross(out, step)), into)) > 0.0 else -1.0
    return way * float(fv.dot(np.asarray(np.cross(q[:-1], q[1:])), np.broadcast_to(out, q[1:].shape)).sum())


# ----------------------------------------------------------------------
# Running on smoothly
# ----------------------------------------------------------------------
def _leaving(shape: Edges, edge: Edge, first: bool) -> Array:
    """The way an edge leaves its corner, at its first place or its last."""
    p = edge.points if first else edge.points[::-1]
    n, m = (shape.facing(k, p[:1])[0] for k in edge.faces)
    way = np.asarray(np.cross(n, m), dtype=np.float64)
    long = float(fv.norm(way))
    chord = p[1] - p[0]
    if long < 1e-9:  # (its two faces touch there)
        return np.asarray(chord / float(fv.norm(chord)))
    way = way / long
    return way if float(fv.matmul(way, chord)) > 0.0 else -way


def _meeting(shape: Edges, mine: Iterable[int]) -> dict[int, list[tuple[int, bool]]]:
    """At each corner, the edges that end there: which, and whether it is their first place."""
    at: dict[int, list[tuple[int, bool]]] = {}
    for k in mine:
        ends = shape.edges[k].ends
        if ends is not None:
            at.setdefault(ends[0], []).append((k, True))
            at.setdefault(ends[1], []).append((k, False))
    return at


def _next(shape: Edges, at: Mapping[int, Sequence[tuple[int, bool]]], k: int, first: bool) -> tuple[int, bool] | None:
    """The edge another runs on into smoothly past its first place (or its last), turning the same way; None: none, or
    more than one."""
    ends = shape.edges[k].ends
    if ends is None:
        return None
    way = _leaving(shape, shape.edges[k], first)
    found = [(j, start) for j, start in at.get(ends[0 if first else 1], ()) if (j, start) != (k, first)
             and shape.edges[j].turn == shape.edges[k].turn
             and float(fv.matmul(way, _leaving(shape, shape.edges[j], start))) < -1.0 + _ALONG]  # fmt: skip
    return found[0] if len(found) == 1 else None


def _smoothly_on(shape: Edges, seen: Mapping[int, _Seen], mine: Iterable[int]) -> set[int]:
    """Edges, and those they run on into smoothly: a ball rolled along the one rolls on along the other."""
    at = _meeting(shape, seen)
    found, waiting = set(mine), list(mine)
    while waiting:
        k = waiting.pop()
        for first in (True, False):
            on = _next(shape, at, k, first)
            if on is not None and on[0] not in found:
                found.add(on[0])
                waiting.append(on[0])
    return found


# ----------------------------------------------------------------------
# As a rounding's chains
# ----------------------------------------------------------------------
def chains(found: Ruled) -> list[tuple[list[rounds.Chain], bool]]:
    """What a rule comes to, as a rounding makes it: the outside edges, and, filled, the inside ones, each run of them
    that goes on smoothly one chain. An end is clean where a flat face stands square across it and none of the others'
    ends."""
    shape, mine = found.all, found.mine
    at = _meeting(shape, mine)
    chained: list[tuple[list[rounds.Chain], bool]] = []
    for turn, fill in (("outside", False), ("inside", True)):
        left = [k for k in mine if shape.edges[k].turn == turn]
        out: list[rounds.Chain] = []
        while left:
            run = _run(shape, at, left[0])
            for k, _ in run[0]:
                left.remove(k)
            out.append(_chain(shape, at, *run))
        if out:
            chained.append((out, fill))
    return chained


def _run(shape: Edges, at: Mapping[int, Sequence[tuple[int, bool]]], k: int) -> tuple[list[tuple[int, bool]], bool]:
    """The edges that run on smoothly either way from one, in order, each with whether it is run the way of its places;
    and whether they close."""
    if shape.edges[k].closed:
        return [(k, True)], True
    run = [(k, True)]
    for forward in (True, False):
        while True:
            j, along = run[-1] if forward else run[0]
            on = _next(shape, at, j, (not along) if forward else along)
            if on is None:
                break
            if on[0] == run[0][0] if forward else on[0] == run[-1][0]:
                return run, True
            step = (on[0], on[1] if forward else not on[1])
            run = [*run, step] if forward else [step, *run]
    return run, False


def _chain(shape: Edges, at: Mapping[int, Sequence[tuple[int, bool]]], run: Sequence[tuple[int, bool]],
           closed: bool) -> rounds.Chain:  # fmt: skip
    edges = tuple(_as_rounded(shape, shape.edges[k], along) for k, along in run)
    if closed:
        return rounds.Chain(edges, closed=True, smooth=(True,) * len(edges))
    clean = []
    for (k, along), first in ((run[0], True), (run[-1], False)):
        edge = shape.edges[k]
        assert edge.ends is not None
        starts = along == first
        corner = shape.corners[edge.ends[0 if starts else 1]]
        way = _leaving(shape, edge, starts)
        square = any(isinstance(shape.sides[n], _Flat) and n not in edge.through
                     and abs(float(fv.matmul(shape.facing(n, corner.at[None, :])[0], way))) > 1.0 - 1e-9
                     for n in corner.sides)  # fmt: skip
        clean.append(square and len(at[edge.ends[0 if starts else 1]]) == 1)
    return rounds.Chain(edges, smooth=(True,) * (len(edges) - 1), clean=(clean[0], clean[1]))


def _as_rounded(shape: Edges, edge: Edge, along: bool) -> rounds.Edge:
    """An edge as :mod:`.rounds` has it: straight, or round a circle, between two faces each seen in its section as a
    line or a circle."""
    points = edge.points if along else edge.points[::-1]
    sides = [(shape.sides[n], out) for n, out in zip(edge.faces, edge.out, strict=True)]
    material = edge.turn == "outside"  # what the rounding is of: the material's corner, or the air's
    line = points[-1] - points[0]
    straight = not edge.closed and float(fv.norm(np.cross(points - points[0], line / float(fv.norm(line))), axis=1).max()) <= _ON
    if straight:
        w = line / float(fv.norm(line))
        k = int(np.argmin(np.abs(w)))
        u = np.asarray(np.cross(np.eye(3)[k], w), dtype=np.float64)
        u = u / float(fv.norm(u))
        v = np.asarray(np.cross(w, u), dtype=np.float64)
        b1, b2 = (_across(side, out == material, points[0], u, v) for side, out in sides)
        return rounds.StraightEdge(_vec(points[0]), _vec(w), float(fv.norm(line)), _vec(u), _vec(v), b1, b2)
    centre, axis = _about(sides, points)
    w = axis
    out0 = points[0] - centre
    rho = float(fv.norm(out0))
    u = out0 / rho
    v = np.asarray(np.cross(w, u), dtype=np.float64)
    if float(fv.matmul(points[1] - points[0], v)) < 0.0:  # (anticlockwise about its axis)
        w, v = -w, -v
    sweep = 2.0 * math.pi
    if not edge.closed:
        last = points[-1] - centre
        sweep = fs.atan2(float(fv.matmul(last, v)), float(fv.matmul(last, u))) % (2.0 * math.pi)
    b1, b2 = (_round_it(side, out == material, centre, w, rho) for side, out in sides)
    return rounds.RoundEdge(_vec(centre), _vec(w), _vec(u), _vec(v), rho, 0.0, b1, b2, 0.0, sweep)


def _across(side: _Side, outward: bool, at: Array, u: Array, v: Array) -> rounds.Boundary:
    """A face in the plane square to a straight edge of it: a flat one's line, or a round one's circle."""
    way = 1.0 if outward else -1.0
    if isinstance(side, _Flat):
        return rounds.Line2((way * float(fv.matmul(side.n, u)), way * float(fv.matmul(side.n, v))))
    if isinstance(side, _Turned) and side.nz == 0.0:
        off = np.asarray(side.frame.origin) - at
        return rounds.Circle2((float(fv.matmul(off, u)), float(fv.matmul(off, v))), side.c / side.nr, outward)
    raise OtherEdgeError(f"a straight edge of a slanting side, by {_said(at)}")


def _about(sides: Sequence[tuple[_Side, bool]], points: Array) -> tuple[Array, Array]:
    """The middle of the circle an edge is an arc of, and its axis, both its faces turned about that."""
    lines = []  # the axis each is turned about: a place on it, and its way; or any line through a ball's middle
    for side, _ in sides:
        if isinstance(side, _Turned):
            lines.append((np.asarray(side.frame.origin), np.asarray(side.frame.w)))
        elif isinstance(side, _Ring):
            lines.append((np.asarray(side.solid.frame.origin), np.asarray(side.solid.frame.w)))
    balls = [np.asarray(side.solid.centre) for side, _ in sides if isinstance(side, _Sphere)]
    flats = [side.n for side, _ in sides if isinstance(side, _Flat)]
    if lines:
        origin, axis = lines[0]
    elif balls and (flats or len(balls) == 2):
        origin = balls[0]
        axis = flats[0] if flats else (balls[1] - balls[0]) / float(fv.norm(balls[1] - balls[0]))
    else:
        raise OtherEdgeError(f"an edge that is no circle, by {_said(points[0])}")
    high = float(fv.matmul(points[0] - origin, axis))
    centre = origin + high * axis
    rho = float(fv.norm(points[0] - centre))
    far = points - centre
    flat = float(np.abs(fv.matmul(far, axis)).max()) <= _ON and float(np.abs(fv.norm(far, axis=1) - rho).max()) <= _ON
    if not flat or rho <= _ON:
        raise OtherEdgeError(f"an edge that is no circle, by {_said(points[0])}")
    for place, way in (*lines, *((ball, axis) for ball in balls), *((centre, n) for n in flats)):
        off = place - centre
        if (float(fv.norm(np.cross(way, axis))) > 1e-9
                or float(fv.norm(off - float(fv.matmul(off, axis)) * axis)) > _ON):  # fmt: skip
            raise OtherEdgeError(f"an edge whose faces aren't turned about one line, by {_said(points[0])}")
    return centre, np.asarray(axis, dtype=np.float64)


def _round_it(side: _Side, outward: bool, centre: Array, w: Array, rho: float) -> rounds.Boundary:
    """A face in the half plane from an edge's axis through it: out from the axis, and along it from the edge's plane."""
    way = 1.0 if outward else -1.0
    if isinstance(side, _Flat):
        return rounds.Line2((0.0, way * math.copysign(1.0, float(fv.matmul(side.n, w)))))
    if isinstance(side, _Turned):
        up = math.copysign(1.0, float(fv.matmul(np.asarray(side.frame.w), w)))
        return rounds.Line2((way * side.nr, way * up * side.nz))
    if isinstance(side, _Sphere):
        high = float(fv.matmul(np.asarray(side.solid.centre) - centre, w))
        return rounds.Circle2((0.0, high), side.solid.r, outward)
    if isinstance(side, _Ring):
        high = float(fv.matmul(np.asarray(side.solid.frame.origin) - centre, w))
        return rounds.Circle2((side.solid.big, high), side.solid.r, outward)
    raise OtherEdgeError(f"an edge of a face Forge doesn't round along, {rho:.4g} mm round")


# ----------------------------------------------------------------------
# What was confirmed
# ----------------------------------------------------------------------
def agrees(found: Ruled, confirmed: Sequence[FoundEdge], bounded: Callable[[Array], NDArray[np.bool_]]) -> str | None:
    """Why what the person confirmed isn't what the rule comes to on the spec's own shape, if it isn't: an edge of it
    that no confirmed one runs along, or one confirmed that isn't there. Not asked where the shape is only ``bounded``."""
    shape = found.all
    mine = [(shape.edges[k], _places(shape.edges[k].points, shape.edges[k].closed)) for k in found.mine]

    theirs = [(edge.turn, _along(edge)) for edge in confirmed]
    for edge, at in mine:
        for share in (0.5, 0.2, 0.8):
            p = at[int(share * (len(at) - 1))]
            if not bool(bounded(p[None, :])[0]) and not any(
                    turn == edge.turn and _off(p, line) <= _NEAR for turn, line in theirs):  # fmt: skip
                return f"the edge by {_said(edge.points[len(edge.points) // 2])} meets the rule, and isn't among them"
    for turn, line in theirs:
        p = line[len(line) // 2]
        if not bool(bounded(p[None, :])[0]) and not any(turn == edge.turn and _runs_by(shape, edge, at, p) for edge, at in mine):
            return f"the edge by {_said(p)} doesn't meet the rule"
    return None


def unsaid(found: Ruled, confirmed: Sequence[FoundEdge] | None, bounded: Callable[[Array], NDArray[np.bool_]]) -> None:
    """Raises :class:`~.euler.NotToldError` where the rule comes to an edge that is all where the shape is only bounded (a
    mitre two roundings meet in, a rod's end its thread runs out at), and none confirmed runs along it: whether it is there
    isn't told."""
    for k in found.mine:
        edge = found.all.edges[k]
        at = _places(edge.points, edge.closed)
        some = _some(at)
        if bool(bounded(some).all()) and not any(_off(some[0], _along(one)) <= _NEAR for one in confirmed or ()):
            raise NotToldError(f"an edge by {_said(some[0])} is where others' rounds meet, or a thread's groove runs, known only within limits")


def _runs_by(shape: Edges, edge: Edge, at: Array, p: Array) -> bool:
    """Whether an edge of a shape, through the places ``at``, runs by a place: on both its faces, and by a chord as near as
    they turn there."""
    if any(abs(float(shape.sides[n].gap(p[None, :])[0])) > _NEAR for n in edge.faces):
        return False
    way = at[1:] - at[:-1]
    long = fv.norm(way, axis=1)
    turn = fv.norm((way / long[:, None])[1:] - (way / long[:, None])[:-1], axis=1)
    turn = np.maximum(np.concatenate([[0.0], turn]), np.concatenate([turn, [0.0]]))
    return bool(np.any(_offs(p, at) <= 0.3 * long * turn + _NEAR))


def _some(at: Array) -> Array:
    """Places half way along a line through places in order, and either side of that."""
    return np.asarray(at[[int(share * (len(at) - 1)) for share in (0.5, 0.2, 0.8)]])


def _places(points: Array, closed: bool) -> Array:
    return np.concatenate([points, points[:1]]) if closed else points


def _along(edge: FoundEdge) -> Array:
    """Places along a confirmed edge, near enough together that none of it is far from the lines between them."""
    if edge.centre is None or edge.axis is None:
        return np.array(edge.ends)
    centre, w = np.array(edge.centre), np.array(edge.axis)
    if edge.ends:
        u = np.array(edge.ends[0]) - centre
        last = np.array(edge.ends[1]) - centre
    else:
        u = np.asarray(np.cross(np.eye(3)[int(np.argmin(np.abs(w)))], w), dtype=np.float64)
        last = u
    u = u / float(fv.norm(u))
    v = np.asarray(np.cross(w, u), dtype=np.float64)
    turn = fs.atan2(float(fv.matmul(last, v)), float(fv.matmul(last, u))) % (2.0 * math.pi) if edge.ends else 2.0 * math.pi
    count = max(8, int(turn / 0.02 * math.sqrt(max(edge.radius, 1.0) / 10.0)) + 1)
    a = turn * np.arange(count + 1) / count
    return np.asarray(centre + edge.radius * (fv.cos(a)[:, None] * u + fv.sin(a)[:, None] * v))


def _offs(p: Array, line: Array) -> Array:
    """How far a place is from each stretch of a line through places in order."""
    a, step = line[:-1], line[1:] - line[:-1]
    long = np.maximum(fv.dot(step, step), 1e-300)
    t = np.clip(fv.dot(p - a, step) / long, 0.0, 1.0)
    return np.asarray(fv.norm(p - (a + t[:, None] * step), axis=1))


def _off(p: Array, line: Array) -> float:
    return float(_offs(p, line).min())


def _vec(v: Array) -> Vec:
    return (float(v[0]), float(v[1]), float(v[2]))


def _said(at: Array) -> str:
    return "(" + ", ".join(f"{float(c):.4g}" for c in at) + ")"
